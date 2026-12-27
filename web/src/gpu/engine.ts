/**
 * SILICA WebGPU Visualization Engine (with automatic Canvas 2D fallback).
 *
 * Manages:
 * - Zero-copy WASM heat buffer -> WebGPU storage buffer upload
 * - GPU Compute Shader pass for smooth thermal decay + persistent wafer etching
 * - 2D Infinite-Zoom Hilbert / Linear Wafer renderer
 * - 3D Orbitable Thermal Heightfield renderer (256x256 mesh)
 * - Exact screen-to-memory picking for live hover tooltips & Cosmic-Ray bit-flipping
 */

import { GRID_SIZE, hilbertD2XY, hilbertXY2D } from './hilbert';
import { HEAT_DECAY_WGSL, VIEW_2D_WGSL, VIEW_3D_WGSL } from './shaders';

export type LayoutMode = 'hilbert' | 'linear';
export type ViewMode = '2d' | '3d';

export interface CameraState {
  panX: number;
  panY: number;
  zoom: number;
  yaw: number;
  pitch: number;
  distance: number;
}

export class SilicaRenderer {
  public readonly canvas: HTMLCanvasElement;
  public readonly backend: 'webgpu' | 'canvas2d';

  // WebGPU resources
  private device?: GPUDevice;
  private context?: GPUCanvasContext;
  private format: GPUTextureFormat = 'bgra8unorm';
  private deltaHeatBuf?: GPUBuffer;
  private thermalBuf?: GPUBuffer;
  private hilbertLutBuf?: GPUBuffer;
  private decayUniformBuf?: GPUBuffer;
  private uniform2DBuf?: GPUBuffer;
  private uniform3DBuf?: GPUBuffer;

  private computePipeline?: GPUComputePipeline;
  private computeBindGroup?: GPUBindGroup;

  private pipeline2D?: GPURenderPipeline;
  private bindGroup2D?: GPUBindGroup;

  private pipeline3D?: GPURenderPipeline;
  private bindGroup3D?: GPUBindGroup;
  private mesh3DVertexBuf?: GPUBuffer;
  private mesh3DIndexBuf?: GPUBuffer;
  private mesh3DIndexCount = 0;
  private depthTex?: GPUTexture;
  private depthW = 0;
  private depthH = 0;

  // Canvas 2D fallback resources
  private ctx2d?: CanvasRenderingContext2D;
  private fallbackImg?: ImageData;
  private fallbackOffscreen?: HTMLCanvasElement;
  private fallbackOffCtx?: CanvasRenderingContext2D;
  private fallbackThermal?: Float32Array;
  private hilbertLut?: Uint32Array;

  // Interactive camera & modes
  public layoutMode: LayoutMode = 'hilbert';
  public viewMode: ViewMode = '2d';
  public faultMode = false;
  public hoverCell: [number, number] | null = null;
  public camera: CameraState = {
    panX: 0.5,
    panY: 0.5,
    zoom: 0.94,
    yaw: 0.68,
    pitch: 0.72,
    distance: 2.65,
  };

  private startTime = performance.now();
  private lastGpuMs = 0;

  // Pre-allocated uniform staging buffers (reused across frames without per-frame allocations)
  private readonly decayUniformBufData = new ArrayBuffer(16);
  private readonly decayUniformView = new DataView(this.decayUniformBufData);
  private readonly uniform2DBufData = new ArrayBuffer(64);
  private readonly uniform2DView = new DataView(this.uniform2DBufData);
  private readonly uniform3DBufData = new ArrayBuffer(80);
  private readonly uniform3DMvpView = new Float32Array(this.uniform3DBufData, 0, 16);
  private readonly uniform3DView = new DataView(this.uniform3DBufData);

  private constructor(canvas: HTMLCanvasElement, backend: 'webgpu' | 'canvas2d') {
    this.canvas = canvas;
    this.backend = backend;
  }

  static async create(canvas: HTMLCanvasElement): Promise<SilicaRenderer> {
    if ('gpu' in navigator && navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (adapter) {
          const device = await adapter.requestDevice();
          const renderer = new SilicaRenderer(canvas, 'webgpu');
          renderer.initWebGPU(device);
          return renderer;
        }
      } catch (err) {
        console.warn('WebGPU init failed, falling back to Canvas 2D:', err);
      }
    }

    const fallback = new SilicaRenderer(canvas, 'canvas2d');
    fallback.initCanvas2D();
    return fallback;
  }

  private initWebGPU(device: GPUDevice): void {
    this.device = device;
    const context = this.canvas.getContext('webgpu');
    if (!context) throw new Error('Could not obtain WebGPU canvas context');
    this.context = context;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format: this.format, alphaMode: 'opaque' });

    const words = GRID_SIZE * GRID_SIZE; // 262,144
    const hilbertLut = new Uint32Array(words);
    for (let y = 0; y < GRID_SIZE; y++) {
      const row = y * GRID_SIZE;
      for (let x = 0; x < GRID_SIZE; x++) {
        hilbertLut[row + x] = hilbertXY2D(GRID_SIZE, x, y);
      }
    }
    this.hilbertLut = hilbertLut;

    this.deltaHeatBuf = device.createBuffer({
      size: words * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.thermalBuf = device.createBuffer({
      size: words * 16, // vec4<f32> per word = 4 MiB on GPU
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.hilbertLutBuf = device.createBuffer({
      size: words * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.hilbertLutBuf, 0, hilbertLut);
    this.decayUniformBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniform2DBuf = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniform3DBuf = device.createBuffer({
      size: 80,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // 1. Compute pipeline: thermal heat decay
    const computeModule = device.createShaderModule({ code: HEAT_DECAY_WGSL });
    this.computePipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: computeModule, entryPoint: 'main' },
    });
    this.computeBindGroup = device.createBindGroup({
      layout: this.computePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.deltaHeatBuf } },
        { binding: 1, resource: { buffer: this.thermalBuf } },
        { binding: 2, resource: { buffer: this.decayUniformBuf } },
      ],
    });

    // 2. Render pipeline: 2D infinite-zoom wafer
    const mod2D = device.createShaderModule({ code: VIEW_2D_WGSL });
    this.pipeline2D = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: mod2D, entryPoint: 'vs_main' },
      fragment: {
        module: mod2D,
        entryPoint: 'fs_main',
        targets: [{ format: this.format }],
      },
      primitive: { topology: 'triangle-list' },
    });
    this.bindGroup2D = device.createBindGroup({
      layout: this.pipeline2D.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniform2DBuf } },
        { binding: 1, resource: { buffer: this.thermalBuf } },
        { binding: 2, resource: { buffer: this.hilbertLutBuf! } },
      ],
    });

    // 3. Render pipeline: 3D thermal heightfield (256x256 mesh)
    this.build3DMesh(device);
    const mod3D = device.createShaderModule({ code: VIEW_3D_WGSL });
    this.pipeline3D = device.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: mod3D,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 8,
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
          },
        ],
      },
      fragment: {
        module: mod3D,
        entryPoint: 'fs_main',
        targets: [{ format: this.format }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth24plus',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    });
    this.bindGroup3D = device.createBindGroup({
      layout: this.pipeline3D.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniform3DBuf } },
        { binding: 1, resource: { buffer: this.thermalBuf } },
        { binding: 2, resource: { buffer: this.hilbertLutBuf! } },
      ],
    });
  }

  private build3DMesh(device: GPUDevice): void {
    const N = 128;
    const verts = new Float32Array(N * N * 2);
    let vi = 0;
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        verts[vi++] = x;
        verts[vi++] = y;
      }
    }
    const quads = (N - 1) * (N - 1);
    const indices = new Uint32Array(quads * 6);
    let ii = 0;
    for (let y = 0; y < N - 1; y++) {
      for (let x = 0; x < N - 1; x++) {
        const i0 = y * N + x;
        const i1 = i0 + 1;
        const i2 = i0 + N;
        const i3 = i2 + 1;
        indices[ii++] = i0;
        indices[ii++] = i2;
        indices[ii++] = i1;
        indices[ii++] = i1;
        indices[ii++] = i2;
        indices[ii++] = i3;
      }
    }
    this.mesh3DIndexCount = indices.length;

    this.mesh3DVertexBuf = device.createBuffer({
      size: verts.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.mesh3DVertexBuf, 0, verts);

    this.mesh3DIndexBuf = device.createBuffer({
      size: indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.mesh3DIndexBuf, 0, indices);
  }

  private initCanvas2D(): void {
    const FB_SIZE = 256; // 4x faster on mobile CPUs while keeping razor-sharp pixels!
    this.ctx2d = this.canvas.getContext('2d') ?? undefined;
    this.fallbackOffscreen = document.createElement('canvas');
    this.fallbackOffscreen.width = FB_SIZE;
    this.fallbackOffscreen.height = FB_SIZE;
    this.fallbackOffCtx = this.fallbackOffscreen.getContext('2d') ?? undefined;
    this.fallbackImg = this.fallbackOffCtx?.createImageData(FB_SIZE, FB_SIZE);
    this.fallbackThermal = new Float32Array(FB_SIZE * FB_SIZE * 4);

    // Precompute 256x256 -> 512x512 Hilbert word index LUT once
    const lut = new Uint32Array(FB_SIZE * FB_SIZE);
    for (let y = 0; y < FB_SIZE; y++) {
      const row = y * FB_SIZE;
      for (let x = 0; x < FB_SIZE; x++) {
        lut[row + x] = hilbertXY2D(GRID_SIZE, x << 1, y << 1);
      }
    }
    this.hilbertLut = lut;
  }

  public clearThermal(): void {
    if (this.backend === 'webgpu' && this.device && this.computePipeline && this.computeBindGroup) {
      this.decayUniformView.setFloat32(0, 0.94, true);
      this.decayUniformView.setFloat32(4, 0.999, true);
      this.decayUniformView.setUint32(8, 1, true);
      this.decayUniformView.setUint32(12, 0, true);
      this.device.queue.writeBuffer(this.decayUniformBuf!, 0, this.decayUniformBufData);

      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.computePipeline);
      pass.setBindGroup(0, this.computeBindGroup);
      pass.dispatchWorkgroups(1024);
      pass.end();
      this.device.queue.submit([enc.finish()]);
    } else if (this.fallbackThermal) {
      this.fallbackThermal.fill(0);
    }
  }

  /** Awaits full GPU queue completion (used by benchmarks to time actual GPU work, not submission). */
  public async waitGpuDone(): Promise<void> {
    if (this.device) {
      await this.device.queue.onSubmittedWorkDone();
    }
  }

  public resetCamera(): void {
    this.camera = {
      panX: 0.5,
      panY: 0.5,
      zoom: 0.94,
      yaw: 0.68,
      pitch: 0.72,
      distance: 2.65,
    };
  }

  public gpuFrameMs(): number {
    return this.lastGpuMs;
  }

  /** Converts canvas client coordinates into a 2D wafer cell + byte address (2D mode). */
  public screenToWafer(clientX: number, clientY: number): { cellX: number; cellY: number; addr: number } | null {
    if (this.viewMode !== '2d') return null;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const u = (clientX - rect.left) / rect.width;
    const v = (clientY - rect.top) / rect.height;

    const aspect = rect.width / rect.height;
    let cx = u - 0.5;
    let cy = v - 0.5;
    if (aspect > 1) cx *= aspect;
    else cy /= aspect;

    const wx = cx / this.camera.zoom + this.camera.panX;
    const wy = cy / this.camera.zoom + this.camera.panY;
    if (wx < 0 || wx >= 1 || wy < 0 || wy >= 1) return null;

    const cellX = Math.floor(wx * GRID_SIZE);
    const cellY = Math.floor(wy * GRID_SIZE);
    const wordIdx =
      this.layoutMode === 'hilbert'
        ? hilbertXY2D(GRID_SIZE, cellX, cellY)
        : cellY * GRID_SIZE + cellX;
    return { cellX, cellY, addr: (wordIdx * 4) >>> 0 };
  }

  /** Uploads zero-copy WASM heat delta and renders 1 frame (WebGPU or Canvas 2D). */
  public render(deltaHeat: Uint32Array, pcByteAddr: number, hasNewHeat = true): void {
    const t0 = performance.now();
    this.syncCanvasSize();

    if (this.backend === 'webgpu') {
      this.renderWebGPU(deltaHeat, pcByteAddr, hasNewHeat);
    } else {
      this.renderCanvas2D(deltaHeat, pcByteAddr, hasNewHeat);
    }
    this.lastGpuMs = performance.now() - t0;
  }

  private syncCanvasSize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.75);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  private renderWebGPU(deltaHeat: Uint32Array, pcByteAddr: number, hasNewHeat: boolean): void {
    const device = this.device!;
    const context = this.context!;

    // 1. Skip 1 MiB WASM -> GPU upload completely when paused/halted!
    if (hasNewHeat) {
      device.queue.writeBuffer(
        this.deltaHeatBuf!,
        0,
        deltaHeat.buffer,
        deltaHeat.byteOffset,
        deltaHeat.byteLength,
      );
    }

    this.decayUniformView.setFloat32(0, hasNewHeat ? 0.935 : 0.965, true);
    this.decayUniformView.setFloat32(4, 0.9994, true);
    this.decayUniformView.setUint32(8, 0, true);
    this.decayUniformView.setUint32(12, hasNewHeat ? 1 : 0, true);
    device.queue.writeBuffer(this.decayUniformBuf!, 0, this.decayUniformBufData);

    const encoder = device.createCommandEncoder();

    // Compute Pass: update all 262,144 words in parallel on the GPU
    const cPass = encoder.beginComputePass();
    cPass.setPipeline(this.computePipeline!);
    cPass.setBindGroup(0, this.computeBindGroup!);
    cPass.dispatchWorkgroups(1024);
    cPass.end();

    const colorView = context.getCurrentTexture().createView();
    const elapsed = (performance.now() - this.startTime) * 0.001;

    if (this.viewMode === '2d') {
      const pcWord = (pcByteAddr >>> 2) & 0x3ffff;
      const [pcX, pcY] =
        this.layoutMode === 'hilbert'
          ? hilbertD2XY(GRID_SIZE, pcWord)
          : [pcWord & 511, pcWord >>> 9];

      const uv = this.uniform2DView;
      uv.setFloat32(0, this.canvas.width, true);
      uv.setFloat32(4, this.canvas.height, true);
      uv.setFloat32(8, this.camera.panX, true);
      uv.setFloat32(12, this.camera.panY, true);
      uv.setFloat32(16, this.camera.zoom, true);
      uv.setUint32(20, this.layoutMode === 'hilbert' ? 0 : 1, true);
      uv.setFloat32(24, pcX, true);
      uv.setFloat32(28, pcY, true);
      uv.setFloat32(32, this.hoverCell ? this.hoverCell[0] : -1, true);
      uv.setFloat32(36, this.hoverCell ? this.hoverCell[1] : -1, true);
      uv.setFloat32(40, elapsed, true);
      uv.setUint32(44, this.faultMode ? 1 : 0, true);
      device.queue.writeBuffer(this.uniform2DBuf!, 0, this.uniform2DBufData);

      const rPass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: colorView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0.015, g: 0.02, b: 0.032, a: 1 },
          },
        ],
      });
      rPass.setPipeline(this.pipeline2D!);
      rPass.setBindGroup(0, this.bindGroup2D!);
      rPass.draw(6);
      rPass.end();
    } else {
      // 3D Thermal Heightfield Render Pass
      if (!this.depthTex || this.depthW !== this.canvas.width || this.depthH !== this.canvas.height) {
        this.depthTex?.destroy();
        this.depthW = this.canvas.width;
        this.depthH = this.canvas.height;
        this.depthTex = device.createTexture({
          size: [this.depthW, this.depthH],
          format: 'depth24plus',
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
      }

      const mvp = buildOrbitMVP(
        this.canvas.width / Math.max(this.canvas.height, 1),
        this.camera.yaw,
        this.camera.pitch,
        this.camera.distance,
      );
      this.uniform3DMvpView.set(mvp);
      this.uniform3DView.setUint32(64, this.layoutMode === 'hilbert' ? 0 : 1, true);
      this.uniform3DView.setFloat32(68, elapsed, true);
      this.uniform3DView.setFloat32(72, 0.62, true);
      device.queue.writeBuffer(this.uniform3DBuf!, 0, this.uniform3DBufData);

      const rPass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: colorView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0.014, g: 0.019, b: 0.032, a: 1 },
          },
        ],
        depthStencilAttachment: {
          view: this.depthTex.createView(),
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      rPass.setPipeline(this.pipeline3D!);
      rPass.setBindGroup(0, this.bindGroup3D!);
      rPass.setVertexBuffer(0, this.mesh3DVertexBuf!);
      rPass.setIndexBuffer(this.mesh3DIndexBuf!, 'uint32');
      rPass.drawIndexed(this.mesh3DIndexCount);
      rPass.end();
    }

    device.queue.submit([encoder.finish()]);
  }

  private renderCanvas2D(deltaHeat: Uint32Array, pcByteAddr: number, hasNewHeat: boolean): void {
    const ctx = this.ctx2d;
    const offCtx = this.fallbackOffCtx;
    const img = this.fallbackImg;
    const thermal = this.fallbackThermal;
    const lut = this.hilbertLut;
    if (!ctx || !offCtx || !img || !thermal || !lut) return;

    const FB_SIZE = 256;
    const total = FB_SIZE * FB_SIZE;
    const data = img.data;
    const useHilbert = this.layoutMode === 'hilbert';

    for (let pixelIdx = 0; pixelIdx < total; pixelIdx++) {
      let packed = 0;
      if (hasNewHeat) {
        if (useHilbert) {
          // Each 2x2 Hilbert super-cell holds 4 contiguous 1D words (Hilbert locality magic!)
          const base = lut[pixelIdx] & ~3;
          packed = deltaHeat[base] | deltaHeat[base + 1] | deltaHeat[base + 2] | deltaHeat[base + 3];
        } else {
          const x = (pixelIdx & 255) << 1;
          const y = (pixelIdx >>> 8) << 1;
          const i0 = (y << 9) | x;
          packed = deltaHeat[i0] | deltaHeat[i0 + 1] | deltaHeat[i0 + 512] | deltaHeat[i0 + 513];
        }
      }

      const tBase = pixelIdx << 2;
      const r = Math.min(1, thermal[tBase] * 0.935 + (packed & 0xff) * 0.0045);
      const w = Math.min(1, thermal[tBase + 1] * 0.935 + ((packed >> 8) & 0xff) * 0.0049);
      const m = Math.min(1, thermal[tBase + 2] * 0.90 + ((packed >> 16) & 0xff) * 0.0053);
      const pulse = r > w ? (r > m ? r : m) : w > m ? w : m;
      const e = Math.min(1, Math.max(thermal[tBase + 3] * 0.9994, pulse * 0.8));

      thermal[tBase] = r;
      thermal[tBase + 1] = w;
      thermal[tBase + 2] = m;
      thermal[tBase + 3] = e;

      const p = pixelIdx << 2;
      const baseR = 7 + e * 16 + w * 248 + m * 245;
      const baseG = 10 + e * 24 + r * 200 + w * 165;
      const baseB = 18 + e * 42 + r * 242 + m * 68;
      data[p] = baseR > 255 ? 255 : baseR;
      data[p + 1] = baseG > 255 ? 255 : baseG;
      data[p + 2] = baseB > 255 ? 255 : baseB;
      data[p + 3] = 255;
    }
    offCtx.putImageData(img, 0, 0);

    ctx.fillStyle = '#060911';
    ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    const size = Math.min(this.canvas.width, this.canvas.height) * this.camera.zoom;
    const dx = this.canvas.width * 0.5 - this.camera.panX * size;
    const dy = this.canvas.height * 0.5 - this.camera.panY * size;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(this.fallbackOffscreen!, dx, dy, size, size);

    // Subtle ASML gold macro-reticle & live PC crosshair in Canvas 2D fallback too!
    ctx.strokeStyle = 'rgba(200, 155, 84, 0.26)';
    ctx.lineWidth = 1;
    ctx.strokeRect(dx, dy, size, size);
    for (let i = 1; i < 4; i++) {
      const off = (size * i) / 4;
      ctx.beginPath();
      ctx.moveTo(dx + off, dy);
      ctx.lineTo(dx + off, dy + size);
      ctx.moveTo(dx, dy + off);
      ctx.lineTo(dx + size, dy + off);
      ctx.stroke();
    }

    const pcWord = (pcByteAddr >>> 2) & 0x3ffff;
    const [pcX, pcY] = useHilbert ? hilbertD2XY(GRID_SIZE, pcWord) : [pcWord & 511, pcWord >>> 9];
    const px = dx + ((pcX + 0.5) / GRID_SIZE) * size;
    const py = dy + ((pcY + 0.5) / GRID_SIZE) * size;
    ctx.strokeStyle = '#ffd37d';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(px, py, 7, 0, Math.PI * 2);
    ctx.stroke();
  }
}

// --- Minimal Column-Major 4×4 Perspective × LookAt Math for 3D Heightfield ---

function buildOrbitMVP(aspect: number, yaw: number, pitch: number, dist: number): Float32Array {
  const eyeX = Math.cos(pitch) * Math.sin(yaw) * dist;
  const eyeY = Math.sin(pitch) * dist + 0.15;
  const eyeZ = Math.cos(pitch) * Math.cos(yaw) * dist;
  const proj = perspective(Math.PI / 4, aspect, 0.05, 50.0);
  const view = lookAt([eyeX, eyeY, eyeZ], [0, 0.08, 0], [0, 1, 0]);
  return mulMat4(proj, view);
}

function perspective(fovRad: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = far * nf;
  out[11] = -1;
  out[14] = far * near * nf;
  return out;
}

function lookAt(eye: number[], target: number[], up: number[]): Float32Array {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len; xy /= len; xz /= len;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  const out = new Float32Array(16);
  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

function mulMat4(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}
