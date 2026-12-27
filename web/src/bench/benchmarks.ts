/**
 * Apples-to-apples live benchmark harness for SILICA:
 * 1. Executes the exact same assembled RV32IM MatMul binary (all 335,980 cycles,
 *    4-way LRU L1 cache, 4 KiB CoW paged RAM, heat map, keyframes, and delta log)
 *    in both Rust-WASM and a feature-equivalent pure TypeScript/JS RV32IM engine,
 *    verifying identical output checksums (`a0 == C[0]`).
 * 2. Compares WebGPU WGSL (timed to actual GPU completion via `onSubmittedWorkDone()`)
 *    against CPU Canvas 2D across all 512×512 Hilbert cells.
 */

import { SilicaRenderer } from '../gpu/engine';
import { GRID_SIZE, hilbertXY2D } from '../gpu/hilbert';
import { SilicaClient } from '../wasm/silica';
import { runEquivalentJsRv32 } from './js_rv32';

export interface BenchmarkReport {
  workloadCycles: number;
  checksumMatch: boolean;
  jsVmMs: number;
  jsVmMips: number;
  wasmVmMs: number;
  wasmVmMips: number;
  vmRatio: number; // > 1.0 means Rust-WASM is faster than JS
  canvas2dMsPerFrame: number;
  webgpuMsPerFrame: number;
  gpuRatio: number; // > 1.0 means WebGPU is faster than Canvas 2D
  backend: 'webgpu' | 'canvas2d';
}

/** Measures CPU-side Canvas 2D software rendering of all 512×512 Hilbert cells using a precomputed LUT. */
function benchmarkCanvas2DHilbert(heat: Uint32Array): number {
  const off = document.createElement('canvas');
  off.width = GRID_SIZE;
  off.height = GRID_SIZE;
  const ctx = off.getContext('2d')!;
  const img = ctx.createImageData(GRID_SIZE, GRID_SIZE);
  const data = img.data;
  const lut = new Uint32Array(GRID_SIZE * GRID_SIZE);
  for (let y = 0; y < GRID_SIZE; y++) {
    const row = y * GRID_SIZE;
    for (let x = 0; x < GRID_SIZE; x++) {
      lut[row + x] = hilbertXY2D(GRID_SIZE, x, y);
    }
  }

  const frames = 5;
  const total = GRID_SIZE * GRID_SIZE;
  const t0 = performance.now();
  for (let f = 0; f < frames; f++) {
    for (let i = 0; i < total; i++) {
      const packed = heat[lut[i]];
      const p = i << 2;
      data[p] = (packed >> 8) & 0xff;
      data[p + 1] = packed & 0xff;
      data[p + 2] = (packed >> 16) & 0xff;
      data[p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
  return (performance.now() - t0) / frames;
}

export async function runLiveBenchmark(
  wasmUrl: string,
  renderer: SilicaRenderer,
): Promise<BenchmarkReport> {
  const benchVm = await SilicaClient.create(wasmUrl);
  try {
    benchVm.loadDemo(0); // Naive 32×32 MatMul (335,980 cycles)
    const programBytes = benchVm.readRamCopy(0, 2048);

    const tWasm0 = performance.now();
    const executed = benchVm.runCycles(500_000);
    const wasmVmMs = Math.max(0.01, performance.now() - tWasm0);
    const wasmA0 = benchVm.getRegsView()[10] >>> 0;
    const wasmVmMips = executed / (wasmVmMs * 1000);

    // Execute the exact same assembled RV32IM program in the feature-equivalent JS VM
    const jsRes = runEquivalentJsRv32(programBytes, 500_000);
    const jsVmMs = jsRes.ms;
    const jsVmMips = jsRes.cycles / (jsVmMs * 1000);
    const checksumMatch = jsRes.cycles === executed && jsRes.a0 === wasmA0;

    // Measure Canvas 2D vs WebGPU (timed to actual GPU completion via onSubmittedWorkDone!)
    const heat = benchVm.getHeatMapView();
    const canvas2dMsPerFrame = Math.max(0.05, benchmarkCanvas2DHilbert(heat));

    let webgpuMsPerFrame = canvas2dMsPerFrame;
    if (renderer.backend === 'webgpu') {
      await renderer.waitGpuDone();
      const gpuFrames = 10;
      const tGpu0 = performance.now();
      for (let i = 0; i < gpuFrames; i++) {
        renderer.render(heat, 0, true);
      }
      await renderer.waitGpuDone();
      webgpuMsPerFrame = Math.max(0.05, (performance.now() - tGpu0) / gpuFrames);
    }

    return {
      workloadCycles: executed,
      checksumMatch,
      jsVmMs,
      jsVmMips,
      wasmVmMs,
      wasmVmMips,
      vmRatio: jsVmMs / wasmVmMs,
      canvas2dMsPerFrame,
      webgpuMsPerFrame,
      gpuRatio: canvas2dMsPerFrame / webgpuMsPerFrame,
      backend: renderer.backend,
    };
  } finally {
    benchVm.dispose();
  }
}
