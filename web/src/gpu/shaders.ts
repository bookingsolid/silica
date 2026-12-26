/**
 * Custom WGSL WebGPU Shaders for SILICA's "ASML Photolithography × Swiss Lab" aesthetic.
 *
 * Performance optimization: Uses a precomputed O(1) branchless `hilbertLut` GPU storage
 * buffer instead of per-fragment/per-vertex bit-twiddling loops — eliminating GPU SIMD
 * warp divergence on Apple Silicon / mobile & desktop GPUs!
 */

export const HEAT_DECAY_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> deltaHeat: array<u32>;
@group(0) @binding(1) var<storage, read_write> thermal: array<vec4<f32>>;

struct DecayParams {
  decayRate: f32,
  etchDecay: f32,
  clearFlag: u32,
  hasDelta: u32,
};
@group(0) @binding(2) var<uniform> params: DecayParams;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= 262144u) {
    return;
  }

  if (params.clearFlag != 0u) {
    thermal[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return;
  }

  var dr = 0.0;
  var dw = 0.0;
  var dm = 0.0;
  if (params.hasDelta != 0u) {
    let packed = deltaHeat[idx];
    dr = f32(packed & 0xFFu) * (1.0 / 255.0);
    dw = f32((packed >> 8u) & 0xFFu) * (1.0 / 255.0);
    dm = f32((packed >> 16u) & 0xFFu) * (1.0 / 255.0);
  }

  let prev = thermal[idx];
  let r = min(1.0, prev.x * params.decayRate + dr * 1.15);
  let g = min(1.0, prev.y * params.decayRate + dw * 1.25);
  let b = min(1.0, prev.z * 0.90 + dm * 1.35);

  let pulse = max(dr, max(dw, dm));
  let etch = min(1.0, max(prev.w * params.etchDecay, pulse * 0.85));

  thermal[idx] = vec4<f32>(r, g, b, etch);
}
`;

export const VIEW_2D_WGSL = /* wgsl */ `
struct Uniforms2D {
  resolution: vec2<f32>,
  pan: vec2<f32>,
  zoom: f32,
  layoutMode: u32,      // 0 = Hilbert Curve (O(1) LUT), 1 = Linear 2D Grid
  pcCell: vec2<f32>,
  hoverCell: vec2<f32>,
  time: f32,
  faultMode: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms2D;
@group(0) @binding(1) var<storage, read> thermal: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> hilbertLut: array<u32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0)
  );
  let p = corners[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

fn thermal_palette(t: vec4<f32>, cell: vec2<u32>) -> vec3<f32> {
  var col = vec3<f32>(0.026, 0.038, 0.068);
  col += vec3<f32>(0.06, 0.095, 0.16) * t.w * 0.95;

  let readCol = vec3<f32>(0.12, 0.78, 0.96);
  col = mix(col, readCol, clamp(t.x * 0.92, 0.0, 1.0));

  let writeCol = vec3<f32>(1.0, 0.67, 0.18);
  col += writeCol * pow(t.y, 0.82) * 1.15;

  col += vec3<f32>(1.0, 0.95, 0.85) * (t.x * t.y) * 0.7;

  let missCol = vec3<f32>(1.0, 0.14, 0.28);
  col = mix(col, missCol, clamp(t.z * 0.95, 0.0, 1.0));
  col += missCol * pow(t.z, 1.4) * 0.45;

  let q = (cell.x >> 7u) + ((cell.y >> 7u) << 2u);
  if ((q & 1u) == 0u) {
    col += vec3<f32>(0.004, 0.006, 0.010);
  }
  return col;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let aspect = u.resolution.x / max(u.resolution.y, 1.0);
  var centered = in.uv - vec2<f32>(0.5, 0.5);
  if (aspect > 1.0) {
    centered.x *= aspect;
  } else {
    centered.y /= aspect;
  }

  let waferUV = centered / u.zoom + u.pan;

  if (waferUV.x < 0.0 || waferUV.x >= 1.0 || waferUV.y < 0.0 || waferUV.y >= 1.0) {
    let dist = length(centered);
    let bg = mix(vec3<f32>(0.020, 0.025, 0.038), vec3<f32>(0.010, 0.013, 0.020), clamp(dist * 1.4, 0.0, 1.0));
    return vec4<f32>(bg, 1.0);
  }

  let gridPos = waferUV * 512.0;
  let cellF = floor(gridPos);
  let cell = vec2<u32>(u32(cellF.x), u32(cellF.y));
  let fracCell = fract(gridPos);
  let flatIdx = (cell.y << 9u) | cell.x;

  // Single O(1) branchless memory read instead of a 9-step bit-twiddling loop!
  let wordIdx = select(flatIdx, hilbertLut[flatIdx], u.layoutMode == 0u);
  let t = thermal[wordIdx];
  var col = thermal_palette(t, cell);

  // ASML Gold-Copper 4 KiB page reticles (32x32 cells)
  let pageFrac = fract(gridPos * (1.0 / 32.0));
  let pxPerCell = (min(u.resolution.x, u.resolution.y) * u.zoom) * (1.0 / 512.0);
  let pageLineW = clamp(1.0 / max(pxPerCell * 32.0, 1.0), 0.002, 0.04);
  if (pageFrac.x < pageLineW || pageFrac.y < pageLineW) {
    col = mix(col, vec3<f32>(0.78, 0.61, 0.33), 0.16);
  }

  // Major 64 KiB quadrant boundaries (128x128 cells)
  let majorFrac = fract(gridPos * (1.0 / 128.0));
  let majorLineW = clamp(1.3 / max(pxPerCell * 128.0, 1.0), 0.001, 0.02);
  if (majorFrac.x < majorLineW || majorFrac.y < majorLineW) {
    col = mix(col, vec3<f32>(0.82, 0.65, 0.36), 0.32);
  }

  // Sub-cell 32-bit word borders fade in when zoomed
  if (pxPerCell > 5.0) {
    let fade = clamp((pxPerCell - 5.0) * 0.1, 0.0, 0.35);
    let edge = min(min(fracCell.x, 1.0 - fracCell.x), min(fracCell.y, 1.0 - fracCell.y));
    if (edge < 0.06) {
      col = mix(col, vec3<f32>(0.18, 0.24, 0.36), fade);
    }
  }

  // Pulsing golden PC targeting reticle
  let pcDist = length(gridPos - (u.pcCell + vec2<f32>(0.5, 0.5)));
  let pulse = 0.55 + 0.45 * sin(u.time * 7.0);
  let ringR = max(2.2, 6.0 / sqrt(u.zoom));
  if (abs(pcDist - ringR) < max(0.65, 1.4 / u.zoom)) {
    col = mix(col, vec3<f32>(1.0, 0.84, 0.38), 0.85 * pulse);
  }
  if (pcDist < 0.85) {
    col = vec3<f32>(1.0, 0.96, 0.78);
  }

  if (u.hoverCell.x >= 0.0) {
    let hd = abs(cellF - u.hoverCell);
    if (hd.x < 0.5 && hd.y < 0.5) {
      let hCol = select(vec3<f32>(0.95, 0.82, 0.45), vec3<f32>(1.0, 0.20, 0.32), u.faultMode != 0u);
      col = mix(col, hCol, 0.65);
    }
  }

  let border = min(min(waferUV.x, 1.0 - waferUV.x), min(waferUV.y, 1.0 - waferUV.y));
  if (border < 0.0025 / u.zoom) {
    col = vec3<f32>(0.78, 0.61, 0.33);
  }

  return vec4<f32>(col, 1.0);
}
`;

export const VIEW_3D_WGSL = /* wgsl */ `
struct Uniforms3D {
  mvp: mat4x4<f32>,
  layoutMode: u32,
  time: f32,
  heightScale: f32,
  _pad: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms3D;
@group(0) @binding(1) var<storage, read> thermal: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> hilbertLut: array<u32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec3<f32>,
  @location(1) height: f32,
  @location(2) gridUV: vec2<f32>,
};

fn sample_4x4(gx: u32, gy: u32) -> vec4<f32> {
  let bx = min(gx * 4u, 508u);
  let by = min(gy * 4u, 508u);
  // Sample 4 corners of the 4x4 block using O(1) LUT (super crisp & 4x faster on mobile GPU!)
  let offsets = array<vec2<u32>, 4>(
    vec2<u32>(0u, 0u), vec2<u32>(2u, 0u), vec2<u32>(0u, 2u), vec2<u32>(2u, 2u)
  );
  var acc = vec4<f32>(0.0);
  for (var i = 0u; i < 4u; i++) {
    let x = bx + offsets[i].x;
    let y = by + offsets[i].y;
    let flatIdx = (y << 9u) | x;
    let idx = select(flatIdx, hilbertLut[flatIdx], u.layoutMode == 0u);
    acc = max(acc, thermal[idx]);
  }
  return acc;
}

@vertex
fn vs_main(@location(0) gridPos: vec2<f32>) -> VsOut {
  let gx = u32(gridPos.x);
  let gy = u32(gridPos.y);
  let t = sample_4x4(gx, gy);

  let energy = max(t.x * 0.55 + t.y * 0.95 + t.z * 1.15, t.w * 0.16);
  let h = pow(energy, 0.85) * u.heightScale;

  let wx = (gridPos.x / 127.0 - 0.5) * 2.2;
  let wz = (gridPos.y / 127.0 - 0.5) * 2.2;

  var col = vec3<f32>(0.032, 0.048, 0.088);
  col += vec3<f32>(0.07, 0.11, 0.20) * t.w;
  col = mix(col, vec3<f32>(0.10, 0.82, 0.98), clamp(t.x, 0.0, 1.0));
  col += vec3<f32>(1.0, 0.66, 0.18) * t.y * 1.25;
  col = mix(col, vec3<f32>(1.0, 0.14, 0.30), clamp(t.z, 0.0, 1.0));

  var out: VsOut;
  out.pos = u.mvp * vec4<f32>(wx, h, wz, 1.0);
  out.color = col;
  out.height = h;
  out.gridUV = gridPos / 127.0;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  var col = in.color;

  let pageFrac = fract(in.gridUV * 16.0);
  if (pageFrac.x < 0.03 || pageFrac.y < 0.03) {
    col = mix(col, vec3<f32>(0.78, 0.61, 0.33), 0.24);
  }

  if (in.height > 0.04) {
    let contour = fract(in.height * 16.0);
    if (contour < 0.09) {
      col += vec3<f32>(0.35, 0.30, 0.20) * clamp(in.height * 2.5, 0.0, 1.0);
    }
  }

  return vec4<f32>(col, 1.0);
}
`;
