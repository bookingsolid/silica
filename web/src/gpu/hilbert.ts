/**
 * Order-9 Hilbert Space-Filling Curve (512 × 512 = 262,144 words = 1 MiB RAM).
 *
 * Adjacent 1D memory addresses map to physically neighboring 2D cells, keeping
 * arrays, stack frames, heap blocks, and cache lines visually clustered.
 */

export const GRID_SIZE = 512;

/** Converts 2D grid coordinates (x, y) in [0, n) -> 1D Hilbert index d in [0, n*n). */
export function hilbertXY2D(n: number, x: number, y: number): number {
  let rx = 0;
  let ry = 0;
  let d = 0;
  let cx = x | 0;
  let cy = y | 0;

  for (let s = n >> 1; s > 0; s >>= 1) {
    rx = (cx & s) > 0 ? 1 : 0;
    ry = (cy & s) > 0 ? 1 : 0;
    d += s * s * ((3 * rx) ^ ry);
    if (ry === 0) {
      if (rx === 1) {
        cx = s - 1 - cx;
        cy = s - 1 - cy;
      }
      const tmp = cx;
      cx = cy;
      cy = tmp;
    }
  }
  return d >>> 0;
}

/** Converts 1D Hilbert index d in [0, n*n) -> 2D grid coordinates [x, y]. */
export function hilbertD2XY(n: number, d: number): [number, number] {
  let rx = 0;
  let ry = 0;
  let t = d >>> 0;
  let x = 0;
  let y = 0;

  for (let s = 1; s < n; s <<= 1) {
    rx = 1 & (t >> 1);
    ry = 1 & (t ^ rx);
    if (ry === 0) {
      if (rx === 1) {
        x = s - 1 - x;
        y = s - 1 - y;
      }
      const tmp = x;
      x = y;
      y = tmp;
    }
    x += s * rx;
    y += s * ry;
    t >>>= 2;
  }
  return [x, y];
}

/** Human-readable memory region label for hover inspection tooltips. */
export function describeMemoryRegion(addr: number): string {
  if (addr < 0x0001_0000) return 'CODE / .TEXT';
  if (addr < 0x0002_0000) return 'DATA / MATRIX A / ARRAY';
  if (addr < 0x0003_0000) return 'HEAP ARENA / MATRIX B';
  if (addr < 0x0004_0000) return 'OUTPUT / MATRIX C';
  if (addr >= 0x000f_0000) return 'STACK (HIGH RAM)';
  return 'MAIN RAM';
}
