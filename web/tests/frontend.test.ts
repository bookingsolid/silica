import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { runEquivalentJsRv32 } from '../src/bench/js_rv32.ts';
import { GRID_SIZE, hilbertD2XY, hilbertXY2D } from '../src/gpu/hilbert.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const wasmPath = path.resolve(__dirname, '../public/silica_wasm.wasm');

test('Order-9 Hilbert curve XY <-> D bijection holds across sampled coordinates', () => {
  const samples = [0, 1, 2, 3, 15, 16, 255, 1024, 65535, 131072, 262143];
  for (const d of samples) {
    const [x, y] = hilbertD2XY(GRID_SIZE, d);
    assert.ok(x >= 0 && x < GRID_SIZE && y >= 0 && y < GRID_SIZE);
    assert.equal(hilbertXY2D(GRID_SIZE, x, y), d);
  }
});

test('JS benchmark VM and Rust-WASM execute the exact same 32x32 MatMul binary with matching checksum', async () => {
  const bytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const e = instance.exports as Record<string, any>;

  const vm = e.silica_new();
  try {
    assert.equal(e.silica_load_demo(vm, 0), 0);
    const len = e.silica_read_ram_bytes(vm, 0, 2048);
    const prog = new Uint8Array(e.memory.buffer, e.silica_scratch_ptr(vm), len).slice();

    const tWasm0 = performance.now();
    const wasmCycles = e.silica_run_cycles(vm, 500_000);
    const wasmMs = performance.now() - tWasm0;
    const wasmA0 = new Uint32Array(e.memory.buffer, e.silica_regs_ptr(vm), 32)[10] >>> 0;

    const jsRes = runEquivalentJsRv32(prog, 500_000);

    console.log(
      `[Bench Parity] cycles=${wasmCycles} a0=${wasmA0} | Rust-WASM=${wasmMs.toFixed(2)}ms (${(wasmCycles / (wasmMs * 1000)).toFixed(1)} MIPS) | JS=${jsRes.ms.toFixed(2)}ms (${(jsRes.cycles / (jsRes.ms * 1000)).toFixed(1)} MIPS) | ratio=${(jsRes.ms / wasmMs).toFixed(2)}x`,
    );

    assert.equal(jsRes.cycles, wasmCycles, 'Cycle counts must match identically');
    assert.equal(jsRes.a0, wasmA0, 'Matrix C[0] checksum must match identically');
  } finally {
    e.silica_free(vm);
  }
});
