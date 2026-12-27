/**
 * TypeScript C-ABI client for `silica_wasm.wasm`.
 *
 * Exposes direct TypedArray views over WebAssembly linear memory (`heat_map`,
 * `framebuffer`, `regs`) to avoid JSON serialization across the JS/WASM boundary.
 */

export interface DemoMeta {
  index: number;
  id: string;
  title: string;
  subtitle: string;
  cyclesPerFrame: number;
}

export interface DisasmLine {
  addr: number;
  word: number;
  text: string;
}

export interface CacheStats {
  accesses: number;
  hits: number;
  misses: number;
  evictions: number;
  hitRate: number;
  dataAccesses: number;
  dataHits: number;
  dataMisses: number;
  dataHitRate: number;
}

interface SilicaWasmExports {
  memory: WebAssembly.Memory;
  silica_alloc(len: number): number;
  silica_dealloc(ptr: number, len: number): void;
  silica_new(): number;
  silica_free(vm: number): void;
  silica_scratch_ptr(vm: number): number;
  silica_scratch_len(vm: number): number;
  silica_last_error_ptr(vm: number): number;
  silica_last_error_len(vm: number): number;
  silica_demo_count(): number;
  silica_demo_meta(vm: number, index: number): number;
  silica_demo_source(vm: number, index: number): number;
  silica_load_demo(vm: number, index: number): number;
  silica_load_assembly(vm: number, ptr: number, len: number): number;
  silica_load_elf(vm: number, ptr: number, len: number): number;
  silica_step(vm: number): number;
  silica_run_cycles(vm: number, count: number): number;
  silica_step_back(vm: number): number;
  silica_seek(vm: number, targetCycle: number): void;
  silica_cycle(vm: number): number;
  silica_max_cycle(vm: number): number;
  silica_pc(vm: number): number;
  silica_halted(vm: number): number;
  silica_trapped(vm: number): number;
  silica_trap_message(vm: number): number;
  silica_heat_map_ptr(vm: number): number;
  silica_heat_map_len(): number;
  silica_clear_heat_map(vm: number): void;
  silica_framebuffer_ptr(vm: number): number;
  silica_framebuffer_len(): number;
  silica_framebuffer_dirty(vm: number): number;
  silica_clear_framebuffer_dirty(vm: number): void;
  silica_regs_ptr(vm: number): number;
  silica_read_word(vm: number, addr: number): number;
  silica_read_ram_bytes(vm: number, addr: number, len: number): number;
  silica_disasm_window(vm: number, centerPc: number, before: number, after: number): number;
  silica_inject_bit_flip(vm: number, addr: number, bit: number): number;
  silica_fault_count(vm: number): number;
  silica_reconfigure_cache(vm: number, totalBytes: number, lineBytes: number, ways: number): void;
  silica_cache_accesses(vm: number): number;
  silica_cache_hits(vm: number): number;
  silica_cache_misses(vm: number): number;
  silica_cache_evictions(vm: number): number;
  silica_cache_data_accesses(vm: number): number;
  silica_cache_data_hits(vm: number): number;
  silica_cache_data_misses(vm: number): number;
  silica_keyframe_count(vm: number): number;
  silica_cow_unique_pages(vm: number): number;
}

export const REG_NAMES = [
  'zero', 'ra', 'sp', 'gp', 'tp', 't0', 't1', 't2',
  's0', 's1', 'a0', 'a1', 'a2', 'a3', 'a4', 'a5',
  'a6', 'a7', 's2', 's3', 's4', 's5', 's6', 's7',
  's8', 's9', 's10', 's11', 't3', 't4', 't5', 't6',
] as const;

const decoder = new TextDecoder('utf-8');
const encoder = new TextEncoder();

export class SilicaClient {
  private exports: SilicaWasmExports;
  private vm: number;
  public readonly wasmBytes: number;
  public readonly heatMapLen: number;
  public readonly framebufferLen: number;

  private constructor(exports: SilicaWasmExports, wasmBytes: number) {
    this.exports = exports;
    this.wasmBytes = wasmBytes;
    this.vm = exports.silica_new();
    this.heatMapLen = exports.silica_heat_map_len();
    this.framebufferLen = exports.silica_framebuffer_len();
  }

  static async create(url = './silica_wasm.wasm'): Promise<SilicaClient> {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`Failed to fetch WASM module (${resp.status}): ${url}`);
    }
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return new SilicaClient(instance.exports as unknown as SilicaWasmExports, bytes.byteLength);
  }

  public dispose(): void {
    if (this.vm !== 0) {
      this.exports.silica_free(this.vm);
      this.vm = 0;
    }
  }

  private readUtf8(ptr: number, len: number): string {
    if (len === 0) return '';
    return decoder.decode(new Uint8Array(this.exports.memory.buffer, ptr, len));
  }

  public lastError(): string {
    return this.readUtf8(
      this.exports.silica_last_error_ptr(this.vm),
      this.exports.silica_last_error_len(this.vm),
    );
  }

  public getDemos(): DemoMeta[] {
    const count = this.exports.silica_demo_count();
    const list: DemoMeta[] = [];
    for (let i = 0; i < count; i++) {
      const len = this.exports.silica_demo_meta(this.vm, i);
      const raw = this.readUtf8(this.exports.silica_scratch_ptr(this.vm), len);
      const parsed = JSON.parse(raw);
      list.push({ index: i, ...parsed });
    }
    return list;
  }

  public getDemoSource(index: number): string {
    const len = this.exports.silica_demo_source(this.vm, index);
    return this.readUtf8(this.exports.silica_scratch_ptr(this.vm), len);
  }

  public loadDemo(index: number): void {
    const rc = this.exports.silica_load_demo(this.vm, index);
    if (rc !== 0) {
      throw new Error(this.lastError() || `Failed to load demo #${index}`);
    }
  }

  public loadAssembly(source: string): void {
    const bytes = encoder.encode(source);
    const ptr = this.exports.silica_alloc(bytes.length);
    try {
      new Uint8Array(this.exports.memory.buffer, ptr, bytes.length).set(bytes);
      const rc = this.exports.silica_load_assembly(this.vm, ptr, bytes.length);
      if (rc !== 0) {
        throw new Error(this.lastError() || 'Assembly failed');
      }
    } finally {
      this.exports.silica_dealloc(ptr, bytes.length);
    }
  }

  public loadElf(bytes: Uint8Array): void {
    const ptr = this.exports.silica_alloc(bytes.length);
    try {
      new Uint8Array(this.exports.memory.buffer, ptr, bytes.length).set(bytes);
      const rc = this.exports.silica_load_elf(this.vm, ptr, bytes.length);
      if (rc !== 0) {
        throw new Error(this.lastError() || 'ELF load failed');
      }
    } finally {
      this.exports.silica_dealloc(ptr, bytes.length);
    }
  }

  public step(): number {
    return this.exports.silica_step(this.vm);
  }

  public runCycles(count: number): number {
    return this.exports.silica_run_cycles(this.vm, count >>> 0);
  }

  public stepBack(): boolean {
    return this.exports.silica_step_back(this.vm) === 1;
  }

  public seek(targetCycle: number): void {
    this.exports.silica_seek(this.vm, targetCycle);
  }

  public cycle(): number {
    return this.exports.silica_cycle(this.vm);
  }

  public maxCycle(): number {
    return this.exports.silica_max_cycle(this.vm);
  }

  public pc(): number {
    return this.exports.silica_pc(this.vm) >>> 0;
  }

  public halted(): boolean {
    return this.exports.silica_halted(this.vm) !== 0;
  }

  public trapped(): boolean {
    return this.exports.silica_trapped(this.vm) !== 0;
  }

  public trapMessage(): string {
    const len = this.exports.silica_trap_message(this.vm);
    return this.readUtf8(this.exports.silica_scratch_ptr(this.vm), len);
  }

  /** Direct Uint32Array view over WASM linear memory (262,144 words). */
  public getHeatMapView(): Uint32Array {
    const ptr = this.exports.silica_heat_map_ptr(this.vm);
    return new Uint32Array(this.exports.memory.buffer, ptr, this.heatMapLen);
  }

  public clearHeatMap(): void {
    this.exports.silica_clear_heat_map(this.vm);
  }

  /** Direct Uint8Array view over the 128×128 RGBA8888 MMIO framebuffer in WASM memory. */
  public getFramebufferView(): Uint8Array {
    const ptr = this.exports.silica_framebuffer_ptr(this.vm);
    return new Uint8Array(this.exports.memory.buffer, ptr, this.framebufferLen);
  }

  public isFramebufferDirty(): boolean {
    return this.exports.silica_framebuffer_dirty(this.vm) !== 0;
  }

  public clearFramebufferDirty(): void {
    this.exports.silica_clear_framebuffer_dirty(this.vm);
  }

  /** Direct Uint32Array view over the 32 RV32IM general-purpose registers. */
  public getRegsView(): Uint32Array {
    const ptr = this.exports.silica_regs_ptr(this.vm);
    return new Uint32Array(this.exports.memory.buffer, ptr, 32);
  }

  public readWord(addr: number): number {
    return this.exports.silica_read_word(this.vm, addr >>> 0) >>> 0;
  }

  /** Copies `len` raw bytes from RAM at `addr` (used to feed identical binaries to the JS benchmark). */
  public readRamCopy(addr: number, len: number): Uint8Array {
    const n = this.exports.silica_read_ram_bytes(this.vm, addr >>> 0, len >>> 0);
    const ptr = this.exports.silica_scratch_ptr(this.vm);
    return new Uint8Array(this.exports.memory.buffer, ptr, n).slice();
  }

  public disasmWindow(centerPc: number, before = 5, after = 9): DisasmLine[] {
    const len = this.exports.silica_disasm_window(this.vm, centerPc >>> 0, before, after);
    const raw = this.readUtf8(this.exports.silica_scratch_ptr(this.vm), len);
    const lines: DisasmLine[] = [];
    for (const row of raw.split('\n')) {
      if (!row) continue;
      const [addrHex, wordHex, text] = row.split('|');
      lines.push({
        addr: parseInt(addrHex, 16) >>> 0,
        word: parseInt(wordHex, 16) >>> 0,
        text: text ?? '',
      });
    }
    return lines;
  }

  public injectBitFlip(addr: number, bit: number): { oldByte: number; newByte: number } {
    const res = this.exports.silica_inject_bit_flip(this.vm, addr >>> 0, bit & 7);
    if (res < 0) {
      throw new Error(this.lastError() || 'Bit flip failed');
    }
    return { oldByte: (res >> 8) & 0xff, newByte: res & 0xff };
  }

  public faultCount(): number {
    return this.exports.silica_fault_count(this.vm);
  }

  public reconfigureCache(totalBytes: number, lineBytes: number, ways: number): void {
    this.exports.silica_reconfigure_cache(this.vm, totalBytes, lineBytes, ways);
  }

  public cacheStats(): CacheStats {
    const accesses = this.exports.silica_cache_accesses(this.vm);
    const hits = this.exports.silica_cache_hits(this.vm);
    const misses = this.exports.silica_cache_misses(this.vm);
    const evictions = this.exports.silica_cache_evictions(this.vm);
    const dataAccesses = this.exports.silica_cache_data_accesses(this.vm);
    const dataHits = this.exports.silica_cache_data_hits(this.vm);
    const dataMisses = this.exports.silica_cache_data_misses(this.vm);
    return {
      accesses,
      hits,
      misses,
      evictions,
      hitRate: accesses > 0 ? hits / accesses : 1,
      dataAccesses,
      dataHits,
      dataMisses,
      dataHitRate: dataAccesses > 0 ? dataHits / dataAccesses : 1,
    };
  }

  public keyframeCount(): number {
    return this.exports.silica_keyframe_count(this.vm);
  }

  public cowUniquePages(): number {
    return this.exports.silica_cow_unique_pages(this.vm);
  }
}
