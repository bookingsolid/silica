# SILICA — Real-Time RISC-V Execution & Memory Microscope

**[Live Interactive Demo → https://bookingsolid.github.io/silica/](https://bookingsolid.github.io/silica/)**

**SILICA** (*Silicon-Level Interactive Live Inspection & Cycle Analyzer*) is a zero-install, browser-based **RISC-V (`RV32IM`) CPU emulator, L1 cache simulator, and deterministic time-travel debugger** written in **zero-dependency Rust → WebAssembly**, paired with a **60 FPS WebGPU (WGSL)** thermal memory visualizer.

It turns invisible hardware behavior — L1 cache thrashing, spatial locality, heap fragmentation, MMIO framebuffer writes, and single-bit corruption — into an interactive silicon wafer you can zoom into, extrude in 3D, inject cosmic rays into, and scrub backward through cycle by cycle.

---

## Key Engineering Highlights

- **Zero-Dependency Rust → WebAssembly Core (`157 KB` `.wasm`)**
  - Full spec-compliant **RV32IM** decoder, disassembler, and execution engine (including RISC-V `DIV`/`REM` overflow & divide-by-zero spec rules and `x0` immutability).
  - **Zero-dependency ELF32 little-endian loader** (`EM_RISCV`, `PT_LOAD`, `.bss` zeroing) — drag and drop real GCC/Clang/Rust-compiled RV32IM `.elf` binaries directly into the browser.
  - **Two-pass in-browser RV32IM assembler** supporting labels, `.word`/`.zero`/`.align` directives, and standard pseudo-instructions (`li`, `la`, `mv`, `j`, `beqz`, `bnez`, `call`, `ret`, `nop`).
- **Deterministic Copy-on-Write Time-Travel Engine**
  - Main RAM (`1 MiB` = `262,144` 32-bit words) is split into `256` independent `4 KiB` pages wrapped in `Rc<[u8; 4096]>`.
  - Captures **O(1) Copy-on-Write keyframes** every `4,096` cycles (cloning only page pointers; physical 4 KiB copies happen lazily via `Rc::make_mut` on write) alongside an **O(1) reverse `StepDelta` ring buffer** for instant backward single-stepping.
  - **Cosmic-Ray Fault Injection:** Click any memory cell on the silicon die to flip a single bit mid-execution — faults are logged by cycle and **replayed deterministically** whenever you scrub across time.
- **Configurable Set-Associative L1 Cache Simulator**
  - Hardware bitfield address splitting (`tag | set_index | block_offset`) with exact **LRU** replacement.
  - Reconfigure capacity (`1–16 KiB`), associativity (`1-way` direct-mapped to `8-way`), and cache line size (`16–64 B`) live and watch hit rates transform immediately.
- **Zero-Copy WASM ↔ WebGPU Pipeline (`WGSL`)**
  - Exposes raw C-ABI linear memory pointers (`heat_map_ptr`, `framebuffer_ptr`, `regs_ptr`) directly as TypedArray views into `WebAssembly.Memory.buffer` — zero JSON serialization and zero per-frame JS allocations.
  - **GPU Compute Shader** updates all `262,144` words in parallel with phosphor-like decay and persistent wafer etching.
  - **Branchless O(1) GPU Hilbert LUT** maps 1D RAM onto an **Order-9 (`512 × 512`) Hilbert Space-Filling Curve** (plus toggleable Linear Grid and orbitable **3D Thermal Heightfield**).
- **Built-In Live Profiler & Shootout Benchmark**
  - Head-to-head in-browser benchmark comparing **Rust-WASM vs. Pure JS RV32** and **WebGPU WGSL vs. CPU Canvas 2D** live on the viewer's own hardware.

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Program Input"]
        D["5 Curated RV32IM Demos"]
        A["Live RV32IM Assembler"]
        E["Drag-and-Drop ELF32"]
    end

    subgraph Rust["Rust Core → WebAssembly (157 KB, 0 Crates)"]
        CPU["RV32IM CPU Core"]
        L1["Set-Associative LRU L1 Cache"]
        MEM["4 KiB CoW Paged RAM + 128×128 MMIO"]
        TT["CoW Keyframes + O(1) Reverse Delta Log"]
    end

    subgraph GPU["WebGPU Renderer (WGSL @ 60 FPS)"]
        CS["Compute Pass: Heat Decay & Etching"]
        V2["2D Infinite-Zoom Wafer (O(1) Hilbert LUT)"]
        V3["3D Thermal Heightfield Mesh"]
    end

    Sources --> MEM
    CPU <--> L1
    L1 <--> MEM
    CPU --> TT
    MEM -- "Zero-copy Uint32Array view" --> CS
    CS --> V2
    CS --> V3
```

---

## Verified Benchmark & Showcase Results

Measured via `cargo test --release` and V8 WebAssembly (`node`):

| Benchmark / Showcase | Measured Result |
|---|---|
| **Naive `i-j-k` MatMul (32×32, 4 KiB 4-way L1)** | `19,345` L1 cache misses (`95.42%` hit rate) |
| **Cache-Tiled `8×8` MatMul (32×32, identical output `C`)** | **`3,382` L1 cache misses (`99.38%` hit rate — 5.7× fewer misses)** |
| **WASM Throughput (with live L1 cache + CoW + delta log)** | **`12.5 MIPS`** (`335,980` cycles in `26.9 ms` in V8) |
| **WASM Binary Size (zero external Rust crates)** | **`157 KB`** raw (`~55 KB` gzipped) |
| **Frontend Bundle (TypeScript + WGSL, zero UI frameworks)** | **`16 KB`** gzipped |

### Included Curated Demos
1. **MatMul: Naive (`i-j-k`)** — Column-major Matrix B strides trigger heavy crimson L1 cache misses.
2. **MatMul: Cache-Tiled (`8×8`)** — L1-resident blocks produce the exact bit-identical 1,024-element matrix with **5.7× fewer L1 misses**.
3. **Live Insertion Sort + MMIO** — Sorts 64 pseudo-random bars in real time while painting swaps directly to the `128 × 128` MMIO framebuffer (`0x1000_0000`).
4. **Heap Allocator & Fragmentation Lab** — Real first-fit `malloc` / `free` / `coalesce` over a 64 KiB arena showing burst allocation, Swiss-cheese fragmentation, hole reuse, and full coalescing back to 64 KiB.
5. **MMIO Mandelbrot Fractal** — Q12 fixed-point fractal computed using real RV32M `mul`/`srai` instructions — ideal for testing live Cosmic-Ray bit flips and time-travel rewind!

---

## Local Development

### Prerequisites
- Rust toolchain with `wasm32-unknown-unknown` target (`rustup target add wasm32-unknown-unknown`)
- Node.js 20+

### Run Tests & Start Dev Server
```bash
# 1. Run all 21 native Rust unit & showcase demo verification tests
cargo test --release

# 2. Compile zero-dependency Rust WebAssembly module
cargo build -p silica-wasm --target wasm32-unknown-unknown --release
cp target/wasm32-unknown-unknown/release/silica_wasm.wasm web/public/silica_wasm.wasm

# 3. Start Vite + WebGPU dev server
cd web
npm install
npm run dev
```

---

## Project Structure

```text
silica/
├── crates/
│   ├── silica-core/          # Pure Rust, zero-dependency RV32IM + L1 Cache + CoW Time-Travel
│   │   └── src/
│   │       ├── cpu.rs        # RV32IM execution core + O(1) StepDelta undo
│   │       ├── decode.rs     # 32-bit bitfield decoder & disassembler
│   │       ├── memory.rs     # 4 KiB CoW paged RAM + MMIO framebuffer + heat telemetry
│   │       ├── cache.rs      # Configurable set-associative LRU L1 cache simulator
│   │       ├── machine.rs    # CoW keyframes + reverse delta log + deterministic fault replay
│   │       ├── asm.rs        # Two-pass RV32IM assembler with pseudo-instructions
│   │       ├── elf.rs        # Zero-dependency ELF32 little-endian loader
│   │       └── demos.rs      # 5 real RV32IM showcase programs
│   └── silica-wasm/          # Raw C-ABI cdylib exposing zero-copy shared memory pointers
└── web/                      # Vite + TypeScript + WebGPU (WGSL) Swiss Lab frontend
    └── src/
        ├── wasm/silica.ts    # Zero-copy TypedArray WASM client
        ├── gpu/shaders.ts    # WGSL Compute, 2D Hilbert LUT & 3D Thermal Relief shaders
        ├── gpu/engine.ts     # WebGPU + 256² Canvas 2D fallback engine
        └── bench/benchmarks.ts # Live Pure-JS vs Rust-WASM & Canvas2D vs WebGPU shootout
```
