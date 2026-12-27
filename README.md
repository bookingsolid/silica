# SILICA — Real-Time RISC-V Execution & Memory Microscope

**[Live Interactive Demo → https://bookingsolid.github.io/silica/](https://bookingsolid.github.io/silica/)**

**SILICA** (*Silicon-Level Interactive Live Inspection & Cycle Analyzer*) is a browser-based **RISC-V (`RV32IM`) CPU emulator, configurable L1 cache simulator, and deterministic time-travel debugger** written in **zero-dependency Rust → WebAssembly**, paired with a **60 FPS WebGPU (WGSL)** thermal memory visualizer.

It makes invisible hardware behavior — L1 cache thrashing, spatial locality, heap fragmentation, MMIO framebuffer writes, and single-bit corruption — interactive on a zoomable silicon wafer that you can extrude in 3D, inject single-bit faults into, and scrub backward through cycle by cycle.

---

## Key Engineering Highlights

- **Zero-Dependency Rust → WebAssembly Core (`~160 KB` `.wasm`)**
  - Implements **RV32IM** integer and multiply/divide instructions (including `x0` immutability, misaligned branch/jump target trapping, and RISC-V `DIV`/`REM` overflow and divide-by-zero semantics), verified by unit, integration, and showcase tests.
  - **Zero-dependency ELF32 little-endian loader** (`EM_RISCV`, `PT_LOAD`, `.bss` zeroing) with atomic validation — rejected binaries never clobber the currently loaded program.
  - **Two-pass in-browser RV32IM assembler** supporting labels, `.word`/`.zero`/`.align` directives, and standard pseudo-instructions (`li`, `la`, `mv`, `j`, `beqz`, `bnez`, `call`, `ret`, `nop`).
- **Bounded Copy-on-Write Time-Travel Engine**
  - Main RAM (`1 MiB` = `262,144` 32-bit words) is split into `256` independent `4 KiB` pages wrapped in `Rc<[u8; 4096]>`.
  - Captures O(1) Copy-on-Write keyframes capped at `MAX_KEYFRAMES = 256` via exponential interval-doubling thinning, keeping long-run execution speed and memory usage bounded across millions of cycles.
  - Maintains a reverse delta ring buffer that rewinds **CPU registers, RAM bytes, and exact L1 cache lines/counters** in O(1) without double-counting accesses.
  - **Cosmic-Ray Fault Injection:** Click any RAM cell while live to flip a single bit mid-execution — faults are rejected after halt/trap and replayed deterministically whenever you scrub across time.
- **Configurable Set-Associative L1 Cache Simulator**
  - Hardware bitfield address splitting (`tag | set_index | block_offset`) with exact **LRU** replacement and separate **Data-only** vs. **Unified (I+D)** hit-rate telemetry.
  - Reconfigure capacity (`1–16 KiB`), associativity (`1-way` direct-mapped to `8-way`), and cache line size (`16–64 B`) live and replay immediately.
- **WebAssembly ↔ WebGPU Pipeline (`WGSL`)**
  - Exposes direct `TypedArray` views over WebAssembly linear memory (`heat_map_ptr`, `framebuffer_ptr`, `regs_ptr`) without JSON serialization, uploading active frames to GPU storage buffers with pre-allocated uniform staging buffers.
  - **GPU Compute Shader** updates all `262,144` words in parallel with phosphor-like decay and persistent wafer etching.
  - **Branchless O(1) GPU Hilbert LUT** maps 1D RAM onto an **Order-9 (`512 × 512`) Hilbert Space-Filling Curve**, plus toggleable Linear Grid and an orbitable **3D Thermal Heightfield**.
- **Apples-to-Apples Live Benchmark**
  - Executes the exact same assembled 32×32 MatMul binary (`335,980` cycles) with identical L1 cache, CoW paging, heat tracking, and checksum verification (`a0 == C[0]`) in both Rust-WASM and a feature-equivalent pure JS RV32IM VM, and times WebGPU to actual GPU completion via `queue.onSubmittedWorkDone()`.

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Program Input"]
        D["5 Curated RV32IM Demos"]
        A["Live RV32IM Assembler"]
        E["Drag-and-Drop ELF32"]
    end

    subgraph Rust["Rust Core → WebAssembly (0 Crate Deps)"]
        CPU["RV32IM CPU Core"]
        L1["Set-Associative LRU L1 Cache (Data + Unified)"]
        MEM["4 KiB CoW Paged RAM + 128×128 MMIO"]
        TT["Bounded CoW Keyframes + Exact O(1) Delta Log"]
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
    MEM -- "Direct WASM Uint32Array view -> 1 MiB writeBuffer" --> CS
    CS --> V2
    CS --> V3
```

---

## Verified Benchmark & Showcase Results

Measured via `cargo test --release` and `npm test` (Node 24 V8):

| Benchmark / Showcase | Measured Result |
|---|---|
| **Naive `i-j-k` MatMul (32×32, 4 KiB 4-way L1)** | **78.71% Data L1 hit rate** (`18,313` data misses; `95.42%` unified I+D) |
| **Cache-Tiled `8×8` MatMul (32×32, identical output `C`)** | **97.28% Data L1 hit rate** (`3,345` data misses — **5.5× fewer data misses**; `99.38%` unified) |
| **Apples-to-Apples RV32IM VM (335,980 cycles, identical checksum)** | **Rust-WASM ~2.6× faster** than feature-equivalent JS VM (`~4.9 MIPS` vs `~1.8 MIPS`) |
| **Long-Run Scaling (5M continuous cycles)** | Flat throughput (`5.6–6.7 MIPS`) with keyframes bounded `≤ 256` |
| **Artifact Sizes** | `~160 KB` raw `.wasm` (0 Rust crate deps) + `~18 KB` gzipped TS/WGSL frontend |

### Included Curated Demos
1. **MatMul: Naive (`i-j-k`)** — Column-major Matrix B strides trigger heavy crimson L1 data misses (`78.7%` data hit rate).
2. **MatMul: Cache-Tiled (`8×8`)** — L1-resident blocks produce the bit-identical 1,024-element matrix at `97.3%` data hit rate.
3. **Live Insertion Sort + MMIO** — Sorts 64 pseudo-random bars in real time while painting swaps directly to the `128 × 128` MMIO framebuffer (`0x1000_0000`).
4. **Heap Allocator & Fragmentation Lab** — First-fit `malloc` / `free` / `coalesce` over a 64 KiB arena showing burst allocation, external fragmentation, hole reuse, and full coalescing back to 64 KiB.
5. **MMIO Mandelbrot Fractal** — Q12 fixed-point fractal computed using RV32M `mul`/`srai` instructions for testing live single-bit fault injection and time-travel rewind.

---

## Local Development

### Prerequisites
- Rust toolchain with `wasm32-unknown-unknown` target (`rustup target add wasm32-unknown-unknown`)
- Node.js 24+

### Run Tests & Start Dev Server
```bash
# 1. Lint & run native Rust unit and integration tests
cargo clippy --workspace --lib -- -D warnings
cargo test --release

# 2. Compile zero-dependency Rust WebAssembly module
cargo build -p silica-wasm --target wasm32-unknown-unknown --release
cp target/wasm32-unknown-unknown/release/silica_wasm.wasm web/public/silica_wasm.wasm

# 3. Run frontend unit & WASM parity tests, then start dev server
cd web
npm install
npm test
npm run dev
```

---

## Project Structure

```text
silica/
├── crates/
│   ├── silica-core/            # Pure Rust, zero-dependency RV32IM + L1 Cache + CoW Time-Travel
│   │   ├── src/
│   │   │   ├── cpu.rs          # RV32IM execution core + misaligned-target traps + O(1) undo
│   │   │   ├── decode.rs       # 32-bit bitfield decoder & disassembler
│   │   │   ├── memory.rs       # 4 KiB CoW paged RAM + MMIO framebuffer + heat telemetry
│   │   │   ├── cache.rs        # Set-associative LRU L1 cache (Data + Unified) + O(1) undo
│   │   │   ├── machine.rs      # Bounded CoW keyframes + exact delta log + deterministic faults
│   │   │   ├── asm.rs          # Two-pass RV32IM assembler with pseudo-instructions
│   │   │   ├── elf.rs          # Zero-dependency ELF32 little-endian loader
│   │   │   └── demos.rs        # 5 RV32IM showcase programs
│   │   └── tests/correctness.rs # Integration tests for traps, scaling, atomic loads & exact rewind
│   └── silica-wasm/            # Raw C-ABI cdylib exposing linear-memory pointers
└── web/                        # Vite + TypeScript + WebGPU (WGSL) frontend
    ├── src/
    │   ├── wasm/silica.ts      # TypedArray WASM linear-memory client
    │   ├── gpu/shaders.ts      # WGSL Compute, 2D Hilbert LUT & 3D Thermal Relief shaders
    │   ├── gpu/engine.ts       # WebGPU + Canvas 2D fallback engine
    │   └── bench/              # Feature-equivalent JS RV32IM VM & GPU completion benchmark
    └── tests/frontend.test.ts  # Hilbert bijection & JS-vs-WASM checksum parity tests
```

## License

MIT — see [LICENSE](LICENSE).
