//! Curated Real RV32IM Showcase Programs for SILICA.
//!
//! Every demo is genuine RISC-V assembly assembled by `silica-core::asm` and executed
//! cycle-by-cycle on the RV32IM CPU + L1 Cache Simulator + 128x128 MMIO Framebuffer.

/// Metadata and assembly source for a built-in showcase demo.
#[derive(Debug, Clone, Copy)]
pub struct DemoSpec {
    pub id: &'static str,
    pub title: &'static str,
    pub subtitle: &'static str,
    pub recommended_cycles_per_frame: u32,
    pub source: &'static str,
}

/// All built-in SILICA showcase demos.
pub const DEMOS: &[DemoSpec] = &[
    DemoSpec {
        id: "matmul_naive",
        title: "MatMul: Naive (i-j-k)",
        subtitle: "32×32 matrix multiply walking B column-by-column — watch L1 conflict misses burn crimson!",
        recommended_cycles_per_frame: 4_000,
        source: DEMO_MATMUL_NAIVE,
    },
    DemoSpec {
        id: "matmul_tiled",
        title: "MatMul: Cache-Tiled (8×8)",
        subtitle: "Same 32×32 matrices, 8×8 L1-resident tiles — identical result, dramatically fewer L1 misses!",
        recommended_cycles_per_frame: 4_000,
        source: DEMO_MATMUL_TILED,
    },
    DemoSpec {
        id: "live_sort",
        title: "Live Insertion Sort + MMIO",
        subtitle: "Sorts 64 pseudo-random bars in real time while painting swaps directly to the 128×128 MMIO display.",
        recommended_cycles_per_frame: 3_000,
        source: DEMO_LIVE_SORT,
    },
    DemoSpec {
        id: "heap_allocator",
        title: "Heap Allocator & Fragmentation",
        subtitle: "Real free-list malloc/free/coalesce arena — watch burst allocation, Swiss-cheese fragmentation & coalescing.",
        recommended_cycles_per_frame: 1_500,
        source: DEMO_HEAP_ALLOCATOR,
    },
    DemoSpec {
        id: "mmio_mandelbrot",
        title: "MMIO Mandelbrot Fractal",
        subtitle: "Fixed-point Q12 fractal rendered live to 0x1000_0000 — click RAM to inject a Cosmic-Ray bit flip!",
        recommended_cycles_per_frame: 12_000,
        source: DEMO_MMIO_MANDELBROT,
    },
];

pub fn find_demo(id: &str) -> Option<&'static DemoSpec> {
    DEMOS.iter().find(|d| d.id == id)
}

/// Demo 1A: 32×32 Naive Matrix Multiply (`i-j-k` order)
/// - Matrix A: 0x0001_0000 (32×32 u32 = 4 KiB)
/// - Matrix B: 0x0002_0000 (32×32 u32 = 4 KiB)
/// - Matrix C: 0x0003_0000 (32×32 u32 = 4 KiB)
/// - Also mirrors each computed C[i][j] as a 4×4 color tile to MMIO (0x1000_0000)!
pub const DEMO_MATMUL_NAIVE: &str = r#"
# SILICA Demo 1A: Naive 32x32 Matrix Multiply (i-j-k order)
# Matrix B is accessed column-by-column (128-byte stride), causing heavy L1 cache misses!
# Memory Layout:
#   A = 0x00010000 (4 KiB)
#   B = 0x00020000 (4 KiB)
#   C = 0x00030000 (4 KiB)
#   MMIO Framebuffer = 0x10000000 (128x128 RGBA8888)

_start:
    li   s0, 0x00010000     # s0 = &A
    li   s1, 0x00020000     # s1 = &B
    li   s2, 0x00030000     # s2 = &C
    li   s3, 32             # s3 = N (32)
    li   s4, 0x10000000     # s4 = MMIO framebuffer base

    # --- Initialize A[idx] = (idx % 7) + 1, B[idx] = ((idx * 3) % 5) + 1 ---
    li   t0, 0              # idx = 0
    li   t1, 1024           # N*N = 1024
    li   t2, 7
    li   t3, 5
init_loop:
    remu t4, t0, t2
    addi t4, t4, 1          # A_val = (idx % 7) + 1
    slli t5, t0, 2          # byte offset
    add  t6, s0, t5
    sw   t4, 0(t6)          # A[idx] = A_val

    add  t4, t0, t0
    add  t4, t4, t0         # idx * 3
    remu t4, t4, t3
    addi t4, t4, 1          # B_val = ((idx * 3) % 5) + 1
    add  t6, s1, t5
    sw   t4, 0(t6)          # B[idx] = B_val

    add  t6, s2, t5
    sw   zero, 0(t6)        # C[idx] = 0

    addi t0, t0, 1
    blt  t0, t1, init_loop

    # --- Naive i-j-k Matrix Multiply ---
    li   s5, 0              # i = 0
loop_i:
    li   s6, 0              # j = 0
loop_j:
    li   a0, 0              # acc = 0
    li   s7, 0              # k = 0
    slli t0, s5, 5          # i * 32
    slli t0, t0, 2          # (i * 32) * 4
    add  a1, s0, t0         # a1 = &A[i][0]
    slli t1, s6, 2          # j * 4
    add  a2, s1, t1         # a2 = &B[0][j]
loop_k:
    lw   t2, 0(a1)          # A[i][k] (sequential)
    lw   t3, 0(a2)          # B[k][j] (STRIDE 128 BYTES -> L1 cache thrash!)
    mul  t4, t2, t3
    add  a0, a0, t4         # acc += A[i][k] * B[k][j]
    addi a1, a1, 4          # &A[i][k+1]
    addi a2, a2, 128        # &B[k+1][j]
    addi s7, s7, 1
    blt  s7, s3, loop_k

    # Store C[i][j] = acc
    slli t0, s5, 5          # i * 32
    add  t0, t0, s6         # i * 32 + j
    slli t0, t0, 2
    add  t1, s2, t0
    sw   a0, 0(t1)

    # Mirror C[i][j] to a 4x4 block on the 128x128 MMIO display (amber/cyan thermal tint)
    andi t2, a0, 0xFF       # intensity
    li   t3, 0xFF000000     # opaque alpha
    or   t3, t3, t2         # R = intensity
    slli t4, t2, 7
    andi t4, t4, -256       # clear low byte: G = intensity / 2
    or   t3, t3, t4
    li   t4, 0x00800000     # B = subtle sapphire glow
    or   t3, t3, t4

    # Draw 4x4 pixel block at (x = j*4, y = i*4)
    slli t5, s5, 2          # py = i * 4
    slli t6, s6, 2          # px = j * 4
    slli a3, t5, 7          # py * 128
    add  a3, a3, t6         # pixel index
    slli a3, a3, 2          # byte offset
    add  a3, s4, a3         # MMIO row 0 ptr
    li   a4, 4              # 4 rows
draw_row:
    sw   t3, 0(a3)
    sw   t3, 4(a3)
    sw   t3, 8(a3)
    sw   t3, 12(a3)
    addi a3, a3, 512        # next scanline (128 * 4 bytes)
    addi a4, a4, -1
    bnez a4, draw_row

    addi s6, s6, 1
    blt  s6, s3, loop_j
    addi s5, s5, 1
    blt  s5, s3, loop_i

    # Checksum C[0] in a0 and halt
    lw   a0, 0(s2)
    ecall
"#;

/// Demo 1B: 32×32 Cache-Tiled Matrix Multiply (8×8 L1-resident tiles, i-k-j inner order)
/// Produces the EXACT bit-identical Matrix C as `DEMO_MATMUL_NAIVE` with far fewer L1 misses!
pub const DEMO_MATMUL_TILED: &str = r#"
# SILICA Demo 1B: Cache-Tiled 32x32 Matrix Multiply (8x8 Tiles, i-k-j order)
# Processes 8x8 blocks that stay hot inside L1, streaming sequentially across B and C!
# Produces the EXACT bit-identical result matrix C as Naive MatMul.

_start:
    li   s0, 0x00010000     # s0 = &A
    li   s1, 0x00020000     # s1 = &B
    li   s2, 0x00030000     # s2 = &C
    li   s3, 32             # s3 = N (32)
    li   s4, 0x10000000     # s4 = MMIO framebuffer base

    # --- Identical A & B Initialization ---
    li   t0, 0
    li   t1, 1024
    li   t2, 7
    li   t3, 5
init_loop:
    remu t4, t0, t2
    addi t4, t4, 1
    slli t5, t0, 2
    add  t6, s0, t5
    sw   t4, 0(t6)

    add  t4, t0, t0
    add  t4, t4, t0
    remu t4, t4, t3
    addi t4, t4, 1
    add  t6, s1, t5
    sw   t4, 0(t6)

    add  t6, s2, t5
    sw   zero, 0(t6)

    addi t0, t0, 1
    blt  t0, t1, init_loop

    # --- Tiled Loop: ii, kk, jj in steps of 8 ---
    li   s5, 0              # ii = 0
tile_ii:
    li   s6, 0              # kk = 0
tile_kk:
    li   s7, 0              # jj = 0
tile_jj:
    addi s8, s5, 8          # i_end = ii + 8
    addi s9, s6, 8          # k_end = kk + 8
    addi s10, s7, 8         # j_end = jj + 8

    mv   a0, s5             # i = ii
inner_i:
    mv   a1, s6             # k = kk
inner_k:
    # Load A[i][k] ONCE and reuse it across 8 contiguous elements of B & C!
    slli t0, a0, 5          # i * 32
    add  t1, t0, a1         # i * 32 + k
    slli t1, t1, 2
    add  t1, s0, t1
    lw   a2, 0(t1)          # a2 = A[i][k] (held in register!)

    # Base pointers for contiguous 32-byte cache lines B[k][jj..jj+8] and C[i][jj..jj+8]
    slli t2, a1, 5          # k * 32
    add  t2, t2, s7         # k * 32 + jj
    slli t2, t2, 2
    add  a3, s1, t2         # a3 = &B[k][jj]

    add  t3, t0, s7         # i * 32 + jj
    slli t3, t3, 2
    add  a4, s2, t3         # a4 = &C[i][jj]

    mv   a5, s7             # j = jj
inner_j:
    lw   t4, 0(a3)          # B[k][j] (SEQUENTIAL — hits same 32B cache line!)
    lw   t5, 0(a4)          # C[i][j] (SEQUENTIAL — hits same 32B cache line!)
    mul  t6, a2, t4
    add  t5, t5, t6
    sw   t5, 0(a4)
    addi a3, a3, 4
    addi a4, a4, 4
    addi a5, a5, 1
    blt  a5, s10, inner_j

    addi a1, a1, 1
    blt  a1, s9, inner_k

    addi a0, a0, 1
    blt  a0, s8, inner_i

    addi s7, s7, 8
    blt  s7, s3, tile_jj
    addi s6, s6, 8
    blt  s6, s3, tile_kk

    # After finishing all 8 rows of tile band ii..ii+8, paint them onto MMIO in emerald-cyan!
    mv   a0, s5             # i = ii
paint_i:
    li   a1, 0              # j = 0
paint_j:
    slli t0, a0, 5
    add  t0, t0, a1
    slli t0, t0, 2
    add  t1, s2, t0
    lw   t2, 0(t1)
    andi t2, t2, 0xFF
    li   t3, 0xFF000000
    slli t4, t2, 8          # G = intensity (emerald cache-friendly glow!)
    or   t3, t3, t4
    slli t4, t2, 16         # B = intensity (cyan blend)
    or   t3, t3, t4

    slli t5, a0, 2
    slli t6, a1, 2
    slli a3, t5, 7
    add  a3, a3, t6
    slli a3, a3, 2
    add  a3, s4, a3
    li   a4, 4
paint_row:
    sw   t3, 0(a3)
    sw   t3, 4(a3)
    sw   t3, 8(a3)
    sw   t3, 12(a3)
    addi a3, a3, 512
    addi a4, a4, -1
    bnez a4, paint_row

    addi a1, a1, 1
    blt  a1, s3, paint_j
    addi a0, a0, 1
    blt  a0, s8, paint_i

    addi s5, s5, 8
    blt  s5, s3, tile_ii

    lw   a0, 0(s2)
    ecall
"#;

/// Demo 2: Live Insertion Sort on 64 elements with real-time MMIO bar rendering!
/// - Array at 0x0001_0000 (64 u32 values in 8..120)
/// - Draws 64 vertical bars (2px wide each = 128px) directly to MMIO (0x1000_0000)
pub const DEMO_LIVE_SORT: &str = r#"
# SILICA Demo 2: Live Insertion Sort + MMIO Bar Visualizer
# Array lives at 0x00010000 (64 integers). Every swap redraws the affected bars
# directly into the 128x128 MMIO framebuffer at 0x10000000!

_start:
    li   s0, 0x00010000     # s0 = array base
    li   s1, 64             # s1 = N = 64 elements
    li   s2, 0x10000000     # s2 = MMIO framebuffer base

    # --- Generate 64 pseudo-random bar heights (8..119) via LCG PRNG ---
    # Note: Keep loop state in callee-saved `s3..s7` because `call draw_bar` clobbers `t0..t5`!
    li   s3, 0              # i = 0
    li   s4, 0x13579BDF     # PRNG seed
    li   s5, 1664525        # LCG multiplier
    li   s6, 1013904223     # LCG increment
    li   s7, 112            # range [0..111] + 8 => [8..119]
gen_loop:
    mul  s4, s4, s5
    add  s4, s4, s6
    srli t5, s4, 16
    remu t5, t5, s7
    addi t5, t5, 8          # height in 8..119
    slli t6, s3, 2
    add  t6, s0, t6
    sw   t5, 0(t6)          # arr[i] = height

    # Draw initial bar i in cool cyan
    mv   a0, s3
    mv   a1, t5
    li   a2, 0xFFE8B84A     # RGBA (gold-cyan)
    call draw_bar

    addi s3, s3, 1
    blt  s3, s1, gen_loop

    # --- Insertion Sort ---
    li   s3, 1              # i = 1
sort_outer:
    slli t0, s3, 2
    add  t0, s0, t0
    lw   s4, 0(t0)          # key = arr[i]
    addi s5, s3, -1         # j = i - 1

sort_inner:
    bltz s5, sort_place     # while j >= 0
    slli t1, s5, 2
    add  t1, s0, t1
    lw   s6, 0(t1)          # arr[j]
    ble  s6, s4, sort_place # if arr[j] <= key, done shifting

    # arr[j + 1] = arr[j]
    sw   s6, 4(t1)

    # Redraw bar j+1 in molten amber (active write!)
    addi a0, s5, 1
    mv   a1, s6
    li   a2, 0xFF44AAFF     # RGBA (amber-orange)
    call draw_bar

    addi s5, s5, -1
    j    sort_inner

sort_place:
    addi s7, s5, 1          # dest = j + 1
    slli t1, s7, 2
    add  t1, s0, t1
    sw   s4, 0(t1)          # arr[j + 1] = key

    # Draw settled bar in crisp cyan-emerald
    mv   a0, s7
    mv   a1, s4
    li   a2, 0xFFDDFF55     # RGBA (bright cyan-mint)
    call draw_bar

    addi s3, s3, 1
    blt  s3, s1, sort_outer

    # --- Final Victory Sweep (paint all sorted bars bright gold) ---
    li   s3, 0
sweep:
    slli t0, s3, 2
    add  t0, s0, t0
    lw   a1, 0(t0)
    mv   a0, s3
    li   a2, 0xFF54C8FF     # RGBA (ASML gold)
    call draw_bar
    addi s3, s3, 1
    blt  s3, s1, sweep

    # Return arr[0] in a0 and halt
    lw   a0, 0(s0)
    ecall

# --- Subroutine: draw_bar(a0 = index 0..63, a1 = height 0..127, a2 = rgba) ---
# Draws a 2px-wide vertical bar from bottom (y=127) upward to (y = 128 - height).
draw_bar:
    slli t0, a0, 1          # x = index * 2
    li   t1, 128
    sub  t2, t1, a1         # top_y = 128 - height
    li   t3, 0              # y = 0
    li   t4, 0xFF120A07     # obsidian background pixel
    slli t5, t0, 2          # x byte offset
    add  t5, s2, t5         # pixel ptr at (x, 0)
bar_y:
    blt  t3, t2, bar_bg
    sw   a2, 0(t5)
    sw   a2, 4(t5)
    j    bar_next
bar_bg:
    sw   t4, 0(t5)
    sw   t4, 4(t5)
bar_next:
    addi t5, t5, 512        # next scanline (128 * 4)
    addi t3, t3, 1
    blt  t3, t1, bar_y
    ret
"#;

/// Demo 3: Real Free-List Heap Allocator & Fragmentation Lab
/// - Arena: 0x0002_0000 .. 0x0003_0000 (64 KiB)
/// - Pointer table: 0x0001_0000 (tracks up to 48 allocated block pointers)
/// - Block header (8 bytes): `[size_bytes, flags (1=used, 0=free)]`
pub const DEMO_HEAP_ALLOCATOR: &str = r#"
# SILICA Demo 3: Free-List Heap Allocator & External Fragmentation Lab
# Manages a real 64 KiB heap arena at 0x00020000..0x00030000 with 8-byte block headers:
#   [+0]: block_total_size (bytes, including 8-byte header)
#   [+4]: status (0 = FREE, 1 = ALLOCATED)
# Phase 1: Burst-allocate 40 variable-sized blocks & fill payloads (glowing Hilbert islands!)
# Phase 2: Free every even block -> Swiss-cheese external fragmentation!
# Phase 3: Allocate new medium blocks into holes, then free all & coalesce back to 64 KiB!

_start:
    li   s0, 0x00020000     # s0 = heap arena start
    li   s1, 0x00030000     # s1 = heap arena end (64 KiB)
    li   s2, 0x00010000     # s2 = pointer table (40 entries * 4B)
    li   s3, 0x10000000     # s3 = MMIO framebuffer base

    # Initialize single 64 KiB free block spanning the entire arena
    li   t0, 65536
    sw   t0, 0(s0)          # header.size = 65536
    sw   zero, 4(s0)        # header.used = 0 (FREE)

    # --- PHASE 1: Burst-allocate 40 variable-sized blocks (256..1024 B) ---
    li   s4, 0              # i = 0
    li   s5, 40             # count = 40
p1_loop:
    andi t0, s4, 3          # i % 4
    addi t0, t0, 1          # 1..4
    slli a0, t0, 8          # req_size = 256, 512, 768, or 1024 bytes
    call heap_alloc         # returns payload ptr in a0
    slli t1, s4, 2
    add  t1, s2, t1
    sw   a0, 0(t1)          # ptr_table[i] = ptr

    # Fill payload with pattern so it glows vividly in Hilbert RAM!
    beqz a0, p1_next
    lw   t2, -8(a0)         # total block size
    addi t2, t2, -8         # payload bytes
    mv   t3, a0
    add  t4, a0, t2
    li   t5, 0xCAFE0000
    or   t5, t5, s4
p1_fill:
    sw   t5, 0(t3)
    addi t3, t3, 4
    blt  t3, t4, p1_fill
p1_next:
    addi s4, s4, 1
    blt  s4, s5, p1_loop

    # Paint Phase 1 heap state onto MMIO top band (rows 8..38)
    li   a0, 8
    call paint_heap_band

    # --- PHASE 2: Free every EVEN block -> External Fragmentation! ---
    li   s4, 0
p2_loop:
    slli t1, s4, 2
    add  t1, s2, t1
    lw   a0, 0(t1)
    beqz a0, p2_next
    call heap_free
    sw   zero, 0(t1)
p2_next:
    addi s4, s4, 2          # step by 2 (evens only!)
    blt  s4, s5, p2_loop

    # Paint Phase 2 fragmented heap onto MMIO middle band (rows 48..78)
    li   a0, 48
    call paint_heap_band

    # --- PHASE 3: Allocate 12 medium (256B) blocks into fragmented holes ---
    li   s4, 0
    li   s6, 24
p3_alloc:
    li   a0, 256
    call heap_alloc
    slli t1, s4, 2
    add  t1, s2, t1
    sw   a0, 0(t1)
    beqz a0, p3_next
    li   t2, 0xBEEF0000
    or   t2, t2, s4
    mv   t3, a0
    addi t4, a0, 256
p3_fill:
    sw   t2, 0(t3)
    addi t3, t3, 4
    blt  t3, t4, p3_fill
p3_next:
    addi s4, s4, 2
    blt  s4, s6, p3_alloc

    # Paint Phase 3 re-packed heap onto MMIO lower band (rows 88..118)
    li   a0, 88
    call paint_heap_band

    # --- PHASE 4: Free ALL remaining blocks & coalesce back to 1 giant 64 KiB block! ---
    li   s4, 0
p4_free:
    slli t1, s4, 2
    add  t1, s2, t1
    lw   a0, 0(t1)
    beqz a0, p4_next
    call heap_free
    sw   zero, 0(t1)
p4_next:
    addi s4, s4, 1
    blt  s4, s5, p4_free

    call heap_coalesce

    # Return final coalesced free block size in a0 (should be 65536!) and halt
    lw   a0, 0(s0)
    ecall

# --- First-Fit Allocator with Block Splitting: heap_alloc(a0 = payload_bytes) -> a0 = ptr ---
heap_alloc:
    addi t0, a0, 8          # needed total size = payload + 8B header
    mv   t1, s0             # cur = arena_start
alloc_scan:
    bge  t1, s1, alloc_fail
    lw   t2, 0(t1)          # cur.size
    lw   t3, 4(t1)          # cur.used
    bnez t3, alloc_next     # skip used block
    blt  t2, t0, alloc_next # too small

    # Found a fit! Split if remainder >= 16 bytes
    sub  t4, t2, t0
    li   t5, 16
    blt  t4, t5, alloc_whole
    # Split block: shrink cur to `t0`, create remainder free block at `t1 + t0`
    sw   t0, 0(t1)
    li   t6, 1
    sw   t6, 4(t1)
    add  t5, t1, t0
    sw   t4, 0(t5)
    sw   zero, 4(t5)
    addi a0, t1, 8
    ret
alloc_whole:
    li   t6, 1
    sw   t6, 4(t1)
    addi a0, t1, 8
    ret
alloc_next:
    add  t1, t1, t2
    j    alloc_scan
alloc_fail:
    li   a0, 0
    ret

# --- Free a payload pointer: heap_free(a0 = payload_ptr) ---
heap_free:
    sw   zero, -4(a0)       # header.used = 0
    ret

# --- Coalesce adjacent FREE blocks across the entire 64 KiB arena ---
heap_coalesce:
    mv   t0, s0
coal_loop:
    bge  t0, s1, coal_done
    lw   t1, 0(t0)          # cur.size
    lw   t2, 4(t0)          # cur.used
    add  t3, t0, t1         # next = cur + cur.size
    bnez t2, coal_advance
    bge  t3, s1, coal_done
    lw   t4, 4(t3)          # next.used
    bnez t4, coal_advance
    # Both cur and next are FREE -> merge!
    lw   t5, 0(t3)          # next.size
    add  t1, t1, t5
    sw   t1, 0(t0)
    j    coal_loop          # check if another free block follows!
coal_advance:
    mv   t0, t3
    j    coal_loop
coal_done:
    ret

# --- Paint 64 KiB heap map (128 pixels = 512 bytes/pixel) at MMIO row `a0` (30px tall) ---
paint_heap_band:
    mv   t0, s0             # block ptr
    li   t1, 0              # pixel x = 0..127
    li   t2, 128
band_walk:
    bge  t0, s1, band_done
    lw   t3, 0(t0)          # block size
    lw   t4, 4(t0)          # block used
    srli t5, t3, 9          # width in pixels (size / 512), min 1
    bnez t5, band_col
    li   t5, 1
band_col:
    beqz t4, col_free
    li   t6, 0xFF48A8FF     # Allocated: molten gold-amber
    j    col_draw
col_free:
    li   t6, 0xFF402514     # Free hole: deep sapphire-slate
col_draw:
    # Paint `t5` columns of height 28 starting at y = a0
    li   a1, 0
col_px:
    bge  t1, t2, band_done
    li   a2, 0              # dy = 0..27
    li   a3, 28
row_px:
    add  a4, a0, a2         # y
    slli a4, a4, 7          # y * 128
    add  a4, a4, t1         # + x
    slli a4, a4, 2
    add  a4, s3, a4
    sw   t6, 0(a4)
    addi a2, a2, 1
    blt  a2, a3, row_px

    addi t1, t1, 1
    addi a1, a1, 1
    blt  a1, t5, col_px

    add  t0, t0, t3
    j    band_walk
band_done:
    ret
"#;

/// Demo 4: Fixed-Point Q12 Mandelbrot Fractal written live to 128×128 MMIO Display!
/// - Also mirrors iteration counts to RAM at 0x0002_0000 so the Hilbert map glows with it.
pub const DEMO_MMIO_MANDELBROT: &str = r#"
# SILICA Demo 4: Fixed-Point Q12 Mandelbrot Fractal (128x128 MMIO Display)
# Scale: 4096 = 1.0 (Q12 fixed-point using real RV32M `mul` and `srai`!).
# Writes live RGBA pixels directly to MMIO (0x10000000) and stores iteration
# telemetry into RAM at 0x00020000 so the Hilbert memory map glows alongside!

_start:
    li   s0, 0x10000000     # s0 = MMIO framebuffer ptr
    li   s1, 0x00020000     # s1 = RAM iteration buffer ptr
    li   s2, 128            # s2 = width & height (128)
    li   s3, 24             # s3 = MAX_ITER = 24
    li   s4, 16384          # s4 = 4.0 in Q12 (escape radius^2)

    # Viewport: cr in [-2.25, +0.95] (step 102/4096 per px), ci in [-1.50, +1.50] (step 96/4096)
    li   s5, 0              # py = 0
    li   s6, -6144          # ci = -1.50 * 4096
loop_y:
    li   s7, 0              # px = 0
    li   s8, -9216          # cr = -2.25 * 4096
loop_x:
    li   t0, 0              # zr = 0
    li   t1, 0              # zi = 0
    li   t2, 0              # iter = 0

iter_loop:
    mul  t3, t0, t0
    srai t3, t3, 12         # zr2 = (zr * zr) >> 12
    mul  t4, t1, t1
    srai t4, t4, 12         # zi2 = (zi * zi) >> 12
    add  t5, t3, t4         # mag2 = zr2 + zi2
    bgt  t5, s4, escaped    # if mag2 > 4.0, escaped!

    # new_zi = ((2 * zr * zi) >> 12) + ci
    mul  t6, t0, t1
    srai t6, t6, 11         # (zr * zi) >> 11 == (2 * zr * zi) >> 12
    add  t1, t6, s6         # zi = new_zi

    # new_zr = zr2 - zi2 + cr
    sub  t0, t3, t4
    add  t0, t0, s8         # zr = new_zr

    addi t2, t2, 1
    blt  t2, s3, iter_loop

escaped:
    # Store iteration count to RAM (lights up Hilbert RAM map!)
    sw   t2, 0(s1)
    addi s1, s1, 4

    # Map iter (0..24) to ASML Sapphire -> Cyan -> Molten Gold RGBA color!
    beq  t2, s3, inside_set
    # Exterior gradient: R = iter*10, G = iter*7 + 24, B = 60 + iter*8
    li   t3, 10
    mul  t4, t2, t3         # R
    andi t4, t4, 0xFF
    slli t5, t2, 3          # iter * 8
    addi t5, t5, 20         # G
    andi t5, t5, 0xFF
    slli t5, t5, 8
    slli t6, t2, 3
    addi t6, t6, 58         # B
    andi t6, t6, 0xFF
    slli t6, t6, 16
    li   a0, 0xFF000000
    or   a0, a0, t4
    or   a0, a0, t5
    or   a0, a0, t6
    j    write_px

inside_set:
    li   a0, 0xFF140B07     # Deep obsidian-sapphire core

write_px:
    sw   a0, 0(s0)          # Write pixel directly to MMIO!
    addi s0, s0, 4

    addi s8, s8, 102        # cr += 102/4096
    addi s7, s7, 1
    blt  s7, s2, loop_x

    addi s6, s6, 96         # ci += 96/4096
    addi s5, s5, 1
    blt  s5, s2, loop_y

    # Finished all 16,384 pixels!
    li   a0, 16384
    ecall
"#;
