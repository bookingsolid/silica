//! SILICA Core — Pure Rust RV32IM Execution & Memory Microscope Engine.

pub mod asm;
pub mod cache;
pub mod cpu;
pub mod decode;
pub mod demos;
pub mod elf;
pub mod machine;
pub mod memory;

#[cfg(test)]
mod tests {
    use crate::asm::assemble;
    use crate::cache::{CacheConfig, CacheOutcome, L1Cache};
    use crate::cpu::{Cpu, CpuTrap};
    use crate::decode::{decode, Instruction};
    use crate::elf::load_elf32;
    use crate::machine::SilicaMachine;
    use crate::memory::{Memory, MMIO_FB_BASE};

    fn enc_addi(rd: u32, rs1: u32, imm: i32) -> u32 {
        (((imm as u32) & 0xFFF) << 20) | (rs1 << 15) | (0b000 << 12) | (rd << 7) | 0b0010011
    }

    fn enc_add(rd: u32, rs1: u32, rs2: u32) -> u32 {
        (0b0000000 << 25) | (rs2 << 20) | (rs1 << 15) | (0b000 << 12) | (rd << 7) | 0b0110011
    }

    fn enc_bne(rs1: u32, rs2: u32, imm: i32) -> u32 {
        let u = imm as u32;
        let b12 = (u >> 12) & 1;
        let b10_5 = (u >> 5) & 0x3F;
        let b4_1 = (u >> 1) & 0xF;
        let b11 = (u >> 11) & 1;
        (b12 << 31)
            | (b10_5 << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (0b001 << 12)
            | (b4_1 << 8)
            | (b11 << 7)
            | 0b1100011
    }

    fn enc_sw(rs1: u32, rs2: u32, imm: i32) -> u32 {
        let u = imm as u32;
        (((u >> 5) & 0x7F) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (0b010 << 12)
            | ((u & 0x1F) << 7)
            | 0b0100011
    }

    fn enc_lw(rd: u32, rs1: u32, imm: i32) -> u32 {
        (((imm as u32) & 0xFFF) << 20) | (rs1 << 15) | (0b010 << 12) | (rd << 7) | 0b0000011
    }

    fn enc_lui(rd: u32, imm_upper20: u32) -> u32 {
        (imm_upper20 << 12) | (rd << 7) | 0b0110111
    }

    fn enc_r_m(rd: u32, rs1: u32, rs2: u32, funct3: u32) -> u32 {
        (0b0000001 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | 0b0110011
    }

    fn load_program(mem: &mut Memory, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            mem.load_bytes((i * 4) as u32, &w.to_le_bytes()).unwrap();
        }
    }

    #[test]
    fn test_decode_and_disassemble() {
        let word = enc_addi(10, 0, 42);
        let instr = decode(word);
        assert_eq!(
            instr,
            Instruction::Addi {
                rd: 10,
                rs1: 0,
                imm: 42
            }
        );
        assert_eq!(instr.to_string(), "addi a0, zero, 42");
    }

    #[test]
    fn test_x0_is_hardwired_zero() {
        let mut mem = Memory::new();
        let mut cpu = Cpu::new();
        load_program(&mut mem, &[enc_addi(0, 0, 123)]);
        let delta = cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.reg(0), 0);
        assert_eq!(delta.reg_written, 0);
    }

    #[test]
    fn test_fibonacci_program_and_exact_time_travel_undo() {
        let program = [
            enc_addi(1, 0, 0),
            enc_addi(2, 0, 1),
            enc_addi(3, 0, 10),
            enc_add(4, 1, 2),
            enc_addi(1, 2, 0),
            enc_addi(2, 4, 0),
            enc_addi(3, 3, -1),
            enc_bne(3, 0, -16),
            enc_addi(10, 1, 0),
            enc_lui(5, 1),
            enc_sw(5, 10, 0),
            enc_lw(11, 5, 0),
            0x0000_0073,
        ];

        let mut mem = Memory::new();
        let mut cpu = Cpu::new();
        load_program(&mut mem, &program);

        let mut history = Vec::new();
        loop {
            match cpu.step(&mut mem) {
                Ok(delta) => history.push(delta),
                Err(CpuTrap::Halted) => break,
                Err(e) => panic!("Unexpected CPU trap: {e:?}"),
            }
        }

        assert_eq!(cpu.reg(10), 55);
        assert_eq!(cpu.reg(11), 55);
        assert_eq!(mem.read_u32_raw(0x1000).unwrap(), 55);
        assert!(mem.heat_map()[0x1000 / 4] > 0);

        while let Some(delta) = history.pop() {
            cpu.undo(&delta, &mut mem);
        }

        assert_eq!(cpu.state.pc, 0);
        assert_eq!(cpu.state.cycle, 0);
        assert_eq!(cpu.reg(10), 0);
        assert_eq!(mem.read_u32_raw(0x1000).unwrap(), 0);
    }

    #[test]
    fn test_rv32m_division_spec_edge_cases() {
        let mut mem = Memory::new();
        let mut cpu = Cpu::new();
        cpu.state.regs[1] = 0x8000_0000;
        cpu.state.regs[2] = 0xFFFF_FFFF;
        cpu.state.regs[3] = 0;

        let program = [
            enc_r_m(10, 1, 2, 0b100),
            enc_r_m(11, 1, 2, 0b110),
            enc_r_m(12, 1, 3, 0b100),
            enc_r_m(13, 1, 3, 0b101),
            enc_r_m(14, 1, 3, 0b110),
        ];
        load_program(&mut mem, &program);

        for _ in 0..program.len() {
            cpu.step(&mut mem).unwrap();
        }

        assert_eq!(cpu.reg(10), 0x8000_0000);
        assert_eq!(cpu.reg(11), 0);
        assert_eq!(cpu.reg(12), 0xFFFF_FFFF);
        assert_eq!(cpu.reg(13), u32::MAX);
        assert_eq!(cpu.reg(14), 0x8000_0000);
    }

    #[test]
    fn test_cow_snapshot_and_mmio_framebuffer() {
        let mut mem = Memory::new();
        assert_eq!(mem.unique_page_count(), 1);

        mem.write_u32(0x1000, 0xDEAD_BEEF).unwrap();
        mem.write_u32(MMIO_FB_BASE, 0xFF00_CCFF).unwrap();
        assert_eq!(mem.unique_page_count(), 2);
        assert!(mem.fb_dirty);

        let snap = mem.snapshot();
        mem.flip_bit(0x1000, 0).unwrap();
        assert_ne!(mem.read_u32_raw(0x1000).unwrap(), 0xDEAD_BEEF);

        mem.restore(&snap);
        assert_eq!(mem.read_u32_raw(0x1000).unwrap(), 0xDEAD_BEEF);
        assert_eq!(mem.read_u32_raw(MMIO_FB_BASE).unwrap(), 0xFF00_CCFF);
    }

    // --- CACHE, ELF, ASSEMBLER & TIME-TRAVEL TESTS ---

    #[test]
    fn test_l1_cache_direct_mapped_vs_associative_conflict_misses() {
        // 256-byte cache, 32-byte lines:
        // Direct-mapped (1-way) has 8 sets => addresses 0x000 and 0x100 alias to Set 0!
        let mut dm = L1Cache::new(CacheConfig {
            total_bytes: 256,
            line_bytes: 32,
            ways: 1,
        });
        assert!(matches!(dm.access(0x000), CacheOutcome::Miss { evicted: false, .. }));
        assert!(matches!(dm.access(0x100), CacheOutcome::Miss { evicted: true, .. }));
        // Thrashing: 0x000 was evicted by 0x100!
        assert!(matches!(dm.access(0x000), CacheOutcome::Miss { evicted: true, .. }));
        assert_eq!(dm.stats.hits, 0);

        // Same 256-byte capacity, but 2-way set-associative => both 0x000 and 0x100 fit in Set 0!
        let mut assoc = L1Cache::new(CacheConfig {
            total_bytes: 256,
            line_bytes: 32,
            ways: 2,
        });
        assert!(matches!(assoc.access(0x000), CacheOutcome::Miss { .. }));
        assert!(matches!(assoc.access(0x100), CacheOutcome::Miss { .. }));
        assert!(matches!(assoc.access(0x000), CacheOutcome::Hit { .. }));
        assert!(matches!(assoc.access(0x100), CacheOutcome::Hit { .. }));
        assert_eq!(assoc.stats.hits, 2);
        assert_eq!(assoc.stats.evictions, 0);
    }

    #[test]
    fn test_elf32_loader_parses_real_riscv_binary() {
        // Construct a minimal spec-compliant ELF32 Little-Endian RV32 binary with 1 PT_LOAD segment.
        let mut elf = vec![0u8; 52 + 32 + 8];
        // ELF header
        elf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
        elf[4] = 1; // ELFCLASS32
        elf[5] = 1; // ELFDATA2LSB
        elf[6] = 1; // EV_CURRENT
        elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf[18..20].copy_from_slice(&243u16.to_le_bytes()); // EM_RISCV
        elf[24..28].copy_from_slice(&0x0000_0200u32.to_le_bytes()); // e_entry = 0x200
        elf[28..32].copy_from_slice(&52u32.to_le_bytes()); // e_phoff = 52
        elf[42..44].copy_from_slice(&32u16.to_le_bytes()); // e_phentsize = 32
        elf[44..46].copy_from_slice(&1u16.to_le_bytes()); // e_phnum = 1

        // Program Header #0 (PT_LOAD)
        let ph = 52;
        elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        elf[ph + 4..ph + 8].copy_from_slice(&84u32.to_le_bytes()); // p_offset = 84
        elf[ph + 8..ph + 12].copy_from_slice(&0x0000_0200u32.to_le_bytes()); // p_vaddr = 0x200
        elf[ph + 16..ph + 20].copy_from_slice(&8u32.to_le_bytes()); // p_filesz = 8
        elf[ph + 20..ph + 24].copy_from_slice(&16u32.to_le_bytes()); // p_memsz = 16 (8B .bss)

        // Payload at offset 84: `addi a0, zero, 77` + `ecall`
        let i0 = enc_addi(10, 0, 77);
        let i1 = 0x0000_0073u32;
        elf[84..88].copy_from_slice(&i0.to_le_bytes());
        elf[88..92].copy_from_slice(&i1.to_le_bytes());

        let mut mem = Memory::new();
        // Pre-dirty the .bss region to verify ELF loader zeroes it.
        mem.write_u32(0x208, 0xAAAA_BBBB).unwrap();

        let loaded = load_elf32(&elf, &mut mem).unwrap();
        assert_eq!(loaded.entry_pc, 0x200);
        assert_eq!(loaded.segments.len(), 1);
        assert_eq!(mem.read_u32_raw(0x200).unwrap(), i0);
        assert_eq!(mem.read_u32_raw(0x208).unwrap(), 0, ".bss must be zeroed");

        let mut machine = SilicaMachine::new();
        machine.load_elf(&elf).unwrap();
        machine.run_cycles(10);
        assert_eq!(machine.cpu.reg(10), 77);
        assert!(machine.cpu.state.halted);
    }

    #[test]
    fn test_assembler_and_machine_cow_time_travel_scrubbing() {
        // Real RV32IM assembly: writes squares i*i into RAM[0x4000..] for i = 0..1000 (~7000 cycles)
        // and sums them in a0!
        let src = r#"
            _start:
                li   s0, 0x4000     # array base address
                li   t0, 0          # i = 0
                li   t1, 1000       # N = 1000
                li   a0, 0          # sum = 0
            loop:
                mul  t2, t0, t0     # t2 = i * i
                slli t3, t0, 2      # byte offset = i * 4
                add  t4, s0, t3     # addr = base + i*4
                sw   t2, 0(t4)      # RAM[addr] = i * i
                add  a0, a0, t2     # sum += i * i
                addi t0, t0, 1      # i++
                blt  t0, t1, loop   # while i < N
                ecall               # halt
        "#;

        let prog = assemble(src, 0).unwrap();
        assert!(prog.symbols.contains_key("loop"));

        // Use small keyframe interval (512) to verify multi-keyframe CoW scrubbing!
        let mut m = SilicaMachine::with_config(CacheConfig::default(), 512);
        m.load_assembly(src).unwrap();

        // Run to completion (~7000 cycles).
        m.run_cycles(20_000);
        assert!(m.cpu.state.halted);
        let final_cycle = m.cpu.state.cycle;
        // Sum of squares 0^2 + 1^2 + ... + 999^2 = 999*1000*1999 / 6 = 332,833,500
        assert_eq!(m.cpu.reg(10), 332_833_500);
        assert_eq!(m.mem.read_u32_raw(0x4000 + 10 * 4).unwrap(), 100);
        assert!(m.keyframe_count() >= 10, "Should capture multiple CoW keyframes");
        assert!(m.cache.stats.hit_rate() > 0.85, "Sequential writes should have high L1 hit rate!");

        // Scrub backward to cycle 2500, snapshot the register state, scrub to 0, then back to 2500 & final_cycle!
        m.seek(2500);
        let a0_at_2500 = m.cpu.reg(10);
        let pc_at_2500 = m.cpu.state.pc;
        let hits_at_2500 = m.cache.stats.hits;

        // Scrub all the way to 0 -> pristine initial state!
        m.seek(0);
        assert_eq!(m.cpu.reg(10), 0);
        assert_eq!(m.mem.read_u32_raw(0x4000 + 10 * 4).unwrap(), 0);

        // Scrub forward to 2500 -> bit-identical CPU + L1 cache state!
        m.seek(2500);
        assert_eq!(m.cpu.reg(10), a0_at_2500);
        assert_eq!(m.cpu.state.pc, pc_at_2500);
        assert_eq!(m.cache.stats.hits, hits_at_2500);

        // Scrub back to final_cycle -> exact same final sum!
        m.seek(final_cycle);
        assert_eq!(m.cpu.reg(10), 332_833_500);
    }

    #[test]
    fn test_cosmic_ray_bit_flip_deterministic_replay() {
        // Simple program that loads a constant from RAM[0x2000] twice, adding it to a0.
        let src = r#"
            _start:
                li   t0, 0x2000
                li   t1, 100
                sw   t1, 0(t0)      # cycle ~3: RAM[0x2000] = 100
                nop
                nop
                lw   a0, 0(t0)      # load RAM[0x2000] into a0
                ecall
        "#;

        let mut m = SilicaMachine::new();
        m.load_assembly(src).unwrap();

        // Step past the store so RAM[0x2000] == 100.
        m.run_cycles(5);
        assert_eq!(m.mem.read_u32_raw(0x2000).unwrap(), 100);

        // Inject a Cosmic-Ray bit flip on bit 0 of RAM[0x2000] (100 ^ 1 = 101)!
        let (old, new) = m.inject_bit_flip(0x2000, 0).unwrap();
        assert_eq!((old, new), (100, 101));

        // Finish execution -> CPU reads the corrupted value 101!
        m.run_cycles(10);
        assert_eq!(m.cpu.reg(10), 101);

        // Scrub back to cycle 0 and replay forward -> fault replays deterministically at cycle 5!
        m.seek(0);
        m.run_cycles(15);
        assert_eq!(m.cpu.reg(10), 101);
    }

    // --- ASSEMBLER DIAGNOSTIC TESTS ---

    /// Asserts `src` is rejected on `line` with a message containing `needle`.
    fn assert_asm_error(src: &str, line: usize, needle: &str) {
        match assemble(src, 0) {
            Ok(_) => panic!("expected an assembler error for {src:?}"),
            Err(e) => {
                assert_eq!(e.line, line, "wrong line for {src:?}: {e}");
                assert!(e.message.contains(needle), "unexpected message for {src:?}: {e}");
            }
        }
    }

    /// Assembles `src` and decodes its first instruction.
    fn first_instr(src: &str) -> Instruction {
        let prog = assemble(src, 0).unwrap_or_else(|e| panic!("{src:?} should assemble: {e}"));
        decode(u32::from_le_bytes(prog.bytes[0..4].try_into().unwrap()))
    }

    #[test]
    fn test_asm_rejects_out_of_range_12_bit_immediates() {
        for src in [
            "nop\naddi a0, x0, 5000",
            "nop\naddi a0, x0, 2048",
            "nop\nandi a0, a0, -2049",
            "nop\nlw a0, 2048(sp)",
            "nop\nsw a0, 4096(sp)",
            "nop\njalr ra, 2048(t0)",
            "nop\njalr ra, t0, -2049",
        ] {
            assert_asm_error(src, 2, "out of range");
        }
    }

    #[test]
    fn test_asm_accepts_12_bit_immediate_limits() {
        assert_eq!(first_instr("addi a0, x0, 2047"), Instruction::Addi { rd: 10, rs1: 0, imm: 2047 });
        assert_eq!(first_instr("lw a0, -2048(sp)"), Instruction::Lw { rd: 10, rs1: 2, imm: -2048 });
        assert_eq!(first_instr("sw a0, 2047(sp)"), Instruction::Sw { rs1: 2, rs2: 10, imm: 2047 });
        // 32-bit hex spellings of small negative numbers stay valid.
        assert_eq!(first_instr("andi a0, a0, 0xFFFFFFF0"), Instruction::Andi { rd: 10, rs1: 10, imm: -16 });
    }

    #[test]
    fn test_asm_rejects_out_of_range_shift_amounts() {
        assert_asm_error("slli a0, a0, 32", 1, "out of range");
        assert_asm_error("srai a0, a0, -1", 1, "out of range");
        assert_eq!(first_instr("srli a0, a0, 31"), Instruction::Srli { rd: 10, rs1: 10, shamt: 31 });
    }

    #[test]
    fn test_asm_rejects_out_of_range_upper_immediates() {
        assert_asm_error("lui a0, 0x100000", 1, "out of range");
        assert_asm_error("auipc a0, -1", 1, "out of range");
        assert_eq!(first_instr("lui a0, 0xFFFFF"), Instruction::Lui { rd: 10, imm: -4096 });
    }

    #[test]
    fn test_asm_rejects_constants_wider_than_32_bits() {
        assert_asm_error("li a0, 0x100000000", 1, "32 bits");
        assert_asm_error(".word -2147483649", 1, "32 bits");
        // 2^32 + 5 must not wrap around to a valid 5.
        assert_asm_error("addi a0, x0, 4294967301", 1, "32 bits");
        assert_eq!(assemble(".word 0xFFFFFFFF", 0).unwrap().bytes, [0xFF; 4]);
    }

    #[test]
    fn test_asm_rejects_unreachable_or_odd_branch_targets() {
        assert_asm_error("beq x0, x0, end\n.zero 4092\nend: ecall", 1, "out of range");
        assert_asm_error("start: .zero 4100\nbnez a0, start", 2, "out of range");
        assert_asm_error("bne a0, a1, 7", 1, "even");

        assert_eq!(first_instr("beq x0, x0, 4094"), Instruction::Beq { rs1: 0, rs2: 0, imm: 4094 });
        assert_eq!(first_instr("beq x0, x0, -4096"), Instruction::Beq { rs1: 0, rs2: 0, imm: -4096 });
    }

    #[test]
    fn test_asm_rejects_unreachable_or_odd_jump_targets() {
        assert_asm_error("j 1048576", 1, "out of range");
        assert_asm_error("jal ra, -1048578", 1, "out of range");
        assert_asm_error("call 3", 1, "even");

        assert_eq!(first_instr("j 1048574"), Instruction::Jal { rd: 0, imm: 1_048_574 });
        assert_eq!(first_instr("j -1048576"), Instruction::Jal { rd: 0, imm: -1_048_576 });
    }

    #[test]
    fn test_asm_rejects_duplicate_labels() {
        assert_asm_error("x: nop\nx: nop\nj x", 2, "Duplicate label 'x'");
    }

    // --- CURATED SHOWCASE DEMO VERIFICATION TESTS ---

    #[test]
    fn test_demo_matmul_naive_vs_tiled_cache_showdown() {
        use crate::demos::{DEMO_MATMUL_NAIVE, DEMO_MATMUL_TILED};

        // Use a realistic 2 KiB, 32-byte line, 2-way L1 cache (also works at 4 KiB!)
        // Wait: let's test with our default 4 KiB 4-way L1 cache so the numbers match default UI!
        let mut naive = SilicaMachine::new();
        naive.load_assembly(DEMO_MATMUL_NAIVE).unwrap();
        naive.run_cycles(1_000_000);
        assert!(naive.cpu.state.halted, "Naive MatMul should halt cleanly");

        let mut tiled = SilicaMachine::new();
        tiled.load_assembly(DEMO_MATMUL_TILED).unwrap();
        tiled.run_cycles(1_000_000);
        assert!(tiled.cpu.state.halted, "Tiled MatMul should halt cleanly");

        // Verify ALL 1,024 entries of result Matrix C are BIT-IDENTICAL!
        for idx in 0..1024u32 {
            let addr = 0x0003_0000 + idx * 4;
            let v_naive = naive.mem.read_u32_raw(addr).unwrap();
            let v_tiled = tiled.mem.read_u32_raw(addr).unwrap();
            assert_eq!(
                v_naive, v_tiled,
                "Matrix C mismatch at index {idx}: naive={v_naive}, tiled={v_tiled}"
            );
            assert!(v_naive > 0, "Matrix C[{idx}] should be non-zero");
        }

        println!(
            "MatMul Showdown (Default 4KiB 4-way L1): Naive misses={} ({:.2}% hit) | Tiled misses={} ({:.2}% hit)",
            naive.cache.stats.misses,
            naive.cache.stats.hit_rate() * 100.0,
            tiled.cache.stats.misses,
            tiled.cache.stats.hit_rate() * 100.0
        );

        assert!(
            tiled.cache.stats.misses < naive.cache.stats.misses,
            "Cache-tiled MatMul ({} misses) MUST beat Naive MatMul ({} misses)!",
            tiled.cache.stats.misses,
            naive.cache.stats.misses
        );
    }

    #[test]
    fn test_demo_live_sort_sorts_array_and_paints_mmio() {
        use crate::demos::DEMO_LIVE_SORT;

        let mut m = SilicaMachine::new();
        m.load_assembly(DEMO_LIVE_SORT).unwrap();
        m.run_cycles(2_000_000);
        assert!(m.cpu.state.halted, "Live Sort should halt cleanly");

        // Verify all 64 elements are strictly non-decreasing!
        let mut prev = 0u32;
        for i in 0..64u32 {
            let val = m.mem.read_u32_raw(0x0001_0000 + i * 4).unwrap();
            assert!((8..=119).contains(&val), "Bar height out of range: {val}");
            assert!(val >= prev, "Array not sorted at index {i}: {prev} > {val}");
            prev = val;
        }
        assert!(m.mem.fb_dirty, "MMIO framebuffer should be painted!");
    }

    #[test]
    fn test_demo_heap_allocator_alloc_fragment_coalesce() {
        use crate::demos::DEMO_HEAP_ALLOCATOR;

        let mut m = SilicaMachine::new();
        m.load_assembly(DEMO_HEAP_ALLOCATOR).unwrap();
        m.run_cycles(1_000_000);
        assert!(m.cpu.state.halted, "Heap Allocator demo should halt cleanly");

        // After freeing all blocks and coalescing, header at 0x20000 must equal full 64 KiB!
        assert_eq!(m.cpu.reg(10), 65536, "Heap must coalesce back to full 65536 bytes");
        assert_eq!(m.mem.read_u32_raw(0x0002_0000).unwrap(), 65536);
        assert_eq!(m.mem.read_u32_raw(0x0002_0004).unwrap(), 0, "Coalesced block must be FREE");
        assert!(m.mem.fb_dirty, "MMIO heap bands should be painted!");
    }

    #[test]
    fn test_demo_mmio_mandelbrot_renders_fractal() {
        use crate::demos::DEMO_MMIO_MANDELBROT;

        let mut m = SilicaMachine::new();
        m.load_assembly(DEMO_MMIO_MANDELBROT).unwrap();
        m.run_cycles(5_000_000);
        assert!(m.cpu.state.halted, "Mandelbrot demo should halt cleanly");
        assert_eq!(m.cpu.reg(10), 16384, "Must render all 128x128 = 16384 pixels");

        // Verify both inside-set (iter=24) and escaped (iter<24) pixels exist!
        let mut inside_count = 0;
        let mut outside_count = 0;
        for i in 0..16384u32 {
            let iter = m.mem.read_u32_raw(0x0002_0000 + i * 4).unwrap();
            if iter == 24 {
                inside_count += 1;
            } else {
                outside_count += 1;
            }
        }
        assert!(inside_count > 1000, "Expected Mandelbrot interior points, got {inside_count}");
        assert!(outside_count > 1000, "Expected Mandelbrot exterior points, got {outside_count}");
    }
}
