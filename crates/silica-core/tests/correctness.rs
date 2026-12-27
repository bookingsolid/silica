//! Integration tests verifying review fixes:
//! - Misaligned jump/branch trapping (RV32I without C-extension)
//! - Separate data-only vs unified L1 cache telemetry
//! - Bounded CoW keyframe scaling over long runs
//! - Atomic ELF & assembly loading (rejected input never wipes live RAM)
//! - Exact O(1) L1 cache rewind on `step_back()` (no double-counting)
//! - Exact Cosmic-Ray bit-flip semantics (rejected after halt, exact undo/replay)

use silica_core::cpu::CpuTrap;
use silica_core::demos::{DEMO_MATMUL_NAIVE, DEMO_MATMUL_TILED};
use silica_core::machine::{FaultError, SilicaMachine, MAX_KEYFRAMES};

#[test]
fn misaligned_jump_traps_without_corrupting_rd() {
    let src = r#"
        _start:
            li   t0, 6          # 2-byte aligned, NOT 4-byte aligned!
            li   ra, 0x1234
            jalr ra, 0(t0)      # must trap InstructionAddressMisaligned without clobbering ra
            ecall
    "#;
    let mut m = SilicaMachine::new();
    m.load_assembly(src).unwrap();
    m.run_cycles(10);

    assert!(m.is_trapped(), "Misaligned jalr must set trap state");
    assert!(matches!(
        m.last_trap,
        Some(CpuTrap::InstructionAddressMisaligned { target: 6, .. })
    ));
    assert_eq!(
        m.cpu.reg(1),
        0x1234,
        "Trapping jalr must not clobber destination register ra"
    );
}

#[test]
fn rejected_elf_and_bad_assembly_preserve_running_program() {
    let mut m = SilicaMachine::new();
    let valid = r#"
        _start:
            li   a0, 42
            li   t0, 0x1000
            sw   a0, 0(t0)
            ecall
    "#;
    m.load_assembly(valid).unwrap();
    m.run_cycles(10);
    assert_eq!(m.cpu.reg(10), 42);
    assert_eq!(m.mem.read_u32_raw(0x1000).unwrap(), 42);

    // Reject a corrupt ELF binary -> existing RAM and registers MUST survive untouched!
    let bad_elf = b"NOT_AN_ELF_FILE_AT_ALL_0123456789012345678901234567890123456789";
    assert!(m.load_elf(bad_elf).is_err());
    assert_eq!(m.cpu.reg(10), 42);
    assert_eq!(m.mem.read_u32_raw(0x1000).unwrap(), 42);

    // Reject invalid assembly -> existing RAM and registers MUST survive untouched!
    assert!(m.load_assembly("invalid_op x1, x2, x3").is_err());
    assert_eq!(m.cpu.reg(10), 42);
    assert_eq!(m.mem.read_u32_raw(0x1000).unwrap(), 42);
}

#[test]
fn step_back_rewinds_l1_cache_exactly_with_zero_double_counting() {
    let src = r#"
        _start:
            li   s0, 0x2000
            li   t0, 1
            sw   t0, 0(s0)
            lw   t1, 0(s0)
            sw   t1, 64(s0)
            lw   t2, 64(s0)
            ecall
    "#;
    let mut m = SilicaMachine::new();
    m.load_assembly(src).unwrap();

    // Advance 4 instructions, snapshot stats, step 2 more, then step_back 2 and step forward 2!
    m.run_cycles(4);
    let stats_at_4 = m.cache.stats;

    m.run_cycles(2);
    let stats_at_6 = m.cache.stats;
    assert!(stats_at_6.accesses > stats_at_4.accesses);

    assert!(m.step_back());
    assert!(m.step_back());
    assert_eq!(m.cpu.state.cycle, 4);
    assert_eq!(
        m.cache.stats, stats_at_4,
        "step_back() must restore L1 cache stats identically"
    );

    // Stepping forward again must NOT double-count accesses!
    m.run_cycles(2);
    assert_eq!(m.cpu.state.cycle, 6);
    assert_eq!(
        m.cache.stats, stats_at_6,
        "Re-executing after step_back() must yield bit-identical L1 cache counters"
    );
}

#[test]
fn bit_flip_rejected_after_halt_and_exact_on_rewind_and_replay() {
    let src = r#"
        _start:
            li   t0, 0x2000
            li   t1, 100
            sw   t1, 0(t0)
            nop
            lw   a0, 0(t0)
            ecall
    "#;
    let mut m = SilicaMachine::new();
    m.load_assembly(src).unwrap();

    // Step until RAM[0x2000] == 100 (after sw), BEFORE lw.
    m.run_cycles(4);
    assert_eq!(m.mem.read_u32_raw(0x2000).unwrap(), 100);

    // Inject bit 0 flip at live cycle 4 -> RAM updates IMMEDIATELY!
    let (old, new) = m.inject_bit_flip(0x2000, 0).unwrap();
    assert_eq!((old, new), (100, 101));
    assert_eq!(m.mem.read_u32_raw(0x2000).unwrap(), 101);

    // Step backward to cycle 3 (across `nop`) -> fault at cycle 4 is cleanly reversed back to 100!
    assert!(m.step_back());
    assert_eq!(m.cpu.state.cycle, 3);
    assert_eq!(m.mem.read_u32_raw(0x2000).unwrap(), 100);

    // Step backward to cycle 2 (across `sw`) -> store itself is reversed back to 0!
    assert!(m.step_back());
    assert_eq!(m.cpu.state.cycle, 2);
    assert_eq!(m.mem.read_u32_raw(0x2000).unwrap(), 0);

    // Step forward twice back to cycle 4 -> sw writes 100, nop runs, fault flips 100 -> 101!
    m.step().unwrap();
    assert_eq!(m.mem.read_u32_raw(0x2000).unwrap(), 100);
    m.step().unwrap();
    assert_eq!(m.cpu.state.cycle, 4);
    assert_eq!(m.mem.read_u32_raw(0x2000).unwrap(), 101);

    // Finish execution -> lw reads 101, CPU halts.
    m.run_cycles(10);
    assert!(m.cpu.state.halted);
    assert_eq!(m.cpu.reg(10), 101);

    // Injecting a fault AFTER halt MUST fail cleanly!
    assert_eq!(
        m.inject_bit_flip(0x2000, 0),
        Err(FaultError::MachineStopped)
    );
    // Subsequent step() clicks after halt MUST NOT toggle the byte!
    assert_eq!(m.step(), Err(CpuTrap::Halted));
    assert_eq!(m.mem.read_u32_raw(0x2000).unwrap(), 101);
    assert_eq!(m.step(), Err(CpuTrap::Halted));
    assert_eq!(m.mem.read_u32_raw(0x2000).unwrap(), 101);

    // Scrubbing to 0 and replaying still deterministically reproduces 101!
    m.seek(0);
    m.run_cycles(15);
    assert_eq!(m.cpu.reg(10), 101);
}

#[test]
fn keyframes_remain_bounded_over_long_runs() {
    // Tight infinite counter loop: runs 200,000 cycles with initial interval 64 (>3,100 raw keyframes).
    let src = r#"
        _start:
            li   t0, 0
        loop:
            addi t0, t0, 1
            j    loop
    "#;
    let mut m = SilicaMachine::with_config(Default::default(), 64);
    m.load_assembly(src).unwrap();
    m.run_cycles(200_000);

    assert!(
        m.keyframe_count() <= MAX_KEYFRAMES,
        "Keyframe count ({}) exceeded hard cap ({MAX_KEYFRAMES})",
        m.keyframe_count()
    );
    assert!(
        m.keyframe_interval() > 64,
        "Interval should have doubled via thinning"
    );

    // Seeking across thinned history must still land on exact cycle & register state!
    let t0_at_200k = m.cpu.reg(5);
    m.seek(100_000);
    assert_eq!(m.cpu.state.cycle, 100_000);
    m.seek(200_000);
    assert_eq!(m.cpu.reg(5), t0_at_200k);
}

#[test]
fn data_only_l1_hit_rate_highlights_naive_vs_tiled_gap() {
    let mut naive = SilicaMachine::new();
    naive.load_assembly(DEMO_MATMUL_NAIVE).unwrap();
    naive.run_cycles(1_000_000);

    let mut tiled = SilicaMachine::new();
    tiled.load_assembly(DEMO_MATMUL_TILED).unwrap();
    tiled.run_cycles(1_000_000);

    let naive_data_pct = naive.cache.stats.data_hit_rate() * 100.0;
    let tiled_data_pct = tiled.cache.stats.data_hit_rate() * 100.0;
    println!(
        "Data-only L1 Hit Rate: Naive = {naive_data_pct:.2}% ({} misses) | Tiled = {tiled_data_pct:.2}% ({} misses)",
        naive.cache.stats.data_misses,
        tiled.cache.stats.data_misses
    );

    assert!(naive_data_pct < 85.0, "Naive data hit rate should show severe misses");
    assert!(tiled_data_pct > 95.0, "Tiled data hit rate should exceed 95%");
}
