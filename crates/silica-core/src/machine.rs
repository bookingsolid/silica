//! Unified SILICA Virtual Machine with Bounded Copy-on-Write Time-Travel Debugging.
//!
//! Combines:
//! - `Cpu` (RV32IM core)
//! - `Memory` (1 MiB 4 KiB CoW paged RAM + 128×128 MMIO display + heat buffer)
//! - `L1Cache` (configurable set-associative LRU cache with O(1) undo records)
//! - **Bounded CoW Time-Travel Engine**:
//!   - Captures O(1) Copy-on-Write keyframes every `keyframe_interval` cycles.
//!   - Bounds total stored keyframes to `MAX_KEYFRAMES` via exponential interval-doubling
//!     thinning so memory and execution throughput remain constant even across 50M+ cycles.
//!   - Maintains a bounded reverse delta ring buffer reversing CPU, RAM, and L1 cache
//!     state in exact O(1) time.
//!   - Deterministically replays user-injected single-bit faults when scrubbing across time.

use std::collections::VecDeque;

use crate::asm::{assemble, AsmError, AssembledProgram};
use crate::cache::{AccessKind, CacheConfig, CacheOutcome, CacheUndo, L1Cache};
use crate::cpu::{Cpu, CpuState, CpuTrap, StepDelta};
use crate::elf::{load_elf32, ElfError, LoadedElf};
use crate::memory::{Memory, MemoryError, MemorySnapshot};

/// Default initial cycle spacing between Copy-on-Write keyframes.
pub const DEFAULT_KEYFRAME_INTERVAL: u64 = 4096;

/// Hard cap on stored keyframes; when exceeded, interval doubles and odd keyframes are pruned.
pub const MAX_KEYFRAMES: usize = 256;

/// Max number of recent cycles kept for O(1) reverse single-stepping.
const MAX_DELTA_LOG: usize = 65_536;

/// A Copy-on-Write checkpoint of the entire machine at a specific cycle.
#[derive(Clone)]
struct Keyframe {
    cycle: u64,
    cpu: CpuState,
    mem: MemorySnapshot,
    cache: L1Cache,
}

/// Complete O(1) undo record for a single executed cycle (CPU + RAM + exact L1 cache state).
#[derive(Debug, Clone, Copy)]
struct TimelineStep {
    cpu: StepDelta,
    ifetch_cache: CacheUndo,
    data_cache: Option<CacheUndo>,
}

/// Recorded single-bit fault applied upon reaching `cycle` (deterministically replayed on seek).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaultEvent {
    pub cycle: u64,
    pub addr: u32,
    pub bit: u8,
}

/// Errors returned when attempting to inject a fault.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultError {
    MachineStopped,
    Memory(MemoryError),
}

impl std::fmt::Display for FaultError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            FaultError::MachineStopped => {
                write!(f, "Cannot inject fault while CPU is halted or trapped — rewind first")
            }
            FaultError::Memory(MemoryError::OutOfBounds { addr, .. }) => {
                write!(f, "Fault address 0x{addr:08x} is out of bounds")
            }
        }
    }
}

/// Complete SILICA virtual machine with exact time-travel debugging.
pub struct SilicaMachine {
    pub cpu: Cpu,
    pub mem: Memory,
    pub cache: L1Cache,
    base_keyframe_interval: u64,
    keyframe_interval: u64,
    keyframes: Vec<Keyframe>,
    delta_log: VecDeque<TimelineStep>,
    pub max_cycle_reached: u64,
    pub faults: Vec<FaultEvent>,
    pub last_trap: Option<CpuTrap>,
}

impl Default for SilicaMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl SilicaMachine {
    pub fn new() -> Self {
        Self::with_config(CacheConfig::default(), DEFAULT_KEYFRAME_INTERVAL)
    }

    pub fn with_config(cache_cfg: CacheConfig, keyframe_interval: u64) -> Self {
        let base_interval = keyframe_interval.max(64);
        let mut machine = Self {
            cpu: Cpu::new(),
            mem: Memory::new(),
            cache: L1Cache::new(cache_cfg),
            base_keyframe_interval: base_interval,
            keyframe_interval: base_interval,
            keyframes: Vec::new(),
            delta_log: VecDeque::with_capacity(1024),
            max_cycle_reached: 0,
            faults: Vec::new(),
            last_trap: None,
        };
        machine.reset_timeline();
        machine
    }

    /// Atomically assembles and loads RISC-V assembly; on error, preserves current machine state.
    pub fn load_assembly(&mut self, source: &str) -> Result<AssembledProgram, AsmError> {
        let prog = assemble(source, 0)?;
        let mut next_mem = Memory::new();
        next_mem.load_bytes(0, &prog.bytes).map_err(|_| AsmError {
            line: 1,
            message: "Assembled program exceeds 1 MiB RAM".into(),
        })?;

        self.mem = next_mem;
        self.cpu.reset(prog.entry_pc);
        self.cache.reset();
        self.faults.clear();
        self.last_trap = None;
        self.reset_timeline();
        Ok(prog)
    }

    /// Atomically validates and loads an ELF32 RISC-V binary; on error, preserves current state.
    pub fn load_elf(&mut self, bytes: &[u8]) -> Result<LoadedElf, ElfError> {
        let mut next_mem = Memory::new();
        let loaded = load_elf32(bytes, &mut next_mem)?;

        self.mem = next_mem;
        self.cpu.reset(loaded.entry_pc);
        self.cache.reset();
        self.faults.clear();
        self.last_trap = None;
        self.reset_timeline();
        Ok(loaded)
    }

    /// Reconfigures the L1 cache live and replays from cycle 0 to `current_cycle` so cache stats
    /// reflect the new geometry deterministically.
    pub fn reconfigure_cache(&mut self, cfg: CacheConfig) {
        let target = self.cpu.state.cycle;
        if let Some(kf0) = self.keyframes.first().cloned() {
            self.cpu.state = kf0.cpu;
            self.mem.restore(&kf0.mem);
        }
        self.cache.reconfigure(cfg);
        self.last_trap = None;
        self.reset_timeline();
        self.apply_faults_at(0);
        if target > 0 {
            self.seek(target);
        }
    }

    /// Returns `true` if execution stopped due to a synchronous CPU fault (not normal `ECALL` halt).
    pub fn is_trapped(&self) -> bool {
        matches!(self.last_trap, Some(t) if t != CpuTrap::Halted)
    }

    /// Human-readable description of the active trap, if any.
    pub fn trap_message(&self) -> Option<String> {
        match self.last_trap {
            Some(t) if t != CpuTrap::Halted => Some(t.to_string()),
            _ => None,
        }
    }

    fn reset_timeline(&mut self) {
        self.keyframes.clear();
        self.delta_log.clear();
        self.keyframe_interval = self.base_keyframe_interval;
        self.max_cycle_reached = self.cpu.state.cycle;
        self.push_keyframe();
    }

    /// Captures an O(1) CoW keyframe without scanning or sorting page pointers in the hot path.
    /// When `MAX_KEYFRAMES` is reached, doubles `keyframe_interval` and prunes odd keyframes.
    fn push_keyframe(&mut self) {
        let cycle = self.cpu.state.cycle;
        if let Some(last) = self.keyframes.last() {
            if last.cycle >= cycle {
                return;
            }
        }
        self.keyframes.push(Keyframe {
            cycle,
            cpu: self.cpu.state,
            mem: self.mem.snapshot(),
            cache: self.cache.clone(),
        });
        if self.keyframes.len() > MAX_KEYFRAMES {
            self.thin_keyframes();
        }
    }

    fn thin_keyframes(&mut self) {
        self.keyframe_interval = self.keyframe_interval.saturating_mul(2);
        let mut thinned = Vec::with_capacity(MAX_KEYFRAMES / 2 + 2);
        for (i, kf) in self.keyframes.drain(..).enumerate() {
            if i == 0 || i % 2 == 0 {
                thinned.push(kf);
            }
        }
        self.keyframes = thinned;
    }

    fn apply_faults_at(&mut self, cycle: u64) {
        for i in 0..self.faults.len() {
            if self.faults[i].cycle == cycle {
                let f = self.faults[i];
                let _ = self.mem.flip_bit(f.addr, f.bit);
            }
        }
    }

    fn unapply_faults_at(&mut self, cycle: u64) {
        for i in (0..self.faults.len()).rev() {
            if self.faults[i].cycle == cycle {
                let f = self.faults[i];
                let _ = self.mem.flip_bit_raw(f.addr, f.bit);
            }
        }
    }

    /// Executes one instruction forward, updating L1 cache, heat telemetry, and time-travel logs.
    pub fn step(&mut self) -> Result<StepDelta, CpuTrap> {
        if let Some(trap) = self.last_trap {
            return Err(trap);
        }
        if self.cpu.state.halted {
            return Err(CpuTrap::Halted);
        }

        let fetch_pc = self.cpu.state.pc;
        let (ifetch_outcome, ifetch_undo) = self
            .cache
            .access_with_undo(fetch_pc, AccessKind::Instruction);

        let delta = match self.cpu.step(&mut self.mem) {
            Ok(d) => d,
            Err(trap) => {
                // Roll back the speculative instruction fetch cache update so state stays exact on trap.
                self.cache.undo(&ifetch_undo);
                self.last_trap = Some(trap);
                return Err(trap);
            }
        };

        if let CacheOutcome::Miss { .. } = ifetch_outcome {
            self.mem.mark_cache_miss(fetch_pc);
        }

        // Simulate L1 data cache access for loads and stores (recording exact O(1) undo).
        let mut data_cache_undo = None;
        if let Some(addr) = delta.mem_read_addr {
            let (outcome, undo) = self.cache.access_with_undo(addr, AccessKind::Data);
            if let CacheOutcome::Miss { .. } = outcome {
                self.mem.mark_cache_miss(addr);
            }
            data_cache_undo = Some(undo);
        } else if let Some(mw) = delta.mem_write {
            let (outcome, undo) = self.cache.access_with_undo(mw.addr, AccessKind::Data);
            if let CacheOutcome::Miss { .. } = outcome {
                self.mem.mark_cache_miss(mw.addr);
            }
            data_cache_undo = Some(undo);
        }

        if self.delta_log.len() >= MAX_DELTA_LOG {
            self.delta_log.pop_front();
        }
        self.delta_log.push_back(TimelineStep {
            cpu: delta,
            ifetch_cache: ifetch_undo,
            data_cache: data_cache_undo,
        });

        let new_cycle = self.cpu.state.cycle;
        if new_cycle > self.max_cycle_reached {
            self.max_cycle_reached = new_cycle;
        }

        // Deterministically apply any faults scheduled at `new_cycle` before capturing a keyframe.
        self.apply_faults_at(new_cycle);

        if new_cycle.is_multiple_of(self.keyframe_interval) {
            self.push_keyframe();
        }

        Ok(delta)
    }

    /// Runs up to `count` cycles forward, returning the number of instructions executed.
    pub fn run_cycles(&mut self, count: u64) -> u64 {
        let mut executed = 0;
        for _ in 0..count {
            if self.step().is_err() {
                break;
            }
            executed += 1;
        }
        executed
    }

    /// Steps backward by 1 cycle with exact O(1) restoration of CPU, RAM, L1 cache, and faults.
    pub fn step_back(&mut self) -> bool {
        let cur = self.cpu.state.cycle;
        if cur == 0 {
            return false;
        }

        // Clear any trap that occurred at `cur` without advancing `cycle`, then unwind cycle `cur`.
        if let Some(step) = self.delta_log.pop_back() {
            self.unapply_faults_at(cur);
            if let Some(dc) = step.data_cache {
                self.cache.undo(&dc);
            }
            self.cache.undo(&step.ifetch_cache);
            self.cpu.undo(&step.cpu, &mut self.mem);
            self.last_trap = None;
            return true;
        }

        self.seek(cur - 1);
        true
    }

    /// Scrubs deterministically to any cycle using bounded CoW keyframes and fast replay.
    pub fn seek(&mut self, target_cycle: u64) {
        if target_cycle == self.cpu.state.cycle && self.last_trap.is_none() {
            return;
        }

        if target_cycle > self.cpu.state.cycle && self.last_trap.is_none() && !self.cpu.state.halted
        {
            self.run_cycles(target_cycle - self.cpu.state.cycle);
            return;
        }

        let kf_idx = match self
            .keyframes
            .binary_search_by_key(&target_cycle, |kf| kf.cycle)
        {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };

        let kf = self.keyframes[kf_idx].clone();
        self.cpu.state = kf.cpu;
        self.mem.restore(&kf.mem);
        self.cache = kf.cache;
        self.delta_log.clear();
        self.last_trap = None;

        // Keyframe 0 is always captured before cycle-0 faults; apply any cycle-0 faults now.
        if kf.cycle == 0 {
            self.apply_faults_at(0);
        }

        let remaining = target_cycle.saturating_sub(self.cpu.state.cycle);
        if remaining > 0 {
            self.run_cycles(remaining);
        }
    }

    /// Injects a deterministic single-bit fault at the current live cycle.
    /// Rejects injection when halted or trapped so faults cannot silently no-op or toggle.
    pub fn inject_bit_flip(&mut self, addr: u32, bit: u8) -> Result<(u8, u8), FaultError> {
        if self.cpu.state.halted || self.last_trap.is_some() {
            return Err(FaultError::MachineStopped);
        }

        let cycle = self.cpu.state.cycle;
        let flipped = self.mem.flip_bit(addr, bit).map_err(FaultError::Memory)?;

        // Truncate future keyframes (and any keyframe at `cycle > 0` captured pre-fault)
        // so scrubbing backward and replaying past `cycle` deterministically re-applies the fault.
        self.keyframes.retain(|kf| kf.cycle < cycle || kf.cycle == 0);
        self.faults.retain(|f| f.cycle <= cycle);
        self.max_cycle_reached = cycle;

        self.faults.push(FaultEvent { cycle, addr, bit });
        Ok(flipped)
    }

    pub fn keyframe_count(&self) -> usize {
        self.keyframes.len()
    }

    pub fn keyframe_interval(&self) -> u64 {
        self.keyframe_interval
    }

    /// Computes distinct 4 KiB CoW pages across stored keyframes on demand (never in `step()`).
    pub fn total_cow_unique_pages(&self) -> usize {
        let mut ptrs: Vec<*const [u8; crate::memory::PAGE_SIZE]> =
            Vec::with_capacity((self.keyframes.len() + 1) * crate::memory::NUM_PAGES);
        for kf in &self.keyframes {
            for p in &kf.mem.pages {
                ptrs.push(std::rc::Rc::as_ptr(p));
            }
        }
        let live_snap = self.mem.snapshot();
        for p in &live_snap.pages {
            ptrs.push(std::rc::Rc::as_ptr(p));
        }
        ptrs.sort_unstable();
        ptrs.dedup();
        ptrs.len()
    }
}
