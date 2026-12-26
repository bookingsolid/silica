//! Unified SILICA Virtual Machine with Deterministic Copy-on-Write Time-Travel Debugging.
//!
//! Combines:
//! - `Cpu` (RV32IM core)
//! - `Memory` (1 MiB 4 KiB CoW paged RAM + 128x128 MMIO display + GPU heat buffer)
//! - `L1Cache` (configurable set-associative cache simulator)
//! - **Time-Travel Engine**:
//!   - Periodic O(1) Copy-on-Write keyframes every `keyframe_interval` cycles.
//!   - Bounded reverse delta ring buffer for instant O(1) `step_back()`.
//!   - Deterministic replay of user-injected Cosmic-Ray bit flips when scrubbing across time!

use std::collections::VecDeque;

use crate::asm::{assemble, AsmError, AssembledProgram};
use crate::cache::{CacheConfig, CacheOutcome, L1Cache};
use crate::cpu::{Cpu, CpuState, CpuTrap, StepDelta};
use crate::elf::{load_elf32, ElfError, LoadedElf};
use crate::memory::{Memory, MemoryError, MemorySnapshot};

/// Default cycles between O(1) Copy-on-Write keyframes.
pub const DEFAULT_KEYFRAME_INTERVAL: u64 = 4096;

/// Max number of recent `StepDelta` entries kept for O(1) reverse single-stepping.
const MAX_DELTA_LOG: usize = 65_536;

/// A Copy-on-Write checkpoint of the entire machine at a specific cycle.
#[derive(Clone)]
struct Keyframe {
    cycle: u64,
    cpu: CpuState,
    mem: MemorySnapshot,
    cache: L1Cache,
}

/// Recorded user-injected Cosmic-Ray bit flip, replayed deterministically on timeline seek!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaultEvent {
    pub cycle: u64,
    pub addr: u32,
    pub bit: u8,
}

/// The complete SILICA Execution Microscope machine.
pub struct SilicaMachine {
    pub cpu: Cpu,
    pub mem: Memory,
    pub cache: L1Cache,
    /// Interval (in cycles) between CoW keyframes.
    keyframe_interval: u64,
    /// Sorted list of CoW keyframes (`keyframes[0]` is always cycle 0).
    keyframes: Vec<Keyframe>,
    /// Recent instruction deltas for O(1) single-step backward.
    delta_log: VecDeque<StepDelta>,
    /// Highest cycle reached so far (defines the scrubber's max range).
    pub max_cycle_reached: u64,
    /// Deterministic log of Cosmic-Ray bit flips injected at specific cycles.
    pub faults: Vec<FaultEvent>,
    /// Last trap encountered (if execution halted or faulted).
    pub last_trap: Option<CpuTrap>,
    /// Cached count of unique CoW 4 KiB pages across keyframes (recomputed only when keyframes change).
    cached_cow_pages: usize,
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
        let cpu = Cpu::new();
        let mem = Memory::new();
        let cache = L1Cache::new(cache_cfg);
        let mut machine = Self {
            cpu,
            mem,
            cache,
            keyframe_interval: keyframe_interval.max(64),
            keyframes: Vec::new(),
            delta_log: VecDeque::with_capacity(1024),
            max_cycle_reached: 0,
            faults: Vec::new(),
            last_trap: None,
            cached_cow_pages: 1,
        };
        machine.reset_timeline();
        machine
    }

    /// Loads assembly source code, resets the CPU/cache/timeline, and captures Keyframe #0.
    pub fn load_assembly(&mut self, source: &str) -> Result<AssembledProgram, AsmError> {
        let prog = assemble(source, 0)?;
        self.mem = Memory::new();
        self.mem
            .load_bytes(0, &prog.bytes)
            .map_err(|_| AsmError {
                line: 1,
                message: "Assembled program exceeds 1 MiB RAM".into(),
            })?;
        self.cpu.reset(prog.entry_pc);
        self.cache.reset();
        self.faults.clear();
        self.last_trap = None;
        self.reset_timeline();
        Ok(prog)
    }

    /// Loads a real ELF32 RISC-V binary, resets the CPU/cache/timeline, and captures Keyframe #0.
    pub fn load_elf(&mut self, bytes: &[u8]) -> Result<LoadedElf, ElfError> {
        self.mem = Memory::new();
        let loaded = load_elf32(bytes, &mut self.mem)?;
        self.cpu.reset(loaded.entry_pc);
        self.cache.reset();
        self.faults.clear();
        self.last_trap = None;
        self.reset_timeline();
        Ok(loaded)
    }

    /// Reconfigures the L1 cache live and replays from cycle 0 to `current_cycle` so cache stats
    /// stay 100% consistent with the new cache geometry!
    pub fn reconfigure_cache(&mut self, cfg: CacheConfig) {
        let target = self.cpu.state.cycle;
        // Restore initial cycle-0 state, swap cache config, rebuild keyframes cleanly.
        if let Some(kf0) = self.keyframes.first().cloned() {
            self.cpu.state = kf0.cpu;
            self.mem.restore(&kf0.mem);
        }
        self.cache.reconfigure(cfg);
        self.last_trap = None;
        self.reset_timeline();
        if target > 0 {
            let _ = self.seek(target);
        }
    }

    /// Resets timeline history and saves Keyframe #0 at the current state.
    fn reset_timeline(&mut self) {
        self.keyframes.clear();
        self.delta_log.clear();
        self.max_cycle_reached = self.cpu.state.cycle;
        self.push_keyframe();
    }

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
        self.recompute_cow_pages();
    }

    fn recompute_cow_pages(&mut self) {
        let mut ptrs: Vec<*const [u8; crate::memory::PAGE_SIZE]> =
            Vec::with_capacity(self.keyframes.len() * crate::memory::NUM_PAGES);
        for kf in &self.keyframes {
            for p in &kf.mem.pages {
                ptrs.push(std::rc::Rc::as_ptr(p));
            }
        }
        ptrs.sort_unstable();
        ptrs.dedup();
        self.cached_cow_pages = ptrs.len().max(1);
    }

    /// Executes 1 instruction forward, updating L1 cache, GPU heat telemetry, and time-travel logs.
    pub fn step(&mut self) -> Result<StepDelta, CpuTrap> {
        let cur_cycle = self.cpu.state.cycle;

        // Deterministically replay any Cosmic-Ray fault scheduled for this exact cycle.
        for i in 0..self.faults.len() {
            if self.faults[i].cycle == cur_cycle {
                let f = self.faults[i];
                let _ = self.mem.flip_bit(f.addr, f.bit);
            }
        }

        // Simulate L1 instruction fetch cache lookup.
        let fetch_pc = self.cpu.state.pc;
        if let CacheOutcome::Miss { .. } = self.cache.access(fetch_pc) {
            self.mem.mark_cache_miss(fetch_pc);
        }

        // Execute the instruction on the RV32IM core.
        let delta = match self.cpu.step(&mut self.mem) {
            Ok(d) => d,
            Err(trap) => {
                self.last_trap = Some(trap);
                return Err(trap);
            }
        };

        // Simulate L1 data cache lookup for loads and stores.
        if let Some(addr) = delta.mem_read_addr {
            if let CacheOutcome::Miss { .. } = self.cache.access(addr) {
                self.mem.mark_cache_miss(addr);
            }
        }
        if let Some(mw) = delta.mem_write {
            if let CacheOutcome::Miss { .. } = self.cache.access(mw.addr) {
                self.mem.mark_cache_miss(mw.addr);
            }
        }

        // Record O(1) reverse delta (ring-bounded).
        if self.delta_log.len() >= MAX_DELTA_LOG {
            self.delta_log.pop_front();
        }
        self.delta_log.push_back(delta);

        let new_cycle = self.cpu.state.cycle;
        if new_cycle > self.max_cycle_reached {
            self.max_cycle_reached = new_cycle;
        }

        // Capture an O(1) Copy-on-Write keyframe every `keyframe_interval` cycles.
        if new_cycle % self.keyframe_interval == 0 {
            self.push_keyframe();
        }

        Ok(delta)
    }

    /// Runs up to `count` cycles forward, returning the number of instructions actually executed.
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

    /// Steps backward by 1 cycle. Uses O(1) delta undo when available and no fault boundary
    /// was crossed; otherwise seamlessly falls back to `seek(cycle - 1)`.
    pub fn step_back(&mut self) -> bool {
        let cur = self.cpu.state.cycle;
        if cur == 0 {
            return false;
        }
        let target = cur - 1;
        let has_fault_at_target = self.faults.iter().any(|f| f.cycle == target);

        // Fast O(1) path if no fault happened at `target` and we have the delta in memory.
        // Note: L1 cache stats are only exact on forward replay, so if cache stats precision
        // is desired after stepping back, seek() replays cleanly from the nearest keyframe.
        // Here we use O(1) CPU+RAM undo when `target` is within the delta log and no fault occurred.
        if !has_fault_at_target {
            if let Some(delta) = self.delta_log.pop_back() {
                self.cpu.undo(&delta, &mut self.mem);
                self.last_trap = None;
                return true;
            }
        }

        self.seek(target);
        true
    }

    /// Scrubs deterministically to ANY target cycle in `[0, ∞)` using CoW keyframes + fast replay!
    pub fn seek(&mut self, target_cycle: u64) {
        if target_cycle == self.cpu.state.cycle {
            return;
        }

        // If moving forward from the current position, just step forward!
        if target_cycle > self.cpu.state.cycle && self.last_trap.is_none() {
            self.run_cycles(target_cycle - self.cpu.state.cycle);
            return;
        }

        // Find the latest CoW keyframe with `kf.cycle <= target_cycle` via binary search.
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

        // Fast-forward from the keyframe to `target_cycle`!
        let remaining = target_cycle.saturating_sub(self.cpu.state.cycle);
        if remaining > 0 {
            self.run_cycles(remaining);
        }
    }

    /// Cosmic-Ray Fault Injection: injects a deterministic single-bit flip at the current cycle!
    /// Truncates future keyframes past this cycle so time-travel scrubbing stays 100% consistent.
    pub fn inject_bit_flip(&mut self, addr: u32, bit: u8) -> Result<(u8, u8), MemoryError> {
        let cycle = self.cpu.state.cycle;
        // Truncate any stale future keyframes beyond `cycle` since the timeline just forked!
        self.keyframes.retain(|kf| kf.cycle <= cycle);
        self.faults.retain(|f| f.cycle <= cycle);
        self.max_cycle_reached = cycle;

        // Record the fault at `cycle` so replaying from an earlier keyframe re-applies it!
        self.faults.push(FaultEvent { cycle, addr, bit });

        // Note: `step()` applies faults scheduled for `cur_cycle` right before executing that cycle.
        // We preview the flip result without double-applying by reading the current byte.
        let old = self.mem.read_u8_raw(addr)?;
        let new = old ^ (1u8 << (bit & 7));
        Ok((old, new))
    }

    /// Number of CoW keyframes currently stored in memory (for the Profiler HUD).
    pub fn keyframe_count(&self) -> usize {
        self.keyframes.len()
    }

    /// Returns cached unique 4 KiB pages allocated across ALL keyframes in O(1) time!
    pub fn total_cow_unique_pages(&self) -> usize {
        self.cached_cow_pages.max(self.mem.unique_page_count())
    }
}
