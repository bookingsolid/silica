//! Zero-dependency WebAssembly C-ABI bridge for SILICA.
//!
//! Exposes direct linear-memory pointers (`heat_map_ptr`, `framebuffer_ptr`, `regs_ptr`)
//! so the TypeScript frontend can construct TypedArray views directly over WebAssembly
//! linear memory without JSON serialization.

use std::alloc::{alloc, dealloc, Layout};
use std::slice;

use silica_core::cache::CacheConfig;
use silica_core::decode::decode;
use silica_core::demos::DEMOS;
use silica_core::machine::SilicaMachine;
use silica_core::memory::{MMIO_FB_SIZE, RAM_WORDS};

pub struct SilicaVm {
    machine: SilicaMachine,
    last_error: String,
    scratch: Vec<u8>,
}

impl SilicaVm {
    fn new() -> Self {
        Self {
            machine: SilicaMachine::new(),
            last_error: String::new(),
            scratch: Vec::with_capacity(8192),
        }
    }

    fn set_scratch_str(&mut self, s: &str) -> u32 {
        self.scratch.clear();
        self.scratch.extend_from_slice(s.as_bytes());
        self.scratch.len() as u32
    }
}

// --- Memory Allocator Exports (for passing UTF-8 assembly / ELF binaries from JS -> WASM) ---

#[no_mangle]
pub extern "C" fn silica_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    let layout = Layout::from_size_align(len, 1).unwrap();
    unsafe { alloc(layout) }
}

/// # Safety
/// `ptr` must have been allocated by `silica_alloc(len)` and not previously freed.
#[no_mangle]
pub unsafe extern "C" fn silica_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let layout = Layout::from_size_align(len, 1).unwrap();
    dealloc(ptr, layout);
}

// --- VM Lifecycle ---

#[no_mangle]
pub extern "C" fn silica_new() -> *mut SilicaVm {
    Box::into_raw(Box::new(SilicaVm::new()))
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()` (or null).
#[no_mangle]
pub unsafe extern "C" fn silica_free(vm: *mut SilicaVm) {
    if !vm.is_null() {
        drop(Box::from_raw(vm));
    }
}

// --- Scratch & Error Buffers ---

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_scratch_ptr(vm: *const SilicaVm) -> *const u8 {
    let vm = &*vm;
    vm.scratch.as_ptr()
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_scratch_len(vm: *const SilicaVm) -> u32 {
    let vm = &*vm;
    vm.scratch.len() as u32
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_last_error_ptr(vm: *const SilicaVm) -> *const u8 {
    let vm = &*vm;
    vm.last_error.as_ptr()
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_last_error_len(vm: *const SilicaVm) -> u32 {
    let vm = &*vm;
    vm.last_error.len() as u32
}

// --- Curated Demos & Program Loading ---

#[no_mangle]
pub extern "C" fn silica_demo_count() -> u32 {
    DEMOS.len() as u32
}

/// Writes metadata for demo `index` as JSON into `vm.scratch` and returns byte length.
///
/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_demo_meta(vm: *mut SilicaVm, index: u32) -> u32 {
    let vm = &mut *vm;
    let Some(demo) = DEMOS.get(index as usize) else {
        return 0;
    };
    let json = format!(
        "{{\"id\":\"{}\",\"title\":\"{}\",\"subtitle\":\"{}\",\"cyclesPerFrame\":{}}}",
        escape_json(demo.id),
        escape_json(demo.title),
        escape_json(demo.subtitle),
        demo.recommended_cycles_per_frame,
    );
    vm.set_scratch_str(&json)
}

/// Writes the assembly source code for demo `index` into `vm.scratch` and returns byte length.
///
/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_demo_source(vm: *mut SilicaVm, index: u32) -> u32 {
    let vm = &mut *vm;
    let Some(demo) = DEMOS.get(index as usize) else {
        return 0;
    };
    vm.set_scratch_str(demo.source.trim_start_matches('\n'))
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_load_demo(vm: *mut SilicaVm, index: u32) -> i32 {
    let vm = &mut *vm;
    let Some(demo) = DEMOS.get(index as usize) else {
        vm.last_error = format!("Invalid demo index {index}");
        return -1;
    };
    match vm.machine.load_assembly(demo.source) {
        Ok(_) => {
            vm.last_error.clear();
            0
        }
        Err(e) => {
            vm.last_error = e.to_string();
            -1
        }
    }
}

/// # Safety
/// `vm` must be valid, and `ptr..ptr+len` must be a valid readable byte slice.
#[no_mangle]
pub unsafe extern "C" fn silica_load_assembly(
    vm: *mut SilicaVm,
    ptr: *const u8,
    len: usize,
) -> i32 {
    let vm = &mut *vm;
    let bytes = slice::from_raw_parts(ptr, len);
    let Ok(src) = std::str::from_utf8(bytes) else {
        vm.last_error = "Assembly source is not valid UTF-8".into();
        return -1;
    };
    match vm.machine.load_assembly(src) {
        Ok(_) => {
            vm.last_error.clear();
            0
        }
        Err(e) => {
            vm.last_error = e.to_string();
            -1
        }
    }
}

/// # Safety
/// `vm` must be valid, and `ptr..ptr+len` must be a valid readable byte slice.
#[no_mangle]
pub unsafe extern "C" fn silica_load_elf(vm: *mut SilicaVm, ptr: *const u8, len: usize) -> i32 {
    let vm = &mut *vm;
    let bytes = slice::from_raw_parts(ptr, len);
    match vm.machine.load_elf(bytes) {
        Ok(_) => {
            vm.last_error.clear();
            0
        }
        Err(e) => {
            vm.last_error = format!("ELF load error: {e:?}");
            -1
        }
    }
}

// --- Execution, Trap State & Time-Travel ---

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_step(vm: *mut SilicaVm) -> i32 {
    let vm = &mut *vm;
    match vm.machine.step() {
        Ok(_) => 1,
        Err(silica_core::cpu::CpuTrap::Halted) => 0,
        Err(trap) => {
            vm.last_error = trap.to_string();
            -1
        }
    }
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_run_cycles(vm: *mut SilicaVm, count: u32) -> u32 {
    let vm = &mut *vm;
    let executed = vm.machine.run_cycles(count as u64) as u32;
    if let Some(msg) = vm.machine.trap_message() {
        vm.last_error = msg;
    }
    executed
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_step_back(vm: *mut SilicaVm) -> i32 {
    let vm = &mut *vm;
    if vm.machine.step_back() {
        1
    } else {
        0
    }
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_seek(vm: *mut SilicaVm, target_cycle: f64) {
    let vm = &mut *vm;
    let target = if target_cycle < 0.0 {
        0
    } else {
        target_cycle as u64
    };
    vm.machine.seek(target);
    if let Some(msg) = vm.machine.trap_message() {
        vm.last_error = msg;
    } else {
        vm.last_error.clear();
    }
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_cycle(vm: *const SilicaVm) -> f64 {
    (*vm).machine.cpu.state.cycle as f64
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_max_cycle(vm: *const SilicaVm) -> f64 {
    (*vm).machine.max_cycle_reached as f64
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_pc(vm: *const SilicaVm) -> u32 {
    (*vm).machine.cpu.state.pc
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_halted(vm: *const SilicaVm) -> u32 {
    (*vm).machine.cpu.state.halted as u32
}

/// Returns `1` if the CPU stopped on a synchronous fault (illegal op, misaligned jump, OOB memory).
///
/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_trapped(vm: *const SilicaVm) -> u32 {
    let vm = &*vm;
    vm.machine.is_trapped() as u32
}

/// Writes the active trap description into `vm.scratch` and returns its byte length (0 if none).
///
/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_trap_message(vm: *mut SilicaVm) -> u32 {
    let vm = &mut *vm;
    match vm.machine.trap_message() {
        Some(msg) => vm.set_scratch_str(&msg),
        None => {
            vm.scratch.clear();
            0
        }
    }
}

// --- Direct Linear Memory Pointers for WebGPU / Inspector ---

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_heat_map_ptr(vm: *const SilicaVm) -> *const u32 {
    let vm = &*vm;
    vm.machine.mem.heat_map().as_ptr()
}

#[no_mangle]
pub extern "C" fn silica_heat_map_len() -> u32 {
    RAM_WORDS as u32
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_clear_heat_map(vm: *mut SilicaVm) {
    let vm = &mut *vm;
    vm.machine.mem.clear_heat_map();
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_framebuffer_ptr(vm: *const SilicaVm) -> *const u8 {
    let vm = &*vm;
    vm.machine.mem.framebuffer().as_ptr()
}

#[no_mangle]
pub extern "C" fn silica_framebuffer_len() -> u32 {
    MMIO_FB_SIZE as u32
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_framebuffer_dirty(vm: *const SilicaVm) -> u32 {
    let vm = &*vm;
    vm.machine.mem.fb_dirty as u32
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_clear_framebuffer_dirty(vm: *mut SilicaVm) {
    let vm = &mut *vm;
    vm.machine.mem.fb_dirty = false;
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_regs_ptr(vm: *const SilicaVm) -> *const u32 {
    let vm = &*vm;
    vm.machine.cpu.state.regs.as_ptr()
}

// --- Memory Inspection, Disassembly & Fault Injection ---

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_read_word(vm: *const SilicaVm, addr: u32) -> u32 {
    let vm = &*vm;
    vm.machine.mem.read_u32_raw(addr & !3).unwrap_or(0)
}

/// Copies `len` raw bytes from RAM starting at `addr` into `vm.scratch` (used by benchmark harness).
///
/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_read_ram_bytes(vm: *mut SilicaVm, addr: u32, len: u32) -> u32 {
    let vm = &mut *vm;
    vm.scratch.clear();
    vm.scratch.reserve(len as usize);
    for i in 0..len {
        let b = vm
            .machine
            .mem
            .read_u8_raw(addr.wrapping_add(i))
            .unwrap_or(0);
        vm.scratch.push(b);
    }
    vm.scratch.len() as u32
}

/// Disassembles `[center_pc - before*4 .. center_pc + after*4]` into `vm.scratch`.
///
/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_disasm_window(
    vm: *mut SilicaVm,
    center_pc: u32,
    before: u32,
    after: u32,
) -> u32 {
    let vm = &mut *vm;
    let aligned = center_pc & !3;
    let start = aligned.saturating_sub(before * 4);
    let count = before + after + 1;
    let mut out = String::with_capacity((count as usize) * 48);

    for i in 0..count {
        let addr = start.wrapping_add(i * 4);
        if let Ok(word) = vm.machine.mem.read_u32_raw(addr) {
            let instr = decode(word);
            use std::fmt::Write;
            let _ = writeln!(out, "{addr:08x}|{word:08x}|{instr}");
        }
    }
    vm.set_scratch_str(&out)
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_inject_bit_flip(vm: *mut SilicaVm, addr: u32, bit: u32) -> i32 {
    let vm = &mut *vm;
    match vm.machine.inject_bit_flip(addr, (bit & 7) as u8) {
        Ok((old, new)) => ((old as i32) << 8) | (new as i32),
        Err(e) => {
            vm.last_error = e.to_string();
            -1
        }
    }
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_fault_count(vm: *const SilicaVm) -> u32 {
    let vm = &*vm;
    vm.machine.faults.len() as u32
}

// --- L1 Cache (Unified + Data-Only) & CoW Profiler Telemetry ---

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_reconfigure_cache(
    vm: *mut SilicaVm,
    total_bytes: u32,
    line_bytes: u32,
    ways: u32,
) {
    let vm = &mut *vm;
    vm.machine.reconfigure_cache(CacheConfig {
        total_bytes: total_bytes as usize,
        line_bytes: line_bytes as usize,
        ways: ways as usize,
    });
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_cache_accesses(vm: *const SilicaVm) -> f64 {
    (*vm).machine.cache.stats.accesses as f64
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_cache_hits(vm: *const SilicaVm) -> f64 {
    (*vm).machine.cache.stats.hits as f64
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_cache_misses(vm: *const SilicaVm) -> f64 {
    (*vm).machine.cache.stats.misses as f64
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_cache_evictions(vm: *const SilicaVm) -> f64 {
    (*vm).machine.cache.stats.evictions as f64
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_cache_data_accesses(vm: *const SilicaVm) -> f64 {
    (*vm).machine.cache.stats.data_accesses as f64
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_cache_data_hits(vm: *const SilicaVm) -> f64 {
    (*vm).machine.cache.stats.data_hits as f64
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_cache_data_misses(vm: *const SilicaVm) -> f64 {
    (*vm).machine.cache.stats.data_misses as f64
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_keyframe_count(vm: *const SilicaVm) -> u32 {
    let vm = &*vm;
    vm.machine.keyframe_count() as u32
}

/// # Safety
/// `vm` must be a valid pointer returned by `silica_new()`.
#[no_mangle]
pub unsafe extern "C" fn silica_cow_unique_pages(vm: *const SilicaVm) -> u32 {
    let vm = &*vm;
    vm.machine.total_cow_unique_pages() as u32
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            _ => out.push(c),
        }
    }
    out
}
