//! Paged Copy-on-Write (CoW) RAM and Memory-Mapped I/O (MMIO) bus for SILICA.
//!
//! # Architecture
//! - **Main RAM (`0x0000_0000 .. 0x0010_0000`)**: 1 MiB split into 256 fixed 4 KiB pages.
//!   Each page is wrapped in `Rc<[u8; PAGE_SIZE]>`, enabling O(1) Copy-on-Write snapshots:
//!   taking a keyframe only clones 256 tiny pointers, and actual 4 KiB page copies happen
//!   lazily only when the CPU mutates a shared page (`Rc::make_mut`).
//! - **262,144 words**: 1 MiB / 4 bytes per word = 262,144 = `512 × 512`, which maps
//!   1-to-1 onto an order-9 Hilbert space-filling curve on the WebGPU canvas!
//! - **MMIO Display Framebuffer (`0x1000_0000 .. 0x1001_0000`)**: 64 KiB (`128 × 128` RGBA8888)
//!   region where normal RISC-V store instructions draw live pixels directly to screen.

use std::rc::Rc;

/// 4 KiB hardware-standard page size (2^12 bytes).
pub const PAGE_SHIFT: u32 = 12;
pub const PAGE_SIZE: usize = 1 << PAGE_SHIFT; // 4096 bytes
pub const PAGE_MASK: usize = PAGE_SIZE - 1;

/// 1 MiB of Main RAM = 256 pages = 262,144 32-bit words (exact 512x512 Hilbert grid).
pub const NUM_PAGES: usize = 256;
pub const RAM_SIZE: usize = NUM_PAGES * PAGE_SIZE; // 1,048,576 bytes (1 MiB)
pub const RAM_WORDS: usize = RAM_SIZE / 4; // 262,144 words

/// Memory-Mapped Display Framebuffer (128x128 RGBA8888 = 65,536 bytes).
pub const MMIO_FB_BASE: u32 = 0x1000_0000;
pub const FB_WIDTH: usize = 128;
pub const FB_HEIGHT: usize = 128;
pub const MMIO_FB_SIZE: usize = FB_WIDTH * FB_HEIGHT * 4; // 65,536 bytes

/// Result of a memory read/write fault.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryError {
    OutOfBounds { addr: u32, size: u8 },
}

/// Snapshot of the entire paged RAM using O(1) Copy-on-Write page sharing.
#[derive(Clone)]
pub struct MemorySnapshot {
    pub pages: Vec<Rc<[u8; PAGE_SIZE]>>,
    pub framebuffer: Rc<Vec<u8>>,
}

/// Paged RAM + MMIO framebuffer + live GPU telemetry heat buffer.
pub struct Memory {
    /// 256 pages of 4 KiB each. Shared across snapshots via `Rc`.
    pages: Vec<Rc<[u8; PAGE_SIZE]>>,
    /// 128x128 RGBA8888 framebuffer mapped at `MMIO_FB_BASE`.
    framebuffer: Rc<Vec<u8>>,
    /// Set to `true` whenever a program writes to the MMIO framebuffer.
    pub fb_dirty: bool,
    /// Per-word access telemetry for WebGPU (packed u32 per 4-byte word in RAM).
    /// Bit layout (consumed directly by WGSL shaders):
    /// - bits [7:0]   : read intensity (0..255)
    /// - bits [15:8]  : write intensity (0..255)
    /// - bits [23:16] : L1 cache miss intensity (0..255)
    /// - bits [31:24] : region / flags (reserved for code/stack/heap tagging)
    heat_map: Vec<u32>,
}

impl Default for Memory {
    fn default() -> Self {
        Self::new()
    }
}

impl Memory {
    /// Allocates 1 MiB of zero-initialized RAM where all pages initially share
    /// a single zeroed 4 KiB page (instant startup, ~4 KiB physical footprint!).
    pub fn new() -> Self {
        let zero_page = Rc::new([0u8; PAGE_SIZE]);
        let pages = vec![zero_page; NUM_PAGES];
        let framebuffer = Rc::new(vec![0u8; MMIO_FB_SIZE]);
        let heat_map = vec![0u32; RAM_WORDS];

        Self {
            pages,
            framebuffer,
            fb_dirty: false,
            heat_map,
        }
    }

    /// Creates an O(1) Copy-on-Write snapshot of all RAM and the MMIO framebuffer.
    /// No 4 KiB page bytes are copied here — only reference counts are incremented!
    pub fn snapshot(&self) -> MemorySnapshot {
        MemorySnapshot {
            pages: self.pages.clone(),
            framebuffer: Rc::clone(&self.framebuffer),
        }
    }

    /// Restores RAM and the framebuffer from a previously captured CoW snapshot.
    pub fn restore(&mut self, snap: &MemorySnapshot) {
        self.pages = snap.pages.clone();
        self.framebuffer = Rc::clone(&snap.framebuffer);
        self.fb_dirty = true;
    }

    /// Returns how many distinct physical 4 KiB pages are currently allocated
    /// (useful for the live memory profiler HUD!).
    pub fn unique_page_count(&self) -> usize {
        let mut ptrs: Vec<*const [u8; PAGE_SIZE]> = self.pages.iter().map(Rc::as_ptr).collect();
        ptrs.sort_unstable();
        ptrs.dedup();
        ptrs.len()
    }

    /// Loads raw bytes into Main RAM starting at `base_addr` (does not record heat).
    pub fn load_bytes(&mut self, base_addr: u32, data: &[u8]) -> Result<(), MemoryError> {
        for (i, &byte) in data.iter().enumerate() {
            let addr = base_addr.wrapping_add(i as u32);
            self.write_u8_raw(addr, byte)?;
        }
        Ok(())
    }

    /// Raw byte read without updating GPU heat telemetry (used by debugger / disassembler).
    #[inline]
    pub fn read_u8_raw(&self, addr: u32) -> Result<u8, MemoryError> {
        let idx = addr as usize;
        if idx < RAM_SIZE {
            let page_idx = idx >> PAGE_SHIFT;
            let offset = idx & PAGE_MASK;
            Ok(self.pages[page_idx][offset])
        } else if addr >= MMIO_FB_BASE && ((addr - MMIO_FB_BASE) as usize) < MMIO_FB_SIZE {
            let fb_idx = (addr - MMIO_FB_BASE) as usize;
            Ok(self.framebuffer[fb_idx])
        } else {
            Err(MemoryError::OutOfBounds { addr, size: 1 })
        }
    }

    /// Raw byte write without updating GPU heat telemetry (used by loader / time-travel undo).
    #[inline]
    pub fn write_u8_raw(&mut self, addr: u32, val: u8) -> Result<(), MemoryError> {
        let idx = addr as usize;
        if idx < RAM_SIZE {
            let page_idx = idx >> PAGE_SHIFT;
            let offset = idx & PAGE_MASK;
            // Copy-on-Write happens right here automatically if this page is shared with a snapshot!
            let page = Rc::make_mut(&mut self.pages[page_idx]);
            page[offset] = val;
            Ok(())
        } else if addr >= MMIO_FB_BASE && ((addr - MMIO_FB_BASE) as usize) < MMIO_FB_SIZE {
            let fb_idx = (addr - MMIO_FB_BASE) as usize;
            let fb = Rc::make_mut(&mut self.framebuffer);
            fb[fb_idx] = val;
            self.fb_dirty = true;
            Ok(())
        } else {
            Err(MemoryError::OutOfBounds { addr, size: 1 })
        }
    }

    /// Records a read access in the GPU heat buffer (saturating at 255).
    #[inline]
    pub fn mark_read(&mut self, addr: u32) {
        let word_idx = (addr as usize) >> 2;
        if word_idx < RAM_WORDS {
            let entry = self.heat_map[word_idx];
            let r = (entry & 0xFF).saturating_add(96).min(255);
            self.heat_map[word_idx] = (entry & !0xFF) | r;
        }
    }

    /// Records a write access in the GPU heat buffer (saturating at 255).
    #[inline]
    pub fn mark_write(&mut self, addr: u32) {
        let word_idx = (addr as usize) >> 2;
        if word_idx < RAM_WORDS {
            let entry = self.heat_map[word_idx];
            let w = ((entry >> 8) & 0xFF).saturating_add(160).min(255);
            self.heat_map[word_idx] = (entry & !(0xFF << 8)) | (w << 8);
        }
    }

    /// Records an L1 cache miss at `addr` in the GPU heat buffer.
    #[inline]
    pub fn mark_cache_miss(&mut self, addr: u32) {
        let word_idx = (addr as usize) >> 2;
        if word_idx < RAM_WORDS {
            let entry = self.heat_map[word_idx];
            let m = ((entry >> 16) & 0xFF).saturating_add(200).min(255);
            self.heat_map[word_idx] = (entry & !(0xFF << 16)) | (m << 16);
        }
    }

    /// Clears the per-frame delta heat buffer after WebGPU uploads it.
    pub fn clear_heat_map(&mut self) {
        self.heat_map.fill(0);
    }

    /// Zero-copy slice to the GPU heat buffer (for `wasm-bindgen` pointer exposure).
    pub fn heat_map(&self) -> &[u32] {
        &self.heat_map
    }

    /// Zero-copy slice to the 128x128 RGBA8888 framebuffer.
    pub fn framebuffer(&self) -> &[u8] {
        &self.framebuffer
    }

    // --- Little-Endian CPU Bus Read/Write Operations ---

    #[inline]
    pub fn read_u8(&mut self, addr: u32) -> Result<u8, MemoryError> {
        let val = self.read_u8_raw(addr)?;
        self.mark_read(addr);
        Ok(val)
    }

    #[inline]
    pub fn read_u16(&mut self, addr: u32) -> Result<u16, MemoryError> {
        let b0 = self.read_u8_raw(addr)? as u16;
        let b1 = self.read_u8_raw(addr.wrapping_add(1))? as u16;
        self.mark_read(addr);
        Ok(b0 | (b1 << 8))
    }

    #[inline]
    pub fn read_u32(&mut self, addr: u32) -> Result<u32, MemoryError> {
        let idx = addr as usize;
        // Fast path: 4-byte aligned read inside Main RAM (99.9% of all fetches & LW ops).
        if idx + 4 <= RAM_SIZE && (idx & 3) == 0 {
            let page_idx = idx >> PAGE_SHIFT;
            let offset = idx & PAGE_MASK;
            let bytes: [u8; 4] = self.pages[page_idx][offset..offset + 4]
                .try_into()
                .unwrap();
            self.mark_read(addr);
            return Ok(u32::from_le_bytes(bytes));
        }
        // Fallback for unaligned reads or MMIO reads.
        let b0 = self.read_u8_raw(addr)? as u32;
        let b1 = self.read_u8_raw(addr.wrapping_add(1))? as u32;
        let b2 = self.read_u8_raw(addr.wrapping_add(2))? as u32;
        let b3 = self.read_u8_raw(addr.wrapping_add(3))? as u32;
        self.mark_read(addr);
        Ok(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
    }

    /// Raw 32-bit read without heat marking (for disassembly/inspection).
    #[inline]
    pub fn read_u32_raw(&self, addr: u32) -> Result<u32, MemoryError> {
        let b0 = self.read_u8_raw(addr)? as u32;
        let b1 = self.read_u8_raw(addr.wrapping_add(1))? as u32;
        let b2 = self.read_u8_raw(addr.wrapping_add(2))? as u32;
        let b3 = self.read_u8_raw(addr.wrapping_add(3))? as u32;
        Ok(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
    }

    #[inline]
    pub fn write_u8(&mut self, addr: u32, val: u8) -> Result<(), MemoryError> {
        self.write_u8_raw(addr, val)?;
        self.mark_write(addr);
        Ok(())
    }

    #[inline]
    pub fn write_u16(&mut self, addr: u32, val: u16) -> Result<(), MemoryError> {
        let bytes = val.to_le_bytes();
        self.write_u8_raw(addr, bytes[0])?;
        self.write_u8_raw(addr.wrapping_add(1), bytes[1])?;
        self.mark_write(addr);
        Ok(())
    }

    #[inline]
    pub fn write_u32(&mut self, addr: u32, val: u32) -> Result<(), MemoryError> {
        let idx = addr as usize;
        // Fast path: 4-byte aligned write inside Main RAM.
        if idx + 4 <= RAM_SIZE && (idx & 3) == 0 {
            let page_idx = idx >> PAGE_SHIFT;
            let offset = idx & PAGE_MASK;
            let page = Rc::make_mut(&mut self.pages[page_idx]);
            page[offset..offset + 4].copy_from_slice(&val.to_le_bytes());
            self.mark_write(addr);
            return Ok(());
        }
        let bytes = val.to_le_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            self.write_u8_raw(addr.wrapping_add(i as u32), b)?;
        }
        self.mark_write(addr);
        Ok(())
    }

    /// Cosmic-Ray Fault Injection: flips a single bit at `(addr, bit)` in RAM or MMIO!
    pub fn flip_bit(&mut self, addr: u32, bit: u8) -> Result<(u8, u8), MemoryError> {
        let old = self.read_u8_raw(addr)?;
        let new = old ^ (1u8 << (bit & 7));
        self.write_u8(addr, new)?;
        Ok((old, new))
    }
}
