//! Zero-dependency ELF32 Little-Endian Loader for real RISC-V (`EM_RISCV`) binaries.
//!
//! Enables dragging and dropping real GCC/Clang/Rust-compiled `.elf` files straight into
//! SILICA. Parses the 52-byte ELF32 header, validates RISC-V architecture flags, and maps
//! every `PT_LOAD` program segment into SILICA's paged RAM (zero-filling `.bss` regions).

use crate::memory::{Memory, MemoryError};

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS32: u8 = 1;
const ELFDATA2LSB: u8 = 1;
const EM_RISCV: u16 = 243;
const PT_LOAD: u32 = 1;

/// Metadata about a loaded `PT_LOAD` segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadedSegment {
    pub vaddr: u32,
    pub filesz: u32,
    pub memsz: u32,
    pub flags: u32,
}

/// Result of successfully loading an ELF32 binary into `Memory`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedElf {
    pub entry_pc: u32,
    pub segments: Vec<LoadedSegment>,
    pub total_bytes_loaded: usize,
}

/// Errors encountered while validating or loading an ELF32 binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElfError {
    TooSmall,
    BadMagic,
    NotElf32LittleEndian,
    NotRiscV { machine: u16 },
    InvalidProgramHeaderTable,
    SegmentOutOfFileBounds,
    MemoryFault(MemoryError),
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// Parses an ELF32 RISC-V binary and loads all `PT_LOAD` segments into `mem`.
pub fn load_elf32(bytes: &[u8], mem: &mut Memory) -> Result<LoadedElf, ElfError> {
    if bytes.len() < 52 {
        return Err(ElfError::TooSmall);
    }
    if bytes[0..4] != ELF_MAGIC {
        return Err(ElfError::BadMagic);
    }
    if bytes[4] != ELFCLASS32 || bytes[5] != ELFDATA2LSB {
        return Err(ElfError::NotElf32LittleEndian);
    }

    let e_machine = read_u16_le(bytes, 18);
    if e_machine != EM_RISCV {
        return Err(ElfError::NotRiscV { machine: e_machine });
    }

    let entry_pc = read_u32_le(bytes, 24);
    let e_phoff = read_u32_le(bytes, 28) as usize;
    let e_phentsize = read_u16_le(bytes, 42) as usize;
    let e_phnum = read_u16_le(bytes, 44) as usize;

    if e_phentsize < 32 {
        return Err(ElfError::InvalidProgramHeaderTable);
    }
    let table_end = e_phoff
        .checked_add(e_phentsize.saturating_mul(e_phnum))
        .ok_or(ElfError::InvalidProgramHeaderTable)?;
    if table_end > bytes.len() {
        return Err(ElfError::InvalidProgramHeaderTable);
    }

    let mut segments = Vec::new();
    let mut total_bytes_loaded = 0usize;

    for i in 0..e_phnum {
        let off = e_phoff + i * e_phentsize;
        let p_type = read_u32_le(bytes, off);
        if p_type != PT_LOAD {
            continue;
        }

        let p_offset = read_u32_le(bytes, off + 4) as usize;
        let p_vaddr = read_u32_le(bytes, off + 8);
        let p_filesz = read_u32_le(bytes, off + 16) as usize;
        let p_memsz = read_u32_le(bytes, off + 20) as usize;
        let p_flags = read_u32_le(bytes, off + 24);

        let file_end = p_offset
            .checked_add(p_filesz)
            .ok_or(ElfError::SegmentOutOfFileBounds)?;
        if file_end > bytes.len() || p_filesz > p_memsz {
            return Err(ElfError::SegmentOutOfFileBounds);
        }

        // Copy initialized bytes from the ELF file into RAM.
        mem.load_bytes(p_vaddr, &bytes[p_offset..file_end])
            .map_err(ElfError::MemoryFault)?;

        // Zero-fill trailing `.bss` bytes where `p_memsz > p_filesz`.
        for bss_i in p_filesz..p_memsz {
            mem.write_u8_raw(p_vaddr.wrapping_add(bss_i as u32), 0)
                .map_err(ElfError::MemoryFault)?;
        }

        total_bytes_loaded += p_memsz;
        segments.push(LoadedSegment {
            vaddr: p_vaddr,
            filesz: p_filesz as u32,
            memsz: p_memsz as u32,
            flags: p_flags,
        });
    }

    Ok(LoadedElf {
        entry_pc,
        segments,
        total_bytes_loaded,
    })
}
