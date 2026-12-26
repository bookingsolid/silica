//! Spec-compliant RV32IM CPU execution core.
//!
//! Each `step()` executes exactly one 32-bit RISC-V instruction and returns a
//! compact `StepDelta` describing the exact state change (previous PC, register
//! written, or memory bytes overwritten). That `StepDelta` is what powers our
//! O(1) reverse time-travel debugger in Milestone 2!

use crate::decode::{decode, Instruction};
use crate::memory::{Memory, MemoryError, RAM_SIZE};

/// Errors that can halt CPU execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuTrap {
    Halted,
    IllegalInstruction { pc: u32, word: u32 },
    MemoryFault { pc: u32, err: MemoryError },
}

/// Compact undo record emitted by every executed instruction.
/// Allows exact O(1) reversal of any single CPU cycle!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepDelta {
    /// Program counter before this instruction executed.
    pub prev_pc: u32,
    /// Register index modified (0 means no register changed, since x0 is hardwired 0).
    pub reg_written: u8,
    /// Value that was in `reg_written` before this instruction.
    pub prev_reg_val: u32,
    /// Memory write undo info, if this instruction stored to RAM/MMIO.
    pub mem_write: Option<MemWriteDelta>,
    /// Memory read address, if this instruction loaded from RAM/MMIO (for L1 cache sim).
    pub mem_read_addr: Option<u32>,
}

/// Captures the exact previous bytes before a store instruction (1, 2, or 4 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemWriteDelta {
    pub addr: u32,
    pub size: u8,
    pub prev_val: u32,
}

/// Pure CPU register state (trivially copyable in 144 bytes for CoW keyframes!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuState {
    pub regs: [u32; 32],
    pub pc: u32,
    pub cycle: u64,
    pub halted: bool,
}

impl Default for CpuState {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuState {
    pub fn new() -> Self {
        let mut regs = [0u32; 32];
        // Initialize stack pointer `sp` (x2) to the top of 1 MiB RAM (16-byte aligned).
        regs[2] = (RAM_SIZE as u32) - 16;
        Self {
            regs,
            pc: 0,
            cycle: 0,
            halted: false,
        }
    }
}

/// The RV32IM CPU core.
pub struct Cpu {
    pub state: CpuState,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Cpu {
    pub fn new() -> Self {
        Self {
            state: CpuState::new(),
        }
    }

    pub fn reset(&mut self, entry_pc: u32) {
        self.state = CpuState::new();
        self.state.pc = entry_pc;
    }

    #[inline]
    pub fn reg(&self, idx: u8) -> u32 {
        self.state.regs[(idx & 31) as usize]
    }

    /// Writes a register, enforcing RISC-V's rule that `x0` is always 0,
    /// and records the previous value in `delta`.
    #[inline]
    fn write_reg(&mut self, rd: u8, val: u32, delta: &mut StepDelta) {
        let idx = (rd & 31) as usize;
        if idx != 0 {
            delta.reg_written = rd & 31;
            delta.prev_reg_val = self.state.regs[idx];
            self.state.regs[idx] = val;
        }
    }

    /// Executes a single RV32IM instruction against `mem` and returns its `StepDelta`.
    pub fn step(&mut self, mem: &mut Memory) -> Result<StepDelta, CpuTrap> {
        if self.state.halted {
            return Err(CpuTrap::Halted);
        }

        let pc = self.state.pc;
        let word = mem
            .read_u32(pc)
            .map_err(|err| CpuTrap::MemoryFault { pc, err })?;
        let instr = decode(word);

        let mut delta = StepDelta {
            prev_pc: pc,
            reg_written: 0,
            prev_reg_val: 0,
            mem_write: None,
            mem_read_addr: None,
        };

        let mut next_pc = pc.wrapping_add(4);

        match instr {
            // --- U-Type ---
            Instruction::Lui { rd, imm } => {
                self.write_reg(rd, imm as u32, &mut delta);
            }
            Instruction::Auipc { rd, imm } => {
                self.write_reg(rd, pc.wrapping_add(imm as u32), &mut delta);
            }

            // --- Jumps ---
            Instruction::Jal { rd, imm } => {
                self.write_reg(rd, pc.wrapping_add(4), &mut delta);
                next_pc = pc.wrapping_add(imm as u32);
            }
            Instruction::Jalr { rd, rs1, imm } => {
                // RISC-V spec: target = (rs1 + imm) & !1; read rs1 BEFORE writing rd (in case rd == rs1).
                let target = self.reg(rs1).wrapping_add(imm as u32) & !1;
                self.write_reg(rd, pc.wrapping_add(4), &mut delta);
                next_pc = target;
            }

            // --- Conditional Branches ---
            Instruction::Beq { rs1, rs2, imm } => {
                if self.reg(rs1) == self.reg(rs2) {
                    next_pc = pc.wrapping_add(imm as u32);
                }
            }
            Instruction::Bne { rs1, rs2, imm } => {
                if self.reg(rs1) != self.reg(rs2) {
                    next_pc = pc.wrapping_add(imm as u32);
                }
            }
            Instruction::Blt { rs1, rs2, imm } => {
                if (self.reg(rs1) as i32) < (self.reg(rs2) as i32) {
                    next_pc = pc.wrapping_add(imm as u32);
                }
            }
            Instruction::Bge { rs1, rs2, imm } => {
                if (self.reg(rs1) as i32) >= (self.reg(rs2) as i32) {
                    next_pc = pc.wrapping_add(imm as u32);
                }
            }
            Instruction::Bltu { rs1, rs2, imm } => {
                if self.reg(rs1) < self.reg(rs2) {
                    next_pc = pc.wrapping_add(imm as u32);
                }
            }
            Instruction::Bgeu { rs1, rs2, imm } => {
                if self.reg(rs1) >= self.reg(rs2) {
                    next_pc = pc.wrapping_add(imm as u32);
                }
            }

            // --- Loads ---
            Instruction::Lb { rd, rs1, imm } => {
                let addr = self.reg(rs1).wrapping_add(imm as u32);
                let val = mem
                    .read_u8(addr)
                    .map_err(|err| CpuTrap::MemoryFault { pc, err })?;
                delta.mem_read_addr = Some(addr);
                self.write_reg(rd, (val as i8) as i32 as u32, &mut delta);
            }
            Instruction::Lh { rd, rs1, imm } => {
                let addr = self.reg(rs1).wrapping_add(imm as u32);
                let val = mem
                    .read_u16(addr)
                    .map_err(|err| CpuTrap::MemoryFault { pc, err })?;
                delta.mem_read_addr = Some(addr);
                self.write_reg(rd, (val as i16) as i32 as u32, &mut delta);
            }
            Instruction::Lw { rd, rs1, imm } => {
                let addr = self.reg(rs1).wrapping_add(imm as u32);
                let val = mem
                    .read_u32(addr)
                    .map_err(|err| CpuTrap::MemoryFault { pc, err })?;
                delta.mem_read_addr = Some(addr);
                self.write_reg(rd, val, &mut delta);
            }
            Instruction::Lbu { rd, rs1, imm } => {
                let addr = self.reg(rs1).wrapping_add(imm as u32);
                let val = mem
                    .read_u8(addr)
                    .map_err(|err| CpuTrap::MemoryFault { pc, err })?;
                delta.mem_read_addr = Some(addr);
                self.write_reg(rd, val as u32, &mut delta);
            }
            Instruction::Lhu { rd, rs1, imm } => {
                let addr = self.reg(rs1).wrapping_add(imm as u32);
                let val = mem
                    .read_u16(addr)
                    .map_err(|err| CpuTrap::MemoryFault { pc, err })?;
                delta.mem_read_addr = Some(addr);
                self.write_reg(rd, val as u32, &mut delta);
            }

            // --- Stores (record previous memory bytes for O(1) time-travel undo!) ---
            Instruction::Sb { rs1, rs2, imm } => {
                let addr = self.reg(rs1).wrapping_add(imm as u32);
                let prev = mem
                    .read_u8_raw(addr)
                    .map_err(|err| CpuTrap::MemoryFault { pc, err })? as u32;
                mem.write_u8(addr, self.reg(rs2) as u8)
                    .map_err(|err| CpuTrap::MemoryFault { pc, err })?;
                delta.mem_write = Some(MemWriteDelta {
                    addr,
                    size: 1,
                    prev_val: prev,
                });
            }
            Instruction::Sh { rs1, rs2, imm } => {
                let addr = self.reg(rs1).wrapping_add(imm as u32);
                let b0 = mem
                    .read_u8_raw(addr)
                    .map_err(|err| CpuTrap::MemoryFault { pc, err })? as u32;
                let b1 = mem
                    .read_u8_raw(addr.wrapping_add(1))
                    .map_err(|err| CpuTrap::MemoryFault { pc, err })? as u32;
                mem.write_u16(addr, self.reg(rs2) as u16)
                    .map_err(|err| CpuTrap::MemoryFault { pc, err })?;
                delta.mem_write = Some(MemWriteDelta {
                    addr,
                    size: 2,
                    prev_val: b0 | (b1 << 8),
                });
            }
            Instruction::Sw { rs1, rs2, imm } => {
                let addr = self.reg(rs1).wrapping_add(imm as u32);
                let prev = mem
                    .read_u32_raw(addr)
                    .map_err(|err| CpuTrap::MemoryFault { pc, err })?;
                mem.write_u32(addr, self.reg(rs2))
                    .map_err(|err| CpuTrap::MemoryFault { pc, err })?;
                delta.mem_write = Some(MemWriteDelta {
                    addr,
                    size: 4,
                    prev_val: prev,
                });
            }

            // --- Immediate ALU ---
            Instruction::Addi { rd, rs1, imm } => {
                self.write_reg(rd, self.reg(rs1).wrapping_add(imm as u32), &mut delta);
            }
            Instruction::Slti { rd, rs1, imm } => {
                let res = ((self.reg(rs1) as i32) < imm) as u32;
                self.write_reg(rd, res, &mut delta);
            }
            Instruction::Sltiu { rd, rs1, imm } => {
                let res = (self.reg(rs1) < (imm as u32)) as u32;
                self.write_reg(rd, res, &mut delta);
            }
            Instruction::Xori { rd, rs1, imm } => {
                self.write_reg(rd, self.reg(rs1) ^ (imm as u32), &mut delta);
            }
            Instruction::Ori { rd, rs1, imm } => {
                self.write_reg(rd, self.reg(rs1) | (imm as u32), &mut delta);
            }
            Instruction::Andi { rd, rs1, imm } => {
                self.write_reg(rd, self.reg(rs1) & (imm as u32), &mut delta);
            }
            Instruction::Slli { rd, rs1, shamt } => {
                self.write_reg(rd, self.reg(rs1) << (shamt & 0x1F), &mut delta);
            }
            Instruction::Srli { rd, rs1, shamt } => {
                self.write_reg(rd, self.reg(rs1) >> (shamt & 0x1F), &mut delta);
            }
            Instruction::Srai { rd, rs1, shamt } => {
                let res = ((self.reg(rs1) as i32) >> (shamt & 0x1F)) as u32;
                self.write_reg(rd, res, &mut delta);
            }

            // --- Register ALU (RV32I) ---
            Instruction::Add { rd, rs1, rs2 } => {
                self.write_reg(rd, self.reg(rs1).wrapping_add(self.reg(rs2)), &mut delta);
            }
            Instruction::Sub { rd, rs1, rs2 } => {
                self.write_reg(rd, self.reg(rs1).wrapping_sub(self.reg(rs2)), &mut delta);
            }
            Instruction::Sll { rd, rs1, rs2 } => {
                self.write_reg(rd, self.reg(rs1) << (self.reg(rs2) & 0x1F), &mut delta);
            }
            Instruction::Slt { rd, rs1, rs2 } => {
                let res = ((self.reg(rs1) as i32) < (self.reg(rs2) as i32)) as u32;
                self.write_reg(rd, res, &mut delta);
            }
            Instruction::Sltu { rd, rs1, rs2 } => {
                let res = (self.reg(rs1) < self.reg(rs2)) as u32;
                self.write_reg(rd, res, &mut delta);
            }
            Instruction::Xor { rd, rs1, rs2 } => {
                self.write_reg(rd, self.reg(rs1) ^ self.reg(rs2), &mut delta);
            }
            Instruction::Srl { rd, rs1, rs2 } => {
                self.write_reg(rd, self.reg(rs1) >> (self.reg(rs2) & 0x1F), &mut delta);
            }
            Instruction::Sra { rd, rs1, rs2 } => {
                let res = ((self.reg(rs1) as i32) >> (self.reg(rs2) & 0x1F)) as u32;
                self.write_reg(rd, res, &mut delta);
            }
            Instruction::Or { rd, rs1, rs2 } => {
                self.write_reg(rd, self.reg(rs1) | self.reg(rs2), &mut delta);
            }
            Instruction::And { rd, rs1, rs2 } => {
                self.write_reg(rd, self.reg(rs1) & self.reg(rs2), &mut delta);
            }

            // --- RV32M Multiply / Divide (exact spec edge cases!) ---
            Instruction::Mul { rd, rs1, rs2 } => {
                self.write_reg(rd, self.reg(rs1).wrapping_mul(self.reg(rs2)), &mut delta);
            }
            Instruction::Mulh { rd, rs1, rs2 } => {
                let a = self.reg(rs1) as i32 as i64;
                let b = self.reg(rs2) as i32 as i64;
                self.write_reg(rd, ((a.wrapping_mul(b)) >> 32) as u32, &mut delta);
            }
            Instruction::Mulhsu { rd, rs1, rs2 } => {
                let a = self.reg(rs1) as i32 as i64 as i128;
                let b = self.reg(rs2) as u64 as i128;
                self.write_reg(rd, ((a.wrapping_mul(b)) >> 32) as u32, &mut delta);
            }
            Instruction::Mulhu { rd, rs1, rs2 } => {
                let a = self.reg(rs1) as u64;
                let b = self.reg(rs2) as u64;
                self.write_reg(rd, ((a.wrapping_mul(b)) >> 32) as u32, &mut delta);
            }
            Instruction::Div { rd, rs1, rs2 } => {
                let a = self.reg(rs1) as i32;
                let b = self.reg(rs2) as i32;
                let res = if b == 0 {
                    -1i32
                } else if a == i32::MIN && b == -1 {
                    i32::MIN
                } else {
                    a.wrapping_div(b)
                };
                self.write_reg(rd, res as u32, &mut delta);
            }
            Instruction::Divu { rd, rs1, rs2 } => {
                let a = self.reg(rs1);
                let b = self.reg(rs2);
                let res = if b == 0 { u32::MAX } else { a / b };
                self.write_reg(rd, res, &mut delta);
            }
            Instruction::Rem { rd, rs1, rs2 } => {
                let a = self.reg(rs1) as i32;
                let b = self.reg(rs2) as i32;
                let res = if b == 0 {
                    a
                } else if a == i32::MIN && b == -1 {
                    0
                } else {
                    a.wrapping_rem(b)
                };
                self.write_reg(rd, res as u32, &mut delta);
            }
            Instruction::Remu { rd, rs1, rs2 } => {
                let a = self.reg(rs1);
                let b = self.reg(rs2);
                let res = if b == 0 { a } else { a % b };
                self.write_reg(rd, res, &mut delta);
            }

            // --- System ---
            Instruction::Fence => {}
            Instruction::Ecall | Instruction::Ebreak => {
                self.state.halted = true;
            }
            Instruction::Illegal(bad_word) => {
                return Err(CpuTrap::IllegalInstruction { pc, word: bad_word });
            }
        }

        self.state.pc = next_pc;
        self.state.cycle += 1;
        Ok(delta)
    }

    /// Reverses a single previously applied `StepDelta` in O(1) time!
    pub fn undo(&mut self, delta: &StepDelta, mem: &mut Memory) {
        self.state.pc = delta.prev_pc;
        self.state.cycle = self.state.cycle.saturating_sub(1);
        self.state.halted = false;

        if delta.reg_written != 0 {
            self.state.regs[delta.reg_written as usize] = delta.prev_reg_val;
        }

        if let Some(mw) = delta.mem_write {
            let bytes = mw.prev_val.to_le_bytes();
            for i in 0..mw.size {
                let _ = mem.write_u8_raw(mw.addr.wrapping_add(i as u32), bytes[i as usize]);
            }
        }
    }
}
