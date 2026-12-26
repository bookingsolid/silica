//! Spec-compliant RV32IM instruction decoder and human-readable disassembler.
//!
//! Every RISC-V base instruction is a fixed 32-bit word. The lowest 7 bits (`word & 0x7F`)
//! hold the `opcode`, which tells us which of the 6 bit-layouts (R, I, S, B, U, J) to decode.

use std::fmt;

/// ABI register names (e.g., `zero`, `ra`, `sp`, `a0`, `t0`) for clean disassembly.
pub const REG_NAMES: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4",
    "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4",
    "t5", "t6",
];

/// Decoded RV32IM instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Instruction {
    // --- U-Type (Upper Immediate) ---
    Lui { rd: u8, imm: i32 },
    Auipc { rd: u8, imm: i32 },

    // --- J-Type & Jump ---
    Jal { rd: u8, imm: i32 },
    Jalr { rd: u8, rs1: u8, imm: i32 },

    // --- B-Type (Conditional Branches) ---
    Beq { rs1: u8, rs2: u8, imm: i32 },
    Bne { rs1: u8, rs2: u8, imm: i32 },
    Blt { rs1: u8, rs2: u8, imm: i32 },
    Bge { rs1: u8, rs2: u8, imm: i32 },
    Bltu { rs1: u8, rs2: u8, imm: i32 },
    Bgeu { rs1: u8, rs2: u8, imm: i32 },

    // --- I-Type Loads ---
    Lb { rd: u8, rs1: u8, imm: i32 },
    Lh { rd: u8, rs1: u8, imm: i32 },
    Lw { rd: u8, rs1: u8, imm: i32 },
    Lbu { rd: u8, rs1: u8, imm: i32 },
    Lhu { rd: u8, rs1: u8, imm: i32 },

    // --- S-Type Stores ---
    Sb { rs1: u8, rs2: u8, imm: i32 },
    Sh { rs1: u8, rs2: u8, imm: i32 },
    Sw { rs1: u8, rs2: u8, imm: i32 },

    // --- I-Type Immediate ALU ---
    Addi { rd: u8, rs1: u8, imm: i32 },
    Slti { rd: u8, rs1: u8, imm: i32 },
    Sltiu { rd: u8, rs1: u8, imm: i32 },
    Xori { rd: u8, rs1: u8, imm: i32 },
    Ori { rd: u8, rs1: u8, imm: i32 },
    Andi { rd: u8, rs1: u8, imm: i32 },
    Slli { rd: u8, rs1: u8, shamt: u8 },
    Srli { rd: u8, rs1: u8, shamt: u8 },
    Srai { rd: u8, rs1: u8, shamt: u8 },

    // --- R-Type Register ALU (RV32I) ---
    Add { rd: u8, rs1: u8, rs2: u8 },
    Sub { rd: u8, rs1: u8, rs2: u8 },
    Sll { rd: u8, rs1: u8, rs2: u8 },
    Slt { rd: u8, rs1: u8, rs2: u8 },
    Sltu { rd: u8, rs1: u8, rs2: u8 },
    Xor { rd: u8, rs1: u8, rs2: u8 },
    Srl { rd: u8, rs1: u8, rs2: u8 },
    Sra { rd: u8, rs1: u8, rs2: u8 },
    Or { rd: u8, rs1: u8, rs2: u8 },
    And { rd: u8, rs1: u8, rs2: u8 },

    // --- R-Type Multiply / Divide Extension (RV32M) ---
    Mul { rd: u8, rs1: u8, rs2: u8 },
    Mulh { rd: u8, rs1: u8, rs2: u8 },
    Mulhsu { rd: u8, rs1: u8, rs2: u8 },
    Mulhu { rd: u8, rs1: u8, rs2: u8 },
    Div { rd: u8, rs1: u8, rs2: u8 },
    Divu { rd: u8, rs1: u8, rs2: u8 },
    Rem { rd: u8, rs1: u8, rs2: u8 },
    Remu { rd: u8, rs1: u8, rs2: u8 },

    // --- System & Memory Ordering ---
    Fence,
    Ecall,
    Ebreak,

    /// Unrecognized / illegal 32-bit instruction encoding.
    Illegal(u32),
}

// --- Immediate Bit Extraction Helpers (per RISC-V Unprivileged Spec) ---

/// I-type: bits [31:20], sign-extended to 32 bits.
#[inline]
fn imm_i(word: u32) -> i32 {
    (word as i32) >> 20
}

/// S-type: bits [31:25] << 5 | bits [11:7], sign-extended from 12 bits.
#[inline]
fn imm_s(word: u32) -> i32 {
    let raw = ((word >> 25) << 5) | ((word >> 7) & 0x1F);
    ((raw as i32) << 20) >> 20
}

/// B-type: scattered branch offset (always a multiple of 2), sign-extended from 13 bits.
#[inline]
fn imm_b(word: u32) -> i32 {
    let bit12 = (word >> 31) & 1;
    let bits10_5 = (word >> 25) & 0x3F;
    let bits4_1 = (word >> 8) & 0xF;
    let bit11 = (word >> 7) & 1;
    let raw = (bit12 << 12) | (bit11 << 11) | (bits10_5 << 5) | (bits4_1 << 1);
    ((raw as i32) << 19) >> 19
}

/// U-type: upper 20 bits [31:12], lower 12 bits zeroed.
#[inline]
fn imm_u(word: u32) -> i32 {
    (word & 0xFFFF_F000) as i32
}

/// J-type: scattered jump offset (always a multiple of 2), sign-extended from 21 bits.
#[inline]
fn imm_j(word: u32) -> i32 {
    let bit20 = (word >> 31) & 1;
    let bits10_1 = (word >> 21) & 0x3FF;
    let bit11 = (word >> 20) & 1;
    let bits19_12 = (word >> 12) & 0xFF;
    let raw = (bit20 << 20) | (bits19_12 << 12) | (bit11 << 11) | (bits10_1 << 1);
    ((raw as i32) << 11) >> 11
}

/// Decodes a raw 32-bit little-endian RV32IM instruction word.
#[inline]
pub fn decode(word: u32) -> Instruction {
    let opcode = word & 0x7F;
    let rd = ((word >> 7) & 0x1F) as u8;
    let funct3 = (word >> 12) & 0x7;
    let rs1 = ((word >> 15) & 0x1F) as u8;
    let rs2 = ((word >> 20) & 0x1F) as u8;
    let funct7 = (word >> 25) & 0x7F;

    match opcode {
        0b0110111 => Instruction::Lui {
            rd,
            imm: imm_u(word),
        },
        0b0010111 => Instruction::Auipc {
            rd,
            imm: imm_u(word),
        },
        0b1101111 => Instruction::Jal {
            rd,
            imm: imm_j(word),
        },
        0b1100111 => match funct3 {
            0b000 => Instruction::Jalr {
                rd,
                rs1,
                imm: imm_i(word),
            },
            _ => Instruction::Illegal(word),
        },
        0b1100011 => {
            let imm = imm_b(word);
            match funct3 {
                0b000 => Instruction::Beq { rs1, rs2, imm },
                0b001 => Instruction::Bne { rs1, rs2, imm },
                0b100 => Instruction::Blt { rs1, rs2, imm },
                0b101 => Instruction::Bge { rs1, rs2, imm },
                0b110 => Instruction::Bltu { rs1, rs2, imm },
                0b111 => Instruction::Bgeu { rs1, rs2, imm },
                _ => Instruction::Illegal(word),
            }
        }
        0b0000011 => {
            let imm = imm_i(word);
            match funct3 {
                0b000 => Instruction::Lb { rd, rs1, imm },
                0b001 => Instruction::Lh { rd, rs1, imm },
                0b010 => Instruction::Lw { rd, rs1, imm },
                0b100 => Instruction::Lbu { rd, rs1, imm },
                0b101 => Instruction::Lhu { rd, rs1, imm },
                _ => Instruction::Illegal(word),
            }
        }
        0b0100011 => {
            let imm = imm_s(word);
            match funct3 {
                0b000 => Instruction::Sb { rs1, rs2, imm },
                0b001 => Instruction::Sh { rs1, rs2, imm },
                0b010 => Instruction::Sw { rs1, rs2, imm },
                _ => Instruction::Illegal(word),
            }
        }
        0b0010011 => {
            let imm = imm_i(word);
            let shamt = rs2; // bits [24:20]
            match funct3 {
                0b000 => Instruction::Addi { rd, rs1, imm },
                0b010 => Instruction::Slti { rd, rs1, imm },
                0b011 => Instruction::Sltiu { rd, rs1, imm },
                0b100 => Instruction::Xori { rd, rs1, imm },
                0b110 => Instruction::Ori { rd, rs1, imm },
                0b111 => Instruction::Andi { rd, rs1, imm },
                0b001 if funct7 == 0b0000000 => Instruction::Slli { rd, rs1, shamt },
                0b101 if funct7 == 0b0000000 => Instruction::Srli { rd, rs1, shamt },
                0b101 if funct7 == 0b0100000 => Instruction::Srai { rd, rs1, shamt },
                _ => Instruction::Illegal(word),
            }
        }
        0b0110011 => match (funct7, funct3) {
            // RV32I ALU
            (0b0000000, 0b000) => Instruction::Add { rd, rs1, rs2 },
            (0b0100000, 0b000) => Instruction::Sub { rd, rs1, rs2 },
            (0b0000000, 0b001) => Instruction::Sll { rd, rs1, rs2 },
            (0b0000000, 0b010) => Instruction::Slt { rd, rs1, rs2 },
            (0b0000000, 0b011) => Instruction::Sltu { rd, rs1, rs2 },
            (0b0000000, 0b100) => Instruction::Xor { rd, rs1, rs2 },
            (0b0000000, 0b101) => Instruction::Srl { rd, rs1, rs2 },
            (0b0100000, 0b101) => Instruction::Sra { rd, rs1, rs2 },
            (0b0000000, 0b110) => Instruction::Or { rd, rs1, rs2 },
            (0b0000000, 0b111) => Instruction::And { rd, rs1, rs2 },
            // RV32M Multiply / Divide
            (0b0000001, 0b000) => Instruction::Mul { rd, rs1, rs2 },
            (0b0000001, 0b001) => Instruction::Mulh { rd, rs1, rs2 },
            (0b0000001, 0b010) => Instruction::Mulhsu { rd, rs1, rs2 },
            (0b0000001, 0b011) => Instruction::Mulhu { rd, rs1, rs2 },
            (0b0000001, 0b100) => Instruction::Div { rd, rs1, rs2 },
            (0b0000001, 0b101) => Instruction::Divu { rd, rs1, rs2 },
            (0b0000001, 0b110) => Instruction::Rem { rd, rs1, rs2 },
            (0b0000001, 0b111) => Instruction::Remu { rd, rs1, rs2 },
            _ => Instruction::Illegal(word),
        },
        0b0001111 => Instruction::Fence,
        0b1110011 => match word {
            0x0000_0073 => Instruction::Ecall,
            0x0010_0073 => Instruction::Ebreak,
            _ => Instruction::Illegal(word),
        },
        _ => Instruction::Illegal(word),
    }
}

impl fmt::Display for Instruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let r = |idx: u8| REG_NAMES[(idx & 31) as usize];
        match *self {
            Instruction::Lui { rd, imm } => write!(f, "lui {}, 0x{:x}", r(rd), (imm as u32) >> 12),
            Instruction::Auipc { rd, imm } => {
                write!(f, "auipc {}, 0x{:x}", r(rd), (imm as u32) >> 12)
            }
            Instruction::Jal { rd, imm } => write!(f, "jal {}, {}", r(rd), imm),
            Instruction::Jalr { rd, rs1, imm } => write!(f, "jalr {}, {}({})", r(rd), imm, r(rs1)),
            Instruction::Beq { rs1, rs2, imm } => write!(f, "beq {}, {}, {}", r(rs1), r(rs2), imm),
            Instruction::Bne { rs1, rs2, imm } => write!(f, "bne {}, {}, {}", r(rs1), r(rs2), imm),
            Instruction::Blt { rs1, rs2, imm } => write!(f, "blt {}, {}, {}", r(rs1), r(rs2), imm),
            Instruction::Bge { rs1, rs2, imm } => write!(f, "bge {}, {}, {}", r(rs1), r(rs2), imm),
            Instruction::Bltu { rs1, rs2, imm } => {
                write!(f, "bltu {}, {}, {}", r(rs1), r(rs2), imm)
            }
            Instruction::Bgeu { rs1, rs2, imm } => {
                write!(f, "bgeu {}, {}, {}", r(rs1), r(rs2), imm)
            }
            Instruction::Lb { rd, rs1, imm } => write!(f, "lb {}, {}({})", r(rd), imm, r(rs1)),
            Instruction::Lh { rd, rs1, imm } => write!(f, "lh {}, {}({})", r(rd), imm, r(rs1)),
            Instruction::Lw { rd, rs1, imm } => write!(f, "lw {}, {}({})", r(rd), imm, r(rs1)),
            Instruction::Lbu { rd, rs1, imm } => write!(f, "lbu {}, {}({})", r(rd), imm, r(rs1)),
            Instruction::Lhu { rd, rs1, imm } => write!(f, "lhu {}, {}({})", r(rd), imm, r(rs1)),
            Instruction::Sb { rs1, rs2, imm } => write!(f, "sb {}, {}({})", r(rs2), imm, r(rs1)),
            Instruction::Sh { rs1, rs2, imm } => write!(f, "sh {}, {}({})", r(rs2), imm, r(rs1)),
            Instruction::Sw { rs1, rs2, imm } => write!(f, "sw {}, {}({})", r(rs2), imm, r(rs1)),
            Instruction::Addi { rd, rs1, imm } => write!(f, "addi {}, {}, {}", r(rd), r(rs1), imm),
            Instruction::Slti { rd, rs1, imm } => write!(f, "slti {}, {}, {}", r(rd), r(rs1), imm),
            Instruction::Sltiu { rd, rs1, imm } => {
                write!(f, "sltiu {}, {}, {}", r(rd), r(rs1), imm)
            }
            Instruction::Xori { rd, rs1, imm } => write!(f, "xori {}, {}, {}", r(rd), r(rs1), imm),
            Instruction::Ori { rd, rs1, imm } => write!(f, "ori {}, {}, {}", r(rd), r(rs1), imm),
            Instruction::Andi { rd, rs1, imm } => write!(f, "andi {}, {}, {}", r(rd), r(rs1), imm),
            Instruction::Slli { rd, rs1, shamt } => {
                write!(f, "slli {}, {}, {}", r(rd), r(rs1), shamt)
            }
            Instruction::Srli { rd, rs1, shamt } => {
                write!(f, "srli {}, {}, {}", r(rd), r(rs1), shamt)
            }
            Instruction::Srai { rd, rs1, shamt } => {
                write!(f, "srai {}, {}, {}", r(rd), r(rs1), shamt)
            }
            Instruction::Add { rd, rs1, rs2 } => write!(f, "add {}, {}, {}", r(rd), r(rs1), r(rs2)),
            Instruction::Sub { rd, rs1, rs2 } => write!(f, "sub {}, {}, {}", r(rd), r(rs1), r(rs2)),
            Instruction::Sll { rd, rs1, rs2 } => write!(f, "sll {}, {}, {}", r(rd), r(rs1), r(rs2)),
            Instruction::Slt { rd, rs1, rs2 } => write!(f, "slt {}, {}, {}", r(rd), r(rs1), r(rs2)),
            Instruction::Sltu { rd, rs1, rs2 } => {
                write!(f, "sltu {}, {}, {}", r(rd), r(rs1), r(rs2))
            }
            Instruction::Xor { rd, rs1, rs2 } => write!(f, "xor {}, {}, {}", r(rd), r(rs1), r(rs2)),
            Instruction::Srl { rd, rs1, rs2 } => write!(f, "srl {}, {}, {}", r(rd), r(rs1), r(rs2)),
            Instruction::Sra { rd, rs1, rs2 } => write!(f, "sra {}, {}, {}", r(rd), r(rs1), r(rs2)),
            Instruction::Or { rd, rs1, rs2 } => write!(f, "or {}, {}, {}", r(rd), r(rs1), r(rs2)),
            Instruction::And { rd, rs1, rs2 } => write!(f, "and {}, {}, {}", r(rd), r(rs1), r(rs2)),
            Instruction::Mul { rd, rs1, rs2 } => write!(f, "mul {}, {}, {}", r(rd), r(rs1), r(rs2)),
            Instruction::Mulh { rd, rs1, rs2 } => {
                write!(f, "mulh {}, {}, {}", r(rd), r(rs1), r(rs2))
            }
            Instruction::Mulhsu { rd, rs1, rs2 } => {
                write!(f, "mulhsu {}, {}, {}", r(rd), r(rs1), r(rs2))
            }
            Instruction::Mulhu { rd, rs1, rs2 } => {
                write!(f, "mulhu {}, {}, {}", r(rd), r(rs1), r(rs2))
            }
            Instruction::Div { rd, rs1, rs2 } => write!(f, "div {}, {}, {}", r(rd), r(rs1), r(rs2)),
            Instruction::Divu { rd, rs1, rs2 } => {
                write!(f, "divu {}, {}, {}", r(rd), r(rs1), r(rs2))
            }
            Instruction::Rem { rd, rs1, rs2 } => write!(f, "rem {}, {}, {}", r(rd), r(rs1), r(rs2)),
            Instruction::Remu { rd, rs1, rs2 } => {
                write!(f, "remu {}, {}, {}", r(rd), r(rs1), r(rs2))
            }
            Instruction::Fence => write!(f, "fence"),
            Instruction::Ecall => write!(f, "ecall"),
            Instruction::Ebreak => write!(f, "ebreak"),
            Instruction::Illegal(w) => write!(f, ".word 0x{:08x} # illegal", w),
        }
    }
}
