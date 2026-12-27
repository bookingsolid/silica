//! Two-Pass In-Browser RV32IM Assembler.
//!
//! Converts human-readable RISC-V assembly (including labels, common pseudo-instructions
//! like `li`, `mv`, `j`, `ret`, `beqz`, `bnez`, `nop`, and `.word`/`.zero` directives)
//! into real 32-bit little-endian RV32IM machine code plus a PC-to-source-line map.

use std::collections::HashMap;

/// Assembly compilation error with 1-indexed line number for UI editor highlighting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsmError {
    pub line: usize,
    pub message: String,
}

impl std::fmt::Display for AsmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Line {}: {}", self.line, self.message)
    }
}

/// Output of assembling a RISC-V source program.
#[derive(Debug, Clone)]
pub struct AssembledProgram {
    /// Raw little-endian bytes to load at `base_addr` (usually `0x0000_0000`).
    pub bytes: Vec<u8>,
    /// Entry PC (`_start` or `main` label if defined, otherwise `base_addr`).
    pub entry_pc: u32,
    /// Map of label names -> resolved byte addresses.
    pub symbols: HashMap<String, u32>,
    /// Maps instruction PC -> 1-indexed source line number.
    pub line_map: HashMap<u32, usize>,
}

/// Parsed item after Pass 1 expansion.
#[derive(Debug, Clone)]
enum Item {
    Instr {
        addr: u32,
        line: usize,
        op: String,
        args: Vec<String>,
    },
    Word {
        line: usize,
        expr: String,
    },
    Zero {
        count: usize,
    },
}

/// Parses a RISC-V register name (`x0`..`x31` or ABI aliases like `zero`, `ra`, `sp`, `a0`, `t0`, `s0`/`fp`).
fn parse_reg(tok: &str, line: usize) -> Result<u32, AsmError> {
    let t = tok.trim().to_ascii_lowercase();
    if let Some(num) = t.strip_prefix('x') {
        if let Ok(idx) = num.parse::<u32>() {
            if idx < 32 {
                return Ok(idx);
            }
        }
    }
    let idx = match t.as_str() {
        "zero" => 0,
        "ra" => 1,
        "sp" => 2,
        "gp" => 3,
        "tp" => 4,
        "t0" => 5,
        "t1" => 6,
        "t2" => 7,
        "s0" | "fp" => 8,
        "s1" => 9,
        "a0" => 10,
        "a1" => 11,
        "a2" => 12,
        "a3" => 13,
        "a4" => 14,
        "a5" => 15,
        "a6" => 16,
        "a7" => 17,
        "s2" => 18,
        "s3" => 19,
        "s4" => 20,
        "s5" => 21,
        "s6" => 22,
        "s7" => 23,
        "s8" => 24,
        "s9" => 25,
        "s10" => 26,
        "s11" => 27,
        "t3" => 28,
        "t4" => 29,
        "t5" => 30,
        "t6" => 31,
        _ => {
            return Err(AsmError {
                line,
                message: format!("Unknown register '{tok}'"),
            })
        }
    };
    Ok(idx)
}

/// Parses a signed integer literal (decimal, `0x` hex, or `0b` binary).
fn parse_int(tok: &str, line: usize) -> Result<i64, AsmError> {
    let s = tok.trim().replace('_', "");
    let (neg, body) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest)
    } else {
        (false, s.as_str())
    };

    let val = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16)
    } else if let Some(bin) = body.strip_prefix("0b").or_else(|| body.strip_prefix("0B")) {
        i64::from_str_radix(bin, 2)
    } else {
        body.parse::<i64>()
    }
    .map_err(|_| AsmError {
        line,
        message: format!("Invalid integer literal '{tok}'"),
    })?;

    Ok(if neg { -val } else { val })
}

/// Parses an integer that must fit in 32 bits, as either a signed or an unsigned value
/// (so `-1` and `0xFFFFFFFF` are both accepted and mean the same thing).
fn parse_i32(tok: &str, line: usize) -> Result<i32, AsmError> {
    let val = parse_int(tok, line)?;
    if (i32::MIN as i64..=u32::MAX as i64).contains(&val) {
        Ok(val as i32)
    } else {
        Err(AsmError {
            line,
            message: format!("Value '{}' does not fit in 32 bits", tok.trim()),
        })
    }
}

/// Rejects values that an instruction field cannot hold, instead of truncating them.
fn check_range(val: i32, min: i32, max: i32, what: &str, line: usize) -> Result<i32, AsmError> {
    if (min..=max).contains(&val) {
        Ok(val)
    } else {
        Err(AsmError {
            line,
            message: format!("{what} {val} is out of range ({min} to {max})"),
        })
    }
}

/// Checks a signed 12-bit I-type or S-type immediate.
fn check_imm12(val: i32, line: usize) -> Result<i32, AsmError> {
    check_range(val, -2048, 2047, "Immediate", line)
}

/// Checks a PC-relative branch or jump offset, which must be even and within `min..=max`.
fn check_offset(val: i32, min: i32, max: i32, what: &str, line: usize) -> Result<i32, AsmError> {
    check_range(val, min, max, what, line)?;
    if val % 2 != 0 {
        return Err(AsmError {
            line,
            message: format!("{what} {val} must be even"),
        });
    }
    Ok(val)
}

/// Checks a B-type branch offset (13-bit signed).
fn check_branch(val: i32, line: usize) -> Result<i32, AsmError> {
    check_offset(val, -4096, 4094, "Branch offset", line)
}

/// Checks a J-type jump offset (21-bit signed).
fn check_jump(val: i32, line: usize) -> Result<i32, AsmError> {
    check_offset(val, -1_048_576, 1_048_574, "Jump offset", line)
}

/// Parses an immediate or label symbol. For branches/jumps, returns PC-relative offset.
fn parse_imm_or_label(
    tok: &str,
    pc: u32,
    relative: bool,
    symbols: &HashMap<String, u32>,
    line: usize,
) -> Result<i32, AsmError> {
    let trimmed = tok.trim();
    if let Some(&target) = symbols.get(trimmed) {
        if relative {
            Ok((target as i64 - pc as i64) as i32)
        } else {
            Ok(target as i32)
        }
    } else {
        parse_i32(trimmed, line)
    }
}

/// Parses memory operand syntax `offset(base)` — e.g. `12(sp)` or `(a0)`.
fn parse_mem_operand(tok: &str, line: usize) -> Result<(i32, u32), AsmError> {
    let t = tok.trim();
    let open = t.find('(').ok_or_else(|| AsmError {
        line,
        message: format!("Expected offset(reg) memory operand, got '{tok}'"),
    })?;
    let close = t.rfind(')').ok_or_else(|| AsmError {
        line,
        message: format!("Missing ')' in memory operand '{tok}'"),
    })?;
    let off_str = t[..open].trim();
    let reg_str = t[open + 1..close].trim();
    let offset = if off_str.is_empty() {
        0
    } else {
        check_imm12(parse_i32(off_str, line)?, line)?
    };
    let rs1 = parse_reg(reg_str, line)?;
    Ok((offset, rs1))
}

fn split_operands(rest: &str) -> Vec<String> {
    if rest.trim().is_empty() {
        return Vec::new();
    }
    rest.split(',').map(|s| s.trim().to_string()).collect()
}

/// Splits a 32-bit constant into `(upper20_for_lui, signed_lower12_for_addi)`.
fn split_hi_lo(val: i32) -> (u32, i32) {
    let u = val as u32;
    let lo = ((u & 0xFFF) as i32) << 20 >> 20; // sign-extended lower 12 bits
    let hi = u.wrapping_sub(lo as u32) >> 12;
    (hi & 0xFFFFF, lo)
}

// --- RV32IM Bit Encoders ---

fn enc_r(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

fn enc_i(imm: i32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    (((imm as u32) & 0xFFF) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

fn enc_s(imm: i32, rs2: u32, rs1: u32, funct3: u32, opcode: u32) -> u32 {
    let u = imm as u32;
    (((u >> 5) & 0x7F) << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (funct3 << 12)
        | ((u & 0x1F) << 7)
        | opcode
}

fn enc_b(imm: i32, rs2: u32, rs1: u32, funct3: u32, opcode: u32) -> u32 {
    let u = imm as u32;
    let b12 = (u >> 12) & 1;
    let b10_5 = (u >> 5) & 0x3F;
    let b4_1 = (u >> 1) & 0xF;
    let b11 = (u >> 11) & 1;
    (b12 << 31)
        | (b10_5 << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (funct3 << 12)
        | (b4_1 << 8)
        | (b11 << 7)
        | opcode
}

fn enc_u(imm_upper20: u32, rd: u32, opcode: u32) -> u32 {
    ((imm_upper20 & 0xFFFFF) << 12) | (rd << 7) | opcode
}

fn enc_j(imm: i32, rd: u32, opcode: u32) -> u32 {
    let u = imm as u32;
    let b20 = (u >> 20) & 1;
    let b10_1 = (u >> 1) & 0x3FF;
    let b11 = (u >> 11) & 1;
    let b19_12 = (u >> 12) & 0xFF;
    (b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | (rd << 7) | opcode
}

fn require_args(args: &[String], expected: usize, op: &str, line: usize) -> Result<(), AsmError> {
    if args.len() != expected {
        Err(AsmError {
            line,
            message: format!("'{op}' expects {expected} operands, got {}", args.len()),
        })
    } else {
        Ok(())
    }
}

/// Assembles RISC-V assembly source code into RV32IM machine code starting at `base_addr`.
pub fn assemble(source: &str, base_addr: u32) -> Result<AssembledProgram, AsmError> {
    let mut symbols: HashMap<String, u32> = HashMap::new();
    let mut items: Vec<Item> = Vec::new();
    let mut pc = base_addr;

    // --- PASS 1: Strip comments, record labels, expand pseudo-instructions, compute PCs ---
    for (idx, raw_line) in source.lines().enumerate() {
        let line_no = idx + 1;
        // Strip '#' or '//' comments.
        let mut s = raw_line;
        if let Some(pos) = s.find('#') {
            s = &s[..pos];
        }
        if let Some(pos) = s.find("//") {
            s = &s[..pos];
        }
        let mut s = s.trim();

        // Extract one or more labels on this line (e.g., `loop: addi t0, t0, 1`).
        while let Some(colon) = s.find(':') {
            let label = s[..colon].trim();
            if label.is_empty() || label.contains(char::is_whitespace) {
                return Err(AsmError {
                    line: line_no,
                    message: format!("Invalid label '{label}'"),
                });
            }
            if symbols.insert(label.to_string(), pc).is_some() {
                return Err(AsmError {
                    line: line_no,
                    message: format!("Duplicate label '{label}'"),
                });
            }
            s = s[colon + 1..].trim();
        }

        if s.is_empty() {
            continue;
        }

        // Split mnemonic / directive from operand list.
        let (op_raw, rest) = match s.find(char::is_whitespace) {
            Some(pos) => (&s[..pos], s[pos..].trim()),
            None => (s, ""),
        };
        let op = op_raw.to_ascii_lowercase();
        let args = split_operands(rest);

        // Directives
        match op.as_str() {
            ".text" | ".data" | ".globl" | ".global" => continue,
            ".align" => {
                require_args(&args, 1, &op, line_no)?;
                let shift = parse_int(&args[0], line_no)? as u32;
                let align = 1u32 << shift.min(12);
                let pad = (align - (pc % align)) % align;
                if pad > 0 {
                    items.push(Item::Zero {
                        count: pad as usize,
                    });
                    pc = pc.wrapping_add(pad);
                }
                continue;
            }
            ".word" => {
                if args.is_empty() {
                    return Err(AsmError {
                        line: line_no,
                        message: ".word requires at least one value".into(),
                    });
                }
                for expr in args {
                    items.push(Item::Word {
                        line: line_no,
                        expr,
                    });
                    pc = pc.wrapping_add(4);
                }
                continue;
            }
            ".zero" | ".space" => {
                require_args(&args, 1, &op, line_no)?;
                let count = parse_int(&args[0], line_no)? as usize;
                items.push(Item::Zero { count });
                pc = pc.wrapping_add(count as u32);
                continue;
            }
            _ => {}
        }

        // Expand pseudo-instructions that produce 1 or 2 real instructions.
        let mut push_instr = |op_name: &str, op_args: Vec<String>| {
            items.push(Item::Instr {
                addr: pc,
                line: line_no,
                op: op_name.to_string(),
                args: op_args,
            });
            pc = pc.wrapping_add(4);
        };

        match op.as_str() {
            "nop" => push_instr("addi", vec!["x0".into(), "x0".into(), "0".into()]),
            "mv" => {
                require_args(&args, 2, "mv", line_no)?;
                push_instr("addi", vec![args[0].clone(), args[1].clone(), "0".into()]);
            }
            "not" => {
                require_args(&args, 2, "not", line_no)?;
                push_instr("xori", vec![args[0].clone(), args[1].clone(), "-1".into()]);
            }
            "neg" => {
                require_args(&args, 2, "neg", line_no)?;
                push_instr("sub", vec![args[0].clone(), "x0".into(), args[1].clone()]);
            }
            "seqz" => {
                require_args(&args, 2, "seqz", line_no)?;
                push_instr("sltiu", vec![args[0].clone(), args[1].clone(), "1".into()]);
            }
            "snez" => {
                require_args(&args, 2, "snez", line_no)?;
                push_instr("sltu", vec![args[0].clone(), "x0".into(), args[1].clone()]);
            }
            "j" => {
                require_args(&args, 1, "j", line_no)?;
                push_instr("jal", vec!["x0".into(), args[0].clone()]);
            }
            "jr" => {
                require_args(&args, 1, "jr", line_no)?;
                push_instr("jalr", vec!["x0".into(), args[0].clone(), "0".into()]);
            }
            "ret" => {
                push_instr("jalr", vec!["x0".into(), "ra".into(), "0".into()]);
            }
            "beqz" => {
                require_args(&args, 2, "beqz", line_no)?;
                push_instr("beq", vec![args[0].clone(), "x0".into(), args[1].clone()]);
            }
            "bnez" => {
                require_args(&args, 2, "bnez", line_no)?;
                push_instr("bne", vec![args[0].clone(), "x0".into(), args[1].clone()]);
            }
            "blez" => {
                require_args(&args, 2, "blez", line_no)?;
                push_instr("bge", vec!["x0".into(), args[0].clone(), args[1].clone()]);
            }
            "bgez" => {
                require_args(&args, 2, "bgez", line_no)?;
                push_instr("bge", vec![args[0].clone(), "x0".into(), args[1].clone()]);
            }
            "bltz" => {
                require_args(&args, 2, "bltz", line_no)?;
                push_instr("blt", vec![args[0].clone(), "x0".into(), args[1].clone()]);
            }
            "bgtz" => {
                require_args(&args, 2, "bgtz", line_no)?;
                push_instr("blt", vec!["x0".into(), args[0].clone(), args[1].clone()]);
            }
            "bgt" => {
                require_args(&args, 3, "bgt", line_no)?;
                push_instr("blt", vec![args[1].clone(), args[0].clone(), args[2].clone()]);
            }
            "ble" => {
                require_args(&args, 3, "ble", line_no)?;
                push_instr("bge", vec![args[1].clone(), args[0].clone(), args[2].clone()]);
            }
            "bgtu" => {
                require_args(&args, 3, "bgtu", line_no)?;
                push_instr("bltu", vec![args[1].clone(), args[0].clone(), args[2].clone()]);
            }
            "bleu" => {
                require_args(&args, 3, "bleu", line_no)?;
                push_instr("bgeu", vec![args[1].clone(), args[0].clone(), args[2].clone()]);
            }
            "li" => {
                require_args(&args, 2, "li", line_no)?;
                let val = parse_i32(&args[1], line_no)?;
                if (-2048..=2047).contains(&val) {
                    push_instr("addi", vec![args[0].clone(), "x0".into(), val.to_string()]);
                } else {
                    let (hi, lo) = split_hi_lo(val);
                    push_instr("lui", vec![args[0].clone(), format!("0x{hi:x}")]);
                    if lo != 0 {
                        push_instr("addi", vec![args[0].clone(), args[0].clone(), lo.to_string()]);
                    }
                }
            }
            "la" => {
                // Always expand `la rd, symbol` into 2 instructions (`lui` + `addi`) resolved in Pass 2.
                require_args(&args, 2, "la", line_no)?;
                push_instr("__la_hi", vec![args[0].clone(), args[1].clone()]);
                push_instr("__la_lo", vec![args[0].clone(), args[1].clone()]);
            }
            "call" => {
                require_args(&args, 1, "call", line_no)?;
                push_instr("jal", vec!["ra".into(), args[0].clone()]);
            }
            _ => push_instr(&op, args),
        }
    }

    // --- PASS 2: Resolve symbols and emit machine code bytes ---
    let mut bytes = Vec::with_capacity((pc.wrapping_sub(base_addr)) as usize);
    let mut line_map = HashMap::new();

    for item in items {
        match item {
            Item::Zero { count } => {
                bytes.resize(bytes.len() + count, 0);
            }
            Item::Word { line, expr } => {
                let val = parse_imm_or_label(&expr, 0, false, &symbols, line)? as u32;
                bytes.extend_from_slice(&val.to_le_bytes());
            }
            Item::Instr {
                addr,
                line,
                op,
                args,
            } => {
                line_map.insert(addr, line);
                let word = encode_instruction(&op, &args, addr, &symbols, line)?;
                bytes.extend_from_slice(&word.to_le_bytes());
            }
        }
    }

    let entry_pc = symbols
        .get("_start")
        .or_else(|| symbols.get("main"))
        .copied()
        .unwrap_or(base_addr);

    Ok(AssembledProgram {
        bytes,
        entry_pc,
        symbols,
        line_map,
    })
}

fn encode_instruction(
    op: &str,
    args: &[String],
    pc: u32,
    symbols: &HashMap<String, u32>,
    line: usize,
) -> Result<u32, AsmError> {
    let r_op = |funct7: u32, funct3: u32| -> Result<u32, AsmError> {
        require_args(args, 3, op, line)?;
        let rd = parse_reg(&args[0], line)?;
        let rs1 = parse_reg(&args[1], line)?;
        let rs2 = parse_reg(&args[2], line)?;
        Ok(enc_r(funct7, rs2, rs1, funct3, rd, 0b0110011))
    };

    let i_alu = |funct3: u32| -> Result<u32, AsmError> {
        require_args(args, 3, op, line)?;
        let rd = parse_reg(&args[0], line)?;
        let rs1 = parse_reg(&args[1], line)?;
        let imm = check_imm12(parse_imm_or_label(&args[2], pc, false, symbols, line)?, line)?;
        Ok(enc_i(imm, rs1, funct3, rd, 0b0010011))
    };

    let i_shift = |funct7: u32, funct3: u32| -> Result<u32, AsmError> {
        require_args(args, 3, op, line)?;
        let rd = parse_reg(&args[0], line)?;
        let rs1 = parse_reg(&args[1], line)?;
        let shamt = check_range(parse_i32(&args[2], line)?, 0, 31, "Shift amount", line)? as u32;
        Ok(enc_r(funct7, shamt, rs1, funct3, rd, 0b0010011))
    };

    let load = |funct3: u32| -> Result<u32, AsmError> {
        require_args(args, 2, op, line)?;
        let rd = parse_reg(&args[0], line)?;
        let (imm, rs1) = parse_mem_operand(&args[1], line)?;
        Ok(enc_i(imm, rs1, funct3, rd, 0b0000011))
    };

    let store = |funct3: u32| -> Result<u32, AsmError> {
        require_args(args, 2, op, line)?;
        let rs2 = parse_reg(&args[0], line)?;
        let (imm, rs1) = parse_mem_operand(&args[1], line)?;
        Ok(enc_s(imm, rs2, rs1, funct3, 0b0100011))
    };

    let branch = |funct3: u32| -> Result<u32, AsmError> {
        require_args(args, 3, op, line)?;
        let rs1 = parse_reg(&args[0], line)?;
        let rs2 = parse_reg(&args[1], line)?;
        let imm = check_branch(parse_imm_or_label(&args[2], pc, true, symbols, line)?, line)?;
        Ok(enc_b(imm, rs2, rs1, funct3, 0b1100011))
    };

    match op {
        // Internal `la` expansions
        "__la_hi" => {
            let rd = parse_reg(&args[0], line)?;
            let addr = parse_imm_or_label(&args[1], pc, false, symbols, line)?;
            let (hi, _) = split_hi_lo(addr);
            Ok(enc_u(hi, rd, 0b0110111))
        }
        "__la_lo" => {
            let rd = parse_reg(&args[0], line)?;
            let addr = parse_imm_or_label(&args[1], pc, false, symbols, line)?;
            let (_, lo) = split_hi_lo(addr);
            Ok(enc_i(lo, rd, 0b000, rd, 0b0010011))
        }

        // U-Type
        "lui" => {
            require_args(args, 2, op, line)?;
            let rd = parse_reg(&args[0], line)?;
            let imm = check_range(parse_i32(&args[1], line)?, 0, 0xFFFFF, "Upper immediate", line)? as u32;
            Ok(enc_u(imm, rd, 0b0110111))
        }
        "auipc" => {
            require_args(args, 2, op, line)?;
            let rd = parse_reg(&args[0], line)?;
            let imm = check_range(parse_i32(&args[1], line)?, 0, 0xFFFFF, "Upper immediate", line)? as u32;
            Ok(enc_u(imm, rd, 0b0010111))
        }

        // Jumps
        "jal" => {
            if args.len() == 1 {
                let imm = check_jump(parse_imm_or_label(&args[0], pc, true, symbols, line)?, line)?;
                Ok(enc_j(imm, 1, 0b1101111))
            } else {
                require_args(args, 2, op, line)?;
                let rd = parse_reg(&args[0], line)?;
                let imm = check_jump(parse_imm_or_label(&args[1], pc, true, symbols, line)?, line)?;
                Ok(enc_j(imm, rd, 0b1101111))
            }
        }
        "jalr" => {
            if args.len() == 2 {
                let rd = parse_reg(&args[0], line)?;
                let (imm, rs1) = parse_mem_operand(&args[1], line)?;
                Ok(enc_i(imm, rs1, 0b000, rd, 0b1100111))
            } else {
                require_args(args, 3, op, line)?;
                let rd = parse_reg(&args[0], line)?;
                let rs1 = parse_reg(&args[1], line)?;
                let imm = check_imm12(parse_i32(&args[2], line)?, line)?;
                Ok(enc_i(imm, rs1, 0b000, rd, 0b1100111))
            }
        }

        // Branches
        "beq" => branch(0b000),
        "bne" => branch(0b001),
        "blt" => branch(0b100),
        "bge" => branch(0b101),
        "bltu" => branch(0b110),
        "bgeu" => branch(0b111),

        // Loads
        "lb" => load(0b000),
        "lh" => load(0b001),
        "lw" => load(0b010),
        "lbu" => load(0b100),
        "lhu" => load(0b101),

        // Stores
        "sb" => store(0b000),
        "sh" => store(0b001),
        "sw" => store(0b010),

        // I-Type ALU
        "addi" => i_alu(0b000),
        "slti" => i_alu(0b010),
        "sltiu" => i_alu(0b011),
        "xori" => i_alu(0b100),
        "ori" => i_alu(0b110),
        "andi" => i_alu(0b111),
        "slli" => i_shift(0b0000000, 0b001),
        "srli" => i_shift(0b0000000, 0b101),
        "srai" => i_shift(0b0100000, 0b101),

        // R-Type RV32I
        "add" => r_op(0b0000000, 0b000),
        "sub" => r_op(0b0100000, 0b000),
        "sll" => r_op(0b0000000, 0b001),
        "slt" => r_op(0b0000000, 0b010),
        "sltu" => r_op(0b0000000, 0b011),
        "xor" => r_op(0b0000000, 0b100),
        "srl" => r_op(0b0000000, 0b101),
        "sra" => r_op(0b0100000, 0b101),
        "or" => r_op(0b0000000, 0b110),
        "and" => r_op(0b0000000, 0b111),

        // R-Type RV32M
        "mul" => r_op(0b0000001, 0b000),
        "mulh" => r_op(0b0000001, 0b001),
        "mulhsu" => r_op(0b0000001, 0b010),
        "mulhu" => r_op(0b0000001, 0b011),
        "div" => r_op(0b0000001, 0b100),
        "divu" => r_op(0b0000001, 0b101),
        "rem" => r_op(0b0000001, 0b110),
        "remu" => r_op(0b0000001, 0b111),

        // System
        "fence" => Ok(0x0000_000F),
        "ecall" => Ok(0x0000_0073),
        "ebreak" => Ok(0x0010_0073),

        _ => Err(AsmError {
            line,
            message: format!("Unknown instruction '{op}'"),
        }),
    }
}
