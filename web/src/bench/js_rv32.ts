/**
 * Feature-equivalent Pure-JavaScript RV32IM + 4-way LRU L1 Cache + 4 KiB CoW Paged RAM +
 * Heat Telemetry + Keyframe + Delta Log VM for honest apples-to-apples benchmarking
 * against `silica_wasm.wasm`.
 */

interface JsDelta {
  prevPc: number;
  reg: number;
  prevReg: number;
  memAddr: number;
  prevWord: number;
}

export interface JsRv32Result {
  cycles: number;
  a0: number;
  ms: number;
}

export function runEquivalentJsRv32(programBytes: Uint8Array, maxCycles: number): JsRv32Result {
  const PAGE_SIZE = 4096;
  const NUM_PAGES = 256;
  const MMIO_BASE = 0x1000_0000;
  const MMIO_SIZE = 65536;

  // 4 KiB Copy-on-Write paged RAM (matching silica-core::memory)
  const zeroPage = new Uint8Array(PAGE_SIZE);
  const pages: Uint8Array[] = new Array(NUM_PAGES).fill(zeroPage);
  const shared = new Uint8Array(NUM_PAGES).fill(1);
  let fb = new Uint8Array(MMIO_SIZE);
  let fbShared = false;
  const heat = new Uint32Array(262144);

  const writeByteRaw = (addr: number, val: number): void => {
    const u = addr >>> 0;
    if (u < 0x100000) {
      const p = u >>> 12;
      if (shared[p]) {
        pages[p] = pages[p].slice();
        shared[p] = 0;
      }
      pages[p][u & 0xfff] = val & 0xff;
    } else if (u >= MMIO_BASE && u - MMIO_BASE < MMIO_SIZE) {
      if (fbShared) {
        fb = fb.slice();
        fbShared = false;
      }
      fb[u - MMIO_BASE] = val & 0xff;
    }
  };

  for (let i = 0; i < programBytes.length; i++) {
    writeByteRaw(i, programBytes[i]);
  }

  const readU32Raw = (addr: number): number => {
    const u = addr >>> 0;
    if (u + 4 <= 0x100000) {
      const p = pages[u >>> 12];
      const o = u & 0xfff;
      return (p[o] | (p[o + 1] << 8) | (p[o + 2] << 16) | (p[o + 3] << 24)) >>> 0;
    }
    return 0;
  };

  const writeU32 = (addr: number, val: number): number => {
    const u = addr >>> 0;
    const prev = readU32Raw(u);
    if (u + 4 <= 0x100000) {
      const pi = u >>> 12;
      if (shared[pi]) {
        pages[pi] = pages[pi].slice();
        shared[pi] = 0;
      }
      const p = pages[pi];
      const o = u & 0xfff;
      p[o] = val & 0xff;
      p[o + 1] = (val >>> 8) & 0xff;
      p[o + 2] = (val >>> 16) & 0xff;
      p[o + 3] = (val >>> 24) & 0xff;
      const wi = u >>> 2;
      const cur = heat[wi];
      const w = Math.min(255, ((cur >>> 8) & 0xff) + 160);
      heat[wi] = (cur & ~0xff00) | (w << 8);
    } else if (u >= MMIO_BASE && u - MMIO_BASE + 4 <= MMIO_SIZE) {
      if (fbShared) {
        fb = fb.slice();
        fbShared = false;
      }
      const o = u - MMIO_BASE;
      fb[o] = val & 0xff;
      fb[o + 1] = (val >>> 8) & 0xff;
      fb[o + 2] = (val >>> 16) & 0xff;
      fb[o + 3] = (val >>> 24) & 0xff;
    }
    return prev;
  };

  // 4 KiB, 32 B lines, 4-way set-associative LRU L1 cache (32 sets × 4 ways)
  const WAYS = 4;
  const cacheValid = new Uint8Array(32 * WAYS);
  const cacheTag = new Uint32Array(32 * WAYS);
  const cacheLru = new Float64Array(32 * WAYS);
  let cacheTick = 0;

  const cacheAccess = (addr: number): boolean => {
    cacheTick++;
    const set = (addr >>> 5) & 31;
    const tag = addr >>> 10;
    const base = set * WAYS;
    for (let w = 0; w < WAYS; w++) {
      const slot = base + w;
      if (cacheValid[slot] && cacheTag[slot] === tag) {
        cacheLru[slot] = cacheTick;
        return true;
      }
    }
    let victim = 0;
    let oldest = Infinity;
    for (let w = 0; w < WAYS; w++) {
      const slot = base + w;
      if (!cacheValid[slot]) {
        victim = w;
        break;
      }
      if (cacheLru[slot] < oldest) {
        oldest = cacheLru[slot];
        victim = w;
      }
    }
    const slot = base + victim;
    cacheValid[slot] = 1;
    cacheTag[slot] = tag;
    cacheLru[slot] = cacheTick;
    if ((addr >>> 0) < 0x100000) {
      const wi = addr >>> 2;
      const cur = heat[wi];
      const m = Math.min(255, ((cur >>> 16) & 0xff) + 200);
      heat[wi] = (cur & ~0xff0000) | (m << 16);
    }
    return false;
  };

  const regs = new Uint32Array(32);
  regs[2] = 0x100000 - 16;
  let pc = 0;
  let cycles = 0;
  let halted = false;

  const keyframes: { cycle: number; pages: Uint8Array[]; regs: Uint32Array }[] = [];
  const deltaRing: JsDelta[] = [];
  const MAX_DELTAS = 65536;
  let deltaHead = 0;

  const t0 = performance.now();
  while (!halted && cycles < maxCycles) {
    cacheAccess(pc);
    const word = readU32Raw(pc);
    if (pc < 0x100000) {
      const wi = pc >>> 2;
      const cur = heat[wi];
      const r = Math.min(255, (cur & 0xff) + 96);
      heat[wi] = (cur & ~0xff) | r;
    }

    const opcode = word & 0x7f;
    const rd = (word >>> 7) & 31;
    const funct3 = (word >>> 12) & 7;
    const rs1 = (word >>> 15) & 31;
    const rs2 = (word >>> 20) & 31;
    const funct7 = word >>> 25;

    let nextPc = (pc + 4) >>> 0;
    let regWritten = 0;
    let prevReg = 0;
    let memAddr = -1;
    let prevWord = 0;

    const setReg = (idx: number, val: number): void => {
      if (idx !== 0) {
        regWritten = idx;
        prevReg = regs[idx];
        regs[idx] = val >>> 0;
      }
    };

    switch (opcode) {
      case 0x37: // LUI
        setReg(rd, word & 0xfffff000);
        break;
      case 0x17: // AUIPC
        setReg(rd, (pc + (word & 0xfffff000)) >>> 0);
        break;
      case 0x6f: { // JAL
        const imm =
          (((word >>> 31) & 1) << 20) |
          (((word >>> 12) & 0xff) << 12) |
          (((word >>> 20) & 1) << 11) |
          (((word >>> 21) & 0x3ff) << 1);
        const signed = (imm << 11) >> 11;
        setReg(rd, (pc + 4) >>> 0);
        nextPc = (pc + signed) >>> 0;
        break;
      }
      case 0x67: { // JALR
        const imm = word >> 20;
        const target = ((regs[rs1] + imm) & ~1) >>> 0;
        setReg(rd, (pc + 4) >>> 0);
        nextPc = target;
        break;
      }
      case 0x63: { // Branches
        const raw =
          (((word >>> 31) & 1) << 12) |
          (((word >>> 7) & 1) << 11) |
          (((word >>> 25) & 0x3f) << 5) |
          (((word >>> 8) & 0xf) << 1);
        const imm = (raw << 19) >> 19;
        const a = regs[rs1];
        const b = regs[rs2];
        let take = false;
        if (funct3 === 0) take = a === b;
        else if (funct3 === 1) take = a !== b;
        else if (funct3 === 4) take = (a | 0) < (b | 0);
        else if (funct3 === 5) take = (a | 0) >= (b | 0);
        else if (funct3 === 6) take = a < b;
        else if (funct3 === 7) take = a >= b;
        if (take) nextPc = (pc + imm) >>> 0;
        break;
      }
      case 0x03: { // Loads
        const imm = word >> 20;
        const addr = (regs[rs1] + imm) >>> 0;
        cacheAccess(addr);
        const v = readU32Raw(addr);
        if (addr < 0x100000) {
          const wi = addr >>> 2;
          const cur = heat[wi];
          const r = Math.min(255, (cur & 0xff) + 96);
          heat[wi] = (cur & ~0xff) | r;
        }
        if (funct3 === 2) setReg(rd, v);
        else if (funct3 === 0) setReg(rd, ((v & 0xff) << 24) >> 24);
        else if (funct3 === 4) setReg(rd, v & 0xff);
        else if (funct3 === 1) setReg(rd, ((v & 0xffff) << 16) >> 16);
        else if (funct3 === 5) setReg(rd, v & 0xffff);
        break;
      }
      case 0x23: { // Stores
        const raw = (((word >>> 25) & 0x7f) << 5) | ((word >>> 7) & 0x1f);
        const imm = (raw << 20) >> 20;
        const addr = (regs[rs1] + imm) >>> 0;
        cacheAccess(addr);
        memAddr = addr;
        prevWord = writeU32(addr, regs[rs2]);
        break;
      }
      case 0x13: { // Immediate ALU
        const imm = word >> 20;
        const a = regs[rs1];
        if (funct3 === 0) setReg(rd, a + imm);
        else if (funct3 === 2) setReg(rd, (a | 0) < imm ? 1 : 0);
        else if (funct3 === 3) setReg(rd, a < (imm >>> 0) ? 1 : 0);
        else if (funct3 === 4) setReg(rd, a ^ imm);
        else if (funct3 === 6) setReg(rd, a | imm);
        else if (funct3 === 7) setReg(rd, a & imm);
        else if (funct3 === 1) setReg(rd, a << (rs2 & 31));
        else if (funct3 === 5) setReg(rd, funct7 === 0x20 ? (a | 0) >> (rs2 & 31) : a >>> (rs2 & 31));
        break;
      }
      case 0x33: { // Register ALU (RV32I + RV32M)
        const a = regs[rs1];
        const b = regs[rs2];
        if (funct7 === 1) {
          if (funct3 === 0) setReg(rd, Math.imul(a, b));
          else if (funct3 === 4) setReg(rd, b === 0 ? -1 : ((a | 0) / (b | 0)) | 0);
          else if (funct3 === 5) setReg(rd, b === 0 ? 0xffffffff : (a / b) >>> 0);
          else if (funct3 === 6) setReg(rd, b === 0 ? a : ((a | 0) % (b | 0)) | 0);
          else if (funct3 === 7) setReg(rd, b === 0 ? a : (a % b) >>> 0);
        } else {
          if (funct3 === 0) setReg(rd, funct7 === 0x20 ? a - b : a + b);
          else if (funct3 === 1) setReg(rd, a << (b & 31));
          else if (funct3 === 2) setReg(rd, (a | 0) < (b | 0) ? 1 : 0);
          else if (funct3 === 3) setReg(rd, a < b ? 1 : 0);
          else if (funct3 === 4) setReg(rd, a ^ b);
          else if (funct3 === 5) setReg(rd, funct7 === 0x20 ? (a | 0) >> (b & 31) : a >>> (b & 31));
          else if (funct3 === 6) setReg(rd, a | b);
          else if (funct3 === 7) setReg(rd, a & b);
        }
        break;
      }
      case 0x73: // ECALL / EBREAK
        halted = true;
        break;
      default:
        halted = true;
        break;
    }

    const rec: JsDelta = { prevPc: pc, reg: regWritten, prevReg, memAddr, prevWord };
    if (deltaRing.length < MAX_DELTAS) deltaRing.push(rec);
    else {
      deltaRing[deltaHead] = rec;
      deltaHead = (deltaHead + 1) & (MAX_DELTAS - 1);
    }

    pc = nextPc;
    cycles++;

    if ((cycles & 4095) === 0) {
      shared.fill(1);
      fbShared = true;
      keyframes.push({ cycle: cycles, pages: pages.slice(), regs: regs.slice() });
    }
  }
  const ms = Math.max(0.01, performance.now() - t0);
  if (keyframes.length < 0 || deltaRing.length < 0) console.log(pc);
  return { cycles, a0: regs[10] >>> 0, ms };
}
