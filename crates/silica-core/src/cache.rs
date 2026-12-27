//! Configurable Set-Associative L1 Cache Simulator with True LRU Replacement
//! and O(1) Undo Records for Exact Time-Travel Rewind.
//!
//! # Hardware Address Splitting
//! Every 32-bit physical address is split into three bitfields:
//! ```text
//! |        TAG (upper bits)        |   SET INDEX (middle)   |  BLOCK OFFSET (lower)  |
//! ```
//! Tracks both unified L1 counters (instruction fetch + data) and data-only L1 counters
//! so data-locality workloads like Naive vs. Tiled matrix multiply can be inspected clearly.

/// Distinguishes instruction fetches from data loads/stores for separate telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessKind {
    Instruction,
    Data,
}

/// Configuration for the simulated L1 cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheConfig {
    /// Total cache capacity in bytes (power of 2, e.g., 4096 = 4 KiB).
    pub total_bytes: usize,
    /// Size of each cache line in bytes (power of 2, e.g., 32 or 64).
    pub line_bytes: usize,
    /// Associativity ("ways" per set: 1 = direct-mapped, 2/4/8 = N-way set-associative).
    pub ways: usize,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            total_bytes: 4096,
            line_bytes: 32,
            ways: 4,
        }
    }
}

/// Outcome of a single L1 cache lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheOutcome {
    Hit { set: usize, way: usize },
    Miss { set: usize, way: usize, evicted: bool },
}

/// A single cache line slot inside a set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct CacheLine {
    valid: bool,
    tag: u32,
    last_used: u64,
}

/// Compact O(1) undo record capturing the exact cache slot and counters mutated by one access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheUndo {
    slot: usize,
    prev_line: CacheLine,
    prev_tick: u64,
    prev_stats: CacheStats,
}

/// Live L1 cache performance counters (unified + data-only).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub accesses: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub data_accesses: u64,
    pub data_hits: u64,
    pub data_misses: u64,
}

impl CacheStats {
    /// Unified L1 hit rate (instruction fetches + data accesses) in `[0.0, 1.0]`.
    pub fn hit_rate(&self) -> f64 {
        if self.accesses == 0 {
            1.0
        } else {
            (self.hits as f64) / (self.accesses as f64)
        }
    }

    /// Data-only L1 hit rate (loads + stores, excluding instruction fetches) in `[0.0, 1.0]`.
    pub fn data_hit_rate(&self) -> f64 {
        if self.data_accesses == 0 {
            1.0
        } else {
            (self.data_hits as f64) / (self.data_accesses as f64)
        }
    }
}

/// Set-associative L1 cache simulator.
#[derive(Debug, Clone)]
pub struct L1Cache {
    config: CacheConfig,
    num_sets: usize,
    offset_bits: u32,
    index_bits: u32,
    index_mask: u32,
    lines: Vec<CacheLine>,
    tick: u64,
    pub stats: CacheStats,
}

impl Default for L1Cache {
    fn default() -> Self {
        Self::new(CacheConfig::default())
    }
}

impl L1Cache {
    /// Creates a new L1 cache with power-of-two clamped geometry.
    pub fn new(mut config: CacheConfig) -> Self {
        config.line_bytes = config.line_bytes.max(4).next_power_of_two();
        config.ways = config.ways.max(1).next_power_of_two();
        let min_total = config.line_bytes * config.ways;
        config.total_bytes = config.total_bytes.max(min_total).next_power_of_two();

        let num_sets = config.total_bytes / (config.line_bytes * config.ways);
        let offset_bits = config.line_bytes.trailing_zeros();
        let index_bits = num_sets.trailing_zeros();
        let index_mask = (num_sets as u32) - 1;

        Self {
            config,
            num_sets,
            offset_bits,
            index_bits,
            index_mask,
            lines: vec![CacheLine::default(); num_sets * config.ways],
            tick: 0,
            stats: CacheStats::default(),
        }
    }

    pub fn config(&self) -> CacheConfig {
        self.config
    }

    pub fn num_sets(&self) -> usize {
        self.num_sets
    }

    /// Flushes all cache lines and resets stats.
    pub fn reset(&mut self) {
        for line in &mut self.lines {
            *line = CacheLine::default();
        }
        self.tick = 0;
        self.stats = CacheStats::default();
    }

    /// Reconfigures the cache geometry live (flushes old contents).
    pub fn reconfigure(&mut self, config: CacheConfig) {
        *self = Self::new(config);
    }

    /// Performs a data cache lookup (convenience wrapper over `access_with_undo`).
    #[inline]
    pub fn access(&mut self, addr: u32) -> CacheOutcome {
        self.access_with_undo(addr, AccessKind::Data).0
    }

    /// Performs a cache lookup for `addr` and returns both the outcome and an O(1) undo record.
    #[inline]
    pub fn access_with_undo(&mut self, addr: u32, kind: AccessKind) -> (CacheOutcome, CacheUndo) {
        let prev_tick = self.tick;
        let prev_stats = self.stats;

        self.tick += 1;
        self.stats.accesses += 1;
        if kind == AccessKind::Data {
            self.stats.data_accesses += 1;
        }

        let set = ((addr >> self.offset_bits) & self.index_mask) as usize;
        let tag = addr >> (self.offset_bits + self.index_bits);
        let base = set * self.config.ways;

        // 1. Search all ways in the target set for a tag hit.
        for w in 0..self.config.ways {
            let slot = base + w;
            let line = self.lines[slot];
            if line.valid && line.tag == tag {
                self.lines[slot].last_used = self.tick;
                self.stats.hits += 1;
                if kind == AccessKind::Data {
                    self.stats.data_hits += 1;
                }
                let undo = CacheUndo {
                    slot,
                    prev_line: line,
                    prev_tick,
                    prev_stats,
                };
                return (CacheOutcome::Hit { set, way: w }, undo);
            }
        }

        // 2. Cache miss: choose an invalid way first, otherwise evict the LRU way.
        self.stats.misses += 1;
        if kind == AccessKind::Data {
            self.stats.data_misses += 1;
        }
        let mut victim_way = 0;
        let mut oldest_tick = u64::MAX;
        let mut evicted = true;

        for w in 0..self.config.ways {
            let line = &self.lines[base + w];
            if !line.valid {
                victim_way = w;
                evicted = false;
                break;
            }
            if line.last_used < oldest_tick {
                oldest_tick = line.last_used;
                victim_way = w;
            }
        }

        if evicted {
            self.stats.evictions += 1;
        }

        let slot = base + victim_way;
        let prev_line = self.lines[slot];
        self.lines[slot] = CacheLine {
            valid: true,
            tag,
            last_used: self.tick,
        };

        let undo = CacheUndo {
            slot,
            prev_line,
            prev_tick,
            prev_stats,
        };
        (
            CacheOutcome::Miss {
                set,
                way: victim_way,
                evicted,
            },
            undo,
        )
    }

    /// Reverses a single `access_with_undo` operation in O(1) time.
    #[inline]
    pub fn undo(&mut self, undo: &CacheUndo) {
        self.lines[undo.slot] = undo.prev_line;
        self.tick = undo.prev_tick;
        self.stats = undo.prev_stats;
    }
}
