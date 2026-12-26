//! Configurable Set-Associative L1 Cache Simulator with True LRU Replacement.
//!
//! # Hardware Address Splitting
//! Every 32-bit physical address is split into three bitfields:
//! ```text
//! |        TAG (upper bits)        |   SET INDEX (middle)   |  BLOCK OFFSET (lower)  |
//! ```
//! - `block_offset`: selects the byte within a cache line (e.g., 64 B line => 6 bits).
//! - `set_index`: selects which cache set to search (e.g., 64 sets => 6 bits).
//! - `tag`: compared against every valid "way" in that set.
//!
//! Users can reconfigure cache size, line size, and associativity live in SILICA to
//! observe cache locality, conflict misses, and thrashing directly on the GPU heatmap.

/// Configuration for the simulated L1 cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheConfig {
    /// Total cache capacity in bytes (must be a power of 2, e.g., 4096 = 4 KiB).
    pub total_bytes: usize,
    /// Size of each cache line in bytes (must be a power of 2, e.g., 32 or 64).
    pub line_bytes: usize,
    /// Associativity ("ways" per set: 1 = direct-mapped, 2/4/8 = N-way set-associative).
    pub ways: usize,
}

impl Default for CacheConfig {
    fn default() -> Self {
        // Default: 4 KiB L1 cache, 32-byte lines, 4-way set-associative (32 sets × 4 ways).
        // Small enough that real 1 MiB demos visibly trigger hits, misses, and cache-tiling wins!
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
#[derive(Debug, Clone, Copy, Default)]
struct CacheLine {
    valid: bool,
    tag: u32,
    /// Logical timestamp of most recent access (used for exact LRU eviction).
    last_used: u64,
}

/// Live L1 cache performance counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub accesses: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl CacheStats {
    /// Hit rate in `[0.0, 1.0]` (returns `1.0` if no accesses have occurred yet).
    pub fn hit_rate(&self) -> f64 {
        if self.accesses == 0 {
            1.0
        } else {
            (self.hits as f64) / (self.accesses as f64)
        }
    }
}

/// Set-associative L1 cache simulator. Cheaply cloneable for time-travel keyframes!
#[derive(Debug, Clone)]
pub struct L1Cache {
    config: CacheConfig,
    num_sets: usize,
    offset_bits: u32,
    index_bits: u32,
    index_mask: u32,
    /// Flat array of `num_sets * ways` cache lines (set `s`, way `w` => `s * ways + w`).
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
    /// Creates a new L1 cache with the given configuration (clamps invalid values safely).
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

    /// Performs a cache lookup for `addr`, updating LRU state and performance counters.
    #[inline]
    pub fn access(&mut self, addr: u32) -> CacheOutcome {
        self.tick += 1;
        self.stats.accesses += 1;

        let set = ((addr >> self.offset_bits) & self.index_mask) as usize;
        let tag = addr >> (self.offset_bits + self.index_bits);
        let base = set * self.config.ways;

        // 1. Search all ways in the target set for a tag hit.
        for w in 0..self.config.ways {
            let line = &mut self.lines[base + w];
            if line.valid && line.tag == tag {
                line.last_used = self.tick;
                self.stats.hits += 1;
                return CacheOutcome::Hit { set, way: w };
            }
        }

        // 2. Cache miss! Find an invalid (empty) way first, otherwise evict the LRU way.
        self.stats.misses += 1;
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

        self.lines[base + victim_way] = CacheLine {
            valid: true,
            tag,
            last_used: self.tick,
        };

        CacheOutcome::Miss {
            set,
            way: victim_way,
            evicted,
        }
    }
}
