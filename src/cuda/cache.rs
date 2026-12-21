//! Device-side weight cache for discrete GPUs.
//!
//! Unlike Apple Silicon (unified memory), a discrete GPU has to copy weights
//! over PCIe before it can use them. A matvec reads each weight exactly once,
//! so copying a weight to use it once is slower than leaving the matvec on
//! the CPU. The GPU only wins when the weights stay resident in VRAM and are
//! reused across tokens.
//!
//! Weights are keyed by *content* (length + sampled fingerprint), not by host
//! address: the SSD streamer frees and reloads layers, and the output
//! projection is loaded into a fresh `Vec` for every token, so the same tensor
//! regularly shows up at a new address.
//!
//! Admission policy: a tensor is uploaded while it fits in the budget. When the
//! cache is full, only entries that have gone unused for several passes over
//! the model are evicted; otherwise the call returns `None` and the caller
//! computes on the CPU. A plain LRU would thrash on the cyclic layer-by-layer
//! access pattern (every lookup a miss, every miss a PCIe upload), which is
//! slower than never using the GPU at all.

use std::collections::{HashMap, HashSet};

/// Content key of a host tensor: (element count, fingerprint).
pub type WeightKey = (usize, u64);

/// Number of evenly spaced elements hashed into the fingerprint.
const FINGERPRINT_SAMPLES: usize = 1024;

/// Fingerprint a weight tensor by hashing its length, its first and last
/// elements, and `FINGERPRINT_SAMPLES` evenly spaced elements (FNV-1a over the
/// raw f32 bits). Costs ~1k reads regardless of tensor size.
pub fn weight_key(w: &[f32]) -> WeightKey {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = FNV_OFFSET;
    let mut mix = |v: u32| {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
    };
    let n = w.len();
    mix(n as u32);
    mix((n >> 32) as u32);
    if n > 0 {
        let head = n.min(32);
        for v in &w[..head] {
            mix(v.to_bits());
        }
        for v in &w[n - head..] {
            mix(v.to_bits());
        }
        let samples = FINGERPRINT_SAMPLES.min(n);
        for i in 0..samples {
            // Spread samples over the whole tensor; the +i*7 term avoids
            // always landing on the same column of a row-major matrix.
            let idx = ((i as u128 * n as u128) / samples as u128) as usize;
            let idx = (idx + i * 7) % n;
            mix(w[idx].to_bits());
        }
    }
    (n, h)
}

struct Entry<B> {
    buf: B,
    bytes: usize,
    last_tick: u64,
    last_op: u64,
}

/// Budgeted, content-addressed cache of device buffers.
pub struct WeightCache<B> {
    entries: HashMap<WeightKey, Entry<B>>,
    /// Every distinct key ever requested; approximates the model's tensor count
    /// so "stale" can be defined as "unused for a few full passes".
    seen: HashSet<WeightKey>,
    used_bytes: usize,
    budget_bytes: usize,
    tick: u64,
    op: u64,
    /// Entries dropped so far: while it is unchanged, every resident buffer
    /// is where it was.
    evictions: u64,
}

/// An entry is stale when it has not been touched for this many passes over
/// all distinct tensors seen so far.
const STALE_PASSES: u64 = 3;

impl<B> WeightCache<B> {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            seen: HashSet::new(),
            used_bytes: 0,
            budget_bytes,
            tick: 0,
            op: 0,
            evictions: 0,
        }
    }

    /// Start a new GPU operation. Entries touched during the current operation
    /// are never evicted by later lookups in the same operation (so the Q, K
    /// and V weights of one fused call can't evict each other).
    pub fn begin_op(&mut self) {
        self.op += 1;
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    /// Lower the budget to `bytes` (entries already over it stay until
    /// evicted).
    pub fn shrink_budget(&mut self, bytes: usize) {
        self.budget_bytes = self.budget_bytes.min(bytes);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// How many entries have been dropped (by [`Self::remove`] or to make
    /// room) so far.
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Look up `key`, uploading with `upload` on a miss if it can be made to
    /// fit. Returns `Ok(false)` when the tensor cannot be cached right now (the
    /// caller should fall back to CPU).
    pub fn ensure<E>(
        &mut self,
        key: WeightKey,
        bytes: usize,
        upload: impl FnOnce() -> Result<B, E>,
    ) -> Result<bool, E> {
        self.tick += 1;
        self.seen.insert(key);
        let (tick, op) = (self.tick, self.op);
        if let Some(e) = self.entries.get_mut(&key) {
            e.last_tick = tick;
            e.last_op = op;
            return Ok(true);
        }
        if bytes > self.budget_bytes {
            return Ok(false);
        }
        if !self.make_room(bytes) {
            return Ok(false);
        }
        let buf = upload()?;
        self.used_bytes += bytes;
        self.entries.insert(
            key,
            Entry {
                buf,
                bytes,
                last_tick: tick,
                last_op: op,
            },
        );
        Ok(true)
    }

    /// Drop `key`, freeing its space. Returns whether it was cached.
    pub fn remove(&mut self, key: &WeightKey) -> bool {
        match self.entries.remove(key) {
            Some(e) => {
                self.used_bytes -= e.bytes;
                self.evictions += 1;
                true
            }
            None => false,
        }
    }

    pub fn get(&self, key: &WeightKey) -> Option<&B> {
        self.entries.get(key).map(|e| &e.buf)
    }

    pub fn contains(&self, key: &WeightKey) -> bool {
        self.entries.contains_key(key)
    }

    /// Whether `bytes` more could be admitted now, evicting only stale
    /// entries. Changes nothing, so a group of tensors that must be resident
    /// together can be checked before any of them is uploaded.
    pub fn can_admit(&self, bytes: usize) -> bool {
        bytes <= self.budget_bytes
            && self.used_bytes - self.stale_bytes(&self.stale_candidates()) + bytes
                <= self.budget_bytes
    }

    /// Stale entries, oldest first: not touched in the current operation nor
    /// in the last few passes over every tensor seen so far.
    fn stale_candidates(&self) -> Vec<(u64, WeightKey)> {
        let stale_after = STALE_PASSES * self.seen.len() as u64;
        let mut candidates: Vec<(u64, WeightKey)> = self
            .entries
            .iter()
            .filter(|(_, e)| e.last_op != self.op && self.tick - e.last_tick > stale_after)
            .map(|(k, e)| (e.last_tick, *k))
            .collect();
        candidates.sort_unstable();
        candidates
    }

    fn stale_bytes(&self, candidates: &[(u64, WeightKey)]) -> usize {
        candidates.iter().map(|(_, k)| self.entries[k].bytes).sum()
    }

    /// Evict stale entries (oldest first) until `bytes` more fit.
    fn make_room(&mut self, bytes: usize) -> bool {
        if self.used_bytes + bytes <= self.budget_bytes {
            return true;
        }
        let candidates = self.stale_candidates();
        let reclaimable = self.stale_bytes(&candidates);
        if self.used_bytes - reclaimable + bytes > self.budget_bytes {
            // Evicting every stale entry still wouldn't make room: keep them
            // rather than throwing away useful residents for nothing.
            return false;
        }
        for (_, k) in candidates {
            if self.used_bytes + bytes <= self.budget_bytes {
                break;
            }
            if let Some(e) = self.entries.remove(&k) {
                self.used_bytes -= e.bytes;
                self.evictions += 1;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn up(v: u32) -> impl FnOnce() -> Result<u32, ()> {
        move || Ok(v)
    }

    #[test]
    fn test_weight_key_content_addressed() {
        let a: Vec<f32> = (0..10_000).map(|i| i as f32 * 0.5).collect();
        let b = a.clone(); // different address, same content
        assert_eq!(weight_key(&a), weight_key(&b));
        let mut c = a.clone();
        c[9_999] += 1.0; // tail is always hashed
        assert_ne!(weight_key(&a), weight_key(&c));
        assert_ne!(weight_key(&a[..9_000]), weight_key(&a));
        assert_eq!(weight_key(&[]), weight_key(&[]));
    }

    #[test]
    fn test_hit_and_miss() {
        let mut c: WeightCache<u32> = WeightCache::new(100);
        c.begin_op();
        assert_eq!(c.ensure((1, 1), 40, up(1)), Ok(true));
        assert_eq!(
            c.ensure((1, 1), 40, || -> Result<u32, ()> { panic!("re-upload") }),
            Ok(true)
        );
        assert_eq!(c.get(&(1, 1)), Some(&1));
        assert_eq!(c.used_bytes(), 40);
    }

    #[test]
    fn test_too_big_is_rejected() {
        let mut c: WeightCache<u32> = WeightCache::new(100);
        c.begin_op();
        assert_eq!(c.ensure((1, 1), 101, up(1)), Ok(false));
        assert_eq!(c.len(), 0);
    }

    #[test]
    fn test_full_cache_does_not_thrash_on_cyclic_scan() {
        // 4 tensors of 40 bytes, budget fits 2. A cyclic scan must keep the
        // first two resident instead of evicting on every miss.
        let mut c: WeightCache<u32> = WeightCache::new(80);
        for _pass in 0..5 {
            for t in 0..4u64 {
                c.begin_op();
                let hit = c.ensure((1, t), 40, up(t as u32)).unwrap();
                assert_eq!(hit, t < 2, "tensor {t}");
            }
        }
    }

    #[test]
    fn test_stale_entries_get_evicted() {
        let mut c: WeightCache<u32> = WeightCache::new(80);
        c.begin_op();
        c.ensure((1, 0), 40, up(0)).unwrap();
        c.ensure((1, 1), 40, up(1)).unwrap();
        // Work set changes to tensors 2 and 3 (e.g. a new model was loaded).
        let mut admitted = false;
        for _ in 0..50 {
            c.begin_op();
            c.ensure((1, 2), 40, up(2)).unwrap();
            c.begin_op();
            admitted |= c.ensure((1, 3), 40, up(3)).unwrap();
        }
        assert!(admitted);
        assert!(c.get(&(1, 2)).is_some() && c.get(&(1, 3)).is_some());
        assert!(c.get(&(1, 0)).is_none() && c.get(&(1, 1)).is_none());
        assert_eq!(c.used_bytes(), 80);
    }

    #[test]
    fn test_can_admit_is_a_dry_run_that_counts_stale_entries() {
        let mut c: WeightCache<u32> = WeightCache::new(100);
        c.begin_op();
        c.ensure((1, 0), 60, up(0)).unwrap();
        assert!(c.can_admit(40));
        assert!(!c.can_admit(41), "only 40 bytes free, nothing stale");
        assert!(!c.can_admit(101));
        // Make entry 0 stale: many passes over another (too big) tensor.
        for _ in 0..20 {
            c.begin_op();
            c.ensure((2, 0), 1000, up(9)).unwrap();
        }
        c.begin_op();
        assert!(c.can_admit(100), "the stale entry can be evicted");
        assert!(c.contains(&(1, 0)), "can_admit evicts nothing");
        assert_eq!(c.used_bytes(), 60);
    }

    #[test]
    fn test_same_op_entries_are_pinned() {
        let mut c: WeightCache<u32> = WeightCache::new(80);
        c.begin_op();
        c.ensure((1, 0), 40, up(0)).unwrap();
        // Age entry 0 far past the stale threshold, but touch it in this op.
        for i in 0..100 {
            c.begin_op();
            c.ensure((2, i), 1000, up(9)).unwrap(); // too big, only ticks
        }
        c.begin_op();
        assert!(c.ensure((1, 0), 40, up(0)).unwrap());
        assert!(c.ensure((1, 1), 40, up(1)).unwrap());
        // Same op: 0 and 1 are pinned, so 2 can't evict either of them.
        assert!(!c.ensure((1, 2), 40, up(2)).unwrap());
        assert!(c.get(&(1, 0)).is_some() && c.get(&(1, 1)).is_some());
    }
}
