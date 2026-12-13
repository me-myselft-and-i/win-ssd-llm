//! Which of one MoE layer's experts to keep in VRAM.
//!
//! The router picks a few experts per token, and within a generation the
//! same ones come back often: on Qwen3-Coder-Next, a decayed usage count
//! that keeps the top 32 of 512 experts per layer resident caught about half
//! of all expert calls, against about 11% for a fixed set taken from another
//! prompt. A plain LRU caught slightly more but uploaded ten times as many
//! experts per token. So each layer keeps a score per expert that grows by
//! one each time it is picked and decays by [`DECAY`] per token, and an
//! expert replaces the lowest-scoring resident one only when it scores
//! clearly higher ([`MARGIN`]), at most [`MAX_SWAPS`] times per token.

/// Per-token decay of the usage scores.
pub const DECAY: f32 = 0.99;
/// How much higher (in picks) a newcomer must score than the resident it
/// replaces, so two experts with similar scores don't keep trading places.
pub const MARGIN: f32 = 0.5;
/// Most experts brought into VRAM per layer per generated token, which
/// bounds the upload traffic.
pub const MAX_SWAPS: usize = 1;
/// Most experts brought in per layer from a prompt, to warm the set.
pub const PROMPT_SWAPS: usize = 8;

/// A layer's usage scores and resident set.
pub struct HotExperts {
    /// Scores in units of `unit`: an expert picked once now has
    /// `score / unit == 1`. Decay is applied by growing `unit` instead of
    /// shrinking every score.
    score: Vec<f32>,
    unit: f32,
    resident: Vec<bool>,
    n_resident: usize,
    capacity: usize,
}

/// One change to the resident set: bring `admit` in, first evicting
/// `evict` if there is one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Swap {
    pub admit: usize,
    pub evict: Option<usize>,
}

impl HotExperts {
    /// No expert resident yet; at most `capacity` will be.
    pub fn new(n_expert: usize, capacity: usize) -> Self {
        Self {
            score: vec![0.0; n_expert],
            unit: 1.0,
            resident: vec![false; n_expert],
            n_resident: 0,
            capacity: capacity.min(n_expert),
        }
    }

    pub fn is_resident(&self, x: usize) -> bool {
        self.resident.get(x).copied().unwrap_or(false)
    }

    pub fn n_resident(&self) -> usize {
        self.n_resident
    }

    /// Record one token's chosen experts, decaying all older picks.
    pub fn record(&mut self, chosen: &[usize]) {
        self.unit /= DECAY;
        if self.unit > 1e20 {
            for s in &mut self.score {
                *s /= self.unit;
            }
            self.unit = 1.0;
        }
        for &x in chosen {
            if let Some(s) = self.score.get_mut(x) {
                *s += self.unit;
            }
        }
    }

    /// Up to `max` changes that would raise the resident set's score: each
    /// expert in `candidates` that isn't resident fills a free slot, or
    /// replaces the lowest-scoring resident expert if it beats it by
    /// [`MARGIN`]. Highest-scoring candidates go first. Nothing changes until
    /// the caller reports [`HotExperts::admitted`] and
    /// [`HotExperts::evicted`].
    pub fn plan(&self, candidates: &[usize], max: usize) -> Vec<Swap> {
        let mut cands: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|&x| x < self.score.len() && !self.resident[x])
            .collect();
        cands.sort_unstable_by(|a, b| self.score[*b].total_cmp(&self.score[*a]));
        cands.dedup();
        let mut taken = vec![false; self.score.len()];
        let mut free = self.capacity - self.n_resident;
        let mut swaps = Vec::new();
        for x in cands {
            if swaps.len() >= max {
                break;
            }
            if free > 0 {
                free -= 1;
                swaps.push(Swap {
                    admit: x,
                    evict: None,
                });
                continue;
            }
            let lowest = (0..self.score.len())
                .filter(|&r| self.resident[r] && !taken[r])
                .min_by(|a, b| self.score[*a].total_cmp(&self.score[*b]));
            match lowest {
                Some(r) if self.score[x] > self.score[r] + MARGIN * self.unit => {
                    taken[r] = true;
                    swaps.push(Swap {
                        admit: x,
                        evict: Some(r),
                    });
                }
                // Candidates are in descending score order: none of the
                // rest can beat it either.
                _ => break,
            }
        }
        swaps
    }

    /// `x` is now resident.
    pub fn admitted(&mut self, x: usize) {
        if !self.resident[x] && self.n_resident < self.capacity {
            self.resident[x] = true;
            self.n_resident += 1;
        }
    }

    /// `x` is no longer resident.
    pub fn evicted(&mut self, x: usize) {
        if self.resident[x] {
            self.resident[x] = false;
            self.n_resident -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(h: &mut HotExperts, swaps: &[Swap]) {
        for s in swaps {
            if let Some(e) = s.evict {
                h.evicted(e);
            }
            h.admitted(s.admit);
        }
    }

    #[test]
    fn test_fills_free_slots_up_to_capacity_and_max() {
        let mut h = HotExperts::new(8, 3);
        h.record(&[1, 2, 3, 4]);
        let swaps = h.plan(&[1, 2, 3, 4], 2);
        assert_eq!(swaps.len(), 2, "limited by max");
        assert!(swaps.iter().all(|s| s.evict.is_none()));
        apply(&mut h, &swaps);
        let swaps = h.plan(&[1, 2, 3, 4], 8);
        assert_eq!(swaps.len(), 1, "one free slot left");
        apply(&mut h, &swaps);
        assert_eq!(h.n_resident(), 3);
        // Full, and the remaining expert scores the same as the residents.
        assert!(h.plan(&[1, 2, 3, 4], 8).is_empty());
    }

    #[test]
    fn test_frequent_expert_replaces_the_coldest() {
        let mut h = HotExperts::new(8, 2);
        h.record(&[0, 1]);
        let swaps = h.plan(&[0, 1], 2);
        apply(&mut h, &swaps);
        assert!(h.is_resident(0) && h.is_resident(1));
        // Expert 5 is picked every token from now on, 0 keeps being picked,
        // 1 never again.
        for _ in 0..3 {
            h.record(&[0, 5]);
        }
        let swaps = h.plan(&[0, 5], 2);
        assert_eq!(
            swaps,
            vec![Swap {
                admit: 5,
                evict: Some(1)
            }]
        );
        apply(&mut h, &swaps);
        assert!(h.is_resident(0) && h.is_resident(5) && !h.is_resident(1));
    }

    #[test]
    fn test_margin_prevents_trading_places() {
        let mut h = HotExperts::new(4, 1);
        h.record(&[0]);
        let swaps = h.plan(&[0], 1);
        apply(&mut h, &swaps);
        // 1 is picked once now: its score (1) beats 0's decayed score
        // (0.99) by less than the margin.
        h.record(&[1]);
        assert!(h.plan(&[1], 1).is_empty());
    }

    #[test]
    fn test_old_picks_decay() {
        let mut h = HotExperts::new(4, 1);
        for _ in 0..10 {
            h.record(&[0]);
        }
        let swaps = h.plan(&[0], 1);
        apply(&mut h, &swaps);
        // Long after 0's last pick, two picks of 3 outweigh its ten.
        for _ in 0..400 {
            h.record(&[]);
        }
        h.record(&[3]);
        h.record(&[3]);
        assert_eq!(
            h.plan(&[3], 1),
            vec![Swap {
                admit: 3,
                evict: Some(0)
            }]
        );
    }

    #[test]
    fn test_unit_rescaling_keeps_order() {
        let mut h = HotExperts::new(3, 3);
        h.record(&[2]);
        // Enough tokens to force a rescale (0.99^-n > 1e20 at n ≈ 4600).
        for _ in 0..5000 {
            h.record(&[1]);
        }
        h.record(&[0, 0]);
        assert!(h.score[1] > h.score[0] && h.score[0] > h.score[2]);
        assert!(h.unit < 1e20);
    }
}
