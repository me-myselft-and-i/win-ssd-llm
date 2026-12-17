//! Which GPU each layer of a model runs on.
//!
//! Layers are placed in order and the GPUs are used in order, so every GPU
//! holds one run of consecutive layers: a token crosses from one GPU to the
//! next (through RAM) once per GPU, not once per layer. That matters most
//! for a GPU on a slow link, such as Thunderbolt.

use std::ops::Range;

/// Place layers on `n_gpus` GPUs, in order, until one fits nowhere. Returns
/// the GPU of each layer placed; the numbers never decrease.
///
/// `fits(gpu, layer)` tries to put a layer on a GPU. Layer `i` starts at
/// `preferred(i)` and moves on to the GPUs after it, then back to the ones
/// between it and the previous layer's. With `preferred` always 0, each GPU
/// is filled before the next one is used.
pub fn place_layers(
    n_layers: usize,
    n_gpus: usize,
    preferred: impl Fn(usize) -> usize,
    mut fits: impl FnMut(usize, usize) -> bool,
) -> Vec<usize> {
    let mut placed: Vec<usize> = Vec::new();
    for layer in 0..n_layers {
        let first = placed.last().copied().unwrap_or(0);
        let start = preferred(layer).clamp(first, n_gpus.max(first + 1) - 1);
        let gpu = (start..n_gpus)
            .chain((first..start).rev())
            .find(|&g| fits(g, layer));
        match gpu {
            Some(g) => placed.push(g),
            None => break,
        }
    }
    placed
}

/// Spread layers of the given sizes over GPUs in proportion to their free
/// space `room`: the preferred GPU of each layer. Used when whole layers
/// could not fill the GPUs but something planned later (kept experts) can.
pub fn spread(sizes: &[usize], room: &[usize]) -> Vec<usize> {
    let total: f64 = sizes.iter().map(|&s| s as f64).sum();
    let total_room: f64 = room.iter().map(|&r| r as f64).sum();
    let mut before = 0.0;
    sizes
        .iter()
        .map(|&s| {
            let middle = (before + s as f64 / 2.0) / total.max(1.0) * total_room;
            before += s as f64;
            let mut end = 0.0;
            room.iter()
                .position(|&r| {
                    end += r as f64;
                    middle < end
                })
                .unwrap_or(room.len().saturating_sub(1))
        })
        .collect()
}

/// The runs of consecutive layers on one GPU, as (GPU, layers).
pub fn runs(placed: &[usize]) -> Vec<(usize, Range<usize>)> {
    let mut at = 0;
    placed
        .chunk_by(|a, b| a == b)
        .map(|c| {
            let run = at..at + c.len();
            at = run.end;
            (c[0], run)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `fits` for GPUs with `room` units and layers of the given sizes.
    fn with_room<'a>(
        mut room: Vec<usize>,
        sizes: &'a [usize],
    ) -> impl FnMut(usize, usize) -> bool + 'a {
        move |g, l| {
            let ok = room[g] >= sizes[l];
            if ok {
                room[g] -= sizes[l];
            }
            ok
        }
    }

    #[test]
    fn test_each_gpu_is_filled_before_the_next() {
        let sizes = [2; 8];
        let p = place_layers(8, 2, |_| 0, with_room(vec![7, 6], &sizes));
        assert_eq!(p, [0, 0, 0, 1, 1, 1], "the last two layers fit nowhere");
        assert_eq!(runs(&p), [(0, 0..3), (1, 3..6)]);
    }

    #[test]
    fn test_one_gpu_and_no_gpu() {
        let sizes = [1; 4];
        assert_eq!(
            place_layers(4, 1, |_| 0, with_room(vec![3], &sizes)),
            [0, 0, 0]
        );
        assert!(place_layers(4, 0, |_| 0, |_, _| unreachable!()).is_empty());
        assert!(runs(&[]).is_empty());
    }

    /// A small layer after a big one must not go back to an earlier GPU.
    #[test]
    fn test_layers_never_go_back_to_an_earlier_gpu() {
        let sizes = [3, 3, 1, 3];
        let p = place_layers(4, 2, |_| 0, with_room(vec![4, 10], &sizes));
        assert_eq!(p, [0, 1, 1, 1]);
    }

    #[test]
    fn test_a_gpu_too_small_for_any_layer_is_skipped() {
        let sizes = [3, 3];
        let p = place_layers(2, 3, |_| 0, with_room(vec![1, 3, 3], &sizes));
        assert_eq!(p, [1, 2]);
    }

    #[test]
    fn test_spread_follows_free_space() {
        let want = spread(&[10; 8], &[300, 100]);
        assert_eq!(want, [0, 0, 0, 0, 0, 0, 1, 1]);
        let sizes = [1; 8];
        let p = place_layers(8, 2, |i| want[i], with_room(vec![30, 10], &sizes));
        assert_eq!(p, want);
        assert_eq!(spread(&[5, 5], &[0, 0]), [1, 1], "no room anywhere");
    }

    /// A layer that doesn't fit where it was spread to uses the free GPU
    /// before it rather than going to the CPU.
    #[test]
    fn test_preferred_gpu_full() {
        let sizes = [1; 4];
        let p = place_layers(4, 2, |i| i / 2, with_room(vec![4, 0], &sizes));
        assert_eq!(p, [0, 0, 0, 0]);
    }
}
