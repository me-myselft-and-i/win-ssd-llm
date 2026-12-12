//! The parts of Qwen3.8-Flash-Next (`general.architecture = qwen4exp`) that
//! Qwen3-Next does not have. The rest of the model (Gated DeltaNet, gated
//! attention, the mixture of experts) is shared and lives in `qwen3next`.
//!
//! - Hyper-connections: the residual is `count` parallel copies ("streams")
//!   of the hidden state instead of one. Before each block a learned gate
//!   blends the normalized streams into the block's input, and the block's
//!   output is added back to every stream with its own weight. A final blend
//!   takes the place of the output norm.
//! - PLE n-gram embeddings: on one layer, each token's last 2..n tokens are
//!   hashed into rows of a large table (the second GGUF file); the rows are
//!   gated by the streams and added to them through a short dilated
//!   convolution.
//! - QSA sparse attention: once a token's context outgrows `top_k` tokens,
//!   it attends only to the `top_k` tokens of the blocks a small indexer
//!   ranks highest, plus its own incomplete block (see [`Indexer`]).
//!
//! Follows llama.cpp's `src/models/qwen4exp.cpp` and Hugging Face's
//! `modular_qwen4_exp.py`. The converter folds the `1 + w` of the RMSNorm
//! gains into the stored weights, so gains are applied as they are.

use super::qmatmul::{matmul_many, QMat};
use super::qwen3next::{rms_norm, rope_neox, sigmoid, silu, take2};
use crate::metal::compute::dot_f32_lanes as dot;
use crate::model::dequant::dequantize_into;
use anyhow::{ensure, Result};
use rayon::prelude::*;

/// The shape of QSA's token indexer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexerShape {
    pub n_head: usize,
    pub head_dim: usize,
    /// Tokens a query attends to beyond its own incomplete block.
    pub top_k: usize,
    /// Consecutive tokens pooled into one block (the compress ratio).
    pub block: usize,
}

/// QSA's token indexer on one full-attention layer. Tokens are grouped
/// into blocks of `block` in order. Each complete block gets one key: the
/// mean of its tokens' raw indexer keys, RMS-normalized and rotated to the
/// block's first position. A query (`n_head` heads, normalized and rotated
/// to its own position) scores a block as Σ_heads relu(q·k) / √head_dim,
/// and attends to the tokens of its `top_k / block` best visible blocks and
/// to the tokens of its own incomplete block. A query with at most that
/// many visible blocks attends to everything, as dense attention does.
///
/// Follows llama.cpp's `build_qsa_sel` and Hugging Face's
/// `Qwen4ExpTextQSAIndexer`.
pub(super) struct Indexer<'a> {
    /// `n_embd → n_head·head_dim`.
    pub q_proj: QMat<'a>,
    /// `n_embd → head_dim`.
    pub k_proj: QMat<'a>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

/// An attention layer's indexer keys: one raw key per token, and the pooled
/// key of each complete block, computed the first time it is needed.
#[derive(Clone, Default)]
pub struct IndexState {
    raw: Vec<f32>,
    pooled: Vec<f32>,
}

impl IndexState {
    /// Number of floats held.
    pub fn len(&self) -> usize {
        self.raw.len() + self.pooled.len()
    }
}

/// RoPE settings shared with the attention: rotated dimensions and base.
#[derive(Clone, Copy)]
pub(super) struct Rope {
    pub dims: usize,
    pub theta: f32,
}

impl Indexer<'_> {
    /// Record the raw keys of `n` tokens at positions `pos..` (their inputs
    /// `h`, n × n_embd) and return, for each, the positions it attends to,
    /// in increasing order; `None` when every one of them attends to all
    /// earlier positions.
    pub fn select(
        &self,
        s: IndexerShape,
        rope: Rope,
        eps: f32,
        h: &[f32],
        n: usize,
        pos: usize,
        st: &mut IndexState,
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let hd = s.head_dim;
        ensure!(
            st.raw.len() == pos * hd,
            "indexer keys out of step with the position"
        );
        st.raw
            .extend(matmul_many(&[(self.k_proj, h, n)])?.remove(0));

        let max_blocks = s.top_k / s.block;
        let visible = |t: usize| (pos + t + 1) / s.block;
        if n == 0 || visible(n - 1) <= max_blocks {
            return Ok(None);
        }

        // Pool the blocks completed since the last time.
        for b in st.pooled.len() / hd..visible(n - 1) {
            let mut k = vec![0.0f32; hd];
            for raw in st.raw[b * s.block * hd..][..s.block * hd].chunks_exact(hd) {
                for (k, &r) in k.iter_mut().zip(raw) {
                    *k += r;
                }
            }
            k.iter_mut().for_each(|k| *k /= s.block as f32);
            rms_norm(&mut k, &self.k_norm, eps);
            rope_neox(&mut k, rope.dims, b * s.block, rope.theta);
            st.pooled.extend(k);
        }

        let mut q = matmul_many(&[(self.q_proj, h, n)])?.remove(0);
        for (t, q) in q.chunks_exact_mut(s.n_head * hd).enumerate() {
            for head in q.chunks_exact_mut(hd) {
                rms_norm(head, &self.q_norm, eps);
                rope_neox(head, rope.dims, pos + t, rope.theta);
            }
        }
        let pooled = &st.pooled;
        let scale = 1.0 / (hd as f32).sqrt();
        let sel = (0..n)
            .into_par_iter()
            .map(|t| {
                let (p, nb) = (pos + t, visible(t));
                if nb <= max_blocks {
                    return (0..=p).collect();
                }
                let q = &q[t * s.n_head * hd..][..s.n_head * hd];
                let scores: Vec<f32> = pooled[..nb * hd]
                    .chunks_exact(hd)
                    .map(|k| {
                        q.chunks_exact(hd)
                            .map(|qh| dot(qh, k).max(0.0))
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let mut top: Vec<usize> = (0..nb).collect();
                top.select_nth_unstable_by(max_blocks - 1, |&a, &b| {
                    scores[b].total_cmp(&scores[a])
                });
                top.truncate(max_blocks);
                top.sort_unstable();
                let mut ps = Vec::with_capacity(max_blocks * s.block + s.block);
                for b in top {
                    ps.extend(b * s.block..(b + 1) * s.block);
                }
                ps.extend(nb * s.block..=p);
                ps
            })
            .collect();
        Ok(Some(sel))
    }
}

/// One hyper-connection module: blends the streams into a block input and
/// gives the weights for adding the block's output back to each stream.
pub(super) struct HyperMix<'a> {
    /// RMSNorm gains per stream, stream-major (`count × n_embd`).
    pub norm: Vec<f32>,
    /// `count·n_embd → low_rank`.
    pub down: QMat<'a>,
    /// `low_rank → count·n_embd`: the per-value gates of the blend.
    pub up: QMat<'a>,
    /// `count·n_embd → count`: the stream weights of the output. Absent for
    /// the final blend before the output projection.
    pub inject: Option<QMat<'a>>,
}

/// Shape of the hyper-connection residual.
#[derive(Debug, Clone, Copy)]
pub(super) struct Streams {
    pub count: usize,
    pub n_embd: usize,
    pub eps: f32,
}

impl Streams {
    pub fn width(&self) -> usize {
        self.count * self.n_embd
    }

    /// The residual at the start: `count` copies of each token's embedding.
    pub fn expand(&self, x: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(x.len() * self.count);
        for tok in x.chunks_exact(self.n_embd) {
            for _ in 0..self.count {
                out.extend_from_slice(tok);
            }
        }
        out
    }

    /// RMSNorm of each stream on its own, with stream-major gains `w`.
    fn norm(&self, x: &mut [f32], w: &[f32]) {
        for tok in x.chunks_exact_mut(self.width()) {
            for (s, g) in tok
                .chunks_exact_mut(self.n_embd)
                .zip(w.chunks_exact(self.n_embd))
            {
                rms_norm(s, g, self.eps);
            }
        }
    }

    /// Blend the streams of `n` tokens (`x`: n × width). Returns the block
    /// inputs (n × n_embd) and, when the module has them, the output weights
    /// (n × count).
    pub fn mix(&self, m: &HyperMix, x: &[f32], n: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let (count, e, w) = (self.count, self.n_embd, self.width());
        ensure!(
            x.len() == n * w,
            "hyper-connection input has the wrong size"
        );
        let mut xn = x.to_vec();
        self.norm(&mut xn, &m.norm);
        let scale = 1.0 / count as f32;

        let mut jobs = vec![(m.down, xn.as_slice(), n)];
        if let Some(inject) = m.inject {
            jobs.push((inject, xn.as_slice(), n));
        }
        let mut outs = matmul_many(&jobs)?.into_iter();
        let mut lo = outs.next().expect("down projection");
        lo.iter_mut().for_each(|v| *v = silu(*v * scale));
        let gate = matmul_many(&[(m.up, &lo, n)])?.remove(0);

        let mut h = vec![0.0f32; n * e];
        for ((h, xn), gate) in h
            .chunks_exact_mut(e)
            .zip(xn.chunks_exact(w))
            .zip(gate.chunks_exact(w))
        {
            for (xs, gs) in xn.chunks_exact(e).zip(gate.chunks_exact(e)) {
                for ((h, &x), &g) in h.iter_mut().zip(xs).zip(gs) {
                    *h += x * sigmoid(g);
                }
            }
            h.iter_mut().for_each(|v| *v *= scale);
        }
        // Centred on 1: a zero injection is a plain residual add.
        let inject = outs
            .next()
            .map(|v| v.iter().map(|&v| 2.0 * sigmoid(v * scale)).collect())
            .unwrap_or_default();
        Ok((h, inject))
    }

    /// Add each token's block output (n × n_embd) to its streams, weighted
    /// per stream by `inject` (n × count).
    pub fn combine(&self, x: &mut [f32], out: &[f32], inject: &[f32]) {
        let (count, e) = (self.count, self.n_embd);
        for ((x, out), w) in x
            .chunks_exact_mut(self.width())
            .zip(out.chunks_exact(e))
            .zip(inject.chunks_exact(count))
        {
            for (xs, &w) in x.chunks_exact_mut(e).zip(w) {
                for (x, &o) in xs.iter_mut().zip(out) {
                    *x += w * o;
                }
            }
        }
    }
}

/// The hash that maps a token and its predecessors to n-gram table rows.
#[derive(Debug, Clone)]
pub struct NgramHash {
    /// Longest n-gram (3: bigrams and trigrams are hashed).
    pub ngram: usize,
    pub heads_per_ngram: usize,
    /// Ends a document: no n-gram reaches back across it.
    pub eos: u32,
    /// One odd multiplier per position in the n-gram.
    pub multipliers: Vec<u64>,
    /// Where each head's rows start in the table, and how many it has.
    pub offsets: Vec<u64>,
    pub vocab_sizes: Vec<u64>,
}

impl NgramHash {
    pub fn n_heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Table rows for `token`, one per head, given the tokens before it
    /// (`prev`, oldest first, at least `ngram - 1` of them). A predecessor
    /// that is EOS, and everything before it, reads as EOS; the token's own
    /// EOS does not cut its context.
    pub fn rows(&self, token: u32, prev: &[u32]) -> Vec<u64> {
        let mut ctx = Vec::with_capacity(self.ngram);
        ctx.push(token as u64);
        let mut cut = false;
        for s in 1..self.ngram {
            let t = prev[prev.len() - s];
            cut = cut || t == self.eos;
            ctx.push(if cut { self.eos } else { t } as u64);
        }
        let mut rows = Vec::with_capacity(self.n_heads());
        for n in 2..=self.ngram {
            let mixed = (1..n).fold(ctx[0].wrapping_mul(self.multipliers[0]), |acc, j| {
                acc ^ ctx[j].wrapping_mul(self.multipliers[j])
            });
            for g in 0..self.heads_per_ngram {
                let h = (n - 2) * self.heads_per_ngram + g;
                rows.push(mixed % self.vocab_sizes[h] + self.offsets[h]);
            }
        }
        rows
    }
}

/// The PLE module of one layer.
pub(super) struct Ple<'a> {
    pub hash: NgramHash,
    /// The n-gram table, one row of `head_dim` values per hashed n-gram.
    pub table: QMat<'a>,
    /// `n_heads·head_dim → count·n_embd`.
    pub key: QMat<'a>,
    /// `n_heads·head_dim → n_embd`.
    pub value: QMat<'a>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// Depthwise conv weights, `kernel` per channel, oldest tap first.
    pub conv: Vec<f32>,
    pub kernel: usize,
}

/// The per-sequence state of the PLE module.
#[derive(Clone, Debug)]
pub(super) struct PleState {
    /// The last `ngram - 1` tokens, oldest first (EOS before the start).
    pub prev: Vec<u32>,
    /// The conv's past inputs, oldest first: `history() × count·n_embd`.
    pub conv: Vec<f32>,
}

impl Ple<'_> {
    /// Past conv inputs the module keeps: the taps reach back
    /// `(kernel - 1) · ngram` tokens.
    pub fn history(&self) -> usize {
        (self.kernel - 1) * self.hash.ngram
    }

    pub fn new_state(&self, width: usize) -> PleState {
        PleState {
            prev: vec![self.hash.eos; self.hash.ngram - 1],
            conv: vec![0.0; self.history() * width],
        }
    }

    /// Add the n-gram features of `tokens` to their streams (`x`: n × width).
    pub fn apply(
        &self,
        sh: &Streams,
        x: &mut [f32],
        tokens: &[u32],
        state: &mut PleState,
    ) -> Result<()> {
        let (n, e, w) = (tokens.len(), sh.n_embd, sh.width());
        let hd = self.table.cols;
        let dim = self.hash.n_heads() * hd;
        let rb = self.table.row_bytes();

        let mut emb = vec![0.0f32; n * dim];
        for (&tok, emb) in tokens.iter().zip(emb.chunks_exact_mut(dim)) {
            let rows = self.hash.rows(tok, &state.prev);
            state.prev.remove(0);
            state.prev.push(tok);
            for (&r, out) in rows.iter().zip(emb.chunks_exact_mut(hd)) {
                let r = r as usize;
                ensure!(r < self.table.rows, "n-gram row {r} is outside the table");
                dequantize_into(&self.table.data[r * rb..][..rb], self.table.dtype, out)?;
            }
        }
        let [mut key, value] = take2(matmul_many(&[(self.key, &emb, n), (self.value, &emb, n)])?);
        sh.norm(&mut key, &self.norm_key);
        let mut query = x.to_vec();
        sh.norm(&mut query, &self.norm_query);

        let hist = self.history();
        let k = self.kernel;
        let dil = self.hash.ngram;
        let inv_sqrt_e = 1.0 / (e as f32).sqrt();
        for t in 0..n {
            let (key, query, value) = (
                &key[t * w..][..w],
                &query[t * w..][..w],
                &value[t * e..][..e],
            );
            // Each stream gates the shared value by how well its key matches.
            let mut gated = vec![0.0f32; w];
            for s in 0..sh.count {
                let score = dot(&key[s * e..][..e], &query[s * e..][..e]) * inv_sqrt_e;
                let sign = if score > 0.0 {
                    1.0
                } else if score < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let g = sigmoid(sign * score.abs().max(1e-6).sqrt());
                for (o, &v) in gated[s * e..][..e].iter_mut().zip(value) {
                    *o = g * v;
                }
            }
            let mut normed = gated.clone();
            sh.norm(&mut normed, &self.norm_conv);

            // Depthwise causal conv over every ngram-th past input, with SiLU.
            let x = &mut x[t * w..][..w];
            for c in 0..w {
                let wc = &self.conv[c * k..][..k];
                let mut acc = wc[k - 1] * normed[c];
                for (tap, &wt) in wc[..k - 1].iter().enumerate() {
                    let back = (k - 1 - tap) * dil;
                    acc += wt * state.conv[(hist - back) * w + c];
                }
                x[c] += gated[c] + silu(acc);
            }
            if hist > 0 {
                state.conv.copy_within(w.., 0);
                state.conv[(hist - 1) * w..].copy_from_slice(&normed);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::gguf::GgmlType;

    fn values(n: usize, seed: u64) -> Vec<f32> {
        (0..n as u64)
            .map(|i| {
                let h = (i.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed)
                    .rotate_left(23)
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                (h >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// An F32 matrix of `rows × cols` (row-major) borrowing `bytes`.
    fn f32_mat(bytes: &[u8], rows: usize, cols: usize) -> QMat<'_> {
        QMat {
            data: bytes,
            dtype: GgmlType::F32,
            rows,
            cols,
        }
    }

    fn to_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
        w.chunks_exact(x.len())
            .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }

    /// RMSNorm of each `group` values with gains `g`, written out plainly.
    fn grouped_norm(x: &[f32], g: &[f32], group: usize, eps: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(x.len());
        for (xs, gs) in x.chunks_exact(group).zip(g.chunks_exact(group)) {
            let ms = xs.iter().map(|v| v * v).sum::<f32>() / group as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            out.extend(xs.iter().zip(gs).map(|(v, g)| v * inv * g));
        }
        out
    }

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-4 * (1.0 + w.abs()),
                "at {i}: {g} vs {w}"
            );
        }
    }

    /// Hugging Face's `apply_rotary_pos_emb` (rotate_half over the first
    /// `dims` values), written out plainly.
    fn rotate(x: &[f32], dims: usize, pos: usize, theta: f32) -> Vec<f32> {
        let half = dims / 2;
        let mut out = x.to_vec();
        for i in 0..half {
            let angle = pos as f64 * (theta as f64).powf(-2.0 * i as f64 / dims as f64);
            let (sin, cos) = (angle.sin() as f32, angle.cos() as f32);
            out[i] = x[i] * cos - x[i + half] * sin;
            out[i + half] = x[i + half] * cos + x[i] * sin;
        }
        out
    }

    /// The tokens QSA lets token `p` attend to, computed from scratch from
    /// the inputs `h` of tokens 0..=p as Hugging Face's indexer does.
    #[allow(clippy::too_many_arguments)]
    fn reference_selection(
        s: IndexerShape,
        rope: Rope,
        wq: &[f32],
        wk: &[f32],
        q_norm: &[f32],
        k_norm: &[f32],
        h: &[f32],
        e: usize,
        p: usize,
    ) -> Vec<usize> {
        let (hd, eps) = (s.head_dim, 1e-6);
        let nb = (p + 1) / s.block;
        let max_blocks = s.top_k / s.block;
        if nb <= max_blocks {
            return (0..=p).collect();
        }
        let raw: Vec<Vec<f32>> = (0..=p).map(|i| matvec(wk, &h[i * e..][..e])).collect();
        let keys: Vec<Vec<f32>> = (0..nb)
            .map(|b| {
                let mean: Vec<f32> = (0..hd)
                    .map(|d| {
                        (0..s.block).map(|j| raw[b * s.block + j][d]).sum::<f32>() / s.block as f32
                    })
                    .collect();
                let normed = grouped_norm(&mean, k_norm, hd, eps);
                rotate(&normed, rope.dims, b * s.block, rope.theta)
            })
            .collect();
        let q = matvec(wq, &h[p * e..][..e]);
        let heads: Vec<Vec<f32>> = q
            .chunks_exact(hd)
            .map(|qh| rotate(&grouped_norm(qh, q_norm, hd, eps), rope.dims, p, rope.theta))
            .collect();
        let score = |k: &[f32]| {
            heads
                .iter()
                .map(|qh| qh.iter().zip(k).map(|(a, b)| a * b).sum::<f32>().max(0.0))
                .sum::<f32>()
                / (hd as f32).sqrt()
        };
        let mut ranked: Vec<usize> = (0..nb).collect();
        ranked.sort_by(|&a, &b| score(&keys[b]).total_cmp(&score(&keys[a])));
        let mut picked: Vec<usize> = ranked[..max_blocks]
            .iter()
            .flat_map(|&b| b * s.block..(b + 1) * s.block)
            .collect();
        picked.extend(nb * s.block..=p);
        picked.sort_unstable();
        picked
    }

    /// `Indexer::select`, fed in uneven chunks, against the selection
    /// recomputed from scratch for every token.
    #[test]
    fn test_indexer_selection_matches_reference() {
        let s = IndexerShape {
            n_head: 3,
            head_dim: 8,
            top_k: 6,
            block: 3,
        };
        let rope = Rope {
            dims: 4,
            theta: 10000.0,
        };
        let (e, n_tok) = (12, 23);
        let wq = values(s.n_head * s.head_dim * e, 1);
        let wk = values(s.head_dim * e, 2);
        let q_norm: Vec<f32> = values(s.head_dim, 3)
            .iter()
            .map(|v| 1.0 + 0.3 * v)
            .collect();
        let k_norm: Vec<f32> = values(s.head_dim, 4)
            .iter()
            .map(|v| 1.0 + 0.3 * v)
            .collect();
        let h = values(n_tok * e, 5);
        let (bq, bk) = (to_bytes(&wq), to_bytes(&wk));
        let ix = Indexer {
            q_proj: f32_mat(&bq, s.n_head * s.head_dim, e),
            k_proj: f32_mat(&bk, s.head_dim, e),
            q_norm: q_norm.clone(),
            k_norm: k_norm.clone(),
        };

        let mut st = IndexState::default();
        let mut pos = 0;
        let mut sparse = 0;
        for n in [4, 1, 7, 1, 1, 9] {
            let got = ix
                .select(s, rope, 1e-6, &h[pos * e..(pos + n) * e], n, pos, &mut st)
                .unwrap();
            for t in 0..n {
                let p = pos + t;
                let want = reference_selection(s, rope, &wq, &wk, &q_norm, &k_norm, &h, e, p);
                let got_t: Vec<usize> = match &got {
                    Some(sel) => sel[t].clone(),
                    None => (0..=p).collect(),
                };
                assert_eq!(got_t, want, "token {p}");
                if want.len() < p + 1 {
                    sparse += 1;
                    // The budget plus the token's own incomplete block.
                    // always including that incomplete block. A token that
                    // completes a block has none: its block competes with
                    // the others, as in llama.cpp's QSA.
                    assert_eq!(want.len(), s.top_k + (p + 1) % s.block);
                    let tail = (p + 1) / s.block * s.block;
                    assert!((tail..=p).all(|i| want.contains(&i)));
                }
            }
            pos += n;
        }
        assert_eq!(pos, n_tok);
        assert!(sparse > 10, "only {sparse} tokens had a selection");
        assert_eq!(st.raw.len(), n_tok * s.head_dim);
    }

    /// `Streams::mix` and `combine` against Hugging Face's
    /// `Qwen4ExpTextGatedResidual` written out for one token.
    #[test]
    fn test_hyper_mix_matches_reference() {
        let sh = Streams {
            count: 3,
            n_embd: 8,
            eps: 1e-6,
        };
        let (w, rank) = (sh.width(), 4);
        let norm: Vec<f32> = values(w, 1).iter().map(|v| 1.0 + 0.3 * v).collect();
        let (down, up, inject) = (values(rank * w, 2), values(w * rank, 3), values(3 * w, 4));
        let (db, ub, ib) = (to_bytes(&down), to_bytes(&up), to_bytes(&inject));
        let m = HyperMix {
            norm: norm.clone(),
            down: f32_mat(&db, rank, w),
            up: f32_mat(&ub, w, rank),
            inject: Some(f32_mat(&ib, 3, w)),
        };
        let x: Vec<f32> = values(2 * w, 5).iter().map(|v| 3.0 * v).collect();
        let (h, inj) = sh.mix(&m, &x, 2).unwrap();

        for t in 0..2 {
            let xt = &x[t * w..][..w];
            // hyper_input_normed = hc_norm(hyper_input)
            let xn = grouped_norm(xt, &norm, 8, 1e-6);
            // input_mix_weight = sigmoid(up(silu(down(xn) / hc)))
            let lo: Vec<f32> = matvec(&down, &xn).iter().map(|&v| silu(v / 3.0)).collect();
            let mixw: Vec<f32> = matvec(&up, &lo).iter().map(|&v| sigmoid(v)).collect();
            // mixed_input = (input_mix_weight * xn).mean over the streams
            let want: Vec<f32> = (0..8)
                .map(|i| (0..3).map(|s| mixw[s * 8 + i] * xn[s * 8 + i]).sum::<f32>() / 3.0)
                .collect();
            assert_close(&h[t * 8..][..8], &want);
            // injection_weights = 2 * sigmoid(inject(xn) / hc)
            let want_inj: Vec<f32> = matvec(&inject, &xn)
                .iter()
                .map(|&v| 2.0 * sigmoid(v / 3.0))
                .collect();
            assert_close(&inj[t * 3..][..3], &want_inj);
        }

        // hidden = hyper_input + (block_out ⊗ injection_weights).flatten()
        let out = values(16, 6);
        let mut y = x.clone();
        sh.combine(&mut y, &out, &inj);
        for t in 0..2 {
            for s in 0..3 {
                for i in 0..8 {
                    let at = t * w + s * 8 + i;
                    let want = x[at] + out[t * 8 + i] * inj[t * 3 + s];
                    assert!((y[at] - want).abs() < 1e-5);
                }
            }
        }
    }

    /// `Ple::apply`, run token by token with its conv history, against the
    /// Hugging Face `Qwen4ExpTextPLELayer` over the whole sequence at once:
    /// a dilated depthwise causal conv with zero padding at the start.
    #[test]
    fn test_ple_matches_whole_sequence_reference() {
        let sh = Streams {
            count: 2,
            n_embd: 8,
            eps: 1e-6,
        };
        let (e, w) = (sh.n_embd, sh.width());
        let hash = NgramHash {
            ngram: 3,
            heads_per_ngram: 2,
            eos: 2,
            multipliers: vec![40503, 2654435761, 97],
            offsets: vec![0, 7, 18, 31],
            vocab_sizes: vec![7, 11, 13, 17],
        };
        let hd = 2; // 4 heads × 2 = 8 = embedding dim
        let kernel = 3;
        let table = values(48 * hd, 10);
        let (key, value) = (values(w * 8, 11), values(e * 8, 12));
        let gains = |seed| -> Vec<f32> { values(w, seed).iter().map(|v| 1.0 + 0.3 * v).collect() };
        let (nk, nq, nc) = (gains(13), gains(14), gains(15));
        let conv = values(w * kernel, 16);
        let (tb, kb, vb) = (to_bytes(&table), to_bytes(&key), to_bytes(&value));
        let ple = Ple {
            hash: hash.clone(),
            table: f32_mat(&tb, 48, hd),
            key: f32_mat(&kb, w, 8),
            value: f32_mat(&vb, e, 8),
            norm_key: nk.clone(),
            norm_query: nq.clone(),
            norm_conv: nc.clone(),
            conv: conv.clone(),
            kernel,
        };

        let tokens = [5u32, 9, 2, 14, 3, 3, 30, 1, 8, 2, 6];
        let n = tokens.len();
        let x0: Vec<f32> = values(n * w, 17).iter().map(|v| 2.0 * v).collect();

        // Reference over the whole sequence.
        let mut prev = vec![hash.eos; 2];
        let mut gated_all = Vec::new();
        let mut normed_all = Vec::new();
        for (t, &tok) in tokens.iter().enumerate() {
            let rows = hash.rows(tok, &prev);
            prev.remove(0);
            prev.push(tok);
            let emb: Vec<f32> = rows
                .iter()
                .flat_map(|&r| table[r as usize * hd..][..hd].to_vec())
                .collect();
            let k = grouped_norm(&matvec(&key, &emb), &nk, e, 1e-6);
            let v = matvec(&value, &emb);
            let q = grouped_norm(&x0[t * w..][..w], &nq, e, 1e-6);
            let mut gated = vec![0.0; w];
            for s in 0..2 {
                let g: f32 =
                    (0..e).map(|i| k[s * e + i] * q[s * e + i]).sum::<f32>() / (e as f32).sqrt();
                let g = g.signum() * g.abs().max(1e-6).sqrt();
                for i in 0..e {
                    gated[s * e + i] = sigmoid(g) * v[i];
                }
            }
            normed_all.push(grouped_norm(&gated, &nc, e, 1e-6));
            gated_all.push(gated);
        }
        let mut want = x0.clone();
        for t in 0..n {
            for c in 0..w {
                let mut acc = 0.0;
                for tap in 0..kernel {
                    let back = (kernel - 1 - tap) * hash.ngram;
                    if t >= back {
                        acc += conv[c * kernel + tap] * normed_all[t - back][c];
                    }
                }
                want[t * w + c] += gated_all[t][c] + silu(acc);
            }
        }

        // Streaming, split into chunks.
        for split in [1, 4, 7] {
            let mut x = x0.clone();
            let mut st = ple.new_state(w);
            let (a, b) = x.split_at_mut(split * w);
            ple.apply(&sh, a, &tokens[..split], &mut st).unwrap();
            ple.apply(&sh, b, &tokens[split..], &mut st).unwrap();
            assert_close(&x, &want);
        }
    }

    /// The constants of the Qwen3.8-Flash-Next GGUF.
    fn flash_next_hash() -> NgramHash {
        NgramHash {
            ngram: 3,
            heads_per_ngram: 8,
            eos: 248044,
            multipliers: vec![23703573157769, 20109073645365, 8052911324071],
            offsets: vec![
                0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
                160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114,
                300001275,
            ],
            vocab_sizes: vec![
                20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
            ],
        }
    }

    /// Rows for each token of `seq`, starting a sequence, as `Ple::apply` walks it.
    fn rows_along(h: &NgramHash, seq: &[u32]) -> Vec<Vec<u64>> {
        let mut prev = vec![h.eos; h.ngram - 1];
        seq.iter()
            .map(|&t| {
                let r = h.rows(t, &prev);
                prev.remove(0);
                prev.push(t);
                r
            })
            .collect()
    }

    #[test]
    fn test_ngram_rows_match_reference_hash() {
        // Expected rows from a plain-Python port of the Hugging Face
        // `Qwen4ExpTextNGramEmbedding` id computation (shift right ignoring
        // EOS, xor of token × multiplier, remainder per head, plus offset).
        let h = flash_next_hash();
        let got = rows_along(&h, &[9707, 11, 1879]);
        let want: [[u64; 16]; 3] = [
            [
                16410909, 39682429, 55103279, 60931720, 87006904, 116506179, 131512017, 152932897,
                169641436, 182022480, 209277433, 237891023, 256841529, 277007269, 290665954,
                300984276,
            ],
            [
                18158303, 36390029, 45652312, 70783524, 98191154, 114024957, 127804916, 159566246,
                175132467, 192583600, 217919476, 237199054, 259336807, 261799367, 289359313,
                307699687,
            ],
            [
                6380558, 26411572, 56460672, 78566983, 94693008, 106742196, 124822692, 148942556,
                164226950, 190352573, 210933682, 238908951, 242182004, 265475238, 299910982,
                312121804,
            ],
        ];
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.as_slice(), w.as_slice());
        }

        // EOS inside the sequence resets the n-grams after it.
        let eos = h.eos;
        let got = rows_along(&h, &[1, eos, 2, 3, eos]);
        let want: [[u64; 16]; 5] = [
            [
                16121432, 28938500, 59087997, 73487090, 81148277, 104500129, 120276032, 149373875,
                176283436, 184305849, 216528839, 231080079, 257961536, 266068568, 289043455,
                305959965,
            ],
            [
                2760535, 21194529, 54821219, 66837341, 96008662, 113339850, 120218497, 157703057,
                168406994, 185107469, 219451979, 237849981, 246295160, 275701920, 292384545,
                317399567,
            ],
            [
                557681, 34951092, 45888726, 61391243, 89998281, 113665401, 129914206, 159642585,
                174754477, 190524023, 208451907, 222160281, 242915276, 264896005, 285828740,
                312534661,
            ],
            [
                14605717, 24410875, 49313567, 72177428, 86060820, 104022010, 130963819, 146886202,
                165072300, 195686070, 213219648, 231243893, 250325810, 269767253, 296327789,
                309728713,
            ],
            [
                1040936, 20493796, 54629949, 79359381, 85142054, 114677089, 129861487, 151753631,
                160770146, 187379937, 207108329, 229509886, 243927029, 279402641, 291463027,
                313528485,
            ],
        ];
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.as_slice(), w.as_slice());
        }
    }

    #[test]
    fn test_ngram_rows_cut_at_eos() {
        let h = flash_next_hash();
        let eos = h.eos;
        // A predecessor EOS hides everything before it.
        assert_eq!(h.rows(5, &[7, eos]), h.rows(5, &[eos, eos]));
        assert_eq!(h.rows(5, &[eos, 9]), h.rows(5, &[eos, 9]));
        assert_ne!(h.rows(5, &[7, 9]), h.rows(5, &[eos, 9]));
        // Bigram heads only see the last predecessor.
        assert_eq!(h.rows(5, &[7, 9])[..8], h.rows(5, &[8, 9])[..8]);
        assert_ne!(h.rows(5, &[7, 9])[8..], h.rows(5, &[8, 9])[8..]);
    }
}
