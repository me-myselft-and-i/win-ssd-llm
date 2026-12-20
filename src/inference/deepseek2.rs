//! DeepSeek-V2 (`general.architecture = deepseek2`), e.g. DeepSeek-V2-Lite
//! and DeepSeek-Coder-V2-Lite, and the models that share its layers, such as
//! GLM-4.7-Flash. Follows llama.cpp's `src/models/deepseek2.cpp`.
//!
//! Layers are pre-norm, with multi-head latent attention (MLA): each token's
//! keys and values are projected from one small latent vector (`kv_rank`
//! values), and only the last `rope_dims` dimensions of a key, stored
//! separately and shared by all heads, are rotated. The first layers have a
//! dense feed-forward, the rest a mixture of experts with an always-on
//! shared expert (see [`crate::inference::experts`]).
//!
//! The cache keeps the latents instead of every head's keys and values: a
//! query is multiplied by its head's key projection once and then compared
//! with the latents directly, and the attention-weighted latent is projected
//! to values at the end. For GLM-4.7-Flash that is 576 values per token and
//! layer instead of 10240. Files store the key and value projections split
//! per head (`attn_k_b`, transposed, and `attn_v_b`) or, older ones, fused
//! (`attn_kv_b`).
//!
//! The model shares the Qwen3-Next path's state, sessions and server
//! support; see [`crate::inference::qwen3next::Model`].

use crate::cuda::GpuSlot;
use crate::inference::experts::{plan_hot_experts, Dense, Ffn, Moe, MoeSizes, Routing};
use crate::inference::glm4::{add_normed, embed, normed, rope, rope_freqs};
use crate::inference::qmatmul::{matmul_many, QMat};
use crate::inference::qwen3next::{
    gpu_prefix, place_output, print_gpu_split, project, rms_norm, softmax, LayerState, State,
    PREFILL_CHUNK,
};
use crate::inference::weights::Weights;
use crate::model::dequant::dequantize;
use crate::model::gguf::{GgmlType, GgufFile, MetadataValue};
use crate::model::qdot::dots_f32;
use crate::model::split_gguf::{SplitModel, TensorRef};
use crate::parallel::{par_items, par_rows_by};
use anyhow::{bail, ensure, Context, Result};

pub const ARCH: &str = "deepseek2";

/// YaRN context extension.
#[derive(Debug, Clone)]
pub struct Yarn {
    pub factor: f32,
    /// Context length the model was first trained with.
    pub orig_ctx: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    /// DeepSeek's `mscale_all_dim`; 0 when absent.
    pub log_mul: f32,
}

#[derive(Debug, Clone)]
pub struct Config {
    /// Layers run; the file may hold `nextn_predict_layers` more (for
    /// multi-token prediction), which are skipped as llama.cpp does.
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    /// Size of each head's keys: `key_dim - rope_dims` values projected from
    /// the latent, then `rope_dims` rotated ones.
    pub key_dim: usize,
    pub value_dim: usize,
    pub rope_dims: usize,
    pub rope_theta: f32,
    pub yarn: Option<Yarn>,
    /// Size of the latent behind the keys and values.
    pub kv_rank: usize,
    /// Width of the dense feed-forwards.
    pub n_ff: usize,
    /// Layers `0..n_dense_lead` have a dense feed-forward.
    pub n_dense_lead: usize,
    pub moe: MoeSizes,
    /// Sigmoid routing, rather than softmax.
    pub sigmoid: bool,
    pub expert_norm: bool,
    pub expert_scale: f32,
    pub eps: f32,
}

impl Config {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch = g.architecture();
        ensure!(arch == ARCH, "architecture {arch} is not {ARCH}");
        let get = |k: &str| g.metadata.get(&format!("{ARCH}.{k}"));
        let u = |k: &str| -> Result<usize> {
            get(k)
                .and_then(|v| v.as_u32())
                .map(|v| v as usize)
                .with_context(|| format!("GGUF metadata has no {ARCH}.{k}"))
        };
        let f = |k: &str| -> Result<f32> {
            get(k)
                .and_then(|v| v.as_f32())
                .with_context(|| format!("GGUF metadata has no {ARCH}.{k}"))
        };
        ensure!(
            u("expert_group_count").unwrap_or(1) <= 1,
            "grouped expert routing is not supported"
        );
        ensure!(
            f("attention.temperature_scale").unwrap_or(0.0) == 0.0,
            "{ARCH}.attention.temperature_scale is not supported"
        );
        let n_layer = u("block_count")?.saturating_sub(u("nextn_predict_layers").unwrap_or(0));
        // Files without `expert_gating_func` use softmax, except early ones
        // of GLM-4.7-Flash, told apart by size as llama.cpp does.
        let sigmoid = match u("expert_gating_func").unwrap_or(0) {
            0 => {
                let vocab = u("vocab_size").unwrap_or(0);
                matches!(n_layer, 47 | 48) && vocab == 154_880
            }
            1 => false,
            2 => true,
            x => bail!("{ARCH}.expert_gating_func {x} is not supported"),
        };
        let yarn = match get("rope.scaling.type").and_then(|v| v.as_string()) {
            None | Some("none") => None,
            Some("yarn") => {
                let factor = f("rope.scaling.factor")?;
                ensure!(factor > 0.0, "invalid YaRN factor {factor}");
                Some(Yarn {
                    factor,
                    orig_ctx: u("rope.scaling.original_context_length")
                        .or_else(|_| u("context_length"))? as f32,
                    beta_fast: f("rope.scaling.yarn_beta_fast").unwrap_or(32.0),
                    beta_slow: f("rope.scaling.yarn_beta_slow").unwrap_or(1.0),
                    // The converter stores 0.1 × mscale_all_dim.
                    log_mul: f("rope.scaling.yarn_log_multiplier").unwrap_or(0.0) / 0.1,
                })
            }
            Some(t) => bail!("RoPE scaling type {t} is not supported"),
        };
        // With split projections, `key_length` describes the latents and the
        // `_mla` keys the heads.
        let head = |k: &str| match u(&format!("attention.{k}_length_mla")) {
            Ok(d) if d > 0 => Ok(d),
            _ => u(&format!("attention.{k}_length")),
        };
        let cfg = Self {
            n_layer,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            key_dim: head("key")?,
            value_dim: head("value")?,
            rope_dims: u("rope.dimension_count")?,
            rope_theta: f("rope.freq_base").unwrap_or(10_000.0),
            yarn,
            kv_rank: u("attention.kv_lora_rank")?,
            n_ff: u("feed_forward_length")?,
            n_dense_lead: u("leading_dense_block_count").unwrap_or(0),
            moe: MoeSizes {
                n_expert: u("expert_count")?,
                n_used: u("expert_used_count")?,
                n_ff_exp: u("expert_feed_forward_length")?,
                n_shared: u("expert_shared_count")?,
            },
            sigmoid,
            expert_norm: get("expert_weights_norm")
                .and_then(|v| match v {
                    MetadataValue::Bool(b) => Some(*b),
                    v => v.as_u32().map(|v| v != 0),
                })
                .unwrap_or(false),
            expert_scale: f("expert_weights_scale")
                .ok()
                .filter(|&s| s != 0.0)
                .unwrap_or(1.0),
            eps: f("attention.layer_norm_rms_epsilon")?,
        };
        let c = &cfg;
        ensure!(
            c.n_layer > 0
                && c.n_embd > 0
                && c.n_head > 0
                && c.value_dim > 0
                && c.kv_rank > 0
                && c.rope_dims < c.key_dim
                && c.rope_dims.is_multiple_of(2)
                && c.n_ff > 0
                && c.moe.is_valid(),
            "inconsistent {ARCH} hyperparameters: {cfg:?}"
        );
        Ok(cfg)
    }

    /// Dimensions of a head's key that are not rotated.
    fn nope(&self) -> usize {
        self.key_dim - self.rope_dims
    }

    /// Values cached per token: the latent, then the rotated key part.
    fn cache_dim(&self) -> usize {
        self.kv_rank + self.rope_dims
    }

    /// The frequency of each rotated pair, the magnitude the rotated parts
    /// are scaled by, and the factor on the attention scores.
    fn rope(&self) -> (Vec<f64>, f32, f32) {
        let mut freqs = rope_freqs(self.rope_dims, self.rope_theta);
        let scale = 1.0 / (self.key_dim as f32).sqrt();
        let Some(y) = &self.yarn else {
            return (freqs, 1.0, scale);
        };
        // Fast pairs keep their frequency, slow ones are stretched by the
        // factor, with a ramp in between.
        let dims = self.rope_dims as f32;
        let corr = |rot: f32| {
            dims * (y.orig_ctx / (rot * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * self.rope_theta.ln())
        };
        let low = corr(y.beta_fast).floor().max(0.0);
        let high = corr(y.beta_slow).ceil().min(dims - 1.0);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f32 - low) / (high - low).max(0.001)).clamp(0.0, 1.0) as f64;
            *f *= (1.0 - ramp) + ramp / y.factor as f64;
        }
        // DeepSeek's mscale equals its mscale_all_dim, so the magnitude
        // cancels out; without the latter it is YaRN's usual one.
        let mscale = |m: f32| match y.factor > 1.0 {
            true => 0.1 * m * y.factor.ln() + 1.0,
            false => 1.0,
        };
        let magnitude = match y.log_mul == 0.0 {
            true => mscale(1.0),
            false => 1.0,
        };
        let m = magnitude * mscale(y.log_mul);
        (freqs, magnitude, scale * m * m)
    }
}

/// How a layer makes its queries.
enum Query<'a> {
    Direct(QMat<'a>),
    /// Through a latent of its own, with an RMS norm on it.
    Latent {
        a: QMat<'a>,
        norm: Vec<f32>,
        b: QMat<'a>,
    },
}

/// The heads' key projections, transposed: `kv_rank` rows of `nope` values
/// per head, taking a query to the latent space.
enum KeyProjection<'a> {
    Split(QMat<'a>),
    /// Transposed from a fused `attn_kv_b`, as f32 bytes.
    Owned(Vec<u8>),
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    query: Query<'a>,
    /// The latent and the rotated key part.
    kv_a: QMat<'a>,
    kv_norm: Vec<f32>,
    k_b: KeyProjection<'a>,
    /// Each head's `value_dim` rows of `kv_rank`.
    v_b: Vec<QMat<'a>>,
    wo: QMat<'a>,
    ffn_norm: Vec<f32>,
    ffn: Ffn<'a>,
    /// The GPU its projections run on (see [`gpu_prefix`]). The
    /// small per-head ones stay on the CPU.
    gpu: GpuSlot,
}

impl<'a> Layer<'a> {
    fn gpu_matrices(&self) -> Vec<QMat<'a>> {
        let mut ms = match &self.query {
            Query::Direct(q) => vec![*q],
            Query::Latent { a, b, .. } => vec![*a, *b],
        };
        ms.extend([self.kv_a, self.wo]);
        ms.extend(self.ffn.gpu_matrices());
        ms
    }
}

pub struct DeepSeek2<'a> {
    pub cfg: Config,
    embd: QMat<'a>,
    output: QMat<'a>,
    /// The GPU the output head runs on.
    output_gpu: GpuSlot,
    output_norm: Vec<f32>,
    layers: Vec<Layer<'a>>,
    freqs: Vec<f64>,
    rope_magnitude: f32,
    attn_scale: f32,
}

impl<'a> DeepSeek2<'a> {
    pub fn load(model: &'a SplitModel) -> Result<Self> {
        Self::build(Config::from_gguf(&model.gguf)?, |name| model.tensor(name))
    }

    fn build(cfg: Config, get: impl Fn(&str) -> Option<TensorRef<'a>>) -> Result<Self> {
        let c = &cfg;
        let w = Weights { get };
        let (e, heads, rank) = (c.n_embd, c.n_head, c.kv_rank);
        let vocab = w.tensor("token_embd.weight")?.dims.get(1).copied();
        let vocab = vocab.unwrap_or(0) as usize;
        let embd = w.mat("token_embd.weight", e, vocab)?;
        let output = if w.has("output.weight") {
            w.mat("output.weight", e, vocab)?
        } else {
            embd
        };

        let mut layers = Vec::with_capacity(c.n_layer);
        for il in 0..c.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            let mat = |s: &str, cols, rows| w.mat(&n(s), cols, rows);
            let vec = |s: &str, len| w.vec(&n(s), len);

            let query = if w.has(&n("attn_q.weight")) {
                Query::Direct(mat("attn_q.weight", e, heads * c.key_dim)?)
            } else {
                let dims = w.tensor(&n("attn_q_a.weight"))?.dims;
                let q_rank = dims.get(1).copied().unwrap_or(0) as usize;
                Query::Latent {
                    a: mat("attn_q_a.weight", e, q_rank)?,
                    norm: vec("attn_q_a_norm.weight", q_rank)?,
                    b: mat("attn_q_b.weight", q_rank, heads * c.key_dim)?,
                }
            };

            let (nope, dv) = (c.nope(), c.value_dim);
            let (k_b, v_b) = if w.has(&n("attn_k_b.weight")) {
                let v = mat("attn_v_b.weight", rank, heads * dv)?;
                (
                    KeyProjection::Split(mat("attn_k_b.weight", nope, heads * rank)?),
                    (0..heads).map(|h| v.rows(h * dv, dv)).collect(),
                )
            } else {
                // Each head's key rows, then its value rows.
                let kv = mat("attn_kv_b.weight", rank, heads * (nope + dv))?;
                let mut k = vec![0u8; 4 * heads * rank * nope];
                for (h, k) in k.chunks_exact_mut(4 * rank * nope).enumerate() {
                    let rows = kv.rows(h * (nope + dv), nope);
                    let rows = dequantize(rows.data, rows.dtype, nope * rank)?;
                    for (i, v) in rows.iter().enumerate() {
                        let at = (i % rank) * nope + i / rank;
                        k[4 * at..][..4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                (
                    KeyProjection::Owned(k),
                    (0..heads)
                        .map(|h| kv.rows(h * (nope + dv) + nope, dv))
                        .collect(),
                )
            };

            let ffn = if il < c.n_dense_lead {
                Ffn::Dense(Dense {
                    gate: mat("ffn_gate.weight", e, c.n_ff)?,
                    up: mat("ffn_up.weight", e, c.n_ff)?,
                    down: mat("ffn_down.weight", c.n_ff, e)?,
                    gpu: None,
                })
            } else {
                let (norm, scale) = (c.expert_norm, c.expert_scale);
                let biased = w.has(&n("exp_probs_b.bias"));
                let routing = if c.sigmoid {
                    let bias = match biased {
                        true => vec("exp_probs_b.bias", c.moe.n_expert)?,
                        false => Vec::new(),
                    };
                    Routing::Sigmoid { bias, norm, scale }
                } else {
                    ensure!(!biased, "softmax routing with a bias is not supported");
                    Routing::Softmax { norm, scale }
                };
                Ffn::Moe(Box::new(Moe::load(&w, il, e, &c.moe, routing)?))
            };
            layers.push(Layer {
                attn_norm: vec("attn_norm.weight", e)?,
                query,
                kv_a: mat("attn_kv_a_mqa.weight", e, c.cache_dim())?,
                kv_norm: vec("attn_kv_a_norm.weight", rank)?,
                k_b,
                v_b,
                wo: mat("attn_output.weight", heads * dv, e)?,
                ffn_norm: vec("ffn_norm.weight", e)?,
                ffn,
                gpu: None,
            });
        }

        let mut output_gpu = None;
        let sizes = layers
            .iter()
            .map(|l| (l.gpu_matrices(), l.ffn.expert_bytes()));
        if let Some(placed) = gpu_prefix(sizes) {
            for (l, &gpu) in layers.iter_mut().zip(&placed) {
                l.gpu = Some(gpu);
                l.ffn.set_gpu(Some(gpu));
            }
            print_gpu_split(&placed, layers.len());
            // The output head is used for every token: it goes before the
            // experts, which get the rest.
            output_gpu = place_output(output);
            if let Some((cap, bytes)) = plan_hot_experts(layers.iter_mut().map(|l| &mut l.ffn)) {
                println!(
                    "Hot experts: up to {cap} per layer kept in VRAM ({:.1} GB)",
                    bytes as f64 / 1e9
                );
            }
        }

        let (freqs, rope_magnitude, attn_scale) = c.rope();
        Ok(Self {
            embd,
            output,
            output_gpu,
            output_norm: w.vec("output_norm.weight", e)?,
            layers,
            freqs,
            rope_magnitude,
            attn_scale,
            cfg,
        })
    }

    pub fn new_state(&self) -> State {
        State {
            pos: 0,
            // `k` holds the latents and rotated key parts; `v` stays empty.
            layers: (0..self.cfg.n_layer)
                .map(|_| LayerState::Attention {
                    k: Vec::new(),
                    v: Vec::new(),
                    idx: Default::default(),
                })
                .collect(),
            ple: None,
            id: State::new_id(),
        }
    }

    /// Process prompt tokens; returns the logits for the token after them.
    pub fn prefill(&self, state: &mut State, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "nothing to process");
        let mut logits = None;
        for chunk in tokens.chunks(PREFILL_CHUNK) {
            logits = self.forward_batch(state, chunk, true)?;
        }
        logits.context("no logits")
    }

    /// Run one token; returns the next-token logits when `want_logits`.
    pub fn forward(
        &self,
        state: &mut State,
        token: u32,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        self.forward_batch(state, &[token], want_logits)
    }

    /// Run `n` tokens through the model at positions `state.pos..`,
    /// returning the last one's logits when `want_logits`.
    fn forward_batch(
        &self,
        state: &mut State,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let c = &self.cfg;
        let (n, e) = (tokens.len(), c.n_embd);
        let mut x = embed(&self.embd, tokens)?;
        for (l, s) in self.layers.iter().zip(&mut state.layers) {
            let h = normed(&x, &l.attn_norm, e, c.eps);
            let mut a = self.attention(l, &h, n, s, state.pos)?;
            add_normed(&mut x, &mut a, None, e, c.eps);
            let h = normed(&x, &l.ffn_norm, e, c.eps);
            let mut f = l.ffn.forward(&h, n)?;
            add_normed(&mut x, &mut f, None, e, c.eps);
        }
        state.pos += n;
        if !want_logits {
            return Ok(None);
        }
        let mut h = x[(n - 1) * e..].to_vec();
        rms_norm(&mut h, &self.output_norm, c.eps);
        Ok(Some(
            project(self.output_gpu, &[self.output], &h, 1)?.remove(0),
        ))
    }

    /// Rotate the key or query part `x` for position `pos`.
    fn rotate(&self, x: &mut [f32], pos: usize) {
        rope(x, &self.freqs, pos);
        if self.rope_magnitude != 1.0 {
            x.iter_mut().for_each(|x| *x *= self.rope_magnitude);
        }
    }

    /// Latent attention for `n` tokens at positions `pos..` (inputs `h`,
    /// n × n_embd), after the output projection. The tokens' latents and
    /// rotated keys are appended to the layer's cache first.
    fn attention(
        &self,
        l: &Layer,
        h: &[f32],
        n: usize,
        state: &mut LayerState,
        pos: usize,
    ) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (heads, rank, nope) = (c.n_head, c.kv_rank, c.nope());
        let (dk, dv, dc) = (c.key_dim, c.value_dim, c.cache_dim());

        let (q, mut kv) = match &l.query {
            Query::Direct(q) => {
                let mut out = project(l.gpu, &[*q, l.kv_a], h, n)?;
                let kv = out.pop().expect("two projections");
                (out.remove(0), kv)
            }
            Query::Latent { a, norm, b } => {
                let mut out = project(l.gpu, &[*a, l.kv_a], h, n)?;
                let kv = out.pop().expect("two projections");
                let latent = normed(&out[0], norm, a.rows, c.eps);
                (project(l.gpu, &[*b], &latent, n)?.remove(0), kv)
            }
        };
        for (t, row) in kv.chunks_exact_mut(dc).enumerate() {
            let (latent, key) = row.split_at_mut(rank);
            rms_norm(latent, &l.kv_norm, c.eps);
            self.rotate(key, pos + t);
        }
        let LayerState::Attention { k: cache, .. } = state else {
            bail!("layer state does not match the layer type");
        };
        ensure!(
            cache.len() == pos * dc,
            "KV cache out of step with the position"
        );
        cache.extend_from_slice(&kv);
        let cache = &*cache;

        // Each head's queries in the latent space: n × rank per head.
        let k_b = match &l.k_b {
            KeyProjection::Split(m) => *m,
            KeyProjection::Owned(data) => QMat {
                data,
                dtype: GgmlType::F32,
                rows: heads * rank,
                cols: nope,
            },
        };
        let nope_q: Vec<Vec<f32>> = (0..heads)
            .map(|head| {
                (0..n)
                    .flat_map(|t| &q[(t * heads + head) * dk..][..nope])
                    .copied()
                    .collect()
            })
            .collect();
        let jobs: Vec<_> = (0..heads)
            .map(|head| (k_b.rows(head * rank, rank), nope_q[head].as_slice(), n))
            .collect();
        let latent_q = matmul_many(&jobs)?;

        // Causal attention over the latents for every (head, token) pair.
        let mut mixed = vec![0.0; heads * n * rank];
        let work = n * heads * (pos + n) * (dc + rank);
        let mix = |first: usize, o: &mut [f32]| {
            let mut scores = vec![0.0; pos + n];
            let mut query = vec![0.0; dc];
            for (i, o) in o.chunks_exact_mut(rank).enumerate() {
                let (head, t) = ((first + i) / n, (first + i) % n);
                let rotated = &q[(t * heads + head) * dk + nope..][..c.rope_dims];
                query[..rank].copy_from_slice(&latent_q[head][t * rank..][..rank]);
                query[rank..].copy_from_slice(rotated);
                self.rotate(&mut query[rank..], pos + t);
                let scores = &mut scores[..pos + t + 1];
                dots_f32(&query, cache, scores);
                scores.iter_mut().for_each(|s| *s *= self.attn_scale);
                softmax(scores);
                for (k, &w) in cache.chunks_exact(dc).zip(&*scores) {
                    for (o, &v) in o.iter_mut().zip(&k[..rank]) {
                        *o += w * v;
                    }
                }
            }
        };
        // A few heavy rows when generating, many when reading a prompt.
        if n < 16 {
            par_items(&mut mixed, rank, work, mix);
        } else {
            par_rows_by(&mut mixed, rank, work, mix);
        }

        let jobs: Vec<_> = l
            .v_b
            .iter()
            .zip(mixed.chunks_exact(n * rank))
            .map(|(&v_b, x)| (v_b, x, n))
            .collect();
        let values = matmul_many(&jobs)?;
        let mut out = Vec::with_capacity(n * heads * dv);
        for t in 0..n {
            for v in &values {
                out.extend_from_slice(&v[t * dv..][..dv]);
            }
        }
        Ok(project(l.gpu, &[l.wo], &out, n)?.remove(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    type Tensors = HashMap<String, (Vec<u64>, Vec<f32>)>;
    type Bytes = HashMap<String, (Vec<u64>, Vec<u8>)>;

    const VOCAB: usize = 16;
    const PROMPT: [u32; 8] = [1, 5, 9, 2, 14, 7, 3, 11];

    fn tiny_config() -> Config {
        Config {
            n_layer: 3,
            n_embd: 16,
            n_head: 2,
            key_dim: 12,
            value_dim: 6,
            rope_dims: 4,
            rope_theta: 10_000.0,
            yarn: None,
            kv_rank: 10,
            n_ff: 32,
            n_dense_lead: 1,
            moe: MoeSizes {
                n_expert: 4,
                n_used: 2,
                n_ff_exp: 8,
                n_shared: 2,
            },
            sigmoid: false,
            expert_norm: false,
            expert_scale: 1.5,
            eps: 1e-5,
        }
    }

    /// DeepSeek-V2-Lite's.
    fn lite_yarn() -> Yarn {
        Yarn {
            factor: 40.0,
            orig_ctx: 4096.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            log_mul: 0.707,
        }
    }

    /// In [-0.5, 0.5), a multiple of 1/1024 (exact in fp16).
    fn pseudo(i: u64, seed: u64) -> f32 {
        let h = (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed.wrapping_mul(0xBF58_476D_1CE4_E5B9))
            .rotate_left(17)
            .wrapping_mul(0x94D0_49BB_1331_11EB);
        (h >> 54) as f32 / 1024.0 - 0.5
    }

    fn add(t: &mut Tensors, name: String, dims: &[usize], around: f32) {
        let seed = t.len() as u64 + 1;
        let n: usize = dims.iter().product();
        let v = (0..n as u64).map(|i| around + pseudo(i, seed)).collect();
        t.insert(name, (dims.iter().map(|&d| d as u64).collect(), v));
    }

    /// DeepSeek-V2-Lite's layout: direct queries, fused `attn_kv_b`.
    fn tiny_tensors(c: &Config) -> Tensors {
        let mut t = Tensors::new();
        let (e, h, m) = (c.n_embd, c.n_head, &c.moe);
        let (x, fx, sh) = (m.n_expert, m.n_ff_exp, m.n_ff_exp * m.n_shared);
        add(&mut t, "token_embd.weight".into(), &[e, VOCAB], 0.0);
        add(&mut t, "output_norm.weight".into(), &[e], 1.0);
        add(&mut t, "output.weight".into(), &[e, VOCAB], 0.0);
        for il in 0..c.n_layer {
            let mut add = |s: &str, dims: &[usize], around: f32| {
                add(&mut t, format!("blk.{il}.{s}.weight"), dims, around)
            };
            add("attn_norm", &[e], 1.0);
            add("attn_q", &[e, h * c.key_dim], 0.0);
            add("attn_kv_a_mqa", &[e, c.cache_dim()], 0.0);
            add("attn_kv_a_norm", &[c.kv_rank], 1.0);
            add("attn_kv_b", &[c.kv_rank, h * (c.nope() + c.value_dim)], 0.0);
            add("attn_output", &[h * c.value_dim, e], 0.0);
            add("ffn_norm", &[e], 1.0);
            if il < c.n_dense_lead {
                add("ffn_gate", &[e, c.n_ff], 0.0);
                add("ffn_up", &[e, c.n_ff], 0.0);
                add("ffn_down", &[c.n_ff, e], 0.0);
            } else {
                add("ffn_gate_inp", &[e, x], 0.0);
                add("ffn_gate_exps", &[e, fx, x], 0.0);
                add("ffn_up_exps", &[e, fx, x], 0.0);
                add("ffn_down_exps", &[fx, e, x], 0.0);
                add("ffn_gate_shexp", &[e, sh], 0.0);
                add("ffn_up_shexp", &[e, sh], 0.0);
                add("ffn_down_shexp", &[sh, e], 0.0);
            }
        }
        t
    }

    /// The same weights with `attn_kv_b` split as newer converters do.
    fn split_layout(c: &Config, t: &Tensors) -> Tensors {
        let mut out = t.clone();
        let (nope, dv, rank) = (c.nope(), c.value_dim, c.kv_rank);
        for il in 0..c.n_layer {
            let kv = out.remove(&format!("blk.{il}.attn_kv_b.weight")).unwrap().1;
            let (mut k, mut v) = (Vec::new(), Vec::new());
            for head in kv.chunks_exact((nope + dv) * rank) {
                for r in 0..rank {
                    k.extend((0..nope).map(|i| head[i * rank + r]));
                }
                v.extend_from_slice(&head[nope * rank..]);
            }
            let dims = |a: usize, b: usize| vec![a as u64, b as u64, c.n_head as u64];
            out.insert(format!("blk.{il}.attn_k_b.weight"), (dims(nope, rank), k));
            out.insert(format!("blk.{il}.attn_v_b.weight"), (dims(rank, dv), v));
        }
        out
    }

    fn bytes(t: &Tensors) -> Bytes {
        t.iter()
            .map(|(n, (d, v))| {
                let b = v.iter().flat_map(|v| v.to_le_bytes()).collect();
                (n.clone(), (d.clone(), b))
            })
            .collect()
    }

    fn tiny_model(cfg: Config, tensors: &Bytes) -> DeepSeek2<'_> {
        DeepSeek2::build(cfg, |name| {
            tensors.get(name).map(|(dims, data)| TensorRef {
                dtype: GgmlType::F32,
                dims,
                data,
            })
        })
        .unwrap()
    }

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= 1e-4 * scale, "mismatch at {i}: {g} vs {w}");
        }
    }

    #[test]
    fn test_prefill_matches_token_by_token() {
        let c = tiny_config();
        let t = bytes(&tiny_tensors(&c));
        let model = tiny_model(c, &t);
        let batched = model.prefill(&mut model.new_state(), &PROMPT).unwrap();
        let mut state = model.new_state();
        let mut stepped = Vec::new();
        for &t in &PROMPT {
            stepped = model.forward(&mut state, t, true).unwrap().unwrap();
        }
        assert_eq!(batched.len(), VOCAB);
        assert_close(&batched, &stepped);
    }

    #[test]
    fn test_fused_and_split_projections_agree() {
        let c = tiny_config();
        let fused = tiny_tensors(&c);
        let (a, b) = (bytes(&fused), bytes(&split_layout(&c, &fused)));
        let (a, b) = (tiny_model(c.clone(), &a), tiny_model(c, &b));
        assert!(matches!(a.layers[0].k_b, KeyProjection::Owned(_)));
        assert!(matches!(b.layers[0].k_b, KeyProjection::Split(_)));
        let la = a.prefill(&mut a.new_state(), &PROMPT).unwrap();
        let lb = b.prefill(&mut b.new_state(), &PROMPT).unwrap();
        assert_close(&la, &lb);
    }

    /// Attention over latents against plain multi-head attention with every
    /// head's keys and values written out, for queries made through their
    /// own latent and with YaRN.
    #[test]
    fn test_attention_matches_decompressed_heads() {
        let mut c = tiny_config();
        c.n_layer = 1;
        c.yarn = Some(lite_yarn());
        let (e, heads, rank, nope) = (c.n_embd, c.n_head, c.kv_rank, c.nope());
        let (dk, dv, q_rank) = (c.key_dim, c.value_dim, 7);
        let mut t = tiny_tensors(&c);
        t.remove("blk.0.attn_q.weight");
        add(&mut t, "blk.0.attn_q_a.weight".into(), &[e, q_rank], 0.0);
        add(&mut t, "blk.0.attn_q_a_norm.weight".into(), &[q_rank], 1.0);
        let q_b = "blk.0.attn_q_b.weight".to_string();
        add(&mut t, q_b, &[q_rank, heads * dk], 0.0);
        let data = bytes(&t);
        let model = tiny_model(c.clone(), &data);

        let w = |name: &str| t[&format!("blk.0.{name}.weight")].1.as_slice();
        let mv = |m: &[f32], x: &[f32]| -> Vec<f32> {
            m.chunks_exact(x.len())
                .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
                .collect()
        };
        let norm = |x: &[f32], g: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0 / (ms + c.eps).sqrt();
            x.iter().zip(g).map(|(v, g)| v * inv * g).collect()
        };
        let (freqs, _, scale) = c.rope();
        let n = 5;
        let h: Vec<f32> = (0..(n * e) as u64).map(|i| pseudo(i, 77) * 3.0).collect();
        // Queries per token; keys and values per token and head.
        let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
        for (t, h) in h.chunks_exact(e).enumerate() {
            let latent = norm(&mv(w("attn_q_a"), h), w("attn_q_a_norm"));
            let mut qs = mv(w("attn_q_b"), &latent);
            for q in qs.chunks_exact_mut(dk) {
                rope(&mut q[nope..], &freqs, t);
            }
            q.push(qs);
            let a = mv(w("attn_kv_a_mqa"), h);
            let mut rotated = a[rank..].to_vec();
            rope(&mut rotated, &freqs, t);
            let kv = mv(w("attn_kv_b"), &norm(&a[..rank], w("attn_kv_a_norm")));
            let (mut ks, mut vs) = (Vec::new(), Vec::new());
            for head in kv.chunks_exact(nope + dv) {
                ks.push([&head[..nope], &rotated].concat());
                vs.push(head[nope..].to_vec());
            }
            k.push(ks);
            v.push(vs);
        }
        let mut want = Vec::new();
        for (t, q) in q.iter().enumerate() {
            let mut out = Vec::new();
            for (head, q) in q.chunks_exact(dk).enumerate() {
                let mut s: Vec<f32> = k[..=t]
                    .iter()
                    .map(|k| q.iter().zip(&k[head]).map(|(a, b)| a * b).sum::<f32>() * scale)
                    .collect();
                softmax(&mut s);
                let mix = |i: usize| s.iter().zip(&v).map(|(s, v)| s * v[head][i]).sum::<f32>();
                out.extend((0..dv).map(mix));
            }
            want.extend(mv(w("attn_output"), &out));
        }

        let mut state = model.new_state();
        let got = model
            .attention(&model.layers[0], &h, n, &mut state.layers[0], 0)
            .unwrap();
        assert_close(&got, &want);
    }

    #[test]
    fn test_yarn_scaling() {
        let mut c = tiny_config();
        (c.key_dim, c.rope_dims) = (192, 64);
        let plain = c.rope();
        assert!((plain.2 - 1.0 / 192f32.sqrt()).abs() < 1e-7);
        c.yarn = Some(lite_yarn());
        let (freqs, magnitude, scale) = c.rope();
        assert_eq!(magnitude, 1.0);
        // (1 + 0.0707 ln 40)²
        assert!((scale * 192f32.sqrt() - 1.589_63).abs() < 1e-3, "{scale}");
        // The ramp runs from pair 10 to pair 23.
        assert_eq!(freqs[..=10], plain.0[..=10]);
        for i in 23..32 {
            assert!((freqs[i] * 40.0 / plain.0[i] - 1.0).abs() < 1e-6);
        }
        let ramp = 5.0 / 13.0;
        let mid = freqs[15] / plain.0[15];
        assert!((mid - (1.0 - ramp + ramp / 40.0)).abs() < 1e-6, "{mid}");
    }
}
