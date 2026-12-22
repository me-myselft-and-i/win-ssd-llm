//! Muse Glimmer (`general.architecture = muse-glimmer`), Meta's 30B dense
//! model (1.0 and 1.5; text only). Follows llama.cpp's
//! `src/models/muse-glimmer.cpp`.
//!
//! The embeddings are RMS-normed (without a weight) before the first layer.
//! Each layer has pre- and post-norms around both attention and the
//! feed-forward; the post-norms use eps 1e-8. Queries and keys get per-head
//! RMS norms. Attention follows a repeating pattern of sliding-window
//! layers and full layers (three of four slide by default): only the
//! sliding-window layers use RoPE (adjacent pairs), and their queries see
//! the last `sliding_window` positions. The attention output is gated,
//! `sigmoid(W_gate · h) ⊙ attn`, before the output projection; the gate
//! reads the layer's normed input. The feed-forward is SwiGLU. The logits
//! are multiplied by `logit_scale` and, if the file says so, soft-capped.
//!
//! The model shares the Qwen3-Next path's state, sessions and server
//! support; see [`crate::inference::qwen3next::Model`].

use crate::cuda::GpuSlot;
use crate::inference::experts::{Dense, Ffn};
use crate::inference::glm4::{embed, normed, rope_freqs};
use crate::inference::qmatmul::QMat;
use crate::inference::qwen3next::{
    attention_gpu, gpu_for, gpu_prefix, place_output, print_gpu_split, project, rms_norm, softmax,
    LayerState, State, PREFILL_CHUNK,
};
use crate::inference::weights::Weights;
use crate::model::gguf::{GgufFile, MetadataValue};
use crate::model::qdot::{add_scaled_rows, dots_f32};
use crate::model::split_gguf::{SplitModel, TensorRef};
use crate::parallel::par_rows_by;
use anyhow::{bail, ensure, Context, Result};

pub const ARCH: &str = "muse-glimmer";

/// The eps of the norms after attention and after the feed-forward
/// (llama.cpp's `post_norm_eps`), unlike the other norms'.
const POST_NORM_EPS: f32 = 1e-8;

#[derive(Debug, Clone)]
pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// Leading dimensions of each head that RoPE rotates.
    pub rope_dims: usize,
    /// RoPE base of the sliding-window layers (the others have no RoPE).
    pub rope_theta_swa: f32,
    pub n_ff: usize,
    pub eps: f32,
    /// How many past positions (the query's own included) a
    /// sliding-window layer attends to.
    pub window: usize,
    /// Which layers use the sliding window (and RoPE).
    pub swa: Vec<bool>,
    pub logit_scale: f32,
    /// `tanh` soft cap of the logits; 0 for none.
    pub softcap: f32,
}

impl Config {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch = g.architecture();
        ensure!(arch == ARCH, "architecture {arch} is not Muse Glimmer");
        let get = |k: &str| g.metadata.get(&format!("{arch}.{k}"));
        let u = |k: &str| -> Result<usize> {
            get(k)
                .and_then(|v| v.as_u32())
                .map(|v| v as usize)
                .with_context(|| format!("GGUF metadata has no {arch}.{k}"))
        };
        let f = |k: &str| -> Result<f32> {
            get(k)
                .and_then(|v| v.as_f32())
                .with_context(|| format!("GGUF metadata has no {arch}.{k}"))
        };
        if let Some(t) = get("rope.scaling.type").and_then(|v| v.as_string()) {
            ensure!(
                t == "none" || f("rope.scaling.factor").unwrap_or(1.0) == 1.0,
                "RoPE scaling ({t}) is not supported for Muse Glimmer"
            );
        }
        let n_embd = u("embedding_length")?;
        let n_head = u("attention.head_count")?;
        let head_dim = match u("attention.key_length") {
            Ok(d) => d,
            Err(_) if n_head > 0 => n_embd / n_head,
            Err(e) => return Err(e),
        };
        if let Ok(dv) = u("attention.value_length") {
            ensure!(
                dv == head_dim,
                "Muse Glimmer needs keys and values of the same size"
            );
        }
        let n_layer = u("block_count")?;
        let rope_theta = f("rope.freq_base").unwrap_or(10_000.0);
        let cfg = Self {
            n_layer,
            n_embd,
            n_head,
            n_head_kv: u("attention.head_count_kv").unwrap_or(n_head),
            head_dim,
            rope_dims: u("rope.dimension_count").unwrap_or(head_dim),
            rope_theta_swa: f("rope.freq_base_swa").unwrap_or(rope_theta),
            n_ff: u("feed_forward_length")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            window: u("attention.sliding_window")?,
            swa: swa_layers(get("attention.sliding_window_pattern"), n_layer)?,
            logit_scale: f("logit_scale")?,
            softcap: f("final_logit_softcapping").unwrap_or(0.0),
        };
        let c = &cfg;
        ensure!(
            c.n_layer > 0
                && c.n_embd > 0
                && c.head_dim > 0
                && c.n_head_kv > 0
                && c.n_head.is_multiple_of(c.n_head_kv)
                && c.rope_dims <= c.head_dim
                && c.rope_dims.is_multiple_of(2)
                && c.n_ff > 0
                && c.window > 0,
            "inconsistent {arch} hyperparameters: {cfg:?}"
        );
        Ok(cfg)
    }

    fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}

/// Which of `n_layer` layers use the sliding window, as llama.cpp's
/// `load_swa_pattern(ml, 4)` reads it: one flag per layer, or a period `p`
/// whose last layer is full (`il % p < p - 1` slide; 0: all slide); a
/// period of 4 without the key.
fn swa_layers(pattern: Option<&MetadataValue>, n_layer: usize) -> Result<Vec<bool>> {
    let period = match pattern {
        Some(MetadataValue::Array(a)) => {
            ensure!(
                a.len() >= n_layer,
                "sliding_window_pattern has {} entries for {n_layer} layers",
                a.len()
            );
            return a[..n_layer]
                .iter()
                .map(|v| match v {
                    MetadataValue::Bool(b) => Ok(*b),
                    v => v
                        .as_u32()
                        .map(|v| v != 0)
                        .context("sliding_window_pattern entries must be flags"),
                })
                .collect();
        }
        Some(v) => {
            v.as_u32()
                .context("sliding_window_pattern must be a number or flags")? as usize
        }
        None => 4,
    };
    Ok((0..n_layer)
        .map(|il| period == 0 || il % period < period - 1)
        .collect())
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    /// The query, key and value projections (one fused matrix, or three),
    /// then the attention gate's: they all read the normed input.
    proj: Vec<QMat<'a>>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wo: QMat<'a>,
    attn_post_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn: Ffn<'a>,
    ffn_post_norm: Vec<f32>,
    /// The GPU its projections run on (see [`gpu_prefix`]).
    gpu: GpuSlot,
}

impl<'a> Layer<'a> {
    fn gpu_matrices(&self) -> Vec<QMat<'a>> {
        let mut ms = self.proj.clone();
        ms.push(self.wo);
        ms.extend(self.ffn.gpu_matrices());
        ms
    }
}

pub struct MuseGlimmer<'a> {
    pub cfg: Config,
    embd: QMat<'a>,
    output: QMat<'a>,
    /// The GPU the output head runs on.
    output_gpu: GpuSlot,
    output_norm: Vec<f32>,
    layers: Vec<Layer<'a>>,
    /// RoPE frequency of each rotated pair (sliding-window layers).
    freqs: Vec<f64>,
}

impl<'a> MuseGlimmer<'a> {
    pub fn load(model: &'a SplitModel) -> Result<Self> {
        Self::build(Config::from_gguf(&model.gguf)?, |name| model.tensor(name))
    }

    fn build(cfg: Config, get: impl Fn(&str) -> Option<TensorRef<'a>>) -> Result<Self> {
        let c = &cfg;
        let w = Weights { get };
        let mat = |name: &str, cols: usize, rows: usize| w.mat(name, cols, rows);
        let vec = |name: &str, len: usize| w.vec(name, len);
        let has = |name: &str| w.has(name);

        let e = c.n_embd;
        let (q_dim, kv_dim) = (c.q_dim(), c.kv_dim());
        let vocab = w
            .tensor("token_embd.weight")?
            .dims
            .get(1)
            .copied()
            .unwrap_or(0) as usize;
        let embd = mat("token_embd.weight", e, vocab)?;
        let output = if has("output.weight") {
            mat("output.weight", e, vocab)?
        } else {
            embd
        };
        ensure!(
            !has("rope_freqs.weight"),
            "per-frequency RoPE factors (rope_freqs.weight) are not supported for Muse Glimmer"
        );

        let mut layers = Vec::with_capacity(c.n_layer);
        for il in 0..c.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            let mut proj = if has(&n("attn_qkv.weight")) {
                vec![mat(&n("attn_qkv.weight"), e, q_dim + 2 * kv_dim)?]
            } else {
                vec![
                    mat(&n("attn_q.weight"), e, q_dim)?,
                    mat(&n("attn_k.weight"), e, kv_dim)?,
                    mat(&n("attn_v.weight"), e, kv_dim)?,
                ]
            };
            proj.push(mat(&n("attn_gate.weight"), e, q_dim)?);
            let ff = c.n_ff;
            layers.push(Layer {
                attn_norm: vec(&n("attn_norm.weight"), e)?,
                proj,
                q_norm: vec(&n("attn_q_norm.weight"), c.head_dim)?,
                k_norm: vec(&n("attn_k_norm.weight"), c.head_dim)?,
                wo: mat(&n("attn_output.weight"), q_dim, e)?,
                attn_post_norm: vec(&n("post_attention_norm.weight"), e)?,
                ffn_norm: vec(&n("ffn_norm.weight"), e)?,
                ffn: Ffn::Dense(Dense {
                    gate: mat(&n("ffn_gate.weight"), e, ff)?,
                    up: mat(&n("ffn_up.weight"), e, ff)?,
                    down: mat(&n("ffn_down.weight"), ff, e)?,
                    gpu: None,
                }),
                ffn_post_norm: vec(&n("post_ffw_norm.weight"), e)?,
                gpu: None,
            });
        }

        let mut output_gpu = None;
        let sizes = layers.iter().map(|l| (l.gpu_matrices(), 0));
        if let Some(placed) = gpu_prefix(sizes) {
            for (l, &gpu) in layers.iter_mut().zip(&placed) {
                l.gpu = Some(gpu);
                l.ffn.set_gpu(Some(gpu));
            }
            print_gpu_split(&placed, layers.len());
            output_gpu = place_output(output);
        }

        Ok(Self {
            embd,
            output,
            output_gpu,
            output_norm: vec("output_norm.weight", e)?,
            layers,
            freqs: rope_freqs(c.rope_dims, c.rope_theta_swa),
            cfg,
        })
    }

    pub fn new_state(&self) -> State {
        State {
            pos: 0,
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
        let pos = state.pos;
        let mut x = embed(&self.embd, tokens)?;
        // The embeddings are normed, without a weight.
        let ones = vec![1.0; e];
        x.chunks_exact_mut(e)
            .for_each(|x| rms_norm(x, &ones, c.eps));

        // A prompt's layers run whole on the GPU when they can, with RoPE's
        // cosines and sines computed here as the CPU path computes them.
        let rope = crate::cuda::gpu_for_attention(n).map(|_| {
            (0..n)
                .flat_map(|i| rope_table(&self.freqs, pos + i))
                .flat_map(|(cos, sin)| [cos, sin])
                .collect::<Vec<f32>>()
        });
        // The GPU holding the residual between whole-layer calls, if any:
        // it stays there from one layer to the next, fetched only for a
        // layer that runs another way, or for the logits.
        let mut held: GpuSlot = None;
        for (il, l) in self.layers.iter().enumerate() {
            if let Some(rope) = &rope {
                match self.layer_gpu(il, l, &mut x, n, state, pos, rope, &mut held)? {
                    Some(true) => continue,
                    Some(false) => {}
                    None => return self.redo_on_cpu(state, tokens, want_logits),
                }
            }
            if let Some(g) = held.take() {
                match g.take_residual(0..n, e) {
                    Some(r) => x = r,
                    None => return self.redo_on_cpu(state, tokens, want_logits),
                }
            }
            let h = normed(&x, &l.attn_norm, e, c.eps);
            let a = self.attention(il, l, &h, n, state, pos)?;
            add_post_normed(&mut x, a, &l.attn_post_norm, e);

            let h = normed(&x, &l.ffn_norm, e, c.eps);
            let f = l.ffn.forward(&h, n)?;
            add_post_normed(&mut x, f, &l.ffn_post_norm, e);
        }
        let last = match held {
            Some(g) if !want_logits => {
                g.drop_residual();
                None
            }
            Some(g) => match g.take_residual(n - 1..n, e) {
                Some(r) => Some(r),
                None => return self.redo_on_cpu(state, tokens, want_logits),
            },
            None => None,
        };
        state.pos += n;

        if !want_logits {
            return Ok(None);
        }
        let mut h = last.unwrap_or_else(|| x[(n - 1) * e..].to_vec());
        rms_norm(&mut h, &self.output_norm, c.eps);
        let mut logits = project(self.output_gpu, &[self.output], &h, 1)?.remove(0);
        scale_logits(&mut logits, c.logit_scale, c.softcap);
        Ok(Some(logits))
    }

    /// [`Self::forward_batch`] again after a GPU failed while it held the
    /// residual: the layers' caches are cut back to the batch's start, and
    /// the failed GPU takes no more calls, so it runs another way.
    fn redo_on_cpu(
        &self,
        state: &mut State,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let keep = state.pos * self.cfg.kv_dim();
        for ls in &mut state.layers {
            if let LayerState::Attention { k, v, .. } = ls {
                k.truncate(keep);
                v.truncate(keep);
            }
        }
        self.forward_batch(state, tokens, want_logits)
    }

    /// Layer `il` for the `n` tokens at positions `pos..`, in one GPU call
    /// ([`crate::cuda::CudaGpu::muse_layer`]), with `rope` their RoPE table
    /// (n rows of (cos, sin) pairs). The residual is `x`, or, if `held`
    /// names a GPU, left there by the last layer; the result is left on
    /// the GPU, which `held` then names. `Some(false)` → run it step by step
    /// (the residual is still where `held` says); `None` → the residual
    /// was lost with a GPU's failure.
    #[allow(clippy::too_many_arguments)]
    fn layer_gpu(
        &self,
        il: usize,
        l: &Layer,
        x: &mut Vec<f32>,
        n: usize,
        state: &mut State,
        pos: usize,
        rope: &[f32],
        held: &mut GpuSlot,
    ) -> Result<Option<bool>> {
        let c = &self.cfg;
        let Ffn::Dense(d) = &l.ffn else {
            return Ok(Some(false));
        };
        let mats = l.gpu_matrices();
        let (gpu, resident) = match gpu_for(l.gpu, &mats) {
            Some(gpu) => (gpu, true),
            None => {
                let qs: Vec<_> = mats.iter().map(|m| m.gpu()).collect();
                match crate::cuda::gpu_for_batch(&qs, n) {
                    Some(gpu) => (gpu, false),
                    None => return Ok(Some(false)),
                }
            }
        };
        let kv_dim = c.kv_dim();
        let sliding = c.swa[il];
        let window = sliding.then_some(c.window);
        // The cache rows from the first one any of the tokens sees.
        let first = window.map_or(0, |w| (pos + 1).saturating_sub(w));
        let LayerState::Attention {
            k: k_cache,
            v: v_cache,
            ..
        } = &mut state.layers[il]
        else {
            bail!("layer state does not match the layer type");
        };
        ensure!(
            k_cache.len() == pos * kv_dim && v_cache.len() == k_cache.len(),
            "KV cache out of step with the position"
        );
        let proj: Vec<_> = l.proj.iter().map(|m| m.gpu()).collect();
        let layer = crate::cuda::MuseLayer {
            attn_norm: &l.attn_norm,
            proj: &proj,
            q_norm: &l.q_norm,
            k_norm: &l.k_norm,
            wo: l.wo.gpu(),
            attn_post_norm: &l.attn_post_norm,
            ffn_norm: &l.ffn_norm,
            ffn: [d.gate, d.up, d.down].map(QMat::gpu),
            ffn_post_norm: &l.ffn_post_norm,
            attn: crate::cuda::PrefillAttn {
                n_head: c.n_head,
                n_head_kv: c.n_head_kv,
                head_dim: c.head_dim,
                q0: pos - first,
                window: window.unwrap_or(0),
                scale: 1.0 / (c.head_dim as f32).sqrt(),
            },
            eps: c.eps,
            post_eps: POST_NORM_EPS,
            resident,
        };
        let old = first * kv_dim..pos * kv_dim;
        let kv_old = (&k_cache[old.clone()], &v_cache[old]);
        // A residual on another GPU comes back here first.
        if let Some(h) = held.filter(|h| !std::ptr::eq(*h, gpu)) {
            match h.take_residual(0..n, c.n_embd) {
                Some(r) => *x = r,
                None => return Ok(None),
            }
            *held = None;
        }
        let input = if held.is_some() { None } else { Some(&x[..]) };
        let Some((k, v)) = gpu.muse_layer(&layer, input, n, kv_old, sliding.then_some(rope)) else {
            return Ok(Some(false));
        };
        *held = Some(gpu);
        k_cache.extend_from_slice(&k);
        v_cache.extend_from_slice(&v);
        Ok(Some(true))
    }

    /// Gated attention of layer `il` for `n` tokens at positions `pos..`
    /// (inputs `h`, n × n_embd), after the output projection. The tokens'
    /// keys and values are appended to the layer's cache first.
    fn attention(
        &self,
        il: usize,
        l: &Layer,
        h: &[f32],
        n: usize,
        state: &mut State,
        pos: usize,
    ) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let hd = c.head_dim;
        let (q_dim, kv_dim) = (c.q_dim(), c.kv_dim());
        let sliding = c.swa[il];
        let [mut q, mut k, v, gate] = self.projections(l, h, n)?;
        // Per-head norms, then RoPE with one table of cosines and sines per
        // token for all its heads; tokens in parallel.
        let prepare = |x: &mut [f32], width: usize, norm: &[f32]| {
            par_rows_by(x, width, x.len() * 16, |first, rows| {
                for (i, row) in rows.chunks_exact_mut(width).enumerate() {
                    let table = sliding.then(|| rope_table(&self.freqs, pos + first + i));
                    for head in row.chunks_exact_mut(hd) {
                        rms_norm(head, norm, c.eps);
                        if let Some(table) = &table {
                            rope_with(head, table);
                        }
                    }
                }
            });
        };
        prepare(&mut q, q_dim, &l.q_norm);
        prepare(&mut k, kv_dim, &l.k_norm);
        let LayerState::Attention {
            k: k_cache,
            v: v_cache,
            ..
        } = &mut state.layers[il]
        else {
            bail!("layer state does not match the layer type");
        };
        ensure!(
            k_cache.len() == pos * kv_dim && v_cache.len() == k_cache.len(),
            "KV cache out of step with the position"
        );
        k_cache.extend_from_slice(&k);
        v_cache.extend_from_slice(&v);
        let (k_cache, v_cache) = (&*k_cache, &*v_cache);

        // Causal attention; a sliding-window query at p sees positions p + 1
        // - window ..= p. A prompt's runs on the GPU, given the cache rows
        // from the first one its tokens see.
        let scale = 1.0 / (hd as f32).sqrt();
        let shape = (c.n_head, c.n_head_kv, hd);
        let window = sliding.then_some(c.window);
        let gpu_out = attention_gpu(&q, k_cache, v_cache, n, pos, shape, window, scale);
        let mut out = gpu_out.unwrap_or_else(|| attend_cpu(c, il, &q, k_cache, v_cache, n, pos));
        let work = out.len() * 16;
        par_rows_by(&mut out, q_dim, work, |first, os| {
            for (o, g) in os.iter_mut().zip(&gate[first * q_dim..]) {
                *o *= sigmoid(*g);
            }
        });
        Ok(project(l.gpu, &[l.wo], &out, n)?.remove(0))
    }

    /// The queries, keys, values and attention gates of `n` tokens (rows
    /// of q_dim, kv_dim, kv_dim and q_dim).
    fn projections(&self, l: &Layer, h: &[f32], n: usize) -> Result<[Vec<f32>; 4]> {
        let (q_dim, kv_dim) = (self.cfg.q_dim(), self.cfg.kv_dim());
        let mut outs = project(l.gpu, &l.proj, h, n)?;
        let gate = outs.pop().context("no gate projection")?;
        let [q, k, v] = if let [fused] = &outs[..] {
            let mut parts = [q_dim, kv_dim, kv_dim].map(|d| Vec::with_capacity(n * d));
            for row in fused.chunks_exact(q_dim + 2 * kv_dim) {
                let (q, kv) = row.split_at(q_dim);
                let (k, v) = kv.split_at(kv_dim);
                parts[0].extend_from_slice(q);
                parts[1].extend_from_slice(k);
                parts[2].extend_from_slice(v);
            }
            parts
        } else {
            outs.try_into()
                .map_err(|_| anyhow::anyhow!("expected three projections"))?
        };
        Ok([q, k, v, gate])
    }
}

/// How many query heads of a token, sharing a KV head, one unit of
/// attention work handles: the whole group of `group`, halved while that
/// leaves too few units (`n` tokens × `n_head` heads in all) to keep
/// `threads` threads busy.
fn heads_per_unit(n: usize, n_head: usize, group: usize, threads: usize) -> usize {
    let mut per = group;
    while per.is_multiple_of(2) && n * n_head / per < 4 * threads {
        per /= 2;
    }
    per
}

/// Causal attention of `n` tokens at positions `pos..` of layer `il` on
/// the CPU: their queries `q` against the cache rows `k_cache`,
/// `v_cache` (which hold them already). n × q_dim, before the gate.
fn attend_cpu(
    c: &Config,
    il: usize,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n: usize,
    pos: usize,
) -> Vec<f32> {
    // A unit of work is `per` heads of one token that share a KV head,
    // so each key and value is read once for all of them.
    let group = c.n_head / c.n_head_kv;
    let per = heads_per_unit(n, c.n_head, group, crate::parallel::cpu_threads());
    // Too few tokens to fill the threads with whole groups: split the
    // positions instead when there are enough of them for two stretches.
    let span = if c.swa[il] {
        c.window.min(pos + n)
    } else {
        pos + n
    };
    if per < group && span >= 512 {
        return attend_split(c, il, q, k_cache, v_cache, n, pos);
    }
    attend_units(c, il, q, k_cache, v_cache, n, pos, per)
}

/// [`attend_cpu`] with units of `per` heads of a token.
#[allow(clippy::too_many_arguments)]
fn attend_units(
    c: &Config,
    il: usize,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n: usize,
    pos: usize,
    per: usize,
) -> Vec<f32> {
    let hd = c.head_dim;
    let (q_dim, kv_dim) = (c.q_dim(), c.kv_dim());
    let sliding = c.swa[il];
    let scale = 1.0 / (hd as f32).sqrt();
    let group = c.n_head / c.n_head_kv;
    let mut out = vec![0.0; n * q_dim];
    let span = if sliding {
        c.window.min(pos + n)
    } else {
        pos + n
    };
    let work = n * c.n_head * span * hd * 2;
    par_rows_by(&mut out, per * hd, work, |first, o| {
        let (mut scores, mut dots) = (Vec::new(), vec![0.0; per]);
        for (i, o) in o.chunks_exact_mut(per * hd).enumerate() {
            // Units are token-major: n_head / per of them per token.
            let unit = first + i;
            let (t, head) = (unit / (c.n_head / per), unit % (c.n_head / per) * per);
            let kv = (head / group) * hd;
            let qs = &q[t * q_dim + head * hd..][..per * hd];
            let p = pos + t;
            let from = if sliding {
                (p + 1).saturating_sub(c.window)
            } else {
                0
            };
            // Scores head by head: `len` for each.
            let len = p + 1 - from;
            scores.clear();
            scores.resize(per * len, 0.0);
            for (j, s) in (from..=p).enumerate() {
                dots_f32(&k_cache[s * kv_dim + kv..][..hd], qs, &mut dots);
                for (g, d) in dots.iter().enumerate() {
                    scores[g * len + j] = d * scale;
                }
            }
            scores.chunks_exact_mut(len).for_each(softmax);
            o.fill(0.0);
            for (j, s) in (from..=p).enumerate() {
                let v = &v_cache[s * kv_dim + kv..][..hd];
                for (o, w) in o.chunks_exact_mut(hd).zip(scores[j..].iter().step_by(len)) {
                    for (o, &v) in o.iter_mut().zip(v) {
                        *o += w * v;
                    }
                }
            }
        }
    });
    out
}

/// [`attend_cpu`] for a few tokens (a generated one, or a draft's
/// check): too few tokens × KV heads to keep the threads busy, so the
/// positions a token sees are split into stretches as well, each unit of
/// work being one stretch for all the heads that share a KV head (so
/// each key and value is read once). Each unit keeps its softmax's max
/// and sum, and the units of a token's head are merged after, as
/// flash-decoding does.
fn attend_split(
    c: &Config,
    il: usize,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n: usize,
    pos: usize,
) -> Vec<f32> {
    let hd = c.head_dim;
    let (q_dim, kv_dim, nkv) = (c.q_dim(), c.kv_dim(), c.n_head_kv);
    let group = c.n_head / nkv;
    let sliding = c.swa[il];
    let scale = 1.0 / (hd as f32).sqrt();
    let seen = |t: usize| {
        let p = pos + t;
        let from = if sliding {
            (p + 1).saturating_sub(c.window)
        } else {
            0
        };
        from..p + 1
    };
    let span = seen(n - 1).len();
    // Enough units for the threads, of 256 positions or more each: waking
    // the threads for less costs more than it saves.
    let threads = crate::parallel::cpu_threads();
    let parts = (4 * threads)
        .div_ceil(n * nkv)
        .min(span.div_ceil(256))
        .max(1);
    // A unit's result: each head's max and sum, then its weighted values.
    let width = group * (hd + 2);
    let mut part = vec![0.0f32; n * nkv * parts * width];
    let work = n * c.n_head * span * hd * 2;
    // A few heavy units: `par_items`, which gives a thread as little as one.
    crate::parallel::par_items(&mut part, width, work, |first, rows| {
        let mut scores = Vec::new();
        for (i, row) in rows.chunks_exact_mut(width).enumerate() {
            let unit = first + i;
            let (t, kvh, j) = (unit / (nkv * parts), unit / parts % nkv, unit % parts);
            let all = seen(t);
            let a = all.start + all.len() * j / parts;
            let b = all.start + all.len() * (j + 1) / parts;
            let (m, rest) = row.split_at_mut(group);
            let (l, o) = rest.split_at_mut(group);
            if a == b {
                m.fill(f32::NEG_INFINITY);
                continue;
            }
            let len = b - a;
            let kv = kvh * hd;
            let qs = &q[t * q_dim + kvh * group * hd..][..group * hd];
            // Scores position-major: the heads' weights of a position are
            // together, for the weighted sum of its value.
            scores.clear();
            scores.resize(group * len, 0.0);
            for (sc, s) in scores.chunks_exact_mut(group).zip(a..b) {
                dots_f32(&k_cache[s * kv_dim + kv..][..hd], qs, sc);
            }
            m.fill(f32::NEG_INFINITY);
            for sc in scores.chunks_exact_mut(group) {
                for (m, v) in m.iter_mut().zip(sc.iter_mut()) {
                    *v *= scale;
                    *m = m.max(*v);
                }
            }
            l.fill(0.0);
            for sc in scores.chunks_exact_mut(group) {
                for ((v, m), l) in sc.iter_mut().zip(&*m).zip(l.iter_mut()) {
                    *v = (*v - m).exp();
                    *l += *v;
                }
            }
            for (sc, s) in scores.chunks_exact(group).zip(a..b) {
                add_scaled_rows(o, sc, &v_cache[s * kv_dim + kv..][..hd]);
            }
        }
    });
    let mut out = vec![0.0; n * q_dim];
    for (unit, o) in out.chunks_exact_mut(group * hd).enumerate() {
        let units = &part[unit * parts * width..][..parts * width];
        for (g, o) in o.chunks_exact_mut(hd).enumerate() {
            let max = units
                .chunks_exact(width)
                .map(|u| u[g])
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for u in units.chunks_exact(width) {
                let f = (u[g] - max).exp();
                if f == 0.0 {
                    continue;
                }
                sum += u[group + g] * f;
                for (o, v) in o.iter_mut().zip(&u[2 * group + g * hd..][..hd]) {
                    *o += v * f;
                }
            }
            o.iter_mut().for_each(|o| *o /= sum);
        }
    }
    out
}

/// Cosine and sine of each rotated pair's angle at `pos`.
fn rope_table(freqs: &[f64], pos: usize) -> Vec<(f32, f32)> {
    freqs
        .iter()
        .map(|&f| {
            let (sin, cos) = (pos as f64 * f).sin_cos();
            (cos as f32, sin as f32)
        })
        .collect()
}

/// RoPE on adjacent pairs, with angles from [`rope_table`]: the same
/// numbers as [`crate::inference::glm4`]'s `rope`.
fn rope_with(x: &mut [f32], table: &[(f32, f32)]) {
    let (pairs, _) = x.as_chunks_mut::<2>();
    for ([a, b], &(cos, sin)) in pairs.iter_mut().zip(table) {
        (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Norm each row of `y` with the post-norm `w` (eps [`POST_NORM_EPS`]) and
/// add it to the residual `x`.
fn add_post_normed(x: &mut [f32], mut y: Vec<f32>, w: &[f32], e: usize) {
    let work = y.len() * 4;
    par_rows_by(&mut y, e, work, |_, ys| {
        ys.chunks_exact_mut(e)
            .for_each(|y| rms_norm(y, w, POST_NORM_EPS));
    });
    par_rows_by(x, e, work, |first, xs| {
        for (x, y) in xs.iter_mut().zip(&y[first * e..]) {
            *x += y;
        }
    });
}

/// Multiply the logits by `scale`, then soft-cap them at `cap` (0: none).
fn scale_logits(logits: &mut [f32], scale: f32, cap: f32) {
    for l in logits.iter_mut() {
        *l *= scale;
        if cap > 0.0 {
            *l = (*l / cap).tanh() * cap;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::gguf::GgmlType;
    use std::collections::HashMap;

    type Tensors = HashMap<String, (Vec<u64>, Vec<u8>)>;

    fn pseudo(i: u64, seed: u64) -> f32 {
        let h = (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed.wrapping_mul(0xBF58_476D_1CE4_E5B9))
            .rotate_left(17)
            .wrapping_mul(0x94D0_49BB_1331_11EB);
        (h >> 54) as f32 / 1024.0 - 0.5
    }

    /// Four layers: three sliding (window 3), then one full, so a
    /// sequence of eight tokens tells the two apart.
    fn tiny_config() -> Config {
        Config {
            n_layer: 4,
            n_embd: 16,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 8,
            rope_dims: 8,
            rope_theta_swa: 10_000.0,
            n_ff: 24,
            eps: 1e-5,
            window: 3,
            swa: swa_layers(None, 4).unwrap(),
            logit_scale: 0.75,
            softcap: 3.0,
        }
    }

    fn tiny_tensors(c: &Config, vocab: usize) -> Tensors {
        let mut t = Tensors::new();
        let mut seed = 0;
        let mut add = |name: String, dims: Vec<u64>, around: f32| {
            seed += 1;
            let n: u64 = dims.iter().product();
            let v: Vec<u8> = (0..n)
                .flat_map(|i| (around + pseudo(i, seed)).to_le_bytes())
                .collect();
            t.insert(name, (dims, v));
        };
        let (e, v) = (c.n_embd as u64, vocab as u64);
        let (q, kv, ff, hd) = (
            c.q_dim() as u64,
            c.kv_dim() as u64,
            c.n_ff as u64,
            c.head_dim as u64,
        );
        add("token_embd.weight".into(), vec![e, v], 0.0);
        add("output_norm.weight".into(), vec![e], 1.0);
        add("output.weight".into(), vec![e, v], 0.0);
        for il in 0..c.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            add(n("attn_norm.weight"), vec![e], 1.0);
            add(n("attn_q.weight"), vec![e, q], 0.0);
            add(n("attn_k.weight"), vec![e, kv], 0.0);
            add(n("attn_v.weight"), vec![e, kv], 0.0);
            add(n("attn_q_norm.weight"), vec![hd], 1.0);
            add(n("attn_k_norm.weight"), vec![hd], 1.0);
            add(n("attn_gate.weight"), vec![e, q], 0.0);
            add(n("attn_output.weight"), vec![q, e], 0.0);
            add(n("post_attention_norm.weight"), vec![e], 1.0);
            add(n("ffn_norm.weight"), vec![e], 1.0);
            add(n("ffn_gate.weight"), vec![e, ff], 0.0);
            add(n("ffn_up.weight"), vec![e, ff], 0.0);
            add(n("ffn_down.weight"), vec![ff, e], 0.0);
            add(n("post_ffw_norm.weight"), vec![e], 1.0);
        }
        t
    }

    fn tiny_model(cfg: Config, tensors: &Tensors) -> MuseGlimmer<'_> {
        MuseGlimmer::build(cfg, |name| {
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

    /// The logits after each token of `tokens`, computed from the formulas
    /// of llama.cpp's graph written out plainly, one token at a time.
    fn reference(c: &Config, t: &Tensors, tokens: &[u32]) -> Vec<Vec<f32>> {
        let w = |name: &str| -> Vec<f32> {
            t[name]
                .1
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect()
        };
        let mv = |m: &[f32], x: &[f32]| -> Vec<f32> {
            m.chunks_exact(x.len())
                .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
                .collect()
        };
        let norm = |x: &[f32], g: Option<&[f32]>, eps: f32| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            (0..x.len())
                .map(|i| x[i] * inv * g.map_or(1.0, |g| g[i]))
                .collect()
        };
        let (e, hd) = (c.n_embd, c.head_dim);
        let group = c.n_head / c.n_head_kv;
        // Per layer, every position's keys and values (per KV head).
        let mut keys = vec![Vec::<Vec<Vec<f32>>>::new(); c.n_layer];
        let mut vals = vec![Vec::<Vec<Vec<f32>>>::new(); c.n_layer];
        let mut all = Vec::new();
        for (p, &tok) in tokens.iter().enumerate() {
            let emb = w("token_embd.weight")[tok as usize * e..][..e].to_vec();
            let mut x = norm(&emb, None, c.eps);
            for il in 0..c.n_layer {
                let n = |s: &str| w(&format!("blk.{il}.{s}"));
                let h = norm(&x, Some(&n("attn_norm.weight")), c.eps);
                let rot = |v: &[f32]| -> Vec<f32> {
                    let mut v = v.to_vec();
                    if c.swa[il] {
                        for i in 0..c.rope_dims / 2 {
                            let th = p as f64
                                * (c.rope_theta_swa as f64)
                                    .powf(-2.0 * i as f64 / c.rope_dims as f64);
                            let (s, co) = (th.sin() as f32, th.cos() as f32);
                            let (a, b) = (v[2 * i], v[2 * i + 1]);
                            v[2 * i] = a * co - b * s;
                            v[2 * i + 1] = a * s + b * co;
                        }
                    }
                    v
                };
                let heads = |m: &str, nh: usize, nw: &str| -> Vec<Vec<f32>> {
                    let y = mv(&n(m), &h);
                    (0..nh)
                        .map(|i| rot(&norm(&y[i * hd..][..hd], Some(&n(nw)), c.eps)))
                        .collect()
                };
                let q = heads("attn_q.weight", c.n_head, "attn_q_norm.weight");
                keys[il].push(heads("attn_k.weight", c.n_head_kv, "attn_k_norm.weight"));
                let v = mv(&n("attn_v.weight"), &h);
                vals[il].push(
                    (0..c.n_head_kv)
                        .map(|i| v[i * hd..][..hd].to_vec())
                        .collect(),
                );
                let from = if c.swa[il] {
                    (p + 1).saturating_sub(c.window)
                } else {
                    0
                };
                let mut attn = Vec::new();
                for (hq, q) in q.iter().enumerate() {
                    let kvh = hq / group;
                    let s: Vec<f32> = (from..=p)
                        .map(|s| {
                            let d: f32 = q.iter().zip(&keys[il][s][kvh]).map(|(a, b)| a * b).sum();
                            d / (hd as f32).sqrt()
                        })
                        .collect();
                    let m = s.iter().cloned().fold(f32::MIN, f32::max);
                    let ex: Vec<f32> = s.iter().map(|v| (v - m).exp()).collect();
                    let z: f32 = ex.iter().sum();
                    let mut o = vec![0.0; hd];
                    for (j, s) in (from..=p).enumerate() {
                        for (o, v) in o.iter_mut().zip(&vals[il][s][kvh]) {
                            *o += ex[j] / z * v;
                        }
                    }
                    attn.extend(o);
                }
                let gate = mv(&n("attn_gate.weight"), &h);
                let gated: Vec<f32> = attn
                    .iter()
                    .zip(&gate)
                    .map(|(a, g)| a / (1.0 + (-g).exp()))
                    .collect();
                let o = mv(&n("attn_output.weight"), &gated);
                let o = norm(&o, Some(&n("post_attention_norm.weight")), 1e-8);
                x = x.iter().zip(&o).map(|(a, b)| a + b).collect();
                let h = norm(&x, Some(&n("ffn_norm.weight")), c.eps);
                let g = mv(&n("ffn_gate.weight"), &h);
                let u = mv(&n("ffn_up.weight"), &h);
                let act: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
                    .collect();
                let f = mv(&n("ffn_down.weight"), &act);
                let f = norm(&f, Some(&n("post_ffw_norm.weight")), 1e-8);
                x = x.iter().zip(&f).map(|(a, b)| a + b).collect();
            }
            let h = norm(&x, Some(&w("output_norm.weight")), c.eps);
            let logits = mv(&w("output.weight"), &h)
                .iter()
                .map(|l| (l * c.logit_scale / c.softcap).tanh() * c.softcap)
                .collect();
            all.push(logits);
        }
        all
    }

    /// Every token's logits match the reference, through a sequence longer
    /// than the window, so the sliding layers drop the oldest tokens.
    #[test]
    fn test_matches_reference_token_by_token() {
        let (c, vocab) = (tiny_config(), 20);
        let tensors = tiny_tensors(&c, vocab);
        let model = tiny_model(c.clone(), &tensors);
        let prompt = [1u32, 5, 9, 2, 14, 7, 3, 11];
        let want = reference(&c, &tensors, &prompt);
        let mut state = model.new_state();
        for (i, &t) in prompt.iter().enumerate() {
            let got = model.forward(&mut state, t, true).unwrap().unwrap();
            assert_eq!(got.len(), vocab);
            assert_close(&got, &want[i]);
        }
    }

    /// The window matters: with it as long as the sequence, the logits
    /// change (else the test above would not check it).
    #[test]
    fn test_window_changes_the_result() {
        let c = tiny_config();
        let tensors = tiny_tensors(&c, 20);
        let prompt = [1u32, 5, 9, 2, 14, 7, 3, 11];
        let wide = Config {
            window: 64,
            ..c.clone()
        };
        let a = reference(&c, &tensors, &prompt).pop().unwrap();
        let b = reference(&wide, &tensors, &prompt).pop().unwrap();
        assert!(a.iter().zip(&b).any(|(a, b)| (a - b).abs() > 1e-3));
        let model = tiny_model(wide.clone(), &tensors);
        let got = model.prefill(&mut model.new_state(), &prompt).unwrap();
        assert_close(&got, &b);
    }

    /// Prefill in one batch matches feeding the tokens one at a time, and
    /// so does a token after it.
    #[test]
    fn test_prefill_matches_token_by_token() {
        let tensors = tiny_tensors(&tiny_config(), 20);
        let model = tiny_model(tiny_config(), &tensors);
        let prompt = [1u32, 5, 9, 2, 14, 7, 3, 11];
        let mut a = model.new_state();
        let batched = model.prefill(&mut a, &prompt).unwrap();
        let mut b = model.new_state();
        let mut stepped = Vec::new();
        for (i, &t) in prompt.iter().enumerate() {
            if let Some(l) = model.forward(&mut b, t, i + 1 == prompt.len()).unwrap() {
                stepped = l;
            }
        }
        assert_close(&batched, &stepped);
        let la = model.forward(&mut a, 4, true).unwrap().unwrap();
        let lb = model.forward(&mut b, 4, true).unwrap().unwrap();
        assert_close(&la, &lb);
    }

    /// A prompt long enough for the attention to work on whole groups of
    /// heads at once gives the same logits as feeding it token by token
    /// (one head at a time), across the window's edge too.
    #[test]
    fn test_long_prefill_matches_token_by_token() {
        let c = tiny_config();
        let tensors = tiny_tensors(&c, 20);
        let model = tiny_model(c.clone(), &tensors);
        let prompt: Vec<u32> = (0..160).map(|i| (i * 7 % 20) as u32).collect();
        let threads = crate::parallel::cpu_threads();
        let group = c.n_head / c.n_head_kv;
        assert_eq!(
            heads_per_unit(prompt.len(), c.n_head, group, threads),
            group
        );
        assert_eq!(heads_per_unit(1, c.n_head, group, threads), 1);
        let batched = model.prefill(&mut model.new_state(), &prompt).unwrap();
        let mut state = model.new_state();
        let mut stepped = Vec::new();
        for (i, &t) in prompt.iter().enumerate() {
            if let Some(l) = model.forward(&mut state, t, i + 1 == prompt.len()).unwrap() {
                stepped = l;
            }
        }
        assert_close(&batched, &stepped);
    }

    /// Muse Glimmer 1.5's attention shape, layer 0 full and layer 1 sliding.
    fn attention_config(window: usize) -> Config {
        let mut c = tiny_config();
        c.n_head = 32;
        c.n_head_kv = 2;
        c.head_dim = 128;
        c.swa = vec![false, true];
        c.window = window;
        c
    }

    /// Queries, keys and values for `n` tokens after `pos` cached rows.
    fn attention_inputs(c: &Config, n: usize, pos: usize) -> [Vec<f32>; 3] {
        let data = |len: usize, seed: u64, scale: f32| -> Vec<f32> {
            (0..len as u64).map(|i| pseudo(i, seed) * scale).collect()
        };
        [
            data(n * c.q_dim(), 3, 6.0),
            data((pos + n) * c.kv_dim(), 1, 4.0),
            data((pos + n) * c.kv_dim(), 2, 1.0),
        ]
    }

    #[test]
    fn test_split_attention_matches_units() {
        let c = attention_config(300);
        let group = c.n_head / c.n_head_kv;
        // Full and sliding layers; one stretch and many; a window shorter
        // and longer than what is cached; several tokens.
        for (il, pos, n) in [
            (0, 0, 1),
            (0, 40, 1),
            (0, 1000, 1),
            (1, 1000, 1),
            (1, 100, 1),
            (0, 700, 3),
            (1, 10, 2),
        ] {
            let [q, k, v] = attention_inputs(&c, n, pos);
            let split = attend_split(&c, il, &q, &k, &v, n, pos);
            let units = attend_units(&c, il, &q, &k, &v, n, pos, group);
            let worst = split
                .iter()
                .zip(&units)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(worst < 1e-5, "layer {il}, pos {pos}, n {n}: off by {worst}");
        }
    }

    /// Time a generated token's attention at a 5000-token context:
    /// `cargo test --release bench_decode_attention -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_decode_attention() {
        let c = attention_config(512);
        let pos = 5000;
        let [q, k, v] = attention_inputs(&c, 1, pos);
        let time = |f: &dyn Fn() -> Vec<f32>| {
            f();
            let t = std::time::Instant::now();
            for _ in 0..50 {
                std::hint::black_box(f());
            }
            t.elapsed().as_secs_f64() / 50.0 * 1e3
        };
        for il in [0, 1] {
            let units = time(&|| attend_units(&c, il, &q, &k, &v, 1, pos, 1));
            let split = time(&|| attend_split(&c, il, &q, &k, &v, 1, pos));
            println!("layer {il}: heads as units {units:.3} ms, split positions {split:.3} ms");
        }
    }

    #[test]
    fn test_heads_per_unit() {
        assert_eq!(heads_per_unit(256, 32, 16, 16), 16);
        assert_eq!(heads_per_unit(1, 32, 16, 16), 1);
        assert_eq!(heads_per_unit(4, 32, 16, 16), 2);
        // A group that can't be halved evenly stays whole.
        assert_eq!(heads_per_unit(1, 12, 3, 16), 3);
    }

    /// A fused `attn_qkv` gives the same results as separate q/k/v.
    #[test]
    fn test_fused_qkv_agrees() {
        let c = tiny_config();
        let tensors = tiny_tensors(&c, 20);
        let mut fused = tensors.clone();
        for il in 0..c.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            let w: Vec<u8> = ["attn_q.weight", "attn_k.weight", "attn_v.weight"]
                .iter()
                .flat_map(|s| fused.remove(&n(s)).unwrap().1)
                .collect();
            let rows = (c.q_dim() + 2 * c.kv_dim()) as u64;
            fused.insert(n("attn_qkv.weight"), (vec![c.n_embd as u64, rows], w));
        }
        let (a, b) = (tiny_model(c.clone(), &tensors), tiny_model(c, &fused));
        assert_eq!(b.layers[0].proj.len(), 2);
        let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let la = a.prefill(&mut a.new_state(), &prompt).unwrap();
        let lb = b.prefill(&mut b.new_state(), &prompt).unwrap();
        assert_close(&la, &lb);
    }

    /// The layer pattern as llama.cpp reads it: a period whose last layer is
    /// full (4 by default), or one flag per layer.
    #[test]
    fn test_swa_layers() {
        let p4 = swa_layers(None, 8).unwrap();
        assert_eq!(p4, [true, true, true, false, true, true, true, false]);
        let p2 = swa_layers(Some(&MetadataValue::UInt32(2)), 4).unwrap();
        assert_eq!(p2, [true, false, true, false]);
        assert_eq!(
            swa_layers(Some(&MetadataValue::UInt32(0)), 2).unwrap(),
            [true, true]
        );
        let flags =
            MetadataValue::Array(vec![MetadataValue::Bool(false), MetadataValue::Bool(true)]);
        assert_eq!(swa_layers(Some(&flags), 2).unwrap(), [false, true]);
        assert!(swa_layers(Some(&flags), 3).is_err());
    }
    /// Prints the five most likely next tokens after the text in the file
    /// SSD_LLM_MUSE_PROMPT, for SSD_LLM_MUSE_GGUF: to see whether two
    /// engines that part ways did so at a near tie.
    #[test]
    #[ignore = "needs SSD_LLM_MUSE_GGUF and SSD_LLM_MUSE_PROMPT"]
    fn test_muse_glimmer_top_logprobs() {
        use crate::inference::qwen3next::Session;
        let (Ok(path), Ok(prompt)) = (
            std::env::var("SSD_LLM_MUSE_GGUF"),
            std::env::var("SSD_LLM_MUSE_PROMPT"),
        ) else {
            eprintln!("SSD_LLM_MUSE_GGUF and SSD_LLM_MUSE_PROMPT not set");
            return;
        };
        let files = SplitModel::open(std::path::Path::new(&path)).unwrap();
        let session = Session::new(&files).unwrap();
        let text = std::fs::read_to_string(prompt).unwrap();
        let tokens = session.tokenize_prompt(&text);
        let mut state = session.model.new_state();
        let logits = session.model.prefill(&mut state, &tokens).unwrap();
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + logits.iter().map(|l| (l - max).exp()).sum::<f32>().ln();
        let mut top: Vec<(usize, f32)> = logits.iter().map(|&l| l - lse).enumerate().collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(i, lp) in &top[..5] {
            let t = session.tokenizer.token_bytes(i as u32);
            eprintln!("{:>8.4} {:?}", lp.exp(), String::from_utf8_lossy(&t));
        }
        eprintln!("after {} tokens", tokens.len());
    }
}
