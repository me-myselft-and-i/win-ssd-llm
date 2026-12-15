//! GLM-4 (`general.architecture = glm4`), e.g. GLM-4-9B-0414 and
//! GLM-4-32B-0414, and GLM-4.5 (`glm4moe`), e.g. GLM-4.5-Air and GLM-4.6.
//! Follows llama.cpp's `src/models/glm4.cpp` and `glm4-moe.cpp`.
//!
//! GLM-4: Llama-like layers with two extra RMS norms, one on the attention
//! output and one on the feed-forward output, each applied before its
//! residual add. Queries, keys and values may have biases (and may be
//! stored as one fused `attn_qkv` matrix). RoPE rotates adjacent pairs, and
//! only the first `rope.dimension_count` dimensions of each head. The
//! feed-forward is SwiGLU with the gate and up projections stored as one
//! `ffn_up` matrix, gate rows first.
//!
//! GLM-4.5: plain pre-norm layers (its `post_attention_norm` is the
//! feed-forward's input norm), the same biased attention with NeoX-style
//! partial RoPE and optional per-head query/key norms, and after the first
//! `leading_dense_block_count` dense layers a mixture of experts: a sigmoid
//! router whose choice is biased by `exp_probs_b`, plus an always-on shared
//! expert (see [`crate::inference::experts`]).
//!
//! The model shares the Qwen3-Next path's state, sessions and server
//! support; see [`crate::inference::qwen3next::Model`].

use crate::inference::experts::{plan_hot_experts, Dense, Ffn, Moe, Routing};
use crate::inference::qmatmul::QMat;
use crate::inference::qwen3next::{
    gpu_for, gpu_prefix, print_gpu_split, project, rms_norm, softmax, LayerState, State,
    PREFILL_CHUNK,
};
use crate::metal::compute::dot_f32_lanes as dot;
use crate::model::dequant::{dequantize, dequantize_into};
use crate::model::gguf::{GgufFile, MetadataValue};
use crate::model::split_gguf::{SplitModel, TensorRef};
use crate::parallel::par_rows_by;
use anyhow::{bail, ensure, Context, Result};

pub const ARCH: &str = "glm4";
/// GLM-4.5's mixture-of-experts architecture.
pub const ARCH_MOE: &str = "glm4moe";

/// The architectures this module runs.
pub fn supports_arch(arch: &str) -> bool {
    arch == ARCH || arch == ARCH_MOE
}

/// GLM-4.5's mixture of experts.
#[derive(Debug, Clone)]
pub struct MoeConfig {
    pub n_expert: usize,
    pub n_used: usize,
    /// Width of each routed expert; the shared expert is `n_shared` times it.
    pub n_ff_exp: usize,
    pub n_shared: usize,
    /// Layers `0..n_dense_lead` have a dense feed-forward instead.
    pub n_dense_lead: usize,
    /// Whether the chosen experts' weights are renormalized to sum to 1.
    pub norm: bool,
    pub scale: f32,
}

#[derive(Debug, Clone)]
pub struct Config {
    /// `glm4` or `glm4moe`.
    pub arch: String,
    /// Layers run; the file may hold `nextn_predict_layers` more (for
    /// multi-token prediction), which are skipped as llama.cpp does.
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// Leading dimensions of each head that RoPE rotates.
    pub rope_dims: usize,
    pub rope_theta: f32,
    /// Width of the dense feed-forwards.
    pub n_ff: usize,
    pub eps: f32,
    /// GLM-4.5's experts; `None` for GLM-4.
    pub moe: Option<MoeConfig>,
}

impl Config {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch = g.architecture();
        ensure!(supports_arch(arch), "architecture {arch} is not GLM-4");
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
        // Multimodal GLM-4V files rotate in sections (M-RoPE).
        if let Some(MetadataValue::Array(a)) = get("rope.dimension_sections") {
            if a.iter().any(|v| v.as_u64().unwrap_or(0) > 0) {
                bail!("GLM-4 files with M-RoPE sections (GLM-4V) are not supported");
            }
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
                "GLM-4 needs keys and values of the same size"
            );
        }
        let all = u("block_count")?;
        let nextn = u("nextn_predict_layers").unwrap_or(0);
        let moe = if arch == ARCH_MOE {
            // llama.cpp: sigmoid unless the file says otherwise.
            let gating = u("expert_gating_func").unwrap_or(2);
            ensure!(
                gating == 2,
                "{arch}.expert_gating_func {gating} is not supported (only sigmoid, 2)"
            );
            ensure!(
                u("expert_group_count").unwrap_or(1) <= 1,
                "grouped expert routing is not supported"
            );
            Some(MoeConfig {
                n_expert: u("expert_count")?,
                n_used: u("expert_used_count")?,
                n_ff_exp: u("expert_feed_forward_length")?,
                n_shared: u("expert_shared_count")?,
                n_dense_lead: u("leading_dense_block_count").unwrap_or(0),
                norm: get("expert_weights_norm")
                    .and_then(|v| match v {
                        MetadataValue::Bool(b) => Some(*b),
                        v => v.as_u32().map(|v| v != 0),
                    })
                    .unwrap_or(false),
                scale: f("expert_weights_scale")
                    .ok()
                    .filter(|&s| s != 0.0)
                    .unwrap_or(1.0),
            })
        } else {
            None
        };
        let cfg = Self {
            arch: arch.to_string(),
            n_layer: all.saturating_sub(nextn),
            n_embd,
            n_head,
            n_head_kv: u("attention.head_count_kv").unwrap_or(n_head),
            head_dim,
            rope_dims: u("rope.dimension_count").unwrap_or(head_dim),
            rope_theta: f("rope.freq_base").unwrap_or(10_000.0),
            n_ff: u("feed_forward_length")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            moe,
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
                && c.moe.as_ref().is_none_or(|m| m.n_used > 0
                    && m.n_used <= m.n_expert
                    && m.n_ff_exp > 0
                    && m.n_shared > 0),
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

    /// GLM-4.5 rotates the halves of each head's rotated part (NeoX), GLM-4
    /// adjacent pairs.
    fn neox(&self) -> bool {
        self.moe.is_some()
    }
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    /// One fused query/key/value matrix, or the three.
    qkv: Vec<QMat<'a>>,
    /// The query, key and value biases, concatenated; empty without.
    qkv_bias: Vec<f32>,
    /// Per-head query and key RMS norms (some GLM-4.5 models).
    qk_norm: Option<(Vec<f32>, Vec<f32>)>,
    wo: QMat<'a>,
    /// The norm on the attention output (GLM-4).
    attn_out_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn: Ffn<'a>,
    /// The norm on the feed-forward output (GLM-4).
    ffn_out_norm: Option<Vec<f32>>,
    /// Whether its attention projections run on the GPU (see [`gpu_prefix`]).
    gpu: bool,
}

impl<'a> Layer<'a> {
    fn gpu_matrices(&self) -> Vec<QMat<'a>> {
        let mut ms = self.qkv.clone();
        ms.push(self.wo);
        ms.extend(self.ffn.gpu_matrices());
        ms
    }
}

pub struct Glm4<'a> {
    pub cfg: Config,
    embd: QMat<'a>,
    output: QMat<'a>,
    output_norm: Vec<f32>,
    layers: Vec<Layer<'a>>,
    /// RoPE frequency of each rotated pair.
    freqs: Vec<f64>,
    vocab: usize,
}

impl<'a> Glm4<'a> {
    pub fn load(model: &'a SplitModel) -> Result<Self> {
        Self::build(Config::from_gguf(&model.gguf)?, |name| model.tensor(name))
    }

    fn build(cfg: Config, get: impl Fn(&str) -> Option<TensorRef<'a>>) -> Result<Self> {
        let c = &cfg;
        let t = |name: &str| -> Result<TensorRef<'a>> {
            get(name).with_context(|| format!("model has no tensor {name}"))
        };
        let mat = |name: &str, cols: usize, rows: usize| -> Result<QMat<'a>> {
            let t = t(name)?;
            let n: u64 = t.dims.iter().product();
            ensure!(
                t.dims.first() == Some(&(cols as u64)) && n == (rows * cols) as u64,
                "{name} has shape {:?}, expected {cols} × {rows}",
                t.dims
            );
            let m = QMat {
                data: t.data,
                dtype: t.dtype,
                rows,
                cols,
            };
            ensure!(
                cols.is_multiple_of(t.dtype.block_size()) && t.data.len() >= rows * m.row_bytes(),
                "{name}: {:?} rows of {cols} do not fit its data",
                t.dtype
            );
            Ok(m)
        };
        let vec = |name: &str, len: usize| -> Result<Vec<f32>> {
            let t = t(name)?;
            let n: u64 = t.dims.iter().product();
            ensure!(
                n == len as u64,
                "{name} has shape {:?}, expected {len}",
                t.dims
            );
            dequantize(t.data, t.dtype, len)
        };
        let has = |name: &str| get(name).is_some();

        let e = c.n_embd;
        let (q_dim, kv_dim) = (c.q_dim(), c.kv_dim());
        let vocab = t("token_embd.weight")?.dims.get(1).copied().unwrap_or(0) as usize;
        let embd = mat("token_embd.weight", e, vocab)?;
        let output = if has("output.weight") {
            mat("output.weight", e, vocab)?
        } else {
            embd
        };

        let mut layers = Vec::with_capacity(c.n_layer);
        for il in 0..c.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            let moe = c.moe.as_ref().filter(|m| il >= m.n_dense_lead);
            ensure!(
                moe.is_some() || !has(&n("ffn_gate_inp.weight")),
                "layer {il} is a mixture of experts; that is the glm4moe architecture"
            );
            let bias = |names: [&str; 3]| -> Result<Vec<f32>> {
                let lens = [q_dim, kv_dim, kv_dim];
                if !names.iter().any(|s| has(&n(s))) {
                    return Ok(Vec::new());
                }
                let mut b = Vec::with_capacity(q_dim + 2 * kv_dim);
                for (s, len) in names.into_iter().zip(lens) {
                    // A missing one of the three is zero.
                    match has(&n(s)) {
                        true => b.extend(vec(&n(s), len)?),
                        false => b.resize(b.len() + len, 0.0),
                    }
                }
                Ok(b)
            };
            let separate = ["attn_q.bias", "attn_k.bias", "attn_v.bias"];
            let (qkv, qkv_bias) = if has(&n("attn_qkv.weight")) {
                let b = if has(&n("attn_qkv.bias")) {
                    vec(&n("attn_qkv.bias"), q_dim + 2 * kv_dim)?
                } else {
                    bias(separate)?
                };
                (vec![mat(&n("attn_qkv.weight"), e, q_dim + 2 * kv_dim)?], b)
            } else {
                (
                    vec![
                        mat(&n("attn_q.weight"), e, q_dim)?,
                        mat(&n("attn_k.weight"), e, kv_dim)?,
                        mat(&n("attn_v.weight"), e, kv_dim)?,
                    ],
                    bias(separate)?,
                )
            };
            let ffn = match moe {
                Some(m) => {
                    let (x, ff, sh) = (m.n_expert, m.n_ff_exp, m.n_ff_exp * m.n_shared);
                    Ffn::Moe(Box::new(Moe {
                        router: mat(&n("ffn_gate_inp.weight"), e, x)?,
                        routing: Routing::Sigmoid {
                            bias: vec(&n("exp_probs_b.bias"), x)?,
                            norm: m.norm,
                            scale: m.scale,
                        },
                        n_used: m.n_used,
                        gate_exps: mat(&n("ffn_gate_exps.weight"), e, x * ff)?,
                        up_exps: mat(&n("ffn_up_exps.weight"), e, x * ff)?,
                        down_exps: mat(&n("ffn_down_exps.weight"), ff, x * e)?,
                        gate_sh: mat(&n("ffn_gate_shexp.weight"), e, sh)?,
                        up_sh: mat(&n("ffn_up_shexp.weight"), e, sh)?,
                        down_sh: mat(&n("ffn_down_shexp.weight"), sh, e)?,
                        sh_gate: None,
                        gpu: false,
                        hot: None,
                    }))
                }
                None => {
                    let ff = c.n_ff;
                    // Gate and up: separate, or stacked in `ffn_up` (gate
                    // rows first).
                    let (gate, up) = if has(&n("ffn_gate.weight")) {
                        (
                            mat(&n("ffn_gate.weight"), e, ff)?,
                            mat(&n("ffn_up.weight"), e, ff)?,
                        )
                    } else {
                        split_rows(mat(&n("ffn_up.weight"), e, 2 * ff)?)
                    };
                    Ffn::Dense(Dense {
                        gate,
                        up,
                        down: mat(&n("ffn_down.weight"), ff, e)?,
                        gpu: false,
                    })
                }
            };
            let qk_norm = if has(&n("attn_q_norm.weight")) {
                Some((
                    vec(&n("attn_q_norm.weight"), c.head_dim)?,
                    vec(&n("attn_k_norm.weight"), c.head_dim)?,
                ))
            } else {
                None
            };
            // GLM-4's post-norms; GLM-4.5's `post_attention_norm` is the
            // feed-forward's input norm.
            let (attn_out_norm, ffn_norm, ffn_out_norm) = if c.moe.is_some() {
                (None, vec(&n("post_attention_norm.weight"), e)?, None)
            } else {
                (
                    Some(vec(&n("post_attention_norm.weight"), e)?),
                    vec(&n("ffn_norm.weight"), e)?,
                    Some(vec(&n("post_ffw_norm.weight"), e)?),
                )
            };
            layers.push(Layer {
                attn_norm: vec(&n("attn_norm.weight"), e)?,
                qkv,
                qkv_bias,
                qk_norm,
                wo: mat(&n("attn_output.weight"), q_dim, e)?,
                attn_out_norm,
                ffn_norm,
                ffn,
                ffn_out_norm,
                gpu: false,
            });
        }

        if let Some(n) = gpu_prefix(layers.iter().map(Layer::gpu_matrices)) {
            for l in &mut layers[..n] {
                l.gpu = true;
                l.ffn.set_gpu(true);
            }
            print_gpu_split(n, layers.len());
            // The output head is used for every token: it goes before the
            // experts, which get the rest.
            if let Some(gpu) = gpu_for(&[output]) {
                gpu.ensure_resident(&[output.gpu()]);
            }
            if let Some((cap, bytes)) = plan_hot_experts(layers.iter_mut().map(|l| &mut l.ffn)) {
                println!(
                    "Hot experts: up to {cap} per layer kept in VRAM ({:.1} GB)",
                    bytes as f64 / 1e9
                );
            }
        }

        Ok(Self {
            embd,
            output,
            output_norm: vec("output_norm.weight", e)?,
            layers,
            freqs: rope_freqs(c.rope_dims, c.rope_theta),
            vocab,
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

    /// Each token's embedding (n × n_embd).
    fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let e = self.cfg.n_embd;
        let mut x = vec![0.0f32; tokens.len() * e];
        let rb = self.embd.row_bytes();
        for (&tok, x) in tokens.iter().zip(x.chunks_exact_mut(e)) {
            ensure!(
                (tok as usize) < self.vocab,
                "token {tok} outside the vocabulary"
            );
            let at = tok as usize * rb;
            dequantize_into(&self.embd.data[at..at + rb], self.embd.dtype, x)?;
        }
        Ok(x)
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
        let mut x = self.embed(tokens)?;

        for (il, l) in self.layers.iter().enumerate() {
            let h = normed(&x, &l.attn_norm, e, c.eps);
            let mut a = self.attention(il, l, &h, n, state, pos)?;
            add_normed(&mut x, &mut a, l.attn_out_norm.as_deref(), e, c.eps);

            let h = normed(&x, &l.ffn_norm, e, c.eps);
            let mut f = l.ffn.forward(&h, n)?;
            add_normed(&mut x, &mut f, l.ffn_out_norm.as_deref(), e, c.eps);
        }
        state.pos += n;

        if !want_logits {
            return Ok(None);
        }
        let mut h = x[(n - 1) * e..].to_vec();
        rms_norm(&mut h, &self.output_norm, c.eps);
        Ok(Some(project(true, &[self.output], &h, 1)?.remove(0)))
    }

    /// Attention of layer `il` for `n` tokens at positions `pos..` (inputs
    /// `h`, n × n_embd), after the output projection. The tokens' keys and
    /// values are appended to the layer's cache first.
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
        let [mut q, mut k, v] = self.qkv(l, h, n)?;
        let rotate = |x: &mut [f32], width: usize, norm: Option<&[f32]>| {
            for (t, row) in x.chunks_exact_mut(width).enumerate() {
                for head in row.chunks_exact_mut(hd) {
                    if let Some(w) = norm {
                        rms_norm(head, w, c.eps);
                    }
                    match c.neox() {
                        true => rope_neox(head, &self.freqs, pos + t),
                        false => rope(head, &self.freqs, pos + t),
                    }
                }
            }
        };
        let (qn, kn) = match &l.qk_norm {
            Some((q, k)) => (Some(q.as_slice()), Some(k.as_slice())),
            None => (None, None),
        };
        rotate(&mut q, q_dim, qn);
        rotate(&mut k, kv_dim, kn);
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

        // Causal attention for every (token, head) pair in parallel.
        let group = c.n_head / c.n_head_kv;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0; n * q_dim];
        let work = n * c.n_head * (pos + n) * hd * 2;
        par_rows_by(&mut out, hd, work, |first, o| {
            let mut scores = Vec::new();
            for (i, o) in o.chunks_exact_mut(hd).enumerate() {
                let (t, head) = ((first + i) / c.n_head, (first + i) % c.n_head);
                let kv = (head / group) * hd;
                let q = &q[t * q_dim + head * hd..][..hd];
                let p = pos + t;
                scores.clear();
                scores.extend((0..=p).map(|s| dot(q, &k_cache[s * kv_dim + kv..][..hd]) * scale));
                softmax(&mut scores);
                o.fill(0.0);
                for (s, &w) in scores.iter().enumerate() {
                    for (o, &v) in o.iter_mut().zip(&v_cache[s * kv_dim + kv..][..hd]) {
                        *o += w * v;
                    }
                }
            }
        });
        Ok(project(l.gpu, &[l.wo], &out, n)?.remove(0))
    }

    /// The queries, keys and values of `n` tokens (rows of q_dim, kv_dim
    /// and kv_dim), biases added.
    fn qkv(&self, l: &Layer, h: &[f32], n: usize) -> Result<[Vec<f32>; 3]> {
        let (q_dim, kv_dim) = (self.cfg.q_dim(), self.cfg.kv_dim());
        let dims = [q_dim, kv_dim, kv_dim];
        let outs = project(l.gpu, &l.qkv, h, n)?;
        let mut qkv: [Vec<f32>; 3] = if let [fused] = &outs[..] {
            let mut parts = dims.map(|d| Vec::with_capacity(n * d));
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
        if !l.qkv_bias.is_empty() {
            let mut at = 0;
            for (x, d) in qkv.iter_mut().zip(dims) {
                let b = &l.qkv_bias[at..at + d];
                x.chunks_exact_mut(d)
                    .for_each(|x| x.iter_mut().zip(b).for_each(|(x, b)| *x += b));
                at += d;
            }
        }
        Ok(qkv)
    }
}

/// The two halves of a matrix's rows, as two matrices.
fn split_rows(m: QMat) -> (QMat, QMat) {
    let half = m.rows / 2;
    let (a, b) = m.data.split_at(half * m.row_bytes());
    let part = |data| QMat {
        data,
        rows: half,
        ..m
    };
    (part(a), part(b))
}

/// RMS-normed copies of the rows of `x` (rows of `e`).
fn normed(x: &[f32], w: &[f32], e: usize, eps: f32) -> Vec<f32> {
    let mut h = x.to_vec();
    h.chunks_exact_mut(e).for_each(|h| rms_norm(h, w, eps));
    h
}

/// Norm each row of `y` (when there is a norm) and add it to the residual
/// `x`.
fn add_normed(x: &mut [f32], y: &mut [f32], w: Option<&[f32]>, e: usize, eps: f32) {
    for (x, y) in x.chunks_exact_mut(e).zip(y.chunks_exact_mut(e)) {
        if let Some(w) = w {
            rms_norm(y, w, eps);
        }
        x.iter_mut().zip(y.iter()).for_each(|(x, y)| *x += y);
    }
}

/// The frequency of each of the `dims / 2` rotated pairs.
fn rope_freqs(dims: usize, theta: f32) -> Vec<f64> {
    (0..dims / 2)
        .map(|i| (theta as f64).powf(-2.0 * i as f64 / dims as f64))
        .collect()
}

/// RoPE on adjacent pairs (2i, 2i + 1) of the first `2 × freqs.len()`
/// dimensions (ggml's normal mode); the rest are left alone.
fn rope(x: &mut [f32], freqs: &[f64], pos: usize) {
    let (pairs, _) = x.as_chunks_mut::<2>();
    for ([a, b], &f) in pairs.iter_mut().zip(freqs) {
        let (sin, cos) = (pos as f64 * f).sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
    }
}

/// NeoX-style RoPE: pairs (i, i + freqs.len()) of the first
/// `2 × freqs.len()` dimensions; the rest are left alone.
fn rope_neox(x: &mut [f32], freqs: &[f64], pos: usize) {
    let half = freqs.len();
    for (i, &f) in freqs.iter().enumerate() {
        let (sin, cos) = (pos as f64 * f).sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos - b * sin;
        x[i + half] = a * sin + b * cos;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::qwen3next::Session;
    use crate::model::gguf::GgmlType;
    use std::collections::HashMap;

    type Tensors = HashMap<String, (Vec<u64>, Vec<u8>)>;

    /// In [-0.5, 0.5), a multiple of 1/1024: the weights built from it
    /// (around 0 or 1) are exact in fp16, as the GPU holds them.
    fn pseudo(i: u64, seed: u64) -> f32 {
        let h = (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed.wrapping_mul(0xBF58_476D_1CE4_E5B9))
            .rotate_left(17)
            .wrapping_mul(0x94D0_49BB_1331_11EB);
        (h >> 54) as f32 / 1024.0 - 0.5
    }

    fn tiny_config() -> Config {
        Config {
            arch: ARCH.into(),
            moe: None,
            n_layer: 3,
            n_embd: 16,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 8,
            rope_dims: 4,
            rope_theta: 10_000.0,
            n_ff: 32,
            eps: 1e-5,
        }
    }

    /// GLM-4.5-like: a dense first layer, then four experts with two used
    /// per token, a shared expert, and per-head query/key norms.
    fn tiny_moe_config(n_layer: usize, n_dense_lead: usize) -> Config {
        Config {
            arch: ARCH_MOE.into(),
            moe: Some(MoeConfig {
                n_expert: 4,
                n_used: 2,
                n_ff_exp: 8,
                n_shared: 1,
                n_dense_lead,
                norm: true,
                scale: 2.5,
            }),
            n_layer,
            ..tiny_config()
        }
    }

    /// GLM-4.5's layout: pre-norm layers, `post_attention_norm` before the
    /// feed-forward, packed experts with a selection bias.
    fn tiny_moe_tensors(c: &Config, vocab: usize) -> Tensors {
        let mut t = Tensors::new();
        let mut seed = 100;
        let mut add = |name: String, dims: Vec<u64>, around: f32| {
            seed += 1;
            let n: u64 = dims.iter().product();
            t.insert(name, (dims, bytes(&values(n, seed, around))));
        };
        let m = c.moe.as_ref().unwrap();
        let (e, v) = (c.n_embd as u64, vocab as u64);
        let (q, kv, ff) = (c.q_dim() as u64, c.kv_dim() as u64, c.n_ff as u64);
        let (x, fx, hd) = (m.n_expert as u64, m.n_ff_exp as u64, c.head_dim as u64);
        add("token_embd.weight".into(), vec![e, v], 0.0);
        add("output_norm.weight".into(), vec![e], 1.0);
        add("output.weight".into(), vec![e, v], 0.0);
        for il in 0..c.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            add(n("attn_norm.weight"), vec![e], 1.0);
            add(n("attn_q.weight"), vec![e, q], 0.0);
            add(n("attn_k.weight"), vec![e, kv], 0.0);
            add(n("attn_v.weight"), vec![e, kv], 0.0);
            add(n("attn_q.bias"), vec![q], 0.0);
            add(n("attn_k.bias"), vec![kv], 0.0);
            add(n("attn_v.bias"), vec![kv], 0.0);
            add(n("attn_q_norm.weight"), vec![hd], 1.0);
            add(n("attn_k_norm.weight"), vec![hd], 1.0);
            add(n("attn_output.weight"), vec![q, e], 0.0);
            add(n("post_attention_norm.weight"), vec![e], 1.0);
            if il < m.n_dense_lead {
                add(n("ffn_gate.weight"), vec![e, ff], 0.0);
                add(n("ffn_up.weight"), vec![e, ff], 0.0);
                add(n("ffn_down.weight"), vec![ff, e], 0.0);
            } else {
                add(n("ffn_gate_inp.weight"), vec![e, x], 0.0);
                add(n("exp_probs_b.bias"), vec![x], 0.0);
                add(n("ffn_gate_exps.weight"), vec![e, fx, x], 0.0);
                add(n("ffn_up_exps.weight"), vec![e, fx, x], 0.0);
                add(n("ffn_down_exps.weight"), vec![fx, e, x], 0.0);
                add(n("ffn_gate_shexp.weight"), vec![e, fx], 0.0);
                add(n("ffn_up_shexp.weight"), vec![e, fx], 0.0);
                add(n("ffn_down_shexp.weight"), vec![fx, e], 0.0);
            }
        }
        t
    }

    fn values(n: u64, seed: u64, around: f32) -> Vec<f32> {
        (0..n).map(|i| around + pseudo(i, seed)).collect()
    }

    fn bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// GLM-4's layout as converted from Hugging Face: separate q/k/v with
    /// biases, gate and up stacked in `ffn_up`, a separate output head.
    fn tiny_tensors(c: &Config, vocab: usize) -> Tensors {
        let mut t = Tensors::new();
        let mut seed = 0;
        let mut add = |name: String, dims: Vec<u64>, around: f32| {
            seed += 1;
            let n: u64 = dims.iter().product();
            t.insert(name, (dims, bytes(&values(n, seed, around))));
        };
        let (e, v) = (c.n_embd as u64, vocab as u64);
        let (q, kv, ff) = (c.q_dim() as u64, c.kv_dim() as u64, c.n_ff as u64);
        add("token_embd.weight".into(), vec![e, v], 0.0);
        add("output_norm.weight".into(), vec![e], 1.0);
        add("output.weight".into(), vec![e, v], 0.0);
        for il in 0..c.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            add(n("attn_norm.weight"), vec![e], 1.0);
            add(n("attn_q.weight"), vec![e, q], 0.0);
            add(n("attn_k.weight"), vec![e, kv], 0.0);
            add(n("attn_v.weight"), vec![e, kv], 0.0);
            add(n("attn_q.bias"), vec![q], 0.0);
            add(n("attn_k.bias"), vec![kv], 0.0);
            add(n("attn_v.bias"), vec![kv], 0.0);
            add(n("attn_output.weight"), vec![q, e], 0.0);
            add(n("post_attention_norm.weight"), vec![e], 1.0);
            add(n("ffn_norm.weight"), vec![e], 1.0);
            add(n("ffn_up.weight"), vec![e, 2 * ff], 0.0);
            add(n("ffn_down.weight"), vec![ff, e], 0.0);
            add(n("post_ffw_norm.weight"), vec![e], 1.0);
        }
        t
    }

    /// The same weights in the other layout: q/k/v fused into `attn_qkv`
    /// with one bias, and separate `ffn_gate` and `ffn_up`.
    fn fused_layout(c: &Config, t: &Tensors) -> Tensors {
        let mut out = t.clone();
        let take = |out: &mut Tensors, name: String| out.remove(&name).unwrap().1;
        let e = c.n_embd as u64;
        for il in 0..c.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            let w = [
                take(&mut out, n("attn_q.weight")),
                take(&mut out, n("attn_k.weight")),
                take(&mut out, n("attn_v.weight")),
            ]
            .concat();
            let b = [
                take(&mut out, n("attn_q.bias")),
                take(&mut out, n("attn_k.bias")),
                take(&mut out, n("attn_v.bias")),
            ]
            .concat();
            let rows = (c.q_dim() + 2 * c.kv_dim()) as u64;
            out.insert(n("attn_qkv.weight"), (vec![e, rows], w));
            out.insert(n("attn_qkv.bias"), (vec![rows], b));
            let up = take(&mut out, n("ffn_up.weight"));
            let (g, u) = up.split_at(up.len() / 2);
            out.insert(n("ffn_gate.weight"), (vec![e, c.n_ff as u64], g.to_vec()));
            out.insert(n("ffn_up.weight"), (vec![e, c.n_ff as u64], u.to_vec()));
        }
        out
    }

    fn tiny_model(cfg: Config, tensors: &Tensors) -> Glm4<'_> {
        Glm4::build(cfg, |name| {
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

    /// Prefill in one batch must match feeding the tokens one at a time.
    #[test]
    fn test_prefill_matches_token_by_token() {
        let vocab = 16;
        let tensors = tiny_tensors(&tiny_config(), vocab);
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
        assert_eq!(batched.len(), vocab);
        assert_close(&batched, &stepped);
        let la = model.forward(&mut a, 4, true).unwrap().unwrap();
        let lb = model.forward(&mut b, 4, true).unwrap().unwrap();
        assert_close(&la, &lb);
    }

    /// Fused q/k/v and gate/up give the same results as separate ones.
    #[test]
    fn test_fused_and_separate_layouts_agree() {
        let c = tiny_config();
        let tensors = tiny_tensors(&c, 16);
        let fused = fused_layout(&c, &tensors);
        let (a, b) = (tiny_model(c.clone(), &tensors), tiny_model(c, &fused));
        assert_eq!(a.layers[0].qkv.len(), 3);
        assert_eq!(b.layers[0].qkv.len(), 1);
        let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let la = a.prefill(&mut a.new_state(), &prompt).unwrap();
        let lb = b.prefill(&mut b.new_state(), &prompt).unwrap();
        assert_close(&la, &lb);
    }

    /// One layer, one token, checked against the formulas written out: the
    /// post-norms, the biases, the stacked gate/up order and SwiGLU. With
    /// one token, attention returns that token's values.
    #[test]
    fn test_single_token_matches_reference() {
        let c = Config {
            n_layer: 1,
            ..tiny_config()
        };
        let tensors = tiny_tensors(&c, 16);
        let model = tiny_model(c.clone(), &tensors);
        let w = |name: &str| -> Vec<f32> {
            tensors[name]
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
        let norm = |x: &[f32], g: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0 / (ms + c.eps).sqrt();
            x.iter().zip(g).map(|(v, g)| v * inv * g).collect()
        };
        let add =
            |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(a, b)| a + b).collect() };
        let e = c.n_embd;
        let tok = 7usize;
        let x = w("token_embd.weight")[tok * e..][..e].to_vec();

        let h = norm(&x, &w("blk.0.attn_norm.weight"));
        let v = add(&mv(&w("blk.0.attn_v.weight"), &h), &w("blk.0.attn_v.bias"));
        // Each query head reads its group's value head.
        let group = c.n_head / c.n_head_kv;
        let attn: Vec<f32> = (0..c.n_head)
            .flat_map(|hq| v[(hq / group) * c.head_dim..][..c.head_dim].to_vec())
            .collect();
        let o = mv(&w("blk.0.attn_output.weight"), &attn);
        let x = add(&x, &norm(&o, &w("blk.0.post_attention_norm.weight")));
        let h = norm(&x, &w("blk.0.ffn_norm.weight"));
        let gu = mv(&w("blk.0.ffn_up.weight"), &h);
        let (g, u) = gu.split_at(c.n_ff);
        let act: Vec<f32> = g
            .iter()
            .zip(u)
            .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        let f = mv(&w("blk.0.ffn_down.weight"), &act);
        let x = add(&x, &norm(&f, &w("blk.0.post_ffw_norm.weight")));
        let want = mv(&w("output.weight"), &norm(&x, &w("output_norm.weight")));

        let got = model
            .forward(&mut model.new_state(), tok as u32, true)
            .unwrap()
            .unwrap();
        assert_close(&got, &want);
    }

    /// GLM-4.5: prefill in one batch (experts grouped over the tokens) must
    /// match feeding the tokens one at a time.
    #[test]
    fn test_moe_prefill_matches_token_by_token() {
        let vocab = 16;
        let c = tiny_moe_config(3, 1);
        let tensors = tiny_moe_tensors(&c, vocab);
        let model = tiny_model(c, &tensors);
        assert!(matches!(model.layers[0].ffn, Ffn::Dense(_)));
        assert!(matches!(model.layers[1].ffn, Ffn::Moe(_)));
        assert!(model.layers[0].qk_norm.is_some() && model.layers[0].attn_out_norm.is_none());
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
    }

    /// One GLM-4.5 mixture-of-experts layer, one token, against the
    /// formulas written out: pre-norm attention without output norm, the
    /// feed-forward input norm, sigmoid routing chosen with the bias but
    /// weighted without it, renormalized and scaled, plus the shared expert.
    #[test]
    fn test_moe_single_token_matches_reference() {
        let c = tiny_moe_config(1, 0);
        let m = c.moe.clone().unwrap();
        let tensors = tiny_moe_tensors(&c, 16);
        let model = tiny_model(c.clone(), &tensors);
        let w = |name: &str| -> Vec<f32> {
            tensors[name]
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
        let norm = |x: &[f32], g: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0 / (ms + c.eps).sqrt();
            x.iter().zip(g).map(|(v, g)| v * inv * g).collect()
        };
        let add =
            |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(a, b)| a + b).collect() };
        let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
        let swiglu = |g: &[f32], u: &[f32]| -> Vec<f32> {
            g.iter().zip(u).map(|(&g, &u)| g * sig(g) * u).collect()
        };
        let (e, ff) = (c.n_embd, m.n_ff_exp);
        let tok = 7usize;
        let x = w("token_embd.weight")[tok * e..][..e].to_vec();

        let h = norm(&x, &w("blk.0.attn_norm.weight"));
        let v = add(&mv(&w("blk.0.attn_v.weight"), &h), &w("blk.0.attn_v.bias"));
        let group = c.n_head / c.n_head_kv;
        let attn: Vec<f32> = (0..c.n_head)
            .flat_map(|hq| v[(hq / group) * c.head_dim..][..c.head_dim].to_vec())
            .collect();
        let x = add(&x, &mv(&w("blk.0.attn_output.weight"), &attn));

        let h = norm(&x, &w("blk.0.post_attention_norm.weight"));
        let probs: Vec<f32> = mv(&w("blk.0.ffn_gate_inp.weight"), &h)
            .into_iter()
            .map(sig)
            .collect();
        let bias = w("blk.0.exp_probs_b.bias");
        let mut order: Vec<usize> = (0..m.n_expert).collect();
        order.sort_by(|&a, &b| (probs[b] + bias[b]).total_cmp(&(probs[a] + bias[a])));
        let chosen = &order[..m.n_used];
        let total: f32 = chosen.iter().map(|&i| probs[i]).sum();
        let (gx, ux, dx) = (
            w("blk.0.ffn_gate_exps.weight"),
            w("blk.0.ffn_up_exps.weight"),
            w("blk.0.ffn_down_exps.weight"),
        );
        let mut y = vec![0.0f32; e];
        for &i in chosen {
            let g = mv(&gx[i * ff * e..][..ff * e], &h);
            let u = mv(&ux[i * ff * e..][..ff * e], &h);
            let o = mv(&dx[i * e * ff..][..e * ff], &swiglu(&g, &u));
            let wt = probs[i] / total * m.scale;
            y.iter_mut().zip(&o).for_each(|(y, o)| *y += wt * o);
        }
        let g = mv(&w("blk.0.ffn_gate_shexp.weight"), &h);
        let u = mv(&w("blk.0.ffn_up_shexp.weight"), &h);
        let y = add(&y, &mv(&w("blk.0.ffn_down_shexp.weight"), &swiglu(&g, &u)));
        let x = add(&x, &y);
        let want = mv(&w("output.weight"), &norm(&x, &w("output_norm.weight")));

        let got = model
            .forward(&mut model.new_state(), tok as u32, true)
            .unwrap()
            .unwrap();
        assert_close(&got, &want);
    }

    #[test]
    fn test_rope_neox_rotates_halves_of_the_first_dims() {
        let freqs = rope_freqs(4, 10_000.0);
        let mut x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        rope_neox(&mut x, &freqs, 3);
        assert_eq!([x[4], x[5]], [5.0, 6.0]);
        // Pair (0, 2) turns by 3 radians, pair (1, 3) by 3 / 100.
        let (s, co) = 3.0f32.sin_cos();
        assert!((x[0] - (co - 3.0 * s)).abs() < 1e-6 && (x[2] - (s + 3.0 * co)).abs() < 1e-6);
        let (s, co) = 0.03f32.sin_cos();
        assert!((x[1] - (2.0 * co - 4.0 * s)).abs() < 1e-6);
        assert!((x[3] - (2.0 * s + 4.0 * co)).abs() < 1e-6);
    }

    #[test]
    fn test_rope_rotates_adjacent_pairs_of_the_first_dims() {
        let freqs = rope_freqs(4, 10_000.0);
        let mut x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        rope(&mut x, &freqs, 3);
        // The last two dimensions are not rotated.
        assert_eq!([x[4], x[5]], [5.0, 6.0]);
        // Pair 0 turns by 3 radians, pair 1 by 3 / 100.
        let (s, co) = 3.0f32.sin_cos();
        assert!((x[0] - (co - 2.0 * s)).abs() < 1e-6 && (x[1] - (s + 2.0 * co)).abs() < 1e-6);
        let (s, co) = 0.03f32.sin_cos();
        assert!((x[2] - (3.0 * co - 4.0 * s)).abs() < 1e-6);
        assert!((x[3] - (3.0 * s + 4.0 * co)).abs() < 1e-6);
    }

    /// Top next-token log-probabilities after a chat prompt, for comparing
    /// with another runtime on the same model.
    #[test]
    #[ignore = "needs SSD_LLM_GLM4_GGUF"]
    fn test_glm4_top_logprobs() {
        let Ok(path) = std::env::var("SSD_LLM_GLM4_GGUF") else {
            eprintln!("SSD_LLM_GLM4_GGUF not set");
            return;
        };
        let files = SplitModel::open(std::path::Path::new(&path)).unwrap();
        let session = Session::new(&files).unwrap();
        let text = session.template.prompt(
            None,
            "Write a haiku about autumn, then translate it into French.",
        );
        let tokens = session.tokenize_prompt(&text);
        let mut state = session.model.new_state();
        let logits = session.model.prefill(&mut state, &tokens).unwrap();
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + logits.iter().map(|l| (l - max).exp()).sum::<f32>().ln();
        let mut top: Vec<(usize, f32)> = logits.iter().map(|&l| l - lse).enumerate().collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        let show: Vec<(String, f32)> = top[..3]
            .iter()
            .map(|&(i, lp)| {
                let t = session.tokenizer.token_bytes(i as u32);
                (String::from_utf8_lossy(&t).into_owned(), lp)
            })
            .collect();
        eprintln!("{} tokens {tokens:?} → {show:?}", tokens.len());
    }
}
