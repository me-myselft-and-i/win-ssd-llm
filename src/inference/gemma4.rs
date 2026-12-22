//! Gemma 4 (`general.architecture = gemma4`), the dense variants (E2B, E4B,
//! 12B, 31B). Follows llama.cpp's `src/models/gemma4.cpp`.
//!
//! Each layer is pre- and post-normed attention followed by a pre- and
//! post-normed GELU feed-forward. Five of every six layers attend to a
//! sliding window of recent tokens with small heads; the others attend to
//! everything with heads twice as wide, and RoPE rotates only part of them
//! (`rope_freqs` turns the rest off). Queries, keys and values are
//! RMS-normed per head and attention is not scaled by 1/√d. The last
//! `shared_kv_layers` layers have no keys or values of their own: they
//! read those of the last earlier layer of the same kind.
//!
//! Per-layer embeddings (PLE): every token also looks up a small vector per
//! layer (`per_layer_token_embd`), mixed with a projection of its embedding.
//! After each layer's feed-forward, a gated projection of that vector is
//! added to the residual. Each layer's output is then scaled by a constant,
//! and the logits are soft-capped with tanh.
//!
//! The model shares the Qwen3-Next path's state, sessions and server
//! support; see [`crate::inference::qwen3next::Model`].

use crate::cuda::{CudaGpu, GpuSlot};
use crate::inference::qmatmul::{project_cpu, QMat};
use crate::inference::qwen3next::{
    attention_gpu, gpu_prefix, place_output, print_gpu_split, project, rms_norm, softmax, take2,
    LayerState, State, PREFILL_CHUNK,
};
use crate::metal::compute::dot_f32_lanes as dot;
use crate::model::dequant::{dequantize, dequantize_into};
use crate::model::gguf::{GgufFile, MetadataValue};
use crate::model::split_gguf::{SplitModel, TensorRef};
use crate::parallel::par_rows_by;
use anyhow::{bail, ensure, Context, Result};

pub const ARCH: &str = "gemma4";

#[derive(Debug, Clone)]
pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: Vec<usize>,
    pub n_head_kv: Vec<usize>,
    /// Feed-forward width of each layer.
    pub n_ff: Vec<usize>,
    /// Head size of the full-attention layers.
    pub head_dim: usize,
    /// Head size of the sliding-window layers.
    pub head_dim_swa: usize,
    pub rope_dims: usize,
    pub rope_dims_swa: usize,
    pub rope_theta: f32,
    pub rope_theta_swa: f32,
    /// Tokens a sliding-window layer attends to, its own included.
    pub window: usize,
    /// Whether each layer uses the sliding window.
    pub swa: Vec<bool>,
    /// Layers `0..n_layer_kv` compute keys and values; the rest reuse them.
    pub n_layer_kv: usize,
    /// Size of each layer's per-layer embedding; 0 without PLE.
    pub n_embd_per_layer: usize,
    pub eps: f32,
    pub softcap: Option<f32>,
}

impl Config {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch = g.architecture();
        ensure!(arch == ARCH, "architecture {arch} is not {ARCH}");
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
        if get("expert_count").is_some_and(|v| v.as_u32().unwrap_or(0) > 0) {
            bail!("Gemma 4 mixture-of-experts models are not supported yet; the dense ones are");
        }
        let n_layer = u("block_count")?;
        // A value that is either one number for all layers or one per layer.
        let per_layer = |k: &str| -> Result<Vec<usize>> {
            match get(k) {
                Some(MetadataValue::Array(a)) => {
                    ensure!(a.len() == n_layer, "{arch}.{k} has {} entries", a.len());
                    a.iter()
                        .map(|v| {
                            v.as_u64()
                                .map(|v| v as usize)
                                .with_context(|| format!("{arch}.{k} holds a non-integer"))
                        })
                        .collect()
                }
                Some(v) => Ok(vec![
                    v.as_u32()
                        .with_context(|| format!("{arch}.{k} is not an integer"))?
                        as usize;
                    n_layer
                ]),
                None => bail!("GGUF metadata has no {arch}.{k}"),
            }
        };
        let swa = match get("attention.sliding_window_pattern") {
            Some(MetadataValue::Array(a)) if a.len() == n_layer => a
                .iter()
                .map(|v| match v {
                    MetadataValue::Bool(b) => Ok(*b),
                    v => Ok(v.as_u32().context("non-boolean sliding_window_pattern")? != 0),
                })
                .collect::<Result<Vec<bool>>>()?,
            _ => bail!("GGUF metadata has no per-layer {arch}.attention.sliding_window_pattern"),
        };
        let head_dim = u("attention.key_length")?;
        let head_dim_swa = u("attention.key_length_swa")?;
        ensure!(
            u("attention.value_length")? == head_dim
                && u("attention.value_length_swa")? == head_dim_swa,
            "Gemma 4 needs keys and values of the same size"
        );
        let shared = u("attention.shared_kv_layers").unwrap_or(0);
        let cfg = Self {
            n_layer,
            n_embd: u("embedding_length")?,
            n_head: per_layer("attention.head_count")?,
            n_head_kv: per_layer("attention.head_count_kv")?,
            n_ff: per_layer("feed_forward_length")?,
            head_dim,
            head_dim_swa,
            rope_dims: u("rope.dimension_count").unwrap_or(head_dim),
            rope_dims_swa: u("rope.dimension_count_swa").unwrap_or(head_dim_swa),
            rope_theta: f("rope.freq_base")?,
            rope_theta_swa: f("rope.freq_base_swa").unwrap_or(10_000.0),
            window: u("attention.sliding_window")?,
            swa,
            n_layer_kv: n_layer.saturating_sub(shared),
            n_embd_per_layer: u("embedding_length_per_layer_input").unwrap_or(0),
            eps: f("attention.layer_norm_rms_epsilon")?,
            softcap: f("final_logit_softcapping").ok().filter(|&c| c > 0.0),
        };
        let c = &cfg;
        ensure!(
            c.n_layer > 0
                && c.n_layer_kv >= 2
                && c.window > 0
                && c.rope_dims <= c.head_dim
                && c.rope_dims_swa <= c.head_dim_swa
                && c.rope_dims.is_multiple_of(2)
                && c.rope_dims_swa.is_multiple_of(2)
                && (0..c.n_layer).all(|il| {
                    let src = c.kv_source(il);
                    c.n_head_kv[il] > 0
                        && c.n_head[il].is_multiple_of(c.n_head_kv[il])
                        && c.n_ff[il] > 0
                        && c.swa[src] == c.swa[il]
                        && c.n_head_kv[src] == c.n_head_kv[il]
                }),
            "inconsistent {arch} hyperparameters: {cfg:?}"
        );
        Ok(cfg)
    }

    pub fn head_dim_of(&self, il: usize) -> usize {
        if self.swa[il] {
            self.head_dim_swa
        } else {
            self.head_dim
        }
    }

    /// The layer whose keys and values layer `il` attends to: itself, or
    /// for a layer without its own, the last earlier one of the same kind.
    pub fn kv_source(&self, il: usize) -> usize {
        if il < self.n_layer_kv {
            il
        } else if self.swa[il] {
            self.n_layer_kv - 2
        } else {
            self.n_layer_kv - 1
        }
    }
}

/// A layer's per-layer-embedding block.
struct LayerPle<'a> {
    inp_gate: QMat<'a>,
    proj: QMat<'a>,
    post_norm: Vec<f32>,
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    wq: QMat<'a>,
    /// Key and (optional, else the keys are used) value projections; `None`
    /// on layers that read another layer's keys and values.
    kv: Option<(QMat<'a>, Option<QMat<'a>>)>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wo: QMat<'a>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: QMat<'a>,
    up: QMat<'a>,
    down: QMat<'a>,
    post_ffn_norm: Vec<f32>,
    ple: Option<LayerPle<'a>>,
    out_scale: f32,
    /// The GPU its projections run on (see [`plan_gpu_layers`]).
    gpu: GpuSlot,
}

impl<'a> Layer<'a> {
    fn gpu_matrices(&self) -> Vec<QMat<'a>> {
        let mut ms = vec![self.wq, self.wo, self.gate, self.up, self.down];
        if let Some((k, v)) = self.kv {
            ms.push(k);
            ms.extend(v);
        }
        if let Some(p) = &self.ple {
            ms.extend([p.inp_gate, p.proj]);
        }
        ms
    }
}

/// Plan which layers run on which GPU (see [`gpu_prefix`]).
fn plan_gpu_layers(layers: &mut [Layer]) -> Option<Vec<&'static CudaGpu>> {
    let placed = gpu_prefix(layers.iter().map(|l| (l.gpu_matrices(), 0)))?;
    for (l, &gpu) in layers.iter_mut().zip(&placed) {
        l.gpu = Some(gpu);
    }
    Some(placed)
}

pub struct Gemma4<'a> {
    pub cfg: Config,
    embd: QMat<'a>,
    output: QMat<'a>,
    /// The GPU the output head runs on.
    output_gpu: GpuSlot,
    output_norm: Vec<f32>,
    /// Per-layer token embeddings (n_layer × n_embd_per_layer per token),
    /// the projection of the embedding added to them, and its norm.
    ple: Option<(QMat<'a>, QMat<'a>, Vec<f32>)>,
    layers: Vec<Layer<'a>>,
    /// RoPE frequency of each rotated pair, for full and sliding-window layers.
    freqs: Vec<f64>,
    freqs_swa: Vec<f64>,
    vocab: usize,
    /// The whole model for the GPU decode, and the GPU, when one GPU has
    /// every layer. (Split over several, the layers run one at a time: the
    /// last ones read the caches of earlier ones, which may be elsewhere.)
    gpu: Option<(&'static CudaGpu, crate::cuda::Gemma4Weights<'a>)>,
    /// The VRAM copy of the caches the GPU decode last worked on.
    gpu_kv: std::sync::Mutex<crate::cuda::Gemma4Kv>,
}

impl<'a> Gemma4<'a> {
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
        // A norm weight as stored, for the GPU decode.
        let norm_mat = |name: &str, len: usize| -> Result<crate::cuda::QMatrix<'a>> {
            let t = t(name)?;
            Ok(crate::cuda::QMatrix {
                data: &t.data[..(len * 4).min(t.data.len())],
                dtype: t.dtype,
                rows: 1,
                cols: len,
            })
        };

        let e = c.n_embd;
        let vocab = t("token_embd.weight")?.dims.get(1).copied().unwrap_or(0) as usize;
        let embd = mat("token_embd.weight", e, vocab)?;
        let output = if has("output.weight") {
            mat("output.weight", e, vocab)?
        } else {
            embd
        };
        let pe = c.n_embd_per_layer;
        let ple = if pe > 0 {
            let w = c.n_layer * pe;
            Some((
                mat("per_layer_token_embd.weight", w, vocab)?,
                mat("per_layer_model_proj.weight", e, w)?,
                vec("per_layer_proj_norm.weight", pe)?,
            ))
        } else {
            None
        };

        let mut layers = Vec::with_capacity(c.n_layer);
        let mut glayers = Vec::with_capacity(c.n_layer);
        for il in 0..c.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            let hd = c.head_dim_of(il);
            let (q_dim, kv_dim) = (c.n_head[il] * hd, c.n_head_kv[il] * hd);
            let ff = c.n_ff[il];
            let kv = if il < c.n_layer_kv {
                let v = if has(&n("attn_v.weight")) {
                    Some(mat(&n("attn_v.weight"), e, kv_dim)?)
                } else {
                    None
                };
                Some((mat(&n("attn_k.weight"), e, kv_dim)?, v))
            } else {
                None
            };
            let layer_ple = if pe > 0 {
                Some(LayerPle {
                    inp_gate: mat(&n("inp_gate.weight"), e, pe)?,
                    proj: mat(&n("proj.weight"), pe, e)?,
                    post_norm: vec(&n("post_norm.weight"), e)?,
                })
            } else {
                None
            };
            let out_scale = if has(&n("layer_output_scale.weight")) {
                vec(&n("layer_output_scale.weight"), 1)?[0]
            } else {
                1.0
            };
            ensure!(
                !has(&n("ffn_gate_inp.weight")),
                "layer {il} is a mixture of experts, which is not supported yet"
            );
            let gkv = match kv {
                Some((k, v)) => Some([
                    k.gpu(),
                    v.unwrap_or(k).gpu(),
                    norm_mat(&n("attn_k_norm.weight"), hd)?,
                ]),
                None => None,
            };
            let gple = match &layer_ple {
                Some(p) => Some([
                    p.inp_gate.gpu(),
                    p.proj.gpu(),
                    norm_mat(&n("post_norm.weight"), e)?,
                ]),
                None => None,
            };
            let (wq, wo) = (
                mat(&n("attn_q.weight"), e, q_dim)?,
                mat(&n("attn_output.weight"), q_dim, e)?,
            );
            let (gate, up, down) = (
                mat(&n("ffn_gate.weight"), e, ff)?,
                mat(&n("ffn_up.weight"), e, ff)?,
                mat(&n("ffn_down.weight"), ff, e)?,
            );
            glayers.push(crate::cuda::Gemma4Layer {
                attn_norm: norm_mat(&n("attn_norm.weight"), e)?,
                q: wq.gpu(),
                q_norm: norm_mat(&n("attn_q_norm.weight"), hd)?,
                kv: gkv,
                o: wo.gpu(),
                post_attn_norm: norm_mat(&n("post_attention_norm.weight"), e)?,
                ffn_norm: norm_mat(&n("ffn_norm.weight"), e)?,
                gate: gate.gpu(),
                up: up.gpu(),
                down: down.gpu(),
                post_ffn_norm: norm_mat(&n("post_ffw_norm.weight"), e)?,
                ple: gple,
                out_scale,
                n_head: c.n_head[il],
                n_head_kv: c.n_head_kv[il],
                head_dim: hd,
                swa: c.swa[il],
                kv_source: c.kv_source(il),
            });
            layers.push(Layer {
                attn_norm: vec(&n("attn_norm.weight"), e)?,
                wq,
                k_norm: if kv.is_some() {
                    vec(&n("attn_k_norm.weight"), hd)?
                } else {
                    Vec::new()
                },
                kv,
                q_norm: vec(&n("attn_q_norm.weight"), hd)?,
                wo,
                post_attn_norm: vec(&n("post_attention_norm.weight"), e)?,
                ffn_norm: vec(&n("ffn_norm.weight"), e)?,
                gate,
                up,
                down,
                post_ffn_norm: vec(&n("post_ffw_norm.weight"), e)?,
                ple: layer_ple,
                out_scale,
                gpu: None,
            });
        }

        // Full-attention layers divide each pair's frequency by a factor;
        // a huge factor leaves the pair unrotated.
        let factors = if has("rope_freqs.weight") {
            vec("rope_freqs.weight", c.rope_dims / 2)?
        } else {
            vec![1.0; c.rope_dims / 2]
        };
        let freqs = rope_freqs(c.rope_dims, c.rope_theta, &factors);
        let freqs_swa = rope_freqs(c.rope_dims_swa, c.rope_theta_swa, &[]);

        let mut gpu = None;
        let mut output_gpu = None;
        if let Some(placed) = plan_gpu_layers(&mut layers) {
            let only = placed
                .first()
                .filter(|g| placed.iter().all(|p| p.index() == g.index()));
            if let Some(&only) = only.filter(|_| placed.len() == layers.len()) {
                let weights = crate::cuda::Gemma4Weights {
                    layers: glayers,
                    output_norm: norm_mat("output_norm.weight", e)?,
                    output: output.gpu(),
                    ple: match &ple {
                        Some((_, proj, _)) => {
                            Some([proj.gpu(), norm_mat("per_layer_proj_norm.weight", pe)?])
                        }
                        None => None,
                    },
                    n_embd: e,
                    n_embd_per_layer: pe,
                    eps: c.eps,
                    window: c.window,
                    freqs: freqs.clone(),
                    freqs_swa: freqs_swa.clone(),
                    softcap: c.softcap,
                };
                gpu = Some((only, weights));
            }
            print_gpu_split(&placed, layers.len());
            // The whole-token decode computes the head on its GPU: put it
            // there if it fits, else on the first GPU with room.
            output_gpu = gpu
                .as_ref()
                .map(|&(only, _)| only)
                .filter(|g| {
                    crate::cuda::has_quant_kernel(output.dtype)
                        && g.ensure_resident(&[output.gpu()])
                })
                .or_else(|| place_output(output));
        }

        Ok(Self {
            embd,
            output,
            output_gpu,
            output_norm: vec("output_norm.weight", e)?,
            ple,
            layers,
            freqs,
            freqs_swa,
            vocab,
            gpu,
            gpu_kv: Default::default(),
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
        if let Some(logits) = self.forward_gpu(state, token, want_logits)? {
            return Ok(logits);
        }
        self.forward_batch(state, &[token], want_logits)
    }

    /// The token through the whole model on the GPU in one round trip
    /// ([`crate::cuda::CudaGpu::gemma4_decode`]); `None` if it can't run
    /// there, with `state` unchanged.
    fn forward_gpu(
        &self,
        state: &mut State,
        token: u32,
        want_logits: bool,
    ) -> Result<Option<Option<Vec<f32>>>> {
        let Some((gpu, w)) = &self.gpu else {
            return Ok(None);
        };
        let x = self.embed(&[token])?;
        let ple_tok = match &self.ple {
            Some((table, _, _)) => {
                let pe = self.cfg.n_embd_per_layer;
                let mut row = vec![0.0f32; self.cfg.n_layer * pe];
                self.row(table, token, &mut row)?;
                let scale = (pe as f32).sqrt() * std::f32::consts::FRAC_1_SQRT_2;
                row.iter_mut().for_each(|v| *v *= scale);
                row
            }
            None => Vec::new(),
        };
        let mut caches: Vec<(&mut Vec<f32>, &mut Vec<f32>)> = state
            .layers
            .iter_mut()
            .take(self.cfg.n_layer_kv)
            .filter_map(|ls| match ls {
                LayerState::Attention { k, v, .. } => Some((k, v)),
                _ => None,
            })
            .collect();
        let mut kv = self.gpu_kv.lock().unwrap_or_else(|e| e.into_inner());
        let out = gpu.gemma4_decode(
            w,
            &mut kv,
            state.id,
            &mut caches,
            &x,
            &ple_tok,
            state.pos,
            want_logits,
        );
        if out.is_some() {
            state.pos += 1;
        }
        Ok(out)
    }

    /// Each token's scaled embedding (n × n_embd).
    fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let e = self.cfg.n_embd;
        let mut x = vec![0.0f32; tokens.len() * e];
        let scale = (e as f32).sqrt();
        for (&tok, x) in tokens.iter().zip(x.chunks_exact_mut(e)) {
            self.row(&self.embd, tok, x)?;
            x.iter_mut().for_each(|v| *v *= scale);
        }
        Ok(x)
    }

    /// Dequantize row `tok` of a vocabulary-sized table into `out`.
    fn row(&self, m: &QMat, tok: u32, out: &mut [f32]) -> Result<()> {
        ensure!(
            (tok as usize) < self.vocab,
            "token {tok} outside the vocabulary"
        );
        let rb = m.row_bytes();
        let at = tok as usize * rb;
        dequantize_into(&m.data[at..at + rb], m.dtype, out)
    }

    /// Every token's per-layer inputs (n × n_layer × n_embd_per_layer): its
    /// per-layer embedding plus the normed projection of its embedding `x`,
    /// both scaled by 1/√2 (llama.cpp's `project_per_layer_inputs`).
    fn ple_inputs(&self, tokens: &[u32], x: &[f32]) -> Result<Vec<f32>> {
        let Some((table, proj, norm)) = &self.ple else {
            return Ok(Vec::new());
        };
        let c = &self.cfg;
        let (pe, n) = (c.n_embd_per_layer, tokens.len());
        let w = c.n_layer * pe;
        let mut out = vec![0.0f32; n * w];
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let tok_scale = (pe as f32).sqrt() * half;
        for (&tok, o) in tokens.iter().zip(out.chunks_exact_mut(w)) {
            self.row(table, tok, o)?;
            o.iter_mut().for_each(|v| *v *= tok_scale);
        }
        // The projection is scaled by 1/√n_embd before the norm, which is
        // the same as norming it unscaled with eps × n_embd.
        let mut p = project_cpu(&[*proj], x, n)?.remove(0);
        let eps = c.eps * c.n_embd as f32;
        for (p, o) in p.chunks_exact_mut(pe).zip(out.chunks_exact_mut(pe)) {
            rms_norm(p, norm, eps);
            for (o, &p) in o.iter_mut().zip(p.iter()) {
                *o += p * half;
            }
        }
        Ok(out)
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
        let ple = self.ple_inputs(tokens, &x)?;
        let pe = c.n_embd_per_layer;

        for (il, l) in self.layers.iter().enumerate() {
            let h = normed(&x, &l.attn_norm, e, c.eps);
            let mut a = self.attention(il, l, &h, n, state, pos)?;
            add_normed(&mut x, &mut a, &l.post_attn_norm, e, c.eps);

            let h = normed(&x, &l.ffn_norm, e, c.eps);
            let [g, u] = take2(project(l.gpu, &[l.gate, l.up], &h, n)?);
            let act: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| gelu(g) * u).collect();
            let mut f = project(l.gpu, &[l.down], &act, n)?.remove(0);
            add_normed(&mut x, &mut f, &l.post_ffn_norm, e, c.eps);

            if let Some(p) = &l.ple {
                let mut g = project(l.gpu, &[p.inp_gate], &x, n)?.remove(0);
                for (t, g) in g.chunks_exact_mut(pe).enumerate() {
                    let inp = &ple[(t * c.n_layer + il) * pe..][..pe];
                    for (g, &i) in g.iter_mut().zip(inp) {
                        *g = gelu(*g) * i;
                    }
                }
                let mut y = project(l.gpu, &[p.proj], &g, n)?.remove(0);
                add_normed(&mut x, &mut y, &p.post_norm, e, c.eps);
            }
            if l.out_scale != 1.0 {
                x.iter_mut().for_each(|v| *v *= l.out_scale);
            }
        }
        state.pos += n;

        if !want_logits {
            return Ok(None);
        }
        let mut h = x[(n - 1) * e..].to_vec();
        rms_norm(&mut h, &self.output_norm, c.eps);
        let mut logits = project(self.output_gpu, &[self.output], &h, 1)?.remove(0);
        if let Some(cap) = c.softcap {
            logits.iter_mut().for_each(|l| *l = cap * (*l / cap).tanh());
        }
        Ok(Some(logits))
    }

    /// Attention of layer `il` for `n` tokens at positions `pos..` (inputs
    /// `h`, n × n_embd), after the output projection. A layer with its own
    /// keys and values appends them to its cache first.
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
        let hd = c.head_dim_of(il);
        let (n_head, n_head_kv) = (c.n_head[il], c.n_head_kv[il]);
        let (q_dim, kv_dim) = (n_head * hd, n_head_kv * hd);
        let (freqs, window) = if c.swa[il] {
            (&self.freqs_swa, Some(c.window))
        } else {
            (&self.freqs, None)
        };

        let mut ms = vec![l.wq];
        if let Some((k, v)) = l.kv {
            ms.push(k);
            ms.extend(v);
        }
        let mut outs = project(l.gpu, &ms, h, n)?.into_iter();
        let mut q = outs.next().context("no query")?;
        for (t, row) in q.chunks_exact_mut(q_dim).enumerate() {
            for head in row.chunks_exact_mut(hd) {
                rms_norm(head, &l.q_norm, c.eps);
                rope(head, freqs, pos + t);
            }
        }
        if let Some((_, v)) = l.kv {
            let mut k = outs.next().context("no keys")?;
            // Without a value projection the values are the raw keys.
            let mut v = match v {
                Some(_) => outs.next().context("no values")?,
                None => k.clone(),
            };
            for (t, row) in k.chunks_exact_mut(kv_dim).enumerate() {
                for head in row.chunks_exact_mut(hd) {
                    rms_norm(head, &l.k_norm, c.eps);
                    rope(head, freqs, pos + t);
                }
            }
            v.chunks_exact_mut(hd)
                .for_each(|head| rms_norm_plain(head, c.eps));
            let LayerState::Attention {
                k: k_cache,
                v: v_cache,
                ..
            } = &mut state.layers[il]
            else {
                bail!("layer state does not match the layer type");
            };
            k_cache.extend_from_slice(&k);
            v_cache.extend_from_slice(&v);
        }
        let LayerState::Attention {
            k: k_cache,
            v: v_cache,
            ..
        } = &state.layers[c.kv_source(il)]
        else {
            bail!("layer state does not match the layer type");
        };
        ensure!(
            k_cache.len() == (pos + n) * kv_dim && v_cache.len() == k_cache.len(),
            "KV cache out of step with the position"
        );

        // Causal (and for sliding-window layers, windowed) attention for
        // every (token, head) pair in parallel. Gemma 4 does not scale the
        // scores: the queries and keys are already normed.
        let group = n_head / n_head_kv;
        let span = window.unwrap_or(pos + n).min(pos + n);
        let shape = (n_head, n_head_kv, hd);
        let gpu_out = attention_gpu(&q, k_cache, v_cache, n, pos, shape, window, 1.0);
        let on_gpu = gpu_out.is_some();
        let mut out = gpu_out.unwrap_or_else(|| vec![0.0; n * q_dim]);
        if !on_gpu {
            let work = n * n_head * span * hd * 2;
            par_rows_by(&mut out, hd, work, |first, o| {
                let mut scores = Vec::new();
                for (i, o) in o.chunks_exact_mut(hd).enumerate() {
                    let (t, head) = ((first + i) / n_head, (first + i) % n_head);
                    let kv = (head / group) * hd;
                    let q = &q[t * q_dim + head * hd..][..hd];
                    let p = pos + t;
                    let lo = window.map_or(0, |w| (p + 1).saturating_sub(w));
                    scores.clear();
                    scores.extend((lo..=p).map(|s| dot(q, &k_cache[s * kv_dim + kv..][..hd])));
                    softmax(&mut scores);
                    o.fill(0.0);
                    for (s, &w) in (lo..=p).zip(&scores) {
                        for (o, &v) in o.iter_mut().zip(&v_cache[s * kv_dim + kv..][..hd]) {
                            *o += w * v;
                        }
                    }
                }
            });
        }
        Ok(project(l.gpu, &[l.wo], &out, n)?.remove(0))
    }
}

/// RMS-normed copies of the rows of `x` (rows of `e`).
fn normed(x: &[f32], w: &[f32], e: usize, eps: f32) -> Vec<f32> {
    super::glm4::normed(x, w, e, eps)
}

/// Norm each row of `y` and add it to the residual `x`.
fn add_normed(x: &mut [f32], y: &mut [f32], w: &[f32], e: usize, eps: f32) {
    super::glm4::add_normed(x, y, Some(w), e, eps);
}

fn rms_norm_plain(x: &mut [f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= inv);
}

/// GELU, tanh approximation (ggml's `gelu`).
fn gelu(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + 0.044_715 * x * x)).tanh())
}

/// The frequency of each of the `dims / 2` rotated pairs, each divided by
/// its factor when `factors` has one.
fn rope_freqs(dims: usize, theta: f32, factors: &[f32]) -> Vec<f64> {
    (0..dims / 2)
        .map(|i| {
            let f = (theta as f64).powf(-2.0 * i as f64 / dims as f64);
            f / factors.get(i).copied().unwrap_or(1.0) as f64
        })
        .collect()
}

/// NeoX-style RoPE: pairs (i, i + freqs.len()).
fn rope(x: &mut [f32], freqs: &[f64], pos: usize) {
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
    /// (around 0, 0.75 or 1) are exact in fp16, as the GPU holds them.
    fn pseudo(i: u64, seed: u64) -> f32 {
        let h = (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed.wrapping_mul(0xBF58_476D_1CE4_E5B9))
            .rotate_left(17)
            .wrapping_mul(0x94D0_49BB_1331_11EB);
        (h >> 54) as f32 / 1024.0 - 0.5
    }

    /// Four layers: sliding-window, sliding-window, full, and a fourth that
    /// shares layer 1's keys and values; a 3-token window and PLE.
    fn tiny_config(window: usize) -> Config {
        Config {
            n_layer: 4,
            n_embd: 8,
            n_head: vec![2; 4],
            n_head_kv: vec![1; 4],
            n_ff: vec![16; 4],
            head_dim: 8,
            head_dim_swa: 4,
            rope_dims: 8,
            rope_dims_swa: 4,
            rope_theta: 1_000_000.0,
            rope_theta_swa: 10_000.0,
            window,
            swa: vec![true, true, false, true],
            n_layer_kv: 3,
            n_embd_per_layer: 4,
            eps: 1e-6,
            softcap: Some(30.0),
        }
    }

    fn tiny_tensors(c: &Config, vocab: usize) -> Tensors {
        let mut t = Tensors::new();
        let mut seed = 0;
        let mut add = |name: String, dims: Vec<u64>, around: f32| {
            seed += 1;
            let n: u64 = dims.iter().product();
            let data = (0..n)
                .flat_map(|i| (around + pseudo(i, seed)).to_le_bytes())
                .collect();
            t.insert(name, (dims, data));
        };
        let (e, pe) = (c.n_embd as u64, c.n_embd_per_layer as u64);
        let v = vocab as u64;
        add("token_embd.weight".into(), vec![e, v], 0.0);
        add("output_norm.weight".into(), vec![e], 1.0);
        add(
            "per_layer_token_embd.weight".into(),
            vec![c.n_layer as u64 * pe, v],
            0.0,
        );
        add(
            "per_layer_model_proj.weight".into(),
            vec![e, c.n_layer as u64 * pe],
            0.0,
        );
        add("per_layer_proj_norm.weight".into(), vec![pe], 1.0);
        add(
            "rope_freqs.weight".into(),
            vec![c.rope_dims as u64 / 2],
            1.0,
        );
        for il in 0..c.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            let hd = c.head_dim_of(il) as u64;
            let (q, kv) = (c.n_head[il] as u64 * hd, c.n_head_kv[il] as u64 * hd);
            let ff = c.n_ff[il] as u64;
            add(n("attn_norm.weight"), vec![e], 1.0);
            add(n("attn_q.weight"), vec![e, q], 0.0);
            if il < c.n_layer_kv {
                add(n("attn_k.weight"), vec![e, kv], 0.0);
                add(n("attn_v.weight"), vec![e, kv], 0.0);
                add(n("attn_k_norm.weight"), vec![hd], 1.0);
            }
            add(n("attn_q_norm.weight"), vec![hd], 1.0);
            add(n("attn_output.weight"), vec![q, e], 0.0);
            add(n("post_attention_norm.weight"), vec![e], 1.0);
            add(n("ffn_norm.weight"), vec![e], 1.0);
            add(n("ffn_gate.weight"), vec![e, ff], 0.0);
            add(n("ffn_up.weight"), vec![e, ff], 0.0);
            add(n("ffn_down.weight"), vec![ff, e], 0.0);
            add(n("post_ffw_norm.weight"), vec![e], 1.0);
            add(n("inp_gate.weight"), vec![e, pe], 0.0);
            add(n("proj.weight"), vec![pe, e], 0.0);
            add(n("post_norm.weight"), vec![e], 1.0);
            add(n("layer_output_scale.weight"), vec![1], 0.75);
        }
        t
    }

    fn tiny_model(cfg: Config, tensors: &Tensors) -> Gemma4<'_> {
        Gemma4::build(cfg, |name| {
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

    /// The keys and values of a state's own-cache layers.
    fn caches(s: &State) -> Vec<f32> {
        s.layers
            .iter()
            .flat_map(|l| match l {
                LayerState::Attention { k, v, .. } => [k.as_slice(), v.as_slice()].concat(),
                _ => Vec::new(),
            })
            .collect()
    }

    #[test]
    fn test_kv_sources_follow_the_layer_kind() {
        let c = tiny_config(3);
        assert_eq!(
            (0..4).map(|il| c.kv_source(il)).collect::<Vec<_>>(),
            [0, 1, 2, 1]
        );
    }

    /// Prefill in one batch must match feeding the tokens one at a time,
    /// past the end of the sliding window; and the window must matter.
    #[test]
    fn test_prefill_matches_token_by_token() {
        let vocab = 16;
        let tensors = tiny_tensors(&tiny_config(3), vocab);
        let model = tiny_model(tiny_config(3), &tensors);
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
        assert!(batched.iter().all(|l| l.abs() <= 30.0), "soft-capped");
        // Decoding continues identically from both states.
        let la = model.forward(&mut a, 4, true).unwrap().unwrap();
        let lb = model.forward(&mut b, 4, true).unwrap().unwrap();
        assert_close(&la, &lb);

        // The same weights with a window covering the whole prompt.
        let wide = tiny_model(tiny_config(64), &tensors);
        let mut w = wide.new_state();
        let all = wide.prefill(&mut w, &prompt).unwrap();
        let diff = all
            .iter()
            .zip(&batched)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        assert!(diff > 1e-3, "the sliding window changed nothing");
    }

    /// The GPU decode (when CUDA is available) matches the CPU token by
    /// token, past the end of the sliding window, for the logits and the
    /// keys and values it appends, and follows switches between states.
    #[test]
    fn test_gpu_decode_matches_cpu() {
        let vocab = 16;
        let tensors = tiny_tensors(&tiny_config(3), vocab);
        let model = tiny_model(tiny_config(3), &tensors);
        if model.gpu.is_none() {
            eprintln!("skipping: no GPU decode");
            return;
        }
        let mut gpu = model.new_state();
        let mut cpu = model.new_state();
        model.prefill(&mut gpu, &[1, 5, 9]).unwrap();
        model.prefill(&mut cpu, &[1, 5, 9]).unwrap();
        // Another state in between makes the GPU copy switch back and forth.
        let mut other = model.new_state();
        model.prefill(&mut other, &[2, 3]).unwrap();
        for (i, t) in [2u32, 14, 7, 3, 11, 6, 0, 15].into_iter().enumerate() {
            let g = model.forward(&mut gpu, t, true).unwrap().unwrap();
            assert_eq!(
                model.gpu_kv.lock().unwrap().state_id(),
                gpu.id,
                "ran on the GPU"
            );
            let c = model.forward_batch(&mut cpu, &[t], true).unwrap().unwrap();
            assert_close(&g, &c);
            assert_close(&caches(&gpu), &caches(&cpu));
            if i % 3 == 1 {
                model.forward(&mut other, t, false).unwrap();
            }
        }
        // A clone is a new state: it continues like the original.
        let mut copy = gpu.clone();
        let a = model.forward(&mut copy, 4, true).unwrap().unwrap();
        let b = model.forward_batch(&mut cpu, &[4], true).unwrap().unwrap();
        assert_close(&a, &b);
    }

    #[test]
    fn test_gelu_matches_reference_points() {
        assert_eq!(gelu(0.0), 0.0);
        assert!((gelu(1.0) - 0.841_192).abs() < 1e-5);
        assert!((gelu(-1.0) + 0.158_808).abs() < 1e-5);
        assert!(gelu(-10.0).abs() < 1e-6 && (gelu(10.0) - 10.0).abs() < 1e-5);
    }

    #[test]
    fn test_rope_factors_switch_pairs_off() {
        let freqs = rope_freqs(8, 10_000.0, &[1.0, 1.0, 1e30, 1e30]);
        let mut x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        rope(&mut x, &freqs, 7);
        // Pairs 2 and 3 (values 3/7 and 4/8) are left alone.
        assert_eq!([x[2], x[3], x[6], x[7]], [3.0, 4.0, 7.0, 8.0]);
        assert!((x[0] - 1.0).abs() > 0.1);
    }

    /// Top next-token log-probabilities after the chat prompts, for
    /// comparing with Ollama's `top_logprobs` on the same model.
    #[test]
    #[ignore = "needs SSD_LLM_GEMMA4_GGUF"]
    fn test_gemma4_top_logprobs() {
        let Ok(path) = std::env::var("SSD_LLM_GEMMA4_GGUF") else {
            eprintln!("SSD_LLM_GEMMA4_GGUF not set");
            return;
        };
        let files = SplitModel::open(std::path::Path::new(&path)).unwrap();
        let session = Session::new(&files).unwrap();
        for (prompt, then) in [
            ("Write a haiku about autumn, then translate it into French and German.", ""),
            (
                "Write a short Python function that checks whether a number is prime, and explain how it works.",
                "Here is a short Python function to check if a number is prime, followed by",
            ),
        ] {
            let text = session.template.prompt(None, prompt) + then;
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
            eprintln!("{} tokens → {show:?}", tokens.len());
        }
    }
}
