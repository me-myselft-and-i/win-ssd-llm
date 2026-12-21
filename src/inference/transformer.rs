//! Transformer forward pass — layer-by-layer streaming inference with KV cache

use crate::cuda::placement::{place_layers, runs};
use crate::cuda::{DecodeLayer, DecodeShape, QMatrix};
use crate::inference::attention::multi_head_attention_fused_rope;
use crate::inference::feed_forward::{feed_forward, feed_forward_gpu};
use crate::inference::kv_cache::KvCache;
use crate::inference::lora::LoraManager;
use crate::inference::moe::{self, ExpertWeights, MoeConfig};
use crate::inference::output_head::OutputHead;
use crate::inference::qmatmul::{project_cpu, QMat};
use crate::inference::sampler::{MirostatMode, Sampler};
use crate::inference::tokenizer::SimpleTokenizer;
use crate::metal::compute::MetalCompute;
use crate::metal::gpu::MetalGpu;
use crate::model::cache::{CachedLayer, LayerCache};
use crate::model::gguf::GgufFile;
use crate::ssd::prefetch::{PrefetchStrategy, Prefetcher};
use crate::ssd::streamer::SsdStreamer;
use anyhow::{bail, Result};
use std::time::Instant;
use tracing::{debug, info, warn};

pub struct InferenceConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub max_tokens: usize,
    pub stop_sequences: Vec<String>,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    /// Tail-Free Sampling z parameter (0.0 = disabled, 0.95 = typical)
    pub tfs_z: f32,
    /// Mirostat mode: 0 = disabled, 1 = v1, 2 = v2
    pub mirostat: u8,
    /// Mirostat target surprise (tau), default 5.0
    pub mirostat_tau: f32,
    /// Mirostat learning rate (eta), default 0.1
    pub mirostat_eta: f32,
    /// GBNF grammar string for constrained generation (empty = disabled)
    pub grammar: String,
    /// Min-P filtering threshold (0.0 = disabled, 0.05–0.2 typical)
    pub min_p: f32,
    /// Optional seed for reproducible sampling (None = random)
    pub seed: Option<u64>,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            max_tokens: 512,
            stop_sequences: Vec::new(),
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            tfs_z: 0.0,
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            grammar: String::new(),
            min_p: 0.0,
            seed: None,
        }
    }
}

/// Build the appropriate sampler from inference configuration
pub(crate) fn build_sampler(config: &InferenceConfig) -> Sampler {
    let sampler = match config.mirostat {
        1 => Sampler::with_mirostat(
            config.temperature,
            MirostatMode::V1,
            config.mirostat_tau,
            config.mirostat_eta,
        ),
        2 => Sampler::with_mirostat(
            config.temperature,
            MirostatMode::V2,
            config.mirostat_tau,
            config.mirostat_eta,
        ),
        _ => {
            if config.tfs_z > 0.0 && config.tfs_z < 1.0 {
                Sampler::with_tfs(
                    config.temperature,
                    config.top_k,
                    config.top_p,
                    config.tfs_z,
                    config.repetition_penalty,
                    config.frequency_penalty,
                    config.presence_penalty,
                )
            } else {
                Sampler::with_min_p(
                    config.temperature,
                    config.top_k,
                    config.top_p,
                    config.min_p,
                    config.repetition_penalty,
                    config.frequency_penalty,
                    config.presence_penalty,
                )
            }
        }
    };
    if let Some(seed) = config.seed {
        sampler.with_seed(seed)
    } else {
        sampler
    }
}

pub struct GenerationResult {
    pub text: String,
    pub token_count: usize,
    pub tokens_per_sec: f64,
    pub prompt_tokens: usize,
    pub kv_cache_bytes: usize,
}

/// Batch prefill: process multiple tokens through all layers efficiently.
/// Loads each layer once and processes all tokens through it before moving to the next layer.
/// This minimizes SSD reads compared to the per-token approach.
pub fn batch_prefill(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    kv_cache: &mut KvCache,
    token_embeddings: &[Vec<f32>], // one embedding per token
    start_position: usize,
    prefetcher: &Prefetcher,
) -> Result<Vec<f32>> {
    batch_prefill_lora(
        gguf,
        streamer,
        layer_cache,
        kv_cache,
        token_embeddings,
        start_position,
        prefetcher,
        None,
    )
}

/// Batch prefill with optional LoRA adapter support.
///
/// v1.35: Uses fused Metal GPU kernels for attention (QKV+RoPE) and FFN (SwiGLU).
#[allow(clippy::too_many_arguments)]
pub fn batch_prefill_lora(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    kv_cache: &mut KvCache,
    token_embeddings: &[Vec<f32>],
    start_position: usize,
    prefetcher: &Prefetcher,
    lora: Option<&mut LoraManager>,
) -> Result<Vec<f32>> {
    let n_embd = gguf.n_embd() as usize;
    let mut hidden = batch_forward_lora(
        gguf,
        streamer,
        layer_cache,
        kv_cache,
        token_embeddings.to_vec(),
        0,
        start_position,
        prefetcher,
        lora,
    )?;
    // The last token's hidden state is what generation needs.
    Ok(hidden.pop().unwrap_or_else(|| vec![0.0f32; n_embd]))
}

/// Run several consecutive tokens through all layers in one batch and
/// return every token's final hidden state (for checking several draft
/// tokens at once in speculative decoding). Up to [`GPU_BATCH_MAX`] tokens go
/// through each GPU's layers in one call, as a decoded token does; the
/// layers after those run as [`batch_prefill`] runs them.
pub fn batch_forward(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    kv_cache: &mut KvCache,
    token_embeddings: &[Vec<f32>],
    start_position: usize,
    prefetcher: &Prefetcher,
) -> Result<Vec<Vec<f32>>> {
    let (hidden, _) = batch_forward_logits(
        gguf,
        streamer,
        layer_cache,
        kv_cache,
        token_embeddings,
        start_position,
        prefetcher,
    )?;
    Ok(hidden)
}

/// Each token's final hidden state, and its logits if the GPU computed
/// them.
pub type HiddenAndLogits = (Vec<Vec<f32>>, Option<Vec<Vec<f32>>>);

/// [`batch_forward`], also returning each token's logits if the GPU
/// computed them with the layers (see [`decode_on_gpus`]); `None` means
/// the caller computes them from the hidden states.
pub fn batch_forward_logits(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    kv_cache: &mut KvCache,
    token_embeddings: &[Vec<f32>],
    start_position: usize,
    prefetcher: &Prefetcher,
) -> Result<HiddenAndLogits> {
    let n_tok = token_embeddings.len();
    let n_embd = gguf.n_embd() as usize;
    let n_head = gguf.n_head() as usize;
    let n_head_kv = gguf.n_head_kv() as usize;
    let head_dim = n_embd / n_head.max(1);
    let (q_dim, kv_dim) = (n_head * head_dim, n_head_kv * head_dim);
    let try_quant_layers = MetalGpu::shared().is_none() && detect_moe_config(gguf).is_none();
    let on_gpu = if try_quant_layers && (1..=GPU_BATCH_MAX).contains(&n_tok) {
        gpu_split(gguf, streamer, n_embd, q_dim, kv_dim)
    } else {
        &[]
    };
    let mut first_layer = 0;
    let mut flat: Vec<f32> = token_embeddings.concat();
    if !on_gpu.is_empty() && flat.len() == n_tok * n_embd {
        let shape = DecodeShape {
            n_head,
            n_head_kv,
            head_dim,
            rope_theta: gguf.rope_freq_base(),
            eps: RMS_NORM_EPS,
        };
        // If one declines, the batched path takes over at its layers.
        let dims = (n_embd, q_dim, kv_dim);
        let (done, logits) = decode_on_gpus(
            gguf,
            streamer,
            on_gpu,
            kv_cache,
            (&mut flat, n_tok, start_position),
            &shape,
            dims,
        );
        first_layer = done;
        if let Some(logits) = logits {
            let hidden = flat.chunks(n_embd).map(<[f32]>::to_vec).collect();
            let vocab = logits.len() / n_tok;
            return Ok((
                hidden,
                Some(logits.chunks(vocab).map(<[f32]>::to_vec).collect()),
            ));
        }
    }
    let hidden = if first_layer == 0 {
        token_embeddings.to_vec()
    } else {
        flat.chunks(n_embd).map(<[f32]>::to_vec).collect()
    };
    let hidden = batch_forward_lora(
        gguf,
        streamer,
        layer_cache,
        kv_cache,
        hidden,
        first_layer,
        start_position,
        prefetcher,
        None,
    )?;
    Ok((hidden, None))
}

/// Run `n_tok` tokens (`flat`, token-major, at positions `position..`)
/// through the layers planned on the GPUs, one round trip per GPU's run of
/// layers. Returns the first layer left for the CPU: the first one not
/// planned on a GPU, or the first of a GPU that declined. If the model's
/// last layer ran on the GPU that keeps the output head, the head ran there
/// too, in the same round trip, and the tokens' logits (token-major) come
/// back with it. Plain decoding and the batched check of draft tokens both
/// come through here, so they compute every token's logits the same way.
fn decode_on_gpus(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    on_gpu: &[usize],
    kv_cache: &mut KvCache,
    (flat, n_tok, position): (&mut [f32], usize, usize),
    shape: &DecodeShape,
    (n_embd, q_dim, kv_dim): (usize, usize, usize),
) -> (u32, Option<Vec<f32>>) {
    let n_layers = gguf.n_layers() as usize;
    let n_gpu = on_gpu.len() as u32;
    let Some(layers) = decode_layers(gguf, streamer, n_gpu, n_embd, q_dim, kv_dim) else {
        return (0, None);
    };
    let vocab = gguf.vocab_size() as usize;
    let head = (on_gpu.len() == n_layers)
        .then(|| crate::inference::output_head::decode_head(gguf, streamer, vocab, n_embd))
        .flatten();
    let gpus = crate::cuda::CudaGpu::all();
    let mut first_layer = 0;
    for (gpu, range) in runs(on_gpu) {
        let (first, end) = (range.start, range.end);
        let layers = &layers[range];
        let with_head = head.filter(|(_, g)| end == n_layers && g.index() == gpu);
        if let Some((h, _)) = with_head {
            let ran = gpus[gpu]
                .decode_with_head(layers, shape, first, kv_cache, flat, n_tok, position, &h);
            match ran {
                Some(logits) => return (end as u32, logits),
                None => break,
            }
        }
        if !gpus[gpu].decode_tokens(layers, shape, first, kv_cache, flat, n_tok, position) {
            break;
        }
        first_layer = end as u32;
    }
    (first_layer, None)
}

/// The most tokens [`batch_forward`] sends through the GPU layers in one
/// call; more take the prefill path.
pub const GPU_BATCH_MAX: usize = 16;

#[allow(clippy::too_many_arguments)]
/// Run `hidden`, the tokens' states before layer `first_layer`, through that
/// layer and the ones after it.
fn batch_forward_lora(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    kv_cache: &mut KvCache,
    hidden: Vec<Vec<f32>>,
    first_layer: u32,
    start_position: usize,
    prefetcher: &Prefetcher,
    mut lora: Option<&mut LoraManager>,
) -> Result<Vec<Vec<f32>>> {
    let n_layers = gguf.n_layers();
    let n_embd = gguf.n_embd() as usize;
    let n_head = gguf.n_head() as usize;
    let n_head_kv = gguf.n_head_kv() as usize;
    let head_dim = n_embd / n_head;
    let moe_config = detect_moe_config(gguf);
    let rope_theta = gguf.rope_freq_base();
    let n_tokens = hidden.len();

    if n_tokens == 0 || first_layer >= n_layers {
        return Ok(hidden);
    }

    // Initialize Metal compute once for the entire prefill
    // Shared: creating these per call recompiled shaders for every token on macOS.
    let metal_compute = MetalCompute::shared();
    let metal_gpu = MetalGpu::shared();

    // Initialize hidden states from embeddings
    let mut hidden_states = hidden;
    let prefill_start = std::time::Instant::now();
    let mut load_time = std::time::Duration::ZERO;
    let (q_dim, kv_dim) = (n_head * head_dim, n_head_kv * head_dim);
    // LoRA edits the decoded f32 weights, so it needs the f32 path; so does
    // Metal, whose kernels take f32.
    let try_quant_layers = metal_gpu.is_none() && moe_config.is_none() && lora.is_none();
    let on_gpu = if try_quant_layers {
        gpu_split(gguf, streamer, n_embd, q_dim, kv_dim)
    } else {
        &[]
    };

    for layer_idx in first_layer..n_layers {
        // Issue prefetch for next layer(s)
        prefetcher.on_layer_start(layer_idx, n_layers, streamer, gguf, layer_cache);

        // The layers planned for the GPU run there from their quantized
        // weights in VRAM, never decoded to f32.
        if try_quant_layers {
            if let Some(gl) = on_gpu
                .get(layer_idx as usize)
                .and_then(|&gpu| gpu_layer(gguf, streamer, layer_idx, n_embd, q_dim, kv_dim, gpu))
            {
                layer_batched(
                    &gl,
                    &gl.attn_norm,
                    &gl.ffn_norm,
                    &mut hidden_states,
                    kv_cache.layer_mut(layer_idx as usize),
                    start_position,
                    n_head,
                    n_head_kv,
                    head_dim,
                    rope_theta,
                );
                prefetcher.on_layer_done(layer_idx, streamer, gguf);
                continue;
            }
            // The rest run on the CPU from their quantized weights.
            if let Some(cl) = cpu_q_layer(gguf, streamer, layer_idx, n_embd, q_dim, kv_dim) {
                layer_batched(
                    &cl,
                    &cl.0.attn_norm,
                    &cl.0.ffn_norm,
                    &mut hidden_states,
                    kv_cache.layer_mut(layer_idx as usize),
                    start_position,
                    n_head,
                    n_head_kv,
                    head_dim,
                    rope_theta,
                );
                prefetcher.on_layer_done(layer_idx, streamer, gguf);
                continue;
            }
        }

        // Load layer once
        let load_start = std::time::Instant::now();
        if layer_cache.get(layer_idx).is_none() {
            let mut layer = streamer.load_layer(gguf, layer_idx)?;
            // Apply LoRA adapters to layer weights before caching
            if let Some(ref mut mgr) = lora {
                apply_lora_to_layer(&mut layer, mgr);
            }
            layer_cache.insert(layer_idx, layer);
        }

        load_time += load_start.elapsed();
        let cached = layer_cache.get(layer_idx).unwrap();

        // Without Metal, run the whole prompt through this layer as a batch:
        // each weight is read once per batch instead of once per token.
        if metal_gpu.is_none()
            && moe_config.is_none()
            && prefill_layer_batched(
                cached,
                layer_idx,
                &mut hidden_states,
                kv_cache.layer_mut(layer_idx as usize),
                start_position,
                n_head,
                n_head_kv,
                head_dim,
                rope_theta,
                metal_compute,
            )
        {
            prefetcher.on_layer_done(layer_idx, streamer, gguf);
            continue;
        }

        // Process ALL tokens through this layer before moving to the next
        for (t, hidden_state) in hidden_states.iter_mut().enumerate().take(n_tokens) {
            let position = start_position + t;

            // 1. RMS Norm (pre-attention)
            let mut attn_input = hidden_state.clone();
            if let Some(norm_w) = find_tensor_in_layer(cached, "attn_norm.weight", layer_idx) {
                rms_norm(&mut attn_input, norm_w);
            }

            // 2. Self-Attention with KV cache (fused QKV + RoPE on GPU)
            if let (Some(wq), Some(wk), Some(wv), Some(wo)) = (
                find_tensor_in_layer(cached, "attn_q.weight", layer_idx),
                find_tensor_in_layer(cached, "attn_k.weight", layer_idx),
                find_tensor_in_layer(cached, "attn_v.weight", layer_idx),
                find_tensor_in_layer(cached, "attn_output.weight", layer_idx),
            ) {
                let kv_layer = kv_cache.layer_mut(layer_idx as usize);
                let attn_output = multi_head_attention_fused_rope(
                    &attn_input,
                    wq,
                    wk,
                    wv,
                    wo,
                    n_head,
                    n_head_kv,
                    head_dim,
                    position,
                    kv_layer,
                    metal_compute,
                    rope_theta,
                );
                // Fused: residual add + FFN RMSNorm
                let ffn_norm_w = find_tensor_in_layer(cached, "ffn_norm.weight", layer_idx);
                if let Some(norm_w) = ffn_norm_w {
                    let ffn_input = if let Some(mc) = metal_compute {
                        mc.fused_post_attn_norm_f32(hidden_state, &attn_output, norm_w, 1e-5)
                    } else {
                        crate::metal::compute::fused_post_attn_norm_f32_cpu(
                            hidden_state,
                            &attn_output,
                            norm_w,
                            1e-5,
                        )
                    };

                    if let Some(ffn_output) = run_ffn_or_moe_gpu(
                        &ffn_input,
                        cached,
                        layer_idx,
                        moe_config.as_ref(),
                        n_embd,
                        metal_gpu,
                    ) {
                        for (h, f) in hidden_state.iter_mut().zip(ffn_output.iter()) {
                            *h += f;
                        }
                    }
                } else {
                    for (i, hs) in hidden_state.iter_mut().enumerate() {
                        *hs += attn_output.get(i).copied().unwrap_or(0.0);
                    }
                    let ffn_input = hidden_state.clone();
                    if let Some(ffn_output) = run_ffn_or_moe_gpu(
                        &ffn_input,
                        cached,
                        layer_idx,
                        moe_config.as_ref(),
                        n_embd,
                        metal_gpu,
                    ) {
                        for (h, f) in hidden_state.iter_mut().zip(ffn_output.iter()) {
                            *h += f;
                        }
                    }
                }
            }
        }

        // Signal layer done for eviction
        prefetcher.on_layer_done(layer_idx, streamer, gguf);
    }

    debug!(
        "Prefill: {} tokens, {:.0} ms loading layers, {:.0} ms compute",
        n_tokens,
        load_time.as_secs_f64() * 1e3,
        (prefill_start.elapsed() - load_time).as_secs_f64() * 1e3
    );

    Ok(hidden_states)
}

/// Where a layer's projection weights come from, for [`layer_batched`].
/// Inputs and outputs are token-major (`n_tok` rows).
trait LayerWeights {
    /// Q, K and V projections of the normed inputs.
    fn qkv(&self, xs: &[f32], n_tok: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>);
    /// Attention output projection.
    fn out(&self, attn: &[f32], n_tok: usize) -> Vec<f32>;
    /// SwiGLU feed-forward of the normed inputs.
    fn ffn(&self, xs: &[f32], n_tok: usize) -> Vec<f32>;
    /// The rest of the layer after attention:
    /// hidden += out(attn); hidden += ffn(rms_norm(hidden, ffn_norm)).
    fn out_ffn(&self, attn: &[f32], ffn_norm: &[f32], hidden: &mut [Vec<f32>]) {
        out_ffn_separately(self, attn, ffn_norm, hidden);
    }
}

/// [`LayerWeights::out_ffn`] as separate output projection and FFN calls.
fn out_ffn_separately(
    w: &(impl LayerWeights + ?Sized),
    attn: &[f32],
    ffn_norm: &[f32],
    hidden: &mut [Vec<f32>],
) {
    let n_tok = hidden.len();
    let n_embd = hidden.first().map_or(0, |h| h.len());
    let o = w.out(attn, n_tok);
    for (i, h) in hidden.iter_mut().enumerate() {
        for (hv, ov) in h.iter_mut().zip(&o[i * n_embd..(i + 1) * n_embd]) {
            *hv += ov;
        }
    }
    let f = w.ffn(&normed_rows(hidden, ffn_norm), n_tok);
    for (i, h) in hidden.iter_mut().enumerate() {
        for (hv, fv) in h.iter_mut().zip(&f[i * n_embd..(i + 1) * n_embd]) {
            *hv += fv;
        }
    }
}

/// RMSNorm of each row, concatenated token-major.
fn normed_rows(hidden: &[Vec<f32>], w: &[f32]) -> Vec<f32> {
    let mut xs = Vec::with_capacity(hidden.len() * hidden.first().map_or(0, |h| h.len()));
    for h in hidden {
        let mut x = h.clone();
        rms_norm(&mut x, w);
        xs.extend_from_slice(&x);
    }
    xs
}

/// Decoded f32 weights from the layer cache: CUDA (fp16 copies in VRAM)
/// when available, else multi-threaded CPU.
struct F32Weights<'a> {
    wq: &'a [f32],
    wk: &'a [f32],
    wv: &'a [f32],
    wo: &'a [f32],
    wg: &'a [f32],
    wu: &'a [f32],
    wd: &'a [f32],
    n_embd: usize,
    q_dim: usize,
    kv_dim: usize,
    compute: Option<&'a MetalCompute>,
}

impl F32Weights<'_> {
    fn matmul(&self, w: &[f32], xs: &[f32], n_tok: usize, out: usize, inp: usize) -> Vec<f32> {
        match self.compute {
            Some(c) => c.matmul_f32(w, xs, n_tok, out, inp),
            None => crate::metal::compute::matmul_f32_cpu(w, xs, n_tok, out, inp),
        }
    }
}

impl LayerWeights for F32Weights<'_> {
    fn qkv(&self, xs: &[f32], n_tok: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        (
            self.matmul(self.wq, xs, n_tok, self.q_dim, self.n_embd),
            self.matmul(self.wk, xs, n_tok, self.kv_dim, self.n_embd),
            self.matmul(self.wv, xs, n_tok, self.kv_dim, self.n_embd),
        )
    }
    fn out(&self, attn: &[f32], n_tok: usize) -> Vec<f32> {
        self.matmul(self.wo, attn, n_tok, self.n_embd, self.q_dim)
    }
    fn ffn(&self, xs: &[f32], n_tok: usize) -> Vec<f32> {
        let (wg, wu, wd, n_embd) = (self.wg, self.wu, self.wd, self.n_embd);
        match self.compute {
            Some(c) => c.feed_forward_batched_f32(xs, n_tok, wg, wu, wd, n_embd),
            None => {
                crate::metal::compute::feed_forward_batched_f32_cpu(xs, n_tok, wg, wu, wd, n_embd)
            }
        }
    }
}

/// A dense layer whose seven projection matrices are resident in VRAM in
/// their GGUF format (4-bit blocks stay 4-bit), so the layer never has to
/// be decoded to f32 in RAM. Built by [`gpu_layer`].
struct GpuLayer<'a> {
    cuda: &'static crate::cuda::CudaGpu,
    q: QMatrix<'a>,
    k: QMatrix<'a>,
    v: QMatrix<'a>,
    o: QMatrix<'a>,
    gate: QMatrix<'a>,
    up: QMatrix<'a>,
    down: QMatrix<'a>,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
}

/// CPU fallback for a GGUF matrix, used only if a GPU call fails after the
/// layer was found resident (e.g. a driver error turned the backend off).
fn qmatmul_cpu(m: &QMatrix, xs: &[f32], n_tok: usize) -> Vec<f32> {
    let w = crate::model::dequant::dequantize(m.data, m.dtype, m.rows * m.cols)
        .expect("a matrix the GPU accepted can be decoded");
    crate::metal::compute::matmul_f32_cpu(&w, xs, n_tok, m.rows, m.cols)
}

impl LayerWeights for GpuLayer<'_> {
    fn qkv(&self, xs: &[f32], n_tok: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let ms = [self.q, self.k, self.v];
        let mut outs = self
            .cuda
            .project_q(&ms, xs, n_tok)
            .unwrap_or_else(|| ms.iter().map(|m| qmatmul_cpu(m, xs, n_tok)).collect())
            .into_iter();
        let mut next = || outs.next().expect("three projections");
        (next(), next(), next())
    }
    fn out(&self, attn: &[f32], n_tok: usize) -> Vec<f32> {
        self.cuda
            .project_q(&[self.o], attn, n_tok)
            .and_then(|mut v| v.pop())
            .unwrap_or_else(|| qmatmul_cpu(&self.o, attn, n_tok))
    }
    fn ffn(&self, xs: &[f32], n_tok: usize) -> Vec<f32> {
        if let Some(y) = self.cuda.ffn_q(&self.gate, &self.up, &self.down, xs, n_tok) {
            return y;
        }
        let dec = |m: &QMatrix| {
            crate::model::dequant::dequantize(m.data, m.dtype, m.rows * m.cols)
                .expect("a matrix the GPU accepted can be decoded")
        };
        crate::metal::compute::feed_forward_batched_f32_cpu(
            xs,
            n_tok,
            &dec(&self.gate),
            &dec(&self.up),
            &dec(&self.down),
            self.gate.cols,
        )
    }
    fn out_ffn(&self, attn: &[f32], ffn_norm: &[f32], hidden: &mut [Vec<f32>]) {
        // One GPU round trip instead of two.
        let mut flat: Vec<f32> = hidden.concat();
        let n_embd = hidden.first().map_or(0, |h| h.len());
        if self.cuda.out_ffn_q(
            &self.o,
            &self.gate,
            &self.up,
            &self.down,
            ffn_norm,
            RMS_NORM_EPS,
            attn,
            &mut flat,
            hidden.len(),
        ) {
            for (h, row) in hidden.iter_mut().zip(flat.chunks_exact(n_embd)) {
                h.copy_from_slice(row);
            }
        } else {
            out_ffn_separately(self, attn, ffn_norm, hidden);
        }
    }
}

/// A dense Llama-style layer's seven projection matrices, borrowed from the
/// memory-mapped file in their GGUF format, and its two norms.
struct LayerMats<'a> {
    q: QMat<'a>,
    k: QMat<'a>,
    v: QMat<'a>,
    o: QMat<'a>,
    gate: QMat<'a>,
    up: QMat<'a>,
    down: QMat<'a>,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
}

impl<'a> LayerMats<'a> {
    fn all(&self) -> [QMat<'a>; 7] {
        [
            self.q, self.k, self.v, self.o, self.gate, self.up, self.down,
        ]
    }
}

/// Layer `layer_idx`'s matrices, if it is a dense Llama-style layer whose
/// tensors all have the expected shapes. Nothing is decoded but the norms.
fn layer_mats<'a>(
    gguf: &GgufFile,
    streamer: &'a SsdStreamer,
    layer_idx: u32,
    n_embd: usize,
    q_dim: usize,
    kv_dim: usize,
) -> Option<LayerMats<'a>> {
    let tensor = |suffix: &str| gguf.find_tensor(&format!("blk.{layer_idx}.{suffix}"));
    // GGUF dimensions are [cols, rows].
    let mat = |suffix: &str, rows: usize, cols: usize| -> Option<QMat<'a>> {
        let ti = tensor(suffix)?;
        if ti.dimensions != [cols as u64, rows as u64] {
            return None;
        }
        let m = QMat {
            data: streamer.tensor_bytes(ti).ok()?,
            dtype: ti.dtype,
            rows,
            cols,
        };
        m.gpu().is_well_formed().then_some(m)
    };
    let norm = |suffix: &str| -> Option<Vec<f32>> {
        let w = streamer.load_tensor_f32(tensor(suffix)?).ok()?;
        (w.len() == n_embd).then_some(w)
    };
    let n_ff = *tensor("ffn_gate.weight")?.dimensions.get(1)? as usize;
    Some(LayerMats {
        q: mat("attn_q.weight", q_dim, n_embd)?,
        k: mat("attn_k.weight", kv_dim, n_embd)?,
        v: mat("attn_v.weight", kv_dim, n_embd)?,
        o: mat("attn_output.weight", n_embd, q_dim)?,
        gate: mat("ffn_gate.weight", n_ff, n_embd)?,
        up: mat("ffn_up.weight", n_ff, n_embd)?,
        down: mat("ffn_down.weight", n_embd, n_ff)?,
        attn_norm: norm("attn_norm.weight")?,
        ffn_norm: norm("ffn_norm.weight")?,
    })
}

/// Layer `layer_idx` as a [`GpuLayer`], if it is a dense Llama-style layer
/// and all seven of its projection matrices are (or can now be made)
/// resident on GPU number `gpu`. `None` → run it on the CPU.
fn gpu_layer<'a>(
    gguf: &GgufFile,
    streamer: &'a SsdStreamer,
    layer_idx: u32,
    n_embd: usize,
    q_dim: usize,
    kv_dim: usize,
    gpu: usize,
) -> Option<GpuLayer<'a>> {
    let cuda = crate::cuda::CudaGpu::all().get(gpu)?;
    let m = layer_mats(gguf, streamer, layer_idx, n_embd, q_dim, kv_dim)?;
    let all = m.all().map(QMat::gpu);
    if !cuda.ensure_resident(&all) {
        return None;
    }
    let [q, k, v, o, gate, up, down] = all;
    Some(GpuLayer {
        cuda,
        q,
        k,
        v,
        o,
        gate,
        up,
        down,
        attn_norm: m.attn_norm,
        ffn_norm: m.ffn_norm,
    })
}

/// A dense layer computed on the CPU straight from its quantized weights in
/// the memory-mapped file: only one row per worker thread is ever decoded,
/// so the layer costs no RAM beyond the OS page cache of the file.
struct CpuQLayer<'a>(LayerMats<'a>);

impl CpuQLayer<'_> {
    fn project(&self, ms: &[QMat], xs: &[f32], n_tok: usize) -> Vec<Vec<f32>> {
        project_cpu(ms, xs, n_tok).expect("cpu_q_layer checked every matrix decodes")
    }
}

impl LayerWeights for CpuQLayer<'_> {
    fn qkv(&self, xs: &[f32], n_tok: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let m = &self.0;
        let mut outs = self.project(&[m.q, m.k, m.v], xs, n_tok).into_iter();
        let mut next = || outs.next().expect("three projections");
        (next(), next(), next())
    }
    fn out(&self, attn: &[f32], n_tok: usize) -> Vec<f32> {
        self.project(&[self.0.o], attn, n_tok).remove(0)
    }
    fn ffn(&self, xs: &[f32], n_tok: usize) -> Vec<f32> {
        let m = &self.0;
        let mut gu = self.project(&[m.gate, m.up], xs, n_tok);
        let up = gu.pop().expect("two projections");
        let mut act = gu.pop().expect("two projections");
        crate::metal::compute::silu_f32(&mut act);
        for (g, u) in act.iter_mut().zip(&up) {
            *g *= u;
        }
        self.project(&[m.down], &act, n_tok).remove(0)
    }
}

/// Layer `layer_idx` as a [`CpuQLayer`], if it is a dense Llama-style layer
/// whose matrices this CPU path can decode. `None` → use the f32 path.
fn cpu_q_layer<'a>(
    gguf: &GgufFile,
    streamer: &'a SsdStreamer,
    layer_idx: u32,
    n_embd: usize,
    q_dim: usize,
    kv_dim: usize,
) -> Option<CpuQLayer<'a>> {
    let m = layer_mats(gguf, streamer, layer_idx, n_embd, q_dim, kv_dim)?;
    // Decoding one row of each matrix proves its type is supported.
    let mut buf = Vec::new();
    for w in m.all() {
        buf.resize(w.cols, 0.0);
        crate::model::dequant::dequantize_into(&w.data[..w.row_bytes()], w.dtype, &mut buf).ok()?;
    }
    Some(CpuQLayer(m))
}

/// Which GPU each of the model's first layers runs on; the rest run on
/// the CPU from their quantized weights. Planned once per model: layers are
/// made resident in VRAM in order, filling one GPU after another, until one
/// fits nowhere or the `--gpu-layers` limit is reached, so the GPUs hold
/// whole layers and the layers they can't hold never compete with them for
/// space.
fn gpu_split<'s>(
    gguf: &GgufFile,
    streamer: &'s SsdStreamer,
    n_embd: usize,
    q_dim: usize,
    kv_dim: usize,
) -> &'s [usize] {
    let n_layers = gguf.n_layers();
    streamer.gpu_layers(|| {
        let gpus = crate::cuda::CudaGpu::all();
        if gpus.is_empty() {
            return Vec::new();
        }
        let limit =
            crate::cuda::gpu_layer_limit().map_or(n_layers, |l| l.min(n_layers as usize) as u32);
        let fits = |gpu: usize, layer: usize| {
            gpu_layer(gguf, streamer, layer as u32, n_embd, q_dim, kv_dim, gpu).is_some()
        };
        let placed = place_layers(limit as usize, gpus.len(), |_| 0, fits);
        let n = placed.len() as u32;
        let why = if n == n_layers {
            "all of them"
        } else if n == limit {
            "the --gpu-layers limit"
        } else {
            "as many as fit"
        };
        info!(
            "GPU/CPU split: layers 0..{n} on the GPU ({why}), {} on the CPU",
            n_layers - n
        );
        let used = runs(&placed);
        if used.len() > 1 {
            for (gpu, layers) in used {
                info!("  layers {layers:?} on GPU {gpu} ({})", gpus[gpu].name());
            }
        }
        placed
    })
}

/// The first `n` layers as [`DecodeLayer`]s, for decoding a token through
/// them on the GPU in one go. `None` if any of them lacks a tensor or has a
/// shape this path doesn't handle.
fn decode_layers<'a>(
    gguf: &GgufFile,
    streamer: &'a SsdStreamer,
    n: u32,
    n_embd: usize,
    q_dim: usize,
    kv_dim: usize,
) -> Option<Vec<DecodeLayer<'a>>> {
    (0..n)
        .map(|li| {
            let tensor = |suffix: &str| gguf.find_tensor(&format!("blk.{li}.{suffix}"));
            // GGUF dimensions are [cols, rows]; norms are one row.
            let mat = |suffix: &str, rows: usize, cols: usize| -> Option<QMatrix<'a>> {
                let ti = tensor(suffix)?;
                let dims_ok = if rows == 1 {
                    ti.dimensions == [cols as u64]
                } else {
                    ti.dimensions == [cols as u64, rows as u64]
                };
                dims_ok.then_some(())?;
                Some(QMatrix {
                    data: streamer.tensor_bytes(ti).ok()?,
                    dtype: ti.dtype,
                    rows,
                    cols,
                })
            };
            let n_ff = *tensor("ffn_gate.weight")?.dimensions.get(1)? as usize;
            let layer = DecodeLayer {
                q: mat("attn_q.weight", q_dim, n_embd)?,
                k: mat("attn_k.weight", kv_dim, n_embd)?,
                v: mat("attn_v.weight", kv_dim, n_embd)?,
                o: mat("attn_output.weight", n_embd, q_dim)?,
                gate: mat("ffn_gate.weight", n_ff, n_embd)?,
                up: mat("ffn_up.weight", n_ff, n_embd)?,
                down: mat("ffn_down.weight", n_embd, n_ff)?,
                attn_norm: mat("attn_norm.weight", 1, n_embd)?,
                ffn_norm: mat("ffn_norm.weight", 1, n_embd)?,
            };
            layer.fits(n_embd, q_dim, kv_dim).then_some(layer)
        })
        .collect()
}

/// One layer of prefill for all prompt tokens at once: batched Q/K/V, output
/// and FFN projections (GPU via CUDA when available, else multi-threaded
/// CPU), with each token's causal attention computed in parallel.
///
/// Returns `false`, changing nothing, if the layer lacks a tensor this path
/// needs; the caller then uses the per-token path.
#[allow(clippy::too_many_arguments)]
fn prefill_layer_batched(
    cached: &CachedLayer,
    layer_idx: u32,
    hidden: &mut [Vec<f32>],
    kv_layer: &mut crate::inference::kv_cache::LayerKvCache,
    start_position: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    rope_theta: f32,
    compute: Option<&MetalCompute>,
) -> bool {
    let t = |name| find_tensor_in_layer(cached, name, layer_idx);
    let (
        Some(attn_norm),
        Some(wq),
        Some(wk),
        Some(wv),
        Some(wo),
        Some(ffn_norm),
        Some(wg),
        Some(wu),
        Some(wd),
    ) = (
        t("attn_norm.weight"),
        t("attn_q.weight"),
        t("attn_k.weight"),
        t("attn_v.weight"),
        t("attn_output.weight"),
        t("ffn_norm.weight"),
        t("ffn_gate.weight"),
        t("ffn_up.weight"),
        t("ffn_down.weight"),
    )
    else {
        return false;
    };
    let n_tok = hidden.len();
    let n_embd = hidden.first().map_or(0, |h| h.len());
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    if n_tok == 0
        || n_embd == 0
        || wq.len() < q_dim * n_embd
        || wk.len() < kv_dim * n_embd
        || wv.len() < kv_dim * n_embd
        || wo.len() < n_embd * q_dim
    {
        return false;
    }
    let weights = F32Weights {
        wq,
        wk,
        wv,
        wo,
        wg,
        wu,
        wd,
        n_embd,
        q_dim,
        kv_dim,
        compute,
    };
    layer_batched(
        &weights,
        attn_norm,
        ffn_norm,
        hidden,
        kv_layer,
        start_position,
        n_head,
        n_head_kv,
        head_dim,
        rope_theta,
    );
    true
}

/// One transformer layer for `hidden.len()` consecutive tokens (one for
/// decode, the whole prompt for prefill): RMSNorm, Q/K/V, RoPE, causal
/// attention against the KV cache (which the tokens are appended to), output
/// projection, RMSNorm and SwiGLU FFN, both with residual adds.
#[allow(clippy::too_many_arguments)]
fn layer_batched(
    weights: &(impl LayerWeights + ?Sized),
    attn_norm: &[f32],
    ffn_norm: &[f32],
    hidden: &mut [Vec<f32>],
    kv_layer: &mut crate::inference::kv_cache::LayerKvCache,
    start_position: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    rope_theta: f32,
) {
    use crate::metal::compute::rope_f32_multi_head;
    let n_tok = hidden.len();
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    // Attention: projections for all tokens, RoPE, append to the KV cache.
    let xs = normed_rows(hidden, attn_norm);
    let (mut q, mut k, v) = weights.qkv(&xs, n_tok);
    for i in 0..n_tok {
        let pos = start_position + i;
        rope_f32_multi_head(
            &mut q[i * q_dim..(i + 1) * q_dim],
            head_dim,
            n_head,
            pos,
            rope_theta,
        );
        rope_f32_multi_head(
            &mut k[i * kv_dim..(i + 1) * kv_dim],
            head_dim,
            n_head_kv,
            pos,
            rope_theta,
        );
    }
    let base_len = kv_layer.seq_len();
    for i in 0..n_tok {
        kv_layer.append(
            k[i * kv_dim..(i + 1) * kv_dim].to_vec(),
            v[i * kv_dim..(i + 1) * kv_dim].to_vec(),
        );
    }
    // Causal: token i attends to everything cached before it plus itself.
    let mut attn = vec![0.0f32; n_tok * q_dim];
    let kv_ref = &*kv_layer;
    let work = n_tok * (base_len + n_tok) * q_dim;
    if n_tok == 1 {
        // Decode: split the one query's heads across threads instead.
        crate::parallel::par_items(&mut attn, head_dim, work, |first, out| {
            crate::inference::attention::attend_heads(
                &q,
                kv_ref,
                base_len + 1,
                n_head,
                n_head_kv,
                head_dim,
                first,
                out,
            );
        });
    } else {
        crate::metal::compute::par_rows_by(&mut attn, q_dim, work, |first, out| {
            for (j, o) in out.chunks_mut(q_dim).enumerate() {
                let i = first + j;
                let qi = &q[i * q_dim..(i + 1) * q_dim];
                let a = crate::inference::attention::attend_cached(
                    qi,
                    kv_ref,
                    base_len + i + 1,
                    n_head,
                    n_head_kv,
                    head_dim,
                );
                o.copy_from_slice(&a);
            }
        });
    }
    // Output projection and feed-forward, each with its residual add.
    weights.out_ffn(&attn, ffn_norm, hidden);
}

/// Run transformer forward pass (public entry point for speculative
/// decoding); returns the logits if the GPU computed them (see
/// [`forward_pass`]).
#[allow(clippy::ptr_arg)]
pub fn forward_pass_pub(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    kv_cache: &mut KvCache,
    hidden_state: &mut Vec<f32>,
    position: usize,
    prefetcher: &Prefetcher,
) -> Result<Option<Vec<f32>>> {
    forward_pass(
        gguf,
        streamer,
        layer_cache,
        kv_cache,
        hidden_state,
        position,
        prefetcher,
        None,
    )
}

/// Run transformer forward pass for a single token through all layers (with KV cache).
///
/// v1.35: Uses fused Metal GPU kernels when available:
/// - Fused QKV + RoPE projection (1 dispatch instead of 5)
/// - Fused SwiGLU FFN (1 dispatch instead of 4)
/// - Fused residual + RMSNorm
///   Falls back to CPU SIMD paths transparently when Metal is unavailable.
///
/// Returns the token's logits if every layer ran on the GPUs and the last
/// one computed the output head too (see [`decode_on_gpus`]); otherwise
/// `None`, and the caller applies the head to `hidden_state`.
#[allow(clippy::ptr_arg)]
fn forward_pass(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    kv_cache: &mut KvCache,
    hidden_state: &mut Vec<f32>,
    position: usize,
    prefetcher: &Prefetcher,
    mut lora: Option<&mut LoraManager>,
) -> Result<Option<Vec<f32>>> {
    let n_layers = gguf.n_layers();
    let n_embd = gguf.n_embd() as usize;
    let n_head = gguf.n_head() as usize;
    let n_head_kv = gguf.n_head_kv() as usize;
    let head_dim = n_embd / n_head;
    let moe_config = detect_moe_config(gguf);
    let rope_theta = gguf.rope_freq_base();

    // Initialize Metal compute once for the entire forward pass
    // Shared: creating these per call recompiled shaders for every token on macOS.
    let metal_compute = MetalCompute::shared();
    let metal_gpu = MetalGpu::shared();
    let (q_dim, kv_dim) = (n_head * head_dim, n_head_kv * head_dim);
    // LoRA edits the decoded f32 weights, so it needs the f32 path; so does
    // Metal, whose kernels take f32.
    let try_quant_layers = metal_gpu.is_none() && moe_config.is_none() && lora.is_none();

    // The layers planned for the GPUs: the token runs through all of one
    // GPU's layers in one round trip, then through the next one's, then
    // through the rest on the CPU.
    let on_gpu = if try_quant_layers {
        gpu_split(gguf, streamer, n_embd, q_dim, kv_dim)
    } else {
        &[]
    };
    let mut first_layer = 0;
    if !on_gpu.is_empty() {
        let shape = DecodeShape {
            n_head,
            n_head_kv,
            head_dim,
            rope_theta,
            eps: RMS_NORM_EPS,
        };
        // If one declines, the loop below takes over at its layers.
        let (done, logits) = decode_on_gpus(
            gguf,
            streamer,
            on_gpu,
            kv_cache,
            (hidden_state, 1, position),
            &shape,
            (n_embd, q_dim, kv_dim),
        );
        if logits.is_some() {
            return Ok(logits);
        }
        first_layer = done;
    }

    for layer_idx in first_layer..n_layers {
        // Issue prefetch for next layer(s)
        prefetcher.on_layer_start(layer_idx, n_layers, streamer, gguf, layer_cache);

        // The layers planned for the GPU run there (one at a time if the
        // whole-token decode above declined), never decoded to f32.
        if try_quant_layers {
            if let Some(gl) = on_gpu
                .get(layer_idx as usize)
                .and_then(|&gpu| gpu_layer(gguf, streamer, layer_idx, n_embd, q_dim, kv_dim, gpu))
            {
                layer_batched(
                    &gl,
                    &gl.attn_norm,
                    &gl.ffn_norm,
                    std::slice::from_mut(hidden_state),
                    kv_cache.layer_mut(layer_idx as usize),
                    position,
                    n_head,
                    n_head_kv,
                    head_dim,
                    rope_theta,
                );
                prefetcher.on_layer_done(layer_idx, streamer, gguf);
                continue;
            }
            // The rest run on the CPU from their quantized weights.
            if let Some(cl) = cpu_q_layer(gguf, streamer, layer_idx, n_embd, q_dim, kv_dim) {
                layer_batched(
                    &cl,
                    &cl.0.attn_norm,
                    &cl.0.ffn_norm,
                    std::slice::from_mut(hidden_state),
                    kv_cache.layer_mut(layer_idx as usize),
                    position,
                    n_head,
                    n_head_kv,
                    head_dim,
                    rope_theta,
                );
                prefetcher.on_layer_done(layer_idx, streamer, gguf);
                continue;
            }
        }

        // Load layer into cache if not present
        if layer_cache.get(layer_idx).is_none() {
            let mut layer = streamer.load_layer(gguf, layer_idx)?;
            if let Some(ref mut mgr) = lora {
                apply_lora_to_layer(&mut layer, mgr);
            }
            layer_cache.insert(layer_idx, layer);
        }

        let cached = layer_cache.get(layer_idx).unwrap();

        // 1. RMS Norm (pre-attention)
        let mut attn_input = hidden_state.clone();
        if let Some(norm_w) = find_tensor_in_layer(cached, "attn_norm.weight", layer_idx) {
            rms_norm(&mut attn_input, norm_w);
        }

        // 2. Self-Attention with KV cache (fused QKV + RoPE on GPU when available)
        if let (Some(wq), Some(wk), Some(wv), Some(wo)) = (
            find_tensor_in_layer(cached, "attn_q.weight", layer_idx),
            find_tensor_in_layer(cached, "attn_k.weight", layer_idx),
            find_tensor_in_layer(cached, "attn_v.weight", layer_idx),
            find_tensor_in_layer(cached, "attn_output.weight", layer_idx),
        ) {
            let kv_layer = kv_cache.layer_mut(layer_idx as usize);
            let attn_output = multi_head_attention_fused_rope(
                &attn_input,
                wq,
                wk,
                wv,
                wo,
                n_head,
                n_head_kv,
                head_dim,
                position,
                kv_layer,
                metal_compute,
                rope_theta,
            );
            // Fused: residual add + FFN RMSNorm (eliminates clone + separate norm)
            let ffn_norm_w = find_tensor_in_layer(cached, "ffn_norm.weight", layer_idx);
            if let Some(norm_w) = ffn_norm_w {
                let ffn_input = if let Some(mc) = metal_compute {
                    mc.fused_post_attn_norm_f32(hidden_state, &attn_output, norm_w, 1e-5)
                } else {
                    crate::metal::compute::fused_post_attn_norm_f32_cpu(
                        hidden_state,
                        &attn_output,
                        norm_w,
                        1e-5,
                    )
                };

                // Feed-Forward Network (dense or MoE) — GPU-accelerated
                if let Some(ffn_output) = run_ffn_or_moe_gpu(
                    &ffn_input,
                    cached,
                    layer_idx,
                    moe_config.as_ref(),
                    n_embd,
                    metal_gpu,
                ) {
                    for (h, f) in hidden_state.iter_mut().zip(ffn_output.iter()) {
                        *h += f;
                    }
                }
            } else {
                // No norm weight: just residual add + run FFN without norm
                for (i, hs) in hidden_state.iter_mut().enumerate() {
                    *hs += attn_output.get(i).copied().unwrap_or(0.0);
                }
                let ffn_input = hidden_state.clone();
                if let Some(ffn_output) = run_ffn_or_moe_gpu(
                    &ffn_input,
                    cached,
                    layer_idx,
                    moe_config.as_ref(),
                    n_embd,
                    metal_gpu,
                ) {
                    for (h, f) in hidden_state.iter_mut().zip(ffn_output.iter()) {
                        *h += f;
                    }
                }
            }
        }

        // Signal layer done for eviction
        prefetcher.on_layer_done(layer_idx, streamer, gguf);
    }

    Ok(None)
}

/// Detect MoE configuration from GGUF metadata
pub fn detect_moe_config(gguf: &GgufFile) -> Option<MoeConfig> {
    if gguf.is_moe() {
        let config = MoeConfig::new(gguf.n_experts() as usize, gguf.n_experts_used() as usize);
        if config.validate() {
            info!(
                "MoE model detected: {} experts, {} used per token",
                config.n_experts, config.n_experts_used
            );
            return Some(config);
        }
    }
    None
}

/// Run FFN or MoE-FFN with GPU acceleration when available.
/// For dense FFN: uses fused SwiGLU Metal kernel (1 dispatch vs 4 separate ops).
/// For MoE: uses GPU-accelerated gating + expert dispatch when available.
pub fn run_ffn_or_moe_gpu(
    ffn_input: &[f32],
    cached: &CachedLayer,
    layer_idx: u32,
    moe_config: Option<&MoeConfig>,
    n_embd: usize,
    gpu: Option<&MetalGpu>,
) -> Option<Vec<f32>> {
    // Check for MoE: look for expert tensors and gate
    if let Some(config) = moe_config {
        let gate_key = format!("blk.{}.ffn_gate_inp.weight", layer_idx);
        if let Some(gate_weights) = cached.tensors.get(&gate_key) {
            let mut experts: Vec<Option<ExpertWeights<'_>>> =
                (0..config.n_experts).map(|_| None).collect();
            let mut all_found = true;

            for (expert_idx, slot) in experts.iter_mut().enumerate().take(config.n_experts) {
                let eg = format!("blk.{}.ffn_gate.{}.weight", layer_idx, expert_idx);
                let eu = format!("blk.{}.ffn_up.{}.weight", layer_idx, expert_idx);
                let ed = format!("blk.{}.ffn_down.{}.weight", layer_idx, expert_idx);

                if let (Some(wg), Some(wu), Some(wd)) = (
                    cached.tensors.get(&eg),
                    cached.tensors.get(&eu),
                    cached.tensors.get(&ed),
                ) {
                    *slot = Some(ExpertWeights {
                        w_gate: wg,
                        w_up: wu,
                        w_down: wd,
                    });
                } else {
                    all_found = false;
                    break;
                }
            }

            if all_found {
                let expert_refs: Vec<ExpertWeights<'_>> =
                    experts.into_iter().map(|e| e.unwrap()).collect();
                return Some(moe::moe_forward(
                    ffn_input,
                    gate_weights,
                    &expert_refs,
                    config,
                    n_embd,
                ));
            }
        }
    }

    // Standard dense FFN with GPU acceleration
    if let (Some(w_gate), Some(w_up), Some(w_down)) = (
        find_tensor_in_layer(cached, "ffn_gate.weight", layer_idx),
        find_tensor_in_layer(cached, "ffn_up.weight", layer_idx),
        find_tensor_in_layer(cached, "ffn_down.weight", layer_idx),
    ) {
        Some(feed_forward_gpu(
            ffn_input, w_gate, w_up, w_down, n_embd, gpu,
        ))
    } else {
        None
    }
}

/// Run FFN or MoE-FFN depending on layer tensors (CPU-only legacy path).
/// For MoE: uses gating network to select top-K experts, runs only those.
/// For dense: runs standard SwiGLU FFN.
pub fn run_ffn_or_moe(
    ffn_input: &[f32],
    cached: &CachedLayer,
    layer_idx: u32,
    moe_config: Option<&MoeConfig>,
    n_embd: usize,
) -> Option<Vec<f32>> {
    // Check for MoE: look for expert tensors and gate
    if let Some(config) = moe_config {
        let gate_key = format!("blk.{}.ffn_gate_inp.weight", layer_idx);
        if let Some(gate_weights) = cached.tensors.get(&gate_key) {
            // Collect expert weights
            let mut experts: Vec<Option<ExpertWeights<'_>>> =
                (0..config.n_experts).map(|_| None).collect();
            let mut all_found = true;

            for (expert_idx, slot) in experts.iter_mut().enumerate().take(config.n_experts) {
                let eg = format!("blk.{}.ffn_gate.{}.weight", layer_idx, expert_idx);
                let eu = format!("blk.{}.ffn_up.{}.weight", layer_idx, expert_idx);
                let ed = format!("blk.{}.ffn_down.{}.weight", layer_idx, expert_idx);

                if let (Some(wg), Some(wu), Some(wd)) = (
                    cached.tensors.get(&eg),
                    cached.tensors.get(&eu),
                    cached.tensors.get(&ed),
                ) {
                    *slot = Some(ExpertWeights {
                        w_gate: wg,
                        w_up: wu,
                        w_down: wd,
                    });
                } else {
                    all_found = false;
                    break;
                }
            }

            if all_found {
                let expert_refs: Vec<ExpertWeights<'_>> =
                    experts.into_iter().map(|e| e.unwrap()).collect();
                return Some(moe::moe_forward(
                    ffn_input,
                    gate_weights,
                    &expert_refs,
                    config,
                    n_embd,
                ));
            }
        }
    }

    // Standard dense FFN fallback
    if let (Some(w_gate), Some(w_up), Some(w_down)) = (
        find_tensor_in_layer(cached, "ffn_gate.weight", layer_idx),
        find_tensor_in_layer(cached, "ffn_up.weight", layer_idx),
        find_tensor_in_layer(cached, "ffn_down.weight", layer_idx),
    ) {
        Some(feed_forward(ffn_input, w_gate, w_up, w_down, n_embd))
    } else {
        None
    }
}

/// Helper: find a tensor in a cached layer by suffix
pub fn find_tensor_in_layer<'a>(
    cached: &'a CachedLayer,
    suffix: &str,
    layer_idx: u32,
) -> Option<&'a Vec<f32>> {
    let full_name = format!("blk.{}.{}", layer_idx, suffix);
    cached.tensors.get(&full_name)
}

/// Apply all LoRA adapters to a cached layer's tensors in-place.
/// This modifies the cached layer so subsequent reads automatically include LoRA deltas.
fn apply_lora_to_layer(cached: &mut CachedLayer, lora: &mut LoraManager) {
    let tensor_names: Vec<String> = cached.tensors.keys().cloned().collect();
    for name in tensor_names {
        if lora.has_weight(&name) {
            if let Some(weight) = cached.tensors.get_mut(&name) {
                lora.apply_to_weight(&name, weight);
            }
        }
    }
}

/// Epsilon of every RMSNorm in the Llama-family path.
const RMS_NORM_EPS: f32 = 1e-5;

/// RMS Normalization in-place
#[allow(clippy::ptr_arg)]
pub fn rms_norm(x: &mut Vec<f32>, weight: &[f32]) {
    crate::metal::compute::rmsnorm_f32_fast(x, weight, RMS_NORM_EPS);
}

/// Generate text token by token with KV cache
pub fn generate(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    prompt: &str,
    config: &InferenceConfig,
) -> Result<GenerationResult> {
    let n_embd = gguf.n_embd() as usize;
    let n_layers = gguf.n_layers();
    let n_head = gguf.n_head() as usize;
    let n_head_kv = gguf.n_head_kv() as usize;
    let head_dim = n_embd / n_head;
    let vocab_size = gguf.vocab_size() as usize;
    let n_ctx = gguf.n_ctx() as usize;

    if n_embd == 0 || n_layers == 0 {
        bail!("Invalid model: n_embd={}, n_layers={}", n_embd, n_layers);
    }

    info!(
        "Model: arch={}, layers={}, embd={}, heads={}/{}, vocab={}, ctx={}",
        gguf.architecture(),
        n_layers,
        n_embd,
        n_head,
        n_head_kv,
        vocab_size,
        n_ctx
    );

    let prefetcher = Prefetcher::new(PrefetchStrategy::LookAhead(2));
    let sampler = build_sampler(config);

    // Parse grammar if provided
    let grammar_acceptor = if !config.grammar.is_empty() {
        match crate::inference::grammar::parse_grammar(&config.grammar) {
            Ok(g) => Some(crate::inference::grammar::GrammarAcceptor::new(g)),
            Err(e) => {
                warn!("Failed to parse grammar, ignoring: {}", e);
                None
            }
        }
    } else {
        None
    };
    let mut grammar_state = grammar_acceptor;

    // Initialize KV cache
    let mut kv_cache = KvCache::new(n_layers as usize, n_head_kv, head_dim, n_ctx);

    let tokenizer = SimpleTokenizer::from_gguf(gguf);
    let tokens = tokenizer.encode(prompt);
    let prompt_len = tokens.len();
    info!("Prompt tokens: {}", prompt_len);

    let mut generated_tokens = Vec::new();
    let mut hidden_state = vec![0.0f32; n_embd];

    let start = Instant::now();

    // Batch prefill: load embeddings once, process layer-by-layer across all tokens
    {
        // One row per prompt token instead of dequantizing the whole table.
        let token_embeddings: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| embed_token(gguf, streamer, t, n_embd))
            .collect();

        hidden_state = batch_prefill(
            gguf,
            streamer,
            layer_cache,
            &mut kv_cache,
            &token_embeddings,
            0,
            &prefetcher,
        )?;
    }

    let prefill_time = start.elapsed();
    info!(
        "Prefill (batch): {} tokens in {:.2}ms ({:.1} tok/s)",
        prompt_len,
        prefill_time.as_millis(),
        prompt_len as f64 / prefill_time.as_secs_f64()
    );

    // Generation phase (decode). The output head is loaded once, not per token.
    let head = OutputHead::load(gguf, streamer, vocab_size, n_embd);
    let decode_start = Instant::now();
    // Logits the GPU computed with the last token's layers, if it did.
    let mut ready: Option<Vec<f32>> = None;
    for pos in tokens.len()..tokens.len() + config.max_tokens {
        if kv_cache.is_full() {
            info!("KV cache full at seq_len={}, stopping", pos);
            break;
        }

        let mut logits = ready
            .take()
            .unwrap_or_else(|| head.logits(&hidden_state, MetalCompute::shared()));

        // Apply grammar constraints to logits
        if let Some(ref acceptor) = grammar_state {
            let token_strings: Vec<String> = (0..vocab_size)
                .map(|id| tokenizer.decode(&[id as u32]))
                .collect();
            crate::inference::grammar::apply_grammar_mask(&mut logits, acceptor, &token_strings);
        }

        let token_id = sampler.sample(&logits);

        if token_id == tokenizer.eos_id || token_id == 0 {
            break;
        }

        generated_tokens.push(token_id);

        // Advance grammar state with the generated token
        if let Some(ref mut acceptor) = grammar_state {
            let token_str = tokenizer.decode(&[token_id]);
            acceptor.accept_str(&token_str);
        }

        // Embed new token (one row, not the whole table) and forward
        if let Ok(row) = streamer.load_tensor_row_f32(gguf, "token_embd.weight", token_id as usize)
        {
            if row.len() == n_embd {
                hidden_state = row;
            }
        }

        ready = forward_pass(
            gguf,
            streamer,
            layer_cache,
            &mut kv_cache,
            &mut hidden_state,
            pos,
            &prefetcher,
            None,
        )?;
    }

    let decode_time = decode_start.elapsed();
    let token_count = generated_tokens.len();
    let tokens_per_sec = if decode_time.as_secs_f64() > 0.0 {
        token_count as f64 / decode_time.as_secs_f64()
    } else {
        0.0
    };

    info!(
        "Decode: {} tokens in {:.2}ms ({:.1} tok/s), KV cache: {:.2} MB",
        token_count,
        decode_time.as_millis(),
        tokens_per_sec,
        kv_cache.size_bytes() as f64 / (1024.0 * 1024.0)
    );

    let text = tokenizer.decode(&generated_tokens);

    Ok(GenerationResult {
        text,
        token_count,
        tokens_per_sec,
        prompt_tokens: prompt_len,
        kv_cache_bytes: kv_cache.size_bytes(),
    })
}

/// Embedding of one token: a single dequantized row of `token_embd.weight`
/// (zeros if the token is out of range or the table is missing).
/// Embedding row for `token`, read from the mmap (zeros if unavailable).
pub(crate) fn embed_token(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    token: u32,
    n_embd: usize,
) -> Vec<f32> {
    streamer
        .load_tensor_row_f32(gguf, "token_embd.weight", token as usize)
        .ok()
        .filter(|row| row.len() == n_embd)
        .unwrap_or_else(|| vec![0.0; n_embd])
}

/// Matrix-vector multiplication: hidden_state (n_embd) × weight (vocab_size × n_embd) → logits (vocab_size)
fn matmul_1d(x: &[f32], weight: &[f32], output_dim: usize) -> Vec<f32> {
    crate::metal::compute::matvec_f32_simd(weight, x, output_dim, x.len())
}

/// Streaming generator — yields one token at a time
pub struct StreamingGenerator<'a> {
    gguf: &'a GgufFile,
    streamer: &'a SsdStreamer,
    layer_cache: &'a mut LayerCache,
    kv_cache: KvCache,
    hidden_state: Vec<f32>,
    tokenizer: SimpleTokenizer,
    sampler: Sampler,
    prefetcher: Prefetcher,
    position: usize,
    remaining: usize,
    done: bool,
    /// Loaded on the first token, then reused.
    head: Option<OutputHead<'a>>,
    /// Logits the GPU computed with the last token's layers, if it did.
    ready: Option<Vec<f32>>,
}

impl<'a> StreamingGenerator<'a> {
    /// Get the next generated token as a string, or None if done
    pub fn next_token(&mut self) -> Result<Option<String>> {
        if self.done || self.remaining == 0 {
            return Ok(None);
        }

        if self.kv_cache.is_full() {
            self.done = true;
            return Ok(None);
        }

        let n_embd = self.gguf.n_embd() as usize;
        let vocab_size = self.gguf.vocab_size() as usize;

        let logits = match self.ready.take() {
            Some(logits) => logits,
            None => self
                .head
                .get_or_insert_with(|| {
                    OutputHead::load(self.gguf, self.streamer, vocab_size, n_embd)
                })
                .logits(&self.hidden_state, MetalCompute::shared()),
        };

        let token_id = self.sampler.sample(&logits);

        if token_id == self.tokenizer.eos_id || token_id == 0 {
            self.done = true;
            return Ok(None);
        }

        let token_text = self.tokenizer.decode_token(token_id);

        // Embed new token (one row, not the whole table) and forward
        if let Ok(row) =
            self.streamer
                .load_tensor_row_f32(self.gguf, "token_embd.weight", token_id as usize)
        {
            if row.len() == n_embd {
                self.hidden_state = row;
            }
        }

        self.ready = forward_pass(
            self.gguf,
            self.streamer,
            self.layer_cache,
            &mut self.kv_cache,
            &mut self.hidden_state,
            self.position,
            &self.prefetcher,
            None,
        )?;

        self.position += 1;
        self.remaining -= 1;

        Ok(Some(token_text))
    }
}

/// Compute embeddings for input text.
///
/// Runs the full forward pass through all transformer layers, then applies
/// final RMS norm. Returns the last-token hidden state as the embedding vector,
/// optionally L2-normalized.
pub fn embed(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    text: &str,
    normalize: bool,
) -> Result<EmbeddingResult> {
    let n_embd = gguf.n_embd() as usize;
    let n_layers = gguf.n_layers();
    let n_head = gguf.n_head() as usize;
    let n_head_kv = gguf.n_head_kv() as usize;
    let head_dim = n_embd / n_head;
    let n_ctx = gguf.n_ctx() as usize;

    if n_embd == 0 || n_layers == 0 {
        bail!("Invalid model: n_embd={}, n_layers={}", n_embd, n_layers);
    }

    let prefetcher = Prefetcher::new(PrefetchStrategy::LookAhead(2));
    let tokenizer = SimpleTokenizer::from_gguf(gguf);
    let tokens = tokenizer.encode(text);
    let prompt_tokens = tokens.len();

    let mut kv_cache = KvCache::new(n_layers as usize, n_head_kv, head_dim, n_ctx);

    // Batch prefill
    let embeddings_data = streamer
        .load_named_tensor_f32(gguf, "token_embd.weight")
        .ok();
    let mut token_embeddings: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
    for &token_id in &tokens {
        let mut emb = vec![0.0f32; n_embd];
        if let Some(ref emb_data) = embeddings_data {
            let s = token_id as usize * n_embd;
            let e = s + n_embd;
            if e <= emb_data.len() {
                emb = emb_data[s..e].to_vec();
            }
        }
        token_embeddings.push(emb);
    }

    let mut hidden_state = batch_prefill(
        gguf,
        streamer,
        layer_cache,
        &mut kv_cache,
        &token_embeddings,
        0,
        &prefetcher,
    )?;

    // Apply final RMS norm
    if let Ok(norm_w) = streamer.load_named_tensor_f32(gguf, "output_norm.weight") {
        rms_norm(&mut hidden_state, &norm_w);
    }

    // Optionally L2-normalize
    if normalize {
        let norm = hidden_state.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-12 {
            for x in &mut hidden_state {
                *x /= norm;
            }
        }
    }

    Ok(EmbeddingResult {
        embedding: hidden_state,
        prompt_tokens,
    })
}

/// Result of embedding extraction
pub struct EmbeddingResult {
    pub embedding: Vec<f32>,
    pub prompt_tokens: usize,
}

/// Create a streaming generator that yields tokens one at a time
pub fn generate_streaming<'a>(
    gguf: &'a GgufFile,
    streamer: &'a SsdStreamer,
    layer_cache: &'a mut LayerCache,
    prompt: &str,
    config: &InferenceConfig,
) -> Result<StreamingGenerator<'a>> {
    let n_embd = gguf.n_embd() as usize;
    let n_layers = gguf.n_layers();
    let n_head = gguf.n_head() as usize;
    let n_head_kv = gguf.n_head_kv() as usize;
    let head_dim = n_embd / n_head;
    let n_ctx = gguf.n_ctx() as usize;

    if n_embd == 0 || n_layers == 0 {
        anyhow::bail!("Invalid model: n_embd={}, n_layers={}", n_embd, n_layers);
    }

    let prefetcher = Prefetcher::new(PrefetchStrategy::LookAhead(2));
    let sampler = build_sampler(config);
    let tokenizer = SimpleTokenizer::from_gguf(gguf);
    let tokens = tokenizer.encode(prompt);

    let mut kv_cache = KvCache::new(n_layers as usize, n_head_kv, head_dim, n_ctx);
    let mut hidden_state = vec![0.0f32; n_embd];

    // Batch prefill — load embedding tensor once, layer-major traversal
    {
        // One row per prompt token instead of dequantizing the whole table.
        let token_embeddings: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| embed_token(gguf, streamer, t, n_embd))
            .collect();

        hidden_state = batch_prefill(
            gguf,
            streamer,
            layer_cache,
            &mut kv_cache,
            &token_embeddings,
            0,
            &prefetcher,
        )?;
    }

    Ok(StreamingGenerator {
        gguf,
        streamer,
        layer_cache,
        kv_cache,
        hidden_state,
        tokenizer,
        sampler,
        prefetcher,
        position: tokens.len(),
        remaining: config.max_tokens,
        done: false,
        head: None,
        ready: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i as u32).wrapping_mul(2_654_435_761) ^ seed) % 1000) as f32 / 1000.0 - 0.5)
            .collect()
    }

    /// The batched prefill layer must match running the tokens one by one
    /// through the per-token path, including after earlier cached tokens.
    /// Mistral v0.2's base, so the batched path must really use its argument.
    const TEST_ROPE_THETA: f32 = 1_000_000.0;

    #[test]
    fn test_prefill_layer_batched_matches_per_token() {
        let (n_embd, n_head, n_head_kv, n_ff) = (64, 4, 2, 96);
        let head_dim = n_embd / n_head;
        let kv_dim = n_head_kv * head_dim;
        let mut tensors = std::collections::HashMap::new();
        for (i, (name, n)) in [
            ("attn_norm", n_embd),
            ("attn_q", n_embd * n_embd),
            ("attn_k", kv_dim * n_embd),
            ("attn_v", kv_dim * n_embd),
            ("attn_output", n_embd * n_embd),
            ("ffn_norm", n_embd),
            ("ffn_gate", n_ff * n_embd),
            ("ffn_up", n_ff * n_embd),
            ("ffn_down", n_embd * n_ff),
        ]
        .into_iter()
        .enumerate()
        {
            tensors.insert(format!("blk.0.{name}.weight"), data(n, i as u32 + 1));
        }
        let layer = CachedLayer {
            layer_idx: 0,
            tensors,
            size_bytes: 0,
        };
        let w = |n: &str| find_tensor_in_layer(&layer, n, 0).unwrap();
        let (n_past, n_tok) = (3, 7);
        let tokens: Vec<Vec<f32>> = (0..n_past + n_tok)
            .map(|t| data(n_embd, 100 + t as u32))
            .collect();

        // Reference: every token through the per-token path.
        let mut kv_ref = crate::inference::kv_cache::LayerKvCache::new(n_head_kv, head_dim);
        let mut want = Vec::new();
        for (pos, tok) in tokens.iter().enumerate() {
            let mut h = tok.clone();
            let mut x = h.clone();
            rms_norm(&mut x, w("attn_norm.weight"));
            let a = crate::inference::attention::multi_head_attention_fused_rope(
                &x,
                w("attn_q.weight"),
                w("attn_k.weight"),
                w("attn_v.weight"),
                w("attn_output.weight"),
                n_head,
                n_head_kv,
                head_dim,
                pos,
                &mut kv_ref,
                None,
                TEST_ROPE_THETA,
            );
            let f_in = crate::metal::compute::fused_post_attn_norm_f32_cpu(
                &mut h,
                &a,
                w("ffn_norm.weight"),
                1e-5,
            );
            let f = crate::inference::feed_forward::feed_forward(
                &f_in,
                w("ffn_gate.weight"),
                w("ffn_up.weight"),
                w("ffn_down.weight"),
                n_embd,
            );
            h.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
            want.push(h);
        }

        // Batched: the first n_past tokens one at a time, then the rest as a batch.
        let mut kv = crate::inference::kv_cache::LayerKvCache::new(n_head_kv, head_dim);
        let mut past: Vec<Vec<f32>> = tokens[..n_past].to_vec();
        for (i, h) in past.iter_mut().enumerate() {
            let mut one = vec![h.clone()];
            assert!(prefill_layer_batched(
                &layer,
                0,
                &mut one,
                &mut kv,
                i,
                n_head,
                n_head_kv,
                head_dim,
                TEST_ROPE_THETA,
                None
            ));
            *h = one.pop().unwrap();
        }
        let mut batch: Vec<Vec<f32>> = tokens[n_past..].to_vec();
        assert!(prefill_layer_batched(
            &layer,
            0,
            &mut batch,
            &mut kv,
            n_past,
            n_head,
            n_head_kv,
            head_dim,
            TEST_ROPE_THETA,
            None
        ));
        assert_eq!(kv.seq_len(), n_past + n_tok);
        for (t, got) in past.iter().chain(&batch).enumerate() {
            for (g, w) in got.iter().zip(&want[t]) {
                assert!((g - w).abs() < 1e-4, "token {t}: got {g}, want {w}");
            }
        }
    }

    /// The GPU path (quantized weights in VRAM, fused output+FFN call) and
    /// the f32 path give the same layer output for the same weights, for
    /// single tokens (decode) and a batch (prefill).
    /// Tolerance of GPU results against the f32 CPU path in
    /// `test_gpu_decode_token_matches_cpu_layers`, as the size of the
    /// difference over the size of the vector. The GPU rounds the inputs of
    /// its quantized matrices to int8 (about 0.5% of the scale per
    /// projection with these random weights), and the errors compound
    /// through three layers and the cache rows earlier tokens wrote: 1.2%
    /// typically, 2.8% for one vector in ten, 13.5% at most, where these
    /// weights' huge activations make the attention very peaked. A wrong
    /// position or mask is off by about the whole size, and single tokens
    /// and batches are also checked against each other exactly.
    #[cfg(feature = "cuda")]
    const GPU_TOL: f32 = 0.3;

    #[cfg(feature = "cuda")]
    #[test]
    fn test_gpu_layer_matches_f32_layer() {
        use crate::inference::qmatmul::random_quant_matrix;
        use crate::model::gguf::GgmlType;
        let Some(cuda) = crate::cuda::CudaGpu::global() else {
            eprintln!("skipping: no CUDA GPU");
            return;
        };
        let (n_embd, n_head, n_head_kv, head_dim, n_ff) = (256, 4, 2, 64, 512);
        let (q_dim, kv_dim) = (n_head * head_dim, n_head_kv * head_dim);
        let shapes = [
            (GgmlType::Q4K, q_dim, n_embd),
            (GgmlType::Q4K, kv_dim, n_embd),
            (GgmlType::Q6K, kv_dim, n_embd),
            (GgmlType::Q4K, n_embd, q_dim),
            (GgmlType::Q4K, n_ff, n_embd),
            (GgmlType::Q4_0, n_ff, n_embd),
            (GgmlType::Q6K, n_embd, n_ff),
        ];
        let blobs: Vec<Vec<u8>> = shapes
            .iter()
            .enumerate()
            .map(|(i, &(t, r, c))| random_quant_matrix(t, r, c, 100 + i as u64))
            .collect();
        let m = |i: usize| QMatrix {
            data: &blobs[i],
            dtype: shapes[i].0,
            rows: shapes[i].1,
            cols: shapes[i].2,
        };
        let dec: Vec<Vec<f32>> = (0..7)
            .map(|i| {
                let q = m(i);
                crate::model::dequant::dequantize(q.data, q.dtype, q.rows * q.cols).unwrap()
            })
            .collect();
        let attn_norm = data(n_embd, 7);
        let ffn_norm = data(n_embd, 8);
        let gpu = GpuLayer {
            cuda,
            q: m(0),
            k: m(1),
            v: m(2),
            o: m(3),
            gate: m(4),
            up: m(5),
            down: m(6),
            attn_norm: attn_norm.clone(),
            ffn_norm: ffn_norm.clone(),
        };
        let cpu = F32Weights {
            wq: &dec[0],
            wk: &dec[1],
            wv: &dec[2],
            wo: &dec[3],
            wg: &dec[4],
            wu: &dec[5],
            wd: &dec[6],
            n_embd,
            q_dim,
            kv_dim,
            compute: None,
        };
        let tokens: Vec<Vec<f32>> = (0..8).map(|t| data(n_embd, 200 + t)).collect();
        type RunLayer<'a> =
            dyn Fn(&mut [Vec<f32>], &mut crate::inference::kv_cache::LayerKvCache, usize) + 'a;
        let run = |w: &RunLayer| {
            let mut kv = crate::inference::kv_cache::LayerKvCache::new(n_head_kv, head_dim);
            let mut out = Vec::new();
            // Three single tokens, then a batch of five.
            for (pos, t) in tokens[..3].iter().enumerate() {
                let mut h = vec![t.clone()];
                w(&mut h, &mut kv, pos);
                out.extend(h);
            }
            let mut batch = tokens[3..].to_vec();
            w(&mut batch, &mut kv, 3);
            out.extend(batch);
            out
        };
        let got = run(&|h, kv, pos| {
            layer_batched(
                &gpu,
                &attn_norm,
                &ffn_norm,
                h,
                kv,
                pos,
                n_head,
                n_head_kv,
                head_dim,
                TEST_ROPE_THETA,
            )
        });
        let want = run(&|h, kv, pos| {
            layer_batched(
                &cpu,
                &attn_norm,
                &ffn_norm,
                h,
                kv,
                pos,
                n_head,
                n_head_kv,
                head_dim,
                TEST_ROPE_THETA,
            )
        });
        for (t, (g, w)) in got.iter().zip(&want).enumerate() {
            let scale = w.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
            // The GPU multiplies with int8 inputs.
            for (a, b) in g.iter().zip(w) {
                assert!(
                    (a - b).abs() <= 2e-2 * scale,
                    "token {t}: gpu {a} vs cpu {b}"
                );
            }
        }
    }

    /// Decoding whole tokens on the GPU must match the per-layer CPU path,
    /// for the hidden state and for every K/V row it appends: after a long
    /// CPU prefill (so the VRAM copy of the cache is filled, then grown past
    /// its first size), after a rollback that replaces cached rows, and after
    /// tokens the CPU appended in between.
    #[cfg(feature = "cuda")]
    #[test]
    fn test_gpu_decode_token_matches_cpu_layers() {
        use crate::inference::kv_cache::KvCache;
        use crate::inference::qmatmul::random_quant_matrix;
        use crate::model::gguf::GgmlType;
        let Some(cuda) = crate::cuda::CudaGpu::global() else {
            eprintln!("skipping: no CUDA GPU");
            return;
        };
        let (n_layers, n_embd, n_head, n_head_kv, head_dim, n_ff) = (3, 256, 4, 2, 64, 512);
        let (q_dim, kv_dim) = (n_head * head_dim, n_head_kv * head_dim);
        let shapes = [
            (GgmlType::Q4K, q_dim, n_embd),
            (GgmlType::Q4K, kv_dim, n_embd),
            (GgmlType::Q6K, kv_dim, n_embd),
            (GgmlType::Q5K, n_embd, q_dim),
            (GgmlType::Q4K, n_ff, n_embd),
            (GgmlType::Q8_0, n_ff, n_embd),
            (GgmlType::Q6K, n_embd, n_ff),
        ];
        // Per layer: 7 matrices, then the attention and FFN norms as bytes.
        let blobs: Vec<Vec<Vec<u8>>> = (0..n_layers)
            .map(|l| {
                let mut v: Vec<Vec<u8>> = shapes
                    .iter()
                    .enumerate()
                    .map(|(i, &(t, r, c))| {
                        random_quant_matrix(t, r, c, 300 + 10 * l as u64 + i as u64)
                    })
                    .collect();
                for seed in [7, 8] {
                    let norm = data(n_embd, seed + 2 * l as u32);
                    v.push(norm.iter().flat_map(|x| x.to_le_bytes()).collect());
                }
                v
            })
            .collect();
        let m = |l: usize, i: usize| {
            let (dtype, rows, cols) = match shapes.get(i) {
                Some(&s) => s,
                None => (GgmlType::F32, 1, n_embd),
            };
            QMatrix {
                data: &blobs[l][i],
                dtype,
                rows,
                cols,
            }
        };
        let layers: Vec<DecodeLayer> = (0..n_layers)
            .map(|l| DecodeLayer {
                q: m(l, 0),
                k: m(l, 1),
                v: m(l, 2),
                o: m(l, 3),
                gate: m(l, 4),
                up: m(l, 5),
                down: m(l, 6),
                attn_norm: m(l, 7),
                ffn_norm: m(l, 8),
            })
            .collect();
        let dec: Vec<Vec<Vec<f32>>> = (0..n_layers)
            .map(|l| {
                (0..7)
                    .map(|i| {
                        let q = m(l, i);
                        crate::model::dequant::dequantize(q.data, q.dtype, q.rows * q.cols).unwrap()
                    })
                    .collect()
            })
            .collect();
        let norms: Vec<[Vec<f32>; 2]> = (0..n_layers)
            .map(|l| {
                [
                    data(n_embd, 7 + 2 * l as u32),
                    data(n_embd, 8 + 2 * l as u32),
                ]
            })
            .collect();
        // The CPU path: layer `l` through layer_batched with f32 weights.
        let cpu_layer = |l: usize, kv: &mut KvCache, hidden: &mut [Vec<f32>], pos: usize| {
            let w = F32Weights {
                wq: &dec[l][0],
                wk: &dec[l][1],
                wv: &dec[l][2],
                wo: &dec[l][3],
                wg: &dec[l][4],
                wu: &dec[l][5],
                wd: &dec[l][6],
                n_embd,
                q_dim,
                kv_dim,
                compute: None,
            };
            let [an, fnorm] = &norms[l];
            layer_batched(
                &w,
                an,
                fnorm,
                hidden,
                kv.layer_mut(l),
                pos,
                n_head,
                n_head_kv,
                head_dim,
                TEST_ROPE_THETA,
            );
        };
        let cpu_step = |kv: &mut KvCache, hidden: &mut [Vec<f32>], pos: usize| {
            for l in 0..n_layers {
                cpu_layer(l, kv, hidden, pos);
            }
        };
        let shape = DecodeShape {
            n_head,
            n_head_kv,
            head_dim,
            rope_theta: TEST_ROPE_THETA,
            eps: RMS_NORM_EPS,
        };
        // The GPU multiplies with int8 inputs, and the cache rows it wrote
        // stay for the tokens after them. Whole vectors: single elements can
        // move far once errors compound through the layers.
        let close = |what: &str, got: &[f32], want: &[f32]| {
            assert_eq!(got.len(), want.len(), "{what}");
            let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|x| x * x).sum::<f32>().sqrt();
            let diff = norm(&mut got.iter().zip(want).map(|(a, b)| a - b));
            let size = norm(&mut want.iter().copied()).max(1e-6);
            assert!(diff <= GPU_TOL * size, "{what}: off by {:.3}", diff / size);
        };
        // A long prompt, to grow the VRAM copy past its first size, and a
        // short one, where one stale cached row changes the output a lot.
        for prompt_len in [250u32, 5] {
            let new_cache = || KvCache::new(n_layers, n_head_kv, head_dim, 4096);
            let (mut gpu_kv, mut cpu_kv) = (new_cache(), new_cache());
            // Both caches get the same CPU prefill; only the GPU's uses decode_token.
            let prompt: Vec<Vec<f32>> = (0..prompt_len).map(|t| data(n_embd, 1000 + t)).collect();
            for kv in [&mut gpu_kv, &mut cpu_kv] {
                let mut h = prompt.clone();
                cpu_step(kv, &mut h, 0);
            }
            let decode = |gpu_kv: &mut KvCache, cpu_kv: &mut KvCache, seed: u32, what: &str| {
                let pos = cpu_kv.seq_len();
                let x = data(n_embd, seed);
                let mut got = x.clone();
                assert!(
                    cuda.decode_token(&layers, &shape, 0, gpu_kv, &mut got, pos),
                    "{what}: decode_token declined"
                );
                let mut want = vec![x];
                cpu_step(cpu_kv, &mut want, pos);
                close(what, &got, &want[0]);
                for l in 0..n_layers {
                    let (g, c) = (gpu_kv.layer(l), cpu_kv.layer(l));
                    assert_eq!(g.seq_len(), c.seq_len(), "{what}: layer {l} length");
                    close(&format!("{what}: layer {l} K"), &g.keys[pos], &c.keys[pos]);
                    close(
                        &format!("{what}: layer {l} V"),
                        &g.values[pos],
                        &c.values[pos],
                    );
                }
            };
            // From 250 positions this crosses 256, where the VRAM copy grows.
            for t in 0..10 {
                decode(&mut gpu_kv, &mut cpu_kv, 2000 + t, &format!("decode {t}"));
            }
            // Replace the last four rows with different tokens.
            let back = gpu_kv.seq_len() - 4;
            gpu_kv.rollback(back);
            cpu_kv.rollback(back);
            for t in 0..3 {
                decode(
                    &mut gpu_kv,
                    &mut cpu_kv,
                    3000 + t,
                    &format!("after rollback {t}"),
                );
            }
            // Tokens appended by the CPU path, then the GPU again: first plain,
            // then over rolled-back rows the VRAM copy still holds old values for.
            let cpu_tokens = |gpu_kv: &mut KvCache, cpu_kv: &mut KvCache, seed: u32| {
                for t in 0..2 {
                    let pos = cpu_kv.seq_len();
                    for kv in [&mut *gpu_kv, &mut *cpu_kv] {
                        let mut h = vec![data(n_embd, seed + t)];
                        cpu_step(kv, &mut h, pos);
                    }
                }
            };
            cpu_tokens(&mut gpu_kv, &mut cpu_kv, 4000);
            decode(&mut gpu_kv, &mut cpu_kv, 5000, "after CPU tokens");
            let back = gpu_kv.seq_len() - 3;
            gpu_kv.rollback(back);
            cpu_kv.rollback(back);
            cpu_tokens(&mut gpu_kv, &mut cpu_kv, 6000);
            decode(
                &mut gpu_kv,
                &mut cpu_kv,
                7000,
                "after rollback and CPU tokens",
            );
        }

        // A GPU/CPU split: the first two layers in one GPU call, the last on
        // the CPU, must match all three on the CPU. The GPU appends K/V only
        // for its own layers. Then the last layer moves to the last GPU (the
        // same one, unless several are in use).
        let last_gpu = crate::cuda::CudaGpu::all().last().unwrap();
        let new_cache = || KvCache::new(n_layers, n_head_kv, head_dim, 4096);
        let (mut split_kv, mut cpu_kv) = (new_cache(), new_cache());
        let prompt: Vec<Vec<f32>> = (0..20).map(|t| data(n_embd, 8000 + t)).collect();
        for kv in [&mut split_kv, &mut cpu_kv] {
            let mut h = prompt.clone();
            cpu_step(kv, &mut h, 0);
        }
        for t in 0..8 {
            let what = format!("split decode {t}");
            let pos = cpu_kv.seq_len();
            let x = data(n_embd, 9000 + t);
            let mut got = vec![x.clone()];
            assert!(
                cuda.decode_token(&layers[..2], &shape, 0, &mut split_kv, &mut got[0], pos),
                "{what}: decode_token declined"
            );
            assert_eq!(
                split_kv.layer(2).seq_len(),
                pos,
                "{what}: CPU layer untouched"
            );
            if t < 4 {
                cpu_layer(2, &mut split_kv, &mut got, pos);
            } else {
                assert!(
                    last_gpu.decode_token(&layers[2..], &shape, 2, &mut split_kv, &mut got[0], pos),
                    "{what}: second decode_token declined"
                );
            }
            let mut want = vec![x];
            cpu_step(&mut cpu_kv, &mut want, pos);
            close(&what, &got[0], &want[0]);
            for l in 0..n_layers {
                let (g, c) = (split_kv.layer(l), cpu_kv.layer(l));
                assert_eq!(g.seq_len(), c.seq_len(), "{what}: layer {l} length");
                close(&format!("{what}: layer {l} K"), &g.keys[pos], &c.keys[pos]);
            }
        }

        // Several tokens in one call must match them one at a time on the
        // CPU: from a fresh cache, across the VRAM copy's growth at 256 rows,
        // after a rollback (as speculative decoding rejects drafts), and on a
        // GPU/CPU split.
        let tokens = |seed: u32, n: u32| -> Vec<Vec<f32>> {
            (0..n).map(|t| data(n_embd, seed + t)).collect()
        };
        let check_batch = |gpu_kv: &KvCache,
                           cpu_kv: &KvCache,
                           got: &[f32],
                           want: &[Vec<f32>],
                           pos: usize,
                           what: &str| {
            for (t, w) in want.iter().enumerate() {
                close(
                    &format!("{what}: token {t}"),
                    &got[t * n_embd..(t + 1) * n_embd],
                    w,
                );
            }
            for l in 0..n_layers {
                let (g, c) = (gpu_kv.layer(l), cpu_kv.layer(l));
                assert_eq!(g.seq_len(), c.seq_len(), "{what}: layer {l} length");
                for p in pos..c.seq_len() {
                    close(&format!("{what}: layer {l} K {p}"), &g.keys[p], &c.keys[p]);
                    close(
                        &format!("{what}: layer {l} V {p}"),
                        &g.values[p],
                        &c.values[p],
                    );
                }
            }
        };
        let (mut gpu_kv, mut cpu_kv) = (new_cache(), new_cache());
        for kv in [&mut gpu_kv, &mut cpu_kv] {
            let mut h = tokens(10_000, 245);
            cpu_step(kv, &mut h, 0);
        }
        // 245 + 6 + 1 + 2 kept of 6, then 16 crosses 256.
        for (round, n) in [6u32, 1, 6, 16, 6, 3].into_iter().enumerate() {
            let what = format!("batch {round} of {n}");
            let pos = cpu_kv.seq_len();
            let xs = tokens(11_000 + 1000 * round as u32, n);
            let mut got: Vec<f32> = xs.concat();
            assert!(
                cuda.decode_tokens(&layers, &shape, 0, &mut gpu_kv, &mut got, n as usize, pos),
                "{what}: decode_tokens declined"
            );
            let mut want = Vec::new();
            for (t, x) in xs.into_iter().enumerate() {
                let mut h = vec![x];
                cpu_step(&mut cpu_kv, &mut h, pos + t);
                want.push(h.remove(0));
            }
            check_batch(&gpu_kv, &cpu_kv, &got, &want, pos, &what);
            if round == 2 {
                // Keep two of the six, as when two drafts were accepted.
                gpu_kv.rollback(pos + 2);
                cpu_kv.rollback(pos + 2);
            }
        }
        let (mut split_kv, mut cpu_kv) = (new_cache(), new_cache());
        for kv in [&mut split_kv, &mut cpu_kv] {
            let mut h = tokens(20_000, 7);
            cpu_step(kv, &mut h, 0);
        }
        let pos = cpu_kv.seq_len();
        let xs = tokens(21_000, 5);
        let mut got: Vec<f32> = xs.concat();
        assert!(
            cuda.decode_tokens(&layers[..2], &shape, 0, &mut split_kv, &mut got, 5, pos),
            "split batch: decode_tokens declined"
        );
        let mut got: Vec<Vec<f32>> = got.chunks(n_embd).map(<[f32]>::to_vec).collect();
        cpu_layer(2, &mut split_kv, &mut got, pos);
        let mut want = xs;
        cpu_step(&mut cpu_kv, &mut want, pos);
        check_batch(&split_kv, &cpu_kv, &got.concat(), &want, pos, "split batch");
        // Single tokens and batches agree exactly: six tokens in one call,
        // in three calls of two and in six of decode_token give the same
        // outputs and cache rows. Every token gets the same arithmetic
        // either way, so this checks the positions, masks and cache rows of
        // a batch exactly, which the comparison with the CPU above can only
        // do to GPU_TOL; and speculative decoding, which checks drafts in
        // batches, picks the tokens plain decoding would.
        let (mut one_kv, mut three_kv, mut six_kv) = (new_cache(), new_cache(), new_cache());
        for kv in [&mut one_kv, &mut three_kv, &mut six_kv] {
            let mut h = tokens(30_000, 30);
            cpu_step(kv, &mut h, 0);
        }
        let xs = tokens(31_000, 6).concat();
        let mut one = xs.clone();
        assert!(cuda.decode_tokens(&layers, &shape, 0, &mut one_kv, &mut one, 6, 30));
        let mut three = Vec::new();
        for (i, pair) in xs.chunks(2 * n_embd).enumerate() {
            let mut h = pair.to_vec();
            assert!(cuda.decode_tokens(&layers, &shape, 0, &mut three_kv, &mut h, 2, 30 + 2 * i));
            three.extend(h);
        }
        let mut six = Vec::new();
        for (i, x) in xs.chunks(n_embd).enumerate() {
            let mut h = x.to_vec();
            assert!(cuda.decode_token(&layers, &shape, 0, &mut six_kv, &mut h, 30 + i));
            six.extend(h);
        }
        // The single tokens after the first replayed the captured decode,
        // at later positions and with longer caches.
        assert!(
            six_kv.parts_mut(cuda.index()).1.graphed(1, false),
            "no graph captured"
        );
        assert!(
            three_kv.parts_mut(cuda.index()).1.graphed(2, false),
            "no graph captured"
        );
        assert_eq!(one, three, "one call of six vs three of two");
        assert_eq!(one, six, "one call of six vs six single tokens");
        for l in 0..n_layers {
            let (a, b, c) = (one_kv.layer(l), three_kv.layer(l), six_kv.layer(l));
            assert_eq!(a.keys, b.keys, "layer {l} K");
            assert_eq!(a.values, b.values, "layer {l} V");
            assert_eq!(a.keys, c.keys, "layer {l} K, single tokens");
            assert_eq!(a.values, c.values, "layer {l} V, single tokens");
        }

        // With the output head in the same call: the same hidden states,
        // logits close to the CPU head's on them, and one call of six the
        // same as six single tokens, bit for bit (plain decoding and the
        // check of draft tokens get the same logits).
        let vocab = 1000;
        let out_w = random_quant_matrix(GgmlType::Q6K, vocab, n_embd, 900);
        let norm_w = data(n_embd, 901);
        let norm_b: Vec<u8> = norm_w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let head = crate::cuda::DecodeHead {
            norm: QMatrix {
                data: &norm_b,
                dtype: GgmlType::F32,
                rows: 1,
                cols: n_embd,
            },
            output: QMatrix {
                data: &out_w,
                dtype: GgmlType::Q6K,
                rows: vocab,
                cols: n_embd,
            },
            eps: RMS_NORM_EPS,
        };
        let out_dec =
            crate::model::dequant::dequantize(&out_w, GgmlType::Q6K, vocab * n_embd).unwrap();
        let cpu_head = |h: &[f32]| {
            let mut x = h.to_vec();
            crate::metal::compute::rmsnorm_f32_fast(&mut x, &norm_w, RMS_NORM_EPS);
            crate::metal::compute::matvec_f32_simd(&out_dec, &x, vocab, n_embd)
        };
        let (mut one_kv, mut six_kv) = (new_cache(), new_cache());
        // Not resident yet: the layers run, the head doesn't.
        let mut h = tokens(32_000, 1).concat();
        let mut probe_kv = new_cache();
        cpu_step(&mut probe_kv, &mut tokens(30_000, 30), 0);
        let ran = cuda.decode_with_head(&layers, &shape, 0, &mut probe_kv, &mut h, 1, 30, &head);
        assert!(
            matches!(ran, Some(None)),
            "a head not in VRAM is not uploaded"
        );
        assert!(cuda.ensure_resident(&[head.output]));
        for kv in [&mut one_kv, &mut six_kv] {
            let mut h = tokens(30_000, 30);
            cpu_step(kv, &mut h, 0);
        }
        let mut hidden_one = xs.clone();
        let logits_one = cuda
            .decode_with_head(
                &layers,
                &shape,
                0,
                &mut one_kv,
                &mut hidden_one,
                6,
                30,
                &head,
            )
            .expect("layers declined")
            .expect("head not run");
        assert_eq!(hidden_one, one, "hidden states with and without the head");
        let mut logits_six = Vec::new();
        for (i, x) in xs.chunks(n_embd).enumerate() {
            let mut h = x.to_vec();
            let ran =
                cuda.decode_with_head(&layers, &shape, 0, &mut six_kv, &mut h, 1, 30 + i, &head);
            logits_six.extend(ran.expect("layers declined").expect("head not run"));
        }
        assert_eq!(
            logits_one, logits_six,
            "head: one call of six vs six single tokens"
        );
        assert!(
            six_kv.parts_mut(cuda.index()).1.graphed(1, true),
            "no graph with the head"
        );
        for (t, h) in hidden_one.chunks(n_embd).enumerate() {
            close(
                &format!("head logits {t}"),
                &logits_one[t * vocab..(t + 1) * vocab],
                &cpu_head(h),
            );
        }

        let mut too_long = vec![0.0; 2 * n_embd];
        let mut full = KvCache::new(n_layers, n_head_kv, head_dim, 1);
        assert!(
            !cuda.decode_tokens(&layers, &shape, 0, &mut full, &mut too_long, 2, 0),
            "more tokens than the cache holds"
        );
    }

    /// The CPU path that reads quantized weights straight from the file and
    /// the f32 path give the same layer output for the same weights, for
    /// single tokens (decode) and a batch (prefill), including a format
    /// without a direct-dot kernel (Q4_0), whose rows are decoded.
    #[test]
    fn test_cpu_quant_layer_matches_f32_layer() {
        use crate::inference::qmatmul::random_quant_matrix;
        use crate::model::gguf::GgmlType;
        let (n_embd, n_head, n_head_kv, head_dim, n_ff) = (256, 4, 2, 64, 512);
        let (q_dim, kv_dim) = (n_head * head_dim, n_head_kv * head_dim);
        let shapes = [
            (GgmlType::Q4K, q_dim, n_embd),
            (GgmlType::Q8_0, kv_dim, n_embd),
            (GgmlType::Q6K, kv_dim, n_embd),
            (GgmlType::Q5K, n_embd, q_dim),
            (GgmlType::Q4K, n_ff, n_embd),
            (GgmlType::Q4_0, n_ff, n_embd),
            (GgmlType::Q6K, n_embd, n_ff),
        ];
        let blobs: Vec<Vec<u8>> = shapes
            .iter()
            .enumerate()
            .map(|(i, &(t, r, c))| random_quant_matrix(t, r, c, 500 + i as u64))
            .collect();
        let m = |i: usize| QMat {
            data: &blobs[i],
            dtype: shapes[i].0,
            rows: shapes[i].1,
            cols: shapes[i].2,
        };
        let dec: Vec<Vec<f32>> = (0..7)
            .map(|i| {
                let q = m(i);
                crate::model::dequant::dequantize(q.data, q.dtype, q.rows * q.cols).unwrap()
            })
            .collect();
        let (attn_norm, ffn_norm) = (data(n_embd, 17), data(n_embd, 18));
        let quant = CpuQLayer(LayerMats {
            q: m(0),
            k: m(1),
            v: m(2),
            o: m(3),
            gate: m(4),
            up: m(5),
            down: m(6),
            attn_norm: attn_norm.clone(),
            ffn_norm: ffn_norm.clone(),
        });
        let f32w = F32Weights {
            wq: &dec[0],
            wk: &dec[1],
            wv: &dec[2],
            wo: &dec[3],
            wg: &dec[4],
            wu: &dec[5],
            wd: &dec[6],
            n_embd,
            q_dim,
            kv_dim,
            compute: None,
        };
        let tokens: Vec<Vec<f32>> = (0..8).map(|t| data(n_embd, 600 + t)).collect();
        let layer = |w: &dyn LayerWeights| {
            let mut kv = crate::inference::kv_cache::LayerKvCache::new(n_head_kv, head_dim);
            let mut step = |h: &mut [Vec<f32>], pos: usize| {
                layer_batched(
                    w,
                    &attn_norm,
                    &ffn_norm,
                    h,
                    &mut kv,
                    pos,
                    n_head,
                    n_head_kv,
                    head_dim,
                    TEST_ROPE_THETA,
                )
            };
            // Three single tokens, then a batch of five.
            let mut out = Vec::new();
            for (pos, t) in tokens[..3].iter().enumerate() {
                let mut h = vec![t.clone()];
                step(&mut h, pos);
                out.extend(h);
            }
            let mut batch = tokens[3..].to_vec();
            step(&mut batch, 3);
            out.extend(batch);
            out
        };
        let (got, want) = (layer(&quant), layer(&f32w));
        for (t, (g, w)) in got.iter().zip(&want).enumerate() {
            let scale = w.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
            // Q4_K's direct dots take the input rounded to int8 in blocks of
            // 32 (as the GPU's kernels and llama.cpp's do): the single
            // tokens were within 0.09% of the scale.
            for (a, b) in g.iter().zip(w) {
                assert!(
                    (a - b).abs() <= 2e-3 * scale,
                    "token {t}: quantized {a} vs f32 {b}"
                );
            }
        }
    }

    #[test]
    fn test_prefill_layer_batched_declines_incomplete_layer() {
        let layer = CachedLayer {
            layer_idx: 0,
            tensors: std::collections::HashMap::new(),
            size_bytes: 0,
        };
        let mut kv = crate::inference::kv_cache::LayerKvCache::new(1, 4);
        let mut h = vec![vec![1.0f32; 4]];
        assert!(!prefill_layer_batched(
            &layer, 0, &mut h, &mut kv, 0, 1, 1, 4, 10000.0, None
        ));
        assert_eq!(kv.seq_len(), 0);
        assert_eq!(h[0], vec![1.0f32; 4]);
    }

    #[test]
    fn test_inference_config_default() {
        let config = InferenceConfig::default();
        assert!((config.temperature - 0.7).abs() < 1e-6);
        assert_eq!(config.top_k, 40);
        assert!((config.top_p - 0.9).abs() < 1e-6);
        assert_eq!(config.max_tokens, 512);
        assert!((config.min_p - 0.0).abs() < 1e-6);
        assert!(config.seed.is_none());
        assert!((config.repetition_penalty - 1.0).abs() < 1e-6);
        assert_eq!(config.mirostat, 0);
    }

    #[test]
    fn test_build_sampler_with_min_p() {
        let config = InferenceConfig {
            min_p: 0.1,
            ..Default::default()
        };
        // Should not panic
        let sampler = build_sampler(&config);
        let logits = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let token = sampler.sample(&logits);
        assert!((token as usize) < logits.len());
    }

    #[test]
    fn test_build_sampler_with_seed_deterministic() {
        let config = InferenceConfig {
            seed: Some(42),
            temperature: 1.0,
            ..Default::default()
        };
        let logits = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        let s1 = build_sampler(&config);
        let s2 = build_sampler(&config);
        let t1: Vec<u32> = (0..10).map(|_| s1.sample(&logits)).collect();
        let t2: Vec<u32> = (0..10).map(|_| s2.sample(&logits)).collect();
        assert_eq!(t1, t2, "Seeded build_sampler should be deterministic");
    }

    #[test]
    fn test_build_sampler_mirostat_mode() {
        let config = InferenceConfig {
            mirostat: 2,
            ..Default::default()
        };
        let sampler = build_sampler(&config);
        let logits = vec![1.0, 2.0, 3.0, 4.0];
        let token = sampler.sample(&logits);
        assert!((token as usize) < logits.len());
    }

    #[test]
    fn test_build_sampler_tfs() {
        let config = InferenceConfig {
            tfs_z: 0.95,
            ..Default::default()
        };
        let sampler = build_sampler(&config);
        let logits = vec![1.0, 2.0, 3.0, 4.0];
        let token = sampler.sample(&logits);
        assert!((token as usize) < logits.len());
    }
}
