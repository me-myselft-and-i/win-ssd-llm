//! Qwen3-Next (`general.architecture = qwen3next`), e.g. Qwen3-Coder-Next;
//! Qwen3.5 (`qwen35`, dense, and `qwen35moe`); and Qwen3.8-Flash-Next
//! (`qwen4exp`), which adds hyper-connections and n-gram embeddings to the
//! same layers (see `qwen4exp`).
//!
//! A hybrid model: three of every four layers use Gated DeltaNet, a linear
//! attention with a fixed-size recurrent state; every fourth layer uses
//! full attention with an output gate and partial RoPE. Each layer's
//! feed-forward is either a mixture of small experts (Qwen3-Next: 512, 10
//! used per token) plus an always-on shared expert, or one dense SwiGLU
//! (`qwen35`).
//!
//! The model has 80B parameters but uses only ~3B per token, so weights are
//! read still quantized from the memory-mapped GGUF files and only the
//! experts the router picks are decoded. Follows llama.cpp's
//! `src/models/qwen3next.cpp` and Hugging Face's `modeling_qwen3_next.py`.
//!
//! The state, checkpoints, sessions and command-line drivers here also run
//! Gemma 4 (`gemma4`) and GLM-4 (`glm4`), whose layers are in `gemma4` and
//! `glm4`; see [`Model`].

use crate::inference::bpe_gpt2::{ByteBpeTokenizer, Utf8Stream};
use crate::inference::chat_template::ChatTemplateFormat;
use crate::inference::gemma4::{self, Gemma4};
use crate::inference::glm4::{self, Glm4};
use crate::inference::hot_experts::{HotExperts, MAX_SWAPS, PROMPT_SWAPS};
use crate::inference::qmatmul::{matmul_many, matvec_many, project_cpu, QMat};
use crate::inference::qwen4exp::{
    HyperMix, IndexState, Indexer, IndexerShape, NgramHash, Ple, PleState, Rope, Streams,
};
use crate::inference::sampler::Sampler;
use crate::metal::compute::dot_f32_lanes as dot;
use crate::model::dequant::{dequantize, dequantize_into};
use crate::model::gguf::{GgufFile, MetadataValue};
use crate::model::split_gguf::{SplitModel, TensorRef};
use crate::parallel::{par_rows, par_rows_by};
use anyhow::{bail, ensure, Context, Result};
use std::io::Write;
use std::time::Instant;

pub const ARCH: &str = "qwen3next";

/// The architectures this module runs (Gemma 4 and GLM-4 through [`Model`]).
pub const ARCHS: [&str; 6] = [
    ARCH,
    "qwen35",
    "qwen35moe",
    "qwen4exp",
    gemma4::ARCH,
    glm4::ARCH,
];

/// Whether a GGUF of architecture `arch` is run by this module.
pub fn supports_arch(arch: &str) -> bool {
    ARCHS.contains(&arch)
}

/// Prompt tokens processed together by `prefill`; bounds its memory use.
pub(super) const PREFILL_CHUNK: usize = 256;

#[derive(Debug, Clone)]
pub struct Config {
    /// `general.architecture`, the prefix of the metadata keys.
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// Leading dimensions of each attention head that RoPE rotates.
    pub rope_dims: usize,
    pub rope_theta: f32,
    pub eps: f32,
    /// Width of the dense feed-forward; 0 for a mixture of experts.
    pub n_ff: usize,
    /// Number of experts; 0 for a dense feed-forward.
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub conv_kernel: usize,
    pub ssm_k_heads: usize,
    pub ssm_v_heads: usize,
    pub ssm_k_dim: usize,
    pub ssm_v_dim: usize,
    pub full_attn_interval: usize,
    /// Number of hyper-connection streams and the rank of their gates
    /// (qwen4exp); `None` for one plain residual with RMSNorms.
    pub hyper: Option<(usize, usize)>,
    /// The layer with PLE n-gram embeddings, their hash and conv kernel.
    pub ple: Option<(usize, NgramHash, usize)>,
    /// Value heads are stored tiled over the key heads (value head `h` reads
    /// key head `h % ssm_k_heads`) instead of grouped (`h / (v/k)`).
    pub v_tiled: bool,
    /// The DeltaNet output gate is a sigmoid instead of SiLU.
    pub sigmoid_out_gate: bool,
    /// QSA's token indexer on the full-attention layers (qwen4exp): beyond
    /// `top_k` tokens of context, each token attends to a selection.
    pub indexer: Option<IndexerShape>,
}

impl Config {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch = g.architecture().to_string();
        ensure!(
            supports_arch(&arch) && arch != gemma4::ARCH && arch != glm4::ARCH,
            "architecture {arch} is not a Qwen3-Next variant"
        );
        let qwen4exp = arch == "qwen4exp";
        // Qwen3.5's converter stores the DeltaNet value heads tiled.
        let v_tiled = qwen4exp || arch.starts_with("qwen35");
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
        let u64s = |k: &str| -> Result<Vec<u64>> {
            match get(k) {
                Some(MetadataValue::Array(a)) => a
                    .iter()
                    .map(|v| {
                        v.as_u64()
                            .with_context(|| format!("{arch}.{k} holds a non-integer"))
                    })
                    .collect(),
                _ => bail!("GGUF metadata has no {arch}.{k}"),
            }
        };
        let hyper = if qwen4exp {
            Some((
                u("hyper_connection.count")?,
                u("hyper_connection.low_rank")?,
            ))
        } else {
            None
        };
        let ple = match get("ple.layers") {
            Some(_) if qwen4exp => {
                let layers = u64s("ple.layers")?;
                ensure!(
                    layers.len() == 1,
                    "{arch}.ple.layers lists {} layers; only one PLE layer is supported",
                    layers.len()
                );
                let hash = NgramHash {
                    ngram: u("ple.ngram_size")?,
                    heads_per_ngram: u("ple.heads_per_ngram")?,
                    eos: u("ple.eos_token_id")? as u32,
                    multipliers: u64s("ple.layer_multipliers")?,
                    offsets: u64s("ple.head_offsets")?,
                    vocab_sizes: u64s("ple.head_vocab_sizes")?,
                };
                ensure!(
                    hash.ngram >= 2
                        && hash.multipliers.len() >= hash.ngram
                        && hash.offsets.len() >= hash.n_heads()
                        && hash.vocab_sizes.len() >= hash.n_heads()
                        && hash.vocab_sizes.iter().all(|&v| v > 0),
                    "inconsistent {arch} PLE hash constants"
                );
                Some((layers[0] as usize, hash, u("ple.conv_kernel")?))
            }
            _ => None,
        };
        let ssm_v_heads = u("ssm.time_step_rank")?;
        // QSA: every full-attention layer pools its indexer keys in blocks
        // of the same size, listed per layer in `compress_ratios`.
        let indexer = match get("attention.indexer.head_count") {
            Some(_) if qwen4exp => {
                let blocks: Vec<u64> = u64s("attention.compress_ratios")?
                    .into_iter()
                    .filter(|&r| r != 0)
                    .collect();
                let block = blocks.first().copied().unwrap_or(0) as usize;
                ensure!(
                    blocks.iter().all(|&b| b as usize == block),
                    "{arch}.attention.compress_ratios mixes block sizes; QSA needs one"
                );
                Some(IndexerShape {
                    n_head: u("attention.indexer.head_count")?,
                    head_dim: u("attention.indexer.key_length")?,
                    top_k: u("attention.indexer.top_k")?,
                    block,
                })
            }
            _ => None,
        };
        // A dense model has no expert keys, a mixture of experts no dense
        // feed-forward width.
        let moe = get("expert_count").is_some();
        let (n_ff, n_expert, n_expert_used, n_ff_exp, n_ff_shexp) = if moe {
            (
                0,
                u("expert_count")?,
                u("expert_used_count")?,
                u("expert_feed_forward_length")?,
                u("expert_shared_feed_forward_length")?,
            )
        } else {
            (u("feed_forward_length")?, 0, 0, 0, 0)
        };
        // Multi-token-prediction layers come after the model's own layers
        // in `block_count`; they only serve speculative decoding.
        let n_mtp = u("nextn_predict_layers").unwrap_or(0);
        let cfg = Self {
            arch: arch.clone(),
            n_layer: u("block_count")?.saturating_sub(n_mtp),
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            rope_dims: u("rope.dimension_count")?,
            rope_theta: f("rope.freq_base")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            n_ff,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_ff_shexp,
            conv_kernel: u("ssm.conv_kernel")?,
            ssm_k_heads: u("ssm.group_count")?,
            ssm_v_heads,
            ssm_k_dim: u("ssm.state_size")?,
            ssm_v_dim: u("ssm.inner_size")? / ssm_v_heads.max(1),
            full_attn_interval: u("full_attention_interval").unwrap_or(4),
            hyper,
            ple,
            v_tiled,
            sigmoid_out_gate: qwen4exp,
            indexer,
        };
        ensure!(
            cfg.n_head_kv > 0
                && cfg.n_head.is_multiple_of(cfg.n_head_kv)
                && cfg.ssm_k_heads > 0
                && cfg.ssm_v_heads.is_multiple_of(cfg.ssm_k_heads)
                && cfg.rope_dims <= cfg.head_dim
                && cfg.rope_dims.is_multiple_of(2)
                && cfg.conv_kernel >= 1
                && cfg.n_layer > 0
                && (if moe {
                    cfg.n_expert_used > 0 && cfg.n_expert_used <= cfg.n_expert
                } else {
                    cfg.n_ff > 0
                })
                && cfg.full_attn_interval > 0
                && cfg.indexer.is_none_or(|ix| {
                    ix.n_head > 0
                        && ix.block > 1
                        && ix.top_k >= ix.block
                        && ix.top_k.is_multiple_of(ix.block)
                        && cfg.rope_dims <= ix.head_dim
                })
                && cfg.hyper.is_none_or(|(count, rank)| count > 1 && rank > 0)
                && cfg.ple.as_ref().is_none_or(|(layer, _, kernel)| {
                    *layer < cfg.n_layer && cfg.is_recurrent(*layer) && *kernel >= 1
                }),
            "inconsistent {arch} hyperparameters: {cfg:?}"
        );
        Ok(cfg)
    }

    pub fn is_recurrent(&self, layer: usize) -> bool {
        !(layer + 1).is_multiple_of(self.full_attn_interval)
    }

    fn conv_dim(&self) -> usize {
        2 * self.ssm_k_heads * self.ssm_k_dim + self.ssm_v_heads * self.ssm_v_dim
    }

    /// The key head that DeltaNet value head `hv` reads.
    fn key_head(&self, hv: usize) -> usize {
        if self.v_tiled {
            hv % self.ssm_k_heads
        } else {
            hv / (self.ssm_v_heads / self.ssm_k_heads)
        }
    }

    /// The activation of the DeltaNet output gate.
    fn out_gate(&self, z: f32) -> f32 {
        if self.sigmoid_out_gate {
            sigmoid(z)
        } else {
            silu(z)
        }
    }
}

/// How a DeltaNet layer projects its input to q, k, v and the output gate z.
enum Qkvz<'a> {
    /// One `ssm_in` matrix whose output is interleaved per key-head group as
    /// [q, k, v.., z..] (the layout of the official Qwen GGUFs).
    Interleaved(QMat<'a>),
    /// Separate `attn_qkv` (already in q, k, v order) and `attn_gate` (z).
    Split { qkv: QMat<'a>, z: QMat<'a> },
}

/// How a DeltaNet layer projects its input to the per-head write strength
/// (b) and decay input (a).
enum Ba<'a> {
    /// One `ssm_ba` matrix, interleaved per key-head group as [b(r), a(r)].
    Interleaved(QMat<'a>),
    /// Separate b and a, one row per value head.
    Split { beta: QMat<'a>, alpha: QMat<'a> },
}

struct DeltaNet<'a> {
    qkvz: Qkvz<'a>,
    ba: Ba<'a>,
    /// Depthwise causal conv weights, `conv_kernel` per channel.
    conv: Vec<f32>,
    dt_bias: Vec<f32>,
    /// Stored already negated: −exp(A_log).
    a: Vec<f32>,
    norm: Vec<f32>,
    out: QMat<'a>,
    /// Whether its projections run on the GPU (see [`plan_gpu_layers`]).
    gpu: bool,
}

impl<'a> DeltaNet<'a> {
    /// The input projections, in the order their outputs are read:
    /// qkvz (one matrix or qkv and z), then ba (one or beta and alpha).
    fn projections(&self) -> Vec<QMat<'a>> {
        let mut ms = Vec::with_capacity(4);
        match self.qkvz {
            Qkvz::Interleaved(w) => ms.push(w),
            Qkvz::Split { qkv, z } => ms.extend([qkv, z]),
        }
        match self.ba {
            Ba::Interleaved(w) => ms.push(w),
            Ba::Split { beta, alpha } => ms.extend([beta, alpha]),
        }
        ms
    }
}

struct Attention<'a> {
    /// Outputs query and gate interleaved per head: [q(head_dim), gate(head_dim)].
    wq: QMat<'a>,
    wk: QMat<'a>,
    wv: QMat<'a>,
    wo: QMat<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// QSA's token indexer, when the model has sparse attention.
    indexer: Option<Indexer<'a>>,
    /// Whether its projections run on the GPU (see [`plan_gpu_layers`]).
    gpu: bool,
}

enum Mixer<'a> {
    Attention(Attention<'a>),
    DeltaNet(DeltaNet<'a>),
}

/// What turns the residual into a block's input, and how the block's output
/// goes back into it.
enum Norm<'a> {
    /// RMSNorm of the single residual, and a plain add.
    Rms(Vec<f32>),
    /// A blend of the hyper-connection streams, and a weighted add to each.
    Hyper(HyperMix<'a>),
}

/// A mixture of experts with an always-on shared expert.
struct Moe<'a> {
    router: QMat<'a>,
    gate_exps: QMat<'a>,
    up_exps: QMat<'a>,
    down_exps: QMat<'a>,
    gate_sh: QMat<'a>,
    up_sh: QMat<'a>,
    down_sh: QMat<'a>,
    /// Input weights of the shared expert's scalar sigmoid gate.
    sh_gate: Vec<f32>,
    /// Whether the shared expert runs on the GPU (see [`plan_gpu_layers`]).
    gpu: bool,
    /// Which routed experts are kept in VRAM, when there is room for some
    /// (see [`plan_hot_experts`]).
    hot: Option<std::sync::Mutex<HotExperts>>,
}

impl<'a> Moe<'a> {
    /// Expert `x`'s gate, up and down matrices: rows of the packed tensors.
    fn expert(&self, x: usize) -> [QMat<'a>; 3] {
        let (ff, e) = (self.down_exps.cols, self.gate_exps.cols);
        [
            self.gate_exps.rows(x * ff, ff),
            self.up_exps.rows(x * ff, ff),
            self.down_exps.rows(x * e, e),
        ]
    }

    fn shared(&self) -> [QMat<'a>; 3] {
        [self.gate_sh, self.up_sh, self.down_sh]
    }
}

/// A dense SwiGLU feed-forward: down(silu(gate·h) ⊙ up·h).
struct Dense<'a> {
    gate: QMat<'a>,
    up: QMat<'a>,
    down: QMat<'a>,
    /// Whether it runs on the GPU (see [`plan_gpu_layers`]).
    gpu: bool,
}

impl Dense<'_> {
    /// The output for `n` inputs `h` (n × n_embd).
    fn forward(&self, h: &[f32], n: usize) -> Result<Vec<f32>> {
        if let Some(gpu) = gpu_for(&[self.gate, self.up, self.down]).filter(|_| self.gpu) {
            let [gate, up, down] = [self.gate, self.up, self.down].map(QMat::gpu);
            if let Some(y) = gpu.ffn_q(&gate, &up, &down, h, n) {
                return Ok(y);
            }
        }
        let act = if n == 1 {
            let [g, u] = take2(matvec_many(&[(self.gate, h), (self.up, h)])?);
            swiglu(&g, &u)
        } else {
            let [g, u] = take2(matmul_many(&[(self.gate, h, n), (self.up, h, n)])?);
            swiglu(&g, &u)
        };
        let mut out = if n == 1 {
            matvec_many(&[(self.down, &act)])?
        } else {
            matmul_many(&[(self.down, &act, n)])?
        };
        Ok(out.remove(0))
    }
}

enum Ffn<'a> {
    Moe(Box<Moe<'a>>),
    Dense(Dense<'a>),
}

struct Layer<'a> {
    attn_norm: Norm<'a>,
    post_norm: Norm<'a>,
    mixer: Mixer<'a>,
    ffn: Ffn<'a>,
}

impl<'a> Layer<'a> {
    /// The matrices that run on the GPU when the layer is planned there:
    /// the mixer's projections and a dense feed-forward, or the shared
    /// expert of a mixture of experts. The routed experts get whatever VRAM
    /// is left (see [`plan_hot_experts`]); the router stays on the CPU.
    fn gpu_matrices(&self) -> Vec<QMat<'a>> {
        let mut ms = match &self.mixer {
            Mixer::Attention(a) => vec![a.wq, a.wk, a.wv, a.wo],
            Mixer::DeltaNet(d) => {
                let mut ms = d.projections();
                ms.push(d.out);
                ms
            }
        };
        match &self.ffn {
            Ffn::Dense(d) => ms.extend([d.gate, d.up, d.down]),
            Ffn::Moe(m) => ms.extend(m.shared()),
        }
        ms
    }

    fn set_gpu(&mut self, gpu: bool) {
        match &mut self.mixer {
            Mixer::Attention(a) => a.gpu = gpu,
            Mixer::DeltaNet(d) => d.gpu = gpu,
        }
        match &mut self.ffn {
            Ffn::Dense(d) => d.gpu = gpu,
            Ffn::Moe(m) => m.gpu = gpu,
        }
    }
}

/// Plan which layers run on the GPU: the first ones, made resident in VRAM
/// in order until one doesn't fit or the `--gpu-layers` limit is reached.
/// The rest never compete with them for space and run on the CPU. Returns
/// how many layers are on the GPU, or `None` without a GPU.
fn plan_gpu_layers(layers: &mut [Layer]) -> Option<usize> {
    let n = gpu_prefix(layers.iter().map(|l| l.gpu_matrices()))?;
    layers[..n].iter_mut().for_each(|l| l.set_gpu(true));
    Some(n)
}

/// Make the matrices of the first layers resident on the GPU, one layer at
/// a time in order, until one doesn't fit or the `--gpu-layers` limit is
/// reached. `None` without a GPU, else the number of layers placed.
pub(super) fn gpu_prefix<'a>(layers: impl Iterator<Item = Vec<QMat<'a>>>) -> Option<usize> {
    let gpu = crate::cuda::CudaGpu::global()?;
    let limit = crate::cuda::gpu_layer_limit().unwrap_or(usize::MAX);
    let mut n = 0;
    for ms in layers.take(limit) {
        // Matrices without a GPU kernel run on the CPU either way.
        let ms: Vec<_> = ms
            .into_iter()
            .filter(|m| crate::cuda::has_quant_kernel(m.dtype))
            .map(QMat::gpu)
            .collect();
        if !ms.is_empty() && !gpu.ensure_resident(&ms) {
            break;
        }
        n += 1;
    }
    Some(n)
}

/// Print how many of `total` layers [`gpu_prefix`] put on the GPU.
pub(super) fn print_gpu_split(n: usize, total: usize) {
    let why = if n == total {
        "all of them"
    } else if Some(n) == crate::cuda::gpu_layer_limit() {
        "the --gpu-layers limit"
    } else {
        "as many as fit"
    };
    println!(
        "GPU/CPU split: layers 0..{n} on the GPU ({why}), {} on the CPU",
        total - n
    );
}

/// VRAM kept free when sizing the hot-expert sets.
const HOT_EXPERT_SLACK: usize = 128 << 20;

/// Give each mixture-of-experts layer on the GPU a [`HotExperts`] set, all
/// the same size, when `SSD_LLM_HOT_EXPERTS` asks for it: `auto` fills the
/// VRAM the planned layers left free, `N` keeps up to N experts per layer.
/// Off by default: on an RTX 5070 Laptop under Windows, a GPU round trip
/// plus the uploads cost as much as the CPU computing the same experts from
/// RAM (Qwen3-Coder-Next decoded at the same speed with or without). It
/// may pay off where GPU calls are cheaper or the CPU is slower. Returns the
/// size and the VRAM it may take, or `None` if no layer gets one.
fn plan_hot_experts(layers: &mut [Layer], n_expert: usize) -> Option<(usize, usize)> {
    let gpu = crate::cuda::CudaGpu::global()?;
    let mut moes: Vec<&mut Moe> = layers
        .iter_mut()
        .filter_map(|l| match &mut l.ffn {
            Ffn::Moe(m) if m.gpu => Some(&mut **m),
            _ => None,
        })
        .collect();
    let first = moes.first()?;
    let probe = first.expert(0);
    if !probe.iter().all(|m| crate::cuda::has_quant_kernel(m.dtype)) {
        return None;
    }
    let expert_bytes: usize = probe.iter().map(|m| m.gpu().data.len()).sum();
    let fits = gpu.cache_room().saturating_sub(HOT_EXPERT_SLACK) / (moes.len() * expert_bytes);
    let setting = std::env::var("SSD_LLM_HOT_EXPERTS").ok()?;
    let capacity = match setting.trim() {
        "auto" => fits,
        n => n.parse().ok()?,
    }
    .min(n_expert);
    if capacity == 0 {
        return None;
    }
    for m in &mut moes {
        m.hot = Some(std::sync::Mutex::new(HotExperts::new(n_expert, capacity)));
    }
    Some((capacity, capacity * expert_bytes * moes.len()))
}

pub struct Qwen3Next<'a> {
    pub cfg: Config,
    embd: QMat<'a>,
    output_norm: Norm<'a>,
    output: QMat<'a>,
    layers: Vec<Layer<'a>>,
    /// The PLE module, on layer `cfg.ple.0`.
    ple: Option<Ple<'a>>,
    vocab: usize,
}

/// Per-sequence state: the KV cache of attention layers and the conv and
/// recurrent states of DeltaNet layers. The default is an empty placeholder,
/// not a usable state: use [`Qwen3Next::new_state`].
#[derive(Default)]
pub struct State {
    pub pos: usize,
    pub(super) layers: Vec<LayerState>,
    pub(super) ple: Option<PleState>,
    /// Tells states apart for copies kept elsewhere (Gemma 4's caches in
    /// VRAM): a state only ever grows, and a clone gets a new id.
    pub(super) id: u64,
}

impl State {
    /// A new state's id (never 0).
    pub(super) fn new_id() -> u64 {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }
}

impl Clone for State {
    fn clone(&self) -> Self {
        Self {
            pos: self.pos,
            layers: self.layers.clone(),
            ple: self.ple.clone(),
            id: Self::new_id(),
        }
    }
}

#[derive(Clone)]
pub(super) enum LayerState {
    Attention {
        k: Vec<f32>,
        v: Vec<f32>,
        idx: IndexState,
    },
    DeltaNet {
        conv: Vec<f32>,
        s: Vec<f32>,
    },
}

impl State {
    fn bytes(&self) -> usize {
        let floats: usize = self
            .layers
            .iter()
            .map(|l| match l {
                LayerState::Attention { k, v, idx } => k.len() + v.len() + idx.len(),
                LayerState::DeltaNet { conv, s } => conv.len() + s.len(),
            })
            .sum();
        let ple = self.ple.as_ref().map_or(0, |p| p.conv.len() + p.prev.len());
        (floats + ple) * std::mem::size_of::<f32>()
    }
}

/// The model's state after `tokens`, kept so that a later prompt starting
/// with the same tokens doesn't process them again. The recurrent layers
/// can't be rewound, so a checkpoint is only reusable by an exact prefix.
#[derive(Clone)]
pub struct Checkpoint {
    tokens: Vec<u32>,
    state: State,
    /// Logits for the token after `tokens`, when they are known unchanged;
    /// without them the checkpoint only serves longer prompts.
    logits: Option<Vec<f32>>,
}

impl Checkpoint {
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Whether a prompt of `tokens` can continue from this checkpoint.
    fn continues_into(&self, tokens: &[u32]) -> bool {
        !self.tokens.is_empty()
            && tokens.starts_with(&self.tokens)
            && (tokens.len() > self.tokens.len() || self.logits.is_some())
    }

    pub fn bytes(&self) -> usize {
        let extra = self.tokens.len() * 4 + self.logits.as_ref().map_or(0, |l| l.len() * 4);
        self.state.bytes() + extra
    }
}

/// Recent checkpoints, oldest first, within a memory limit.
pub struct CheckpointCache {
    entries: Vec<Checkpoint>,
    max_bytes: usize,
}

impl CheckpointCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_bytes,
        }
    }

    /// Remove and return the checkpoint that saves the most work for a
    /// prompt of `tokens`.
    pub fn take_best(&mut self, tokens: &[u32]) -> Option<Checkpoint> {
        let best = (0..self.entries.len())
            .filter(|&i| self.entries[i].continues_into(tokens))
            .max_by_key(|&i| self.entries[i].tokens.len())?;
        Some(self.entries.remove(best))
    }

    /// Add a checkpoint as the most recent, replacing one for the same
    /// tokens and dropping the oldest ones beyond the memory limit.
    pub fn insert(&mut self, cp: Checkpoint) {
        self.entries.retain(|e| e.tokens != cp.tokens);
        self.entries.push(cp);
        while self.bytes() > self.max_bytes {
            self.entries.remove(0);
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn bytes(&self) -> usize {
        self.entries.iter().map(Checkpoint::bytes).sum()
    }
}

impl<'a> Qwen3Next<'a> {
    pub fn load(model: &'a SplitModel) -> Result<Self> {
        Self::build(Config::from_gguf(&model.gguf)?, |name| model.tensor(name))
    }

    /// Assemble the model from tensors looked up by GGUF name, checking
    /// every shape against `cfg`.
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

        let vocab = t("token_embd.weight")?.dims.get(1).copied().unwrap_or(0) as usize;
        let e = c.n_embd;
        // A hyper-connection module `<prefix>_{norm,down,up,inject}`; down
        // and inject may be stored merged as `<prefix>_down_inject`.
        let hyper_mix = |prefix: &str, inject: bool| -> Result<HyperMix<'a>> {
            let (count, rank) = c.hyper.context("model has no hyper-connections")?;
            let w = count * e;
            let merged = format!("{prefix}_down_inject.weight");
            let (down, inj) = if has(&merged) {
                let m = mat(&merged, w, rank + count)?;
                (m.rows(0, rank), Some(m.rows(rank, count)))
            } else {
                let down = mat(&format!("{prefix}_down.weight"), w, rank)?;
                let inj = if inject {
                    Some(mat(&format!("{prefix}_inject.weight"), w, count)?)
                } else {
                    None
                };
                (down, inj)
            };
            Ok(HyperMix {
                norm: vec(&format!("{prefix}_norm.weight"), w)?,
                down,
                up: mat(&format!("{prefix}_up.weight"), rank, w)?,
                inject: if inject { inj } else { None },
            })
        };
        let norm = |rms: &str, hyper: &str, inject: bool| -> Result<Norm<'a>> {
            Ok(if c.hyper.is_some() {
                Norm::Hyper(hyper_mix(hyper, inject)?)
            } else {
                Norm::Rms(vec(rms, e)?)
            })
        };
        let output = if has("output.weight") {
            mat("output.weight", e, vocab)?
        } else {
            mat("token_embd.weight", e, vocab)?
        };
        let (key_dim, value_dim) = (c.ssm_k_heads * c.ssm_k_dim, c.ssm_v_heads * c.ssm_v_dim);

        let mut layers = Vec::with_capacity(c.n_layer);
        for il in 0..c.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            let mixer = if c.is_recurrent(il) {
                let qkvz = if has(&n("ssm_in.weight")) {
                    Qkvz::Interleaved(mat(&n("ssm_in.weight"), e, 2 * key_dim + 2 * value_dim)?)
                } else if has(&n("attn_qkv_gate.weight")) {
                    let qkv_dim = 2 * key_dim + value_dim;
                    let m = mat(&n("attn_qkv_gate.weight"), e, qkv_dim + value_dim)?;
                    Qkvz::Split {
                        qkv: m.rows(0, qkv_dim),
                        z: m.rows(qkv_dim, value_dim),
                    }
                } else {
                    Qkvz::Split {
                        qkv: mat(&n("attn_qkv.weight"), e, 2 * key_dim + value_dim)?,
                        z: mat(&n("attn_gate.weight"), e, value_dim)?,
                    }
                };
                let nv = c.ssm_v_heads;
                let ba = if has(&n("ssm_ba.weight")) {
                    Ba::Interleaved(mat(&n("ssm_ba.weight"), e, 2 * nv)?)
                } else if has(&n("ssm_beta_alpha.weight")) {
                    let m = mat(&n("ssm_beta_alpha.weight"), e, 2 * nv)?;
                    Ba::Split {
                        beta: m.rows(0, nv),
                        alpha: m.rows(nv, nv),
                    }
                } else {
                    Ba::Split {
                        beta: mat(&n("ssm_beta.weight"), e, nv)?,
                        alpha: mat(&n("ssm_alpha.weight"), e, nv)?,
                    }
                };
                Mixer::DeltaNet(DeltaNet {
                    qkvz,
                    ba,
                    conv: vec(&n("ssm_conv1d.weight"), c.conv_kernel * c.conv_dim())?,
                    dt_bias: vec(&n("ssm_dt.bias"), c.ssm_v_heads)?,
                    a: vec(&n("ssm_a"), c.ssm_v_heads)?,
                    norm: vec(&n("ssm_norm.weight"), c.ssm_v_dim)?,
                    out: mat(&n("ssm_out.weight"), value_dim, e)?,
                    gpu: false,
                })
            } else {
                let q_dim = c.n_head * c.head_dim;
                let kv_dim = c.n_head_kv * c.head_dim;
                Mixer::Attention(Attention {
                    wq: mat(&n("attn_q.weight"), e, 2 * q_dim)?,
                    wk: mat(&n("attn_k.weight"), e, kv_dim)?,
                    wv: mat(&n("attn_v.weight"), e, kv_dim)?,
                    wo: mat(&n("attn_output.weight"), q_dim, e)?,
                    q_norm: vec(&n("attn_q_norm.weight"), c.head_dim)?,
                    k_norm: vec(&n("attn_k_norm.weight"), c.head_dim)?,
                    indexer: match c.indexer {
                        Some(ix) => Some(Indexer {
                            q_proj: mat(&n("indexer.q_proj.weight"), e, ix.n_head * ix.head_dim)?,
                            k_proj: mat(&n("indexer.k_proj.weight"), e, ix.head_dim)?,
                            q_norm: vec(&n("indexer.q_norm.weight"), ix.head_dim)?,
                            k_norm: vec(&n("indexer.k_norm.weight"), ix.head_dim)?,
                        }),
                        None => None,
                    },
                    gpu: false,
                })
            };
            layers.push(Layer {
                attn_norm: norm(&n("attn_norm.weight"), &n("hc_attn"), true)?,
                post_norm: norm(&n("post_attention_norm.weight"), &n("hc_ffn"), true)?,
                mixer,
                ffn: if c.n_expert > 0 {
                    Ffn::Moe(Box::new(Moe {
                        router: mat(&n("ffn_gate_inp.weight"), e, c.n_expert)?,
                        gate_exps: mat(&n("ffn_gate_exps.weight"), e, c.n_expert * c.n_ff_exp)?,
                        up_exps: mat(&n("ffn_up_exps.weight"), e, c.n_expert * c.n_ff_exp)?,
                        down_exps: mat(&n("ffn_down_exps.weight"), c.n_ff_exp, c.n_expert * e)?,
                        gate_sh: mat(&n("ffn_gate_shexp.weight"), e, c.n_ff_shexp)?,
                        up_sh: mat(&n("ffn_up_shexp.weight"), e, c.n_ff_shexp)?,
                        down_sh: mat(&n("ffn_down_shexp.weight"), c.n_ff_shexp, e)?,
                        sh_gate: vec(&n("ffn_gate_inp_shexp.weight"), e)?,
                        gpu: false,
                        hot: None,
                    }))
                } else {
                    Ffn::Dense(Dense {
                        gate: mat(&n("ffn_gate.weight"), e, c.n_ff)?,
                        up: mat(&n("ffn_up.weight"), e, c.n_ff)?,
                        down: mat(&n("ffn_down.weight"), c.n_ff, e)?,
                        gpu: false,
                    })
                },
            });
        }

        let ple = match &c.ple {
            Some((layer, hash, kernel)) => {
                let (count, _) = c.hyper.context("PLE needs hyper-connections")?;
                let w = count * e;
                let name = "per_layer_token_embd.weight";
                let dims = t(name)?.dims;
                let (hd, rows) = (dims[0] as usize, dims.get(1).copied().unwrap_or(1) as usize);
                let table = mat(name, hd, rows)?;
                let needed = (0..hash.n_heads())
                    .map(|h| hash.offsets[h] + hash.vocab_sizes[h])
                    .max()
                    .unwrap_or(0);
                ensure!(
                    needed <= rows as u64,
                    "{name} has {rows} rows, too few for the n-gram hash ({needed})"
                );
                let dim = hash.n_heads() * hd;
                let n = |s: &str| format!("blk.{layer}.{s}");
                Some(Ple {
                    hash: hash.clone(),
                    table,
                    key: mat(&n("ple_key.weight"), dim, w)?,
                    value: mat(&n("ple_value.weight"), dim, e)?,
                    norm_key: vec(&n("ple_norm_key.weight"), w)?,
                    norm_query: vec(&n("ple_norm_query.weight"), w)?,
                    norm_conv: vec(&n("ple_norm_conv.weight"), w)?,
                    conv: vec(&n("ple_conv1d.weight"), kernel * w)?,
                    kernel: *kernel,
                })
            }
            None => None,
        };

        if let Some(n) = plan_gpu_layers(&mut layers) {
            print_gpu_split(n, layers.len());
            // The output head is used for every token: it goes before the
            // experts, which get the rest.
            if let Some(gpu) = gpu_for(&[output]) {
                gpu.ensure_resident(&[output.gpu()]);
            }
            if let Some((cap, bytes)) = plan_hot_experts(&mut layers, c.n_expert) {
                println!(
                    "Hot experts: up to {cap} of {} per layer kept in VRAM ({:.1} GB)",
                    c.n_expert,
                    bytes as f64 / 1e9
                );
            }
        }

        Ok(Self {
            embd: mat("token_embd.weight", e, vocab)?,
            output_norm: norm("output_norm.weight", "output_hc", false)?,
            output,
            layers,
            ple,
            vocab,
            cfg,
        })
    }

    /// Bring a state up to `tokens`, continuing from `from` when its tokens
    /// are a prefix of them. Returns the state, the logits for the next
    /// token, and how many tokens were reused instead of processed.
    pub fn resume(
        &self,
        from: Option<Checkpoint>,
        tokens: &[u32],
    ) -> Result<(State, Vec<f32>, usize)> {
        resume_with(from, tokens, || self.new_state(), |s, t| self.prefill(s, t))
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let layers = (0..c.n_layer)
            .map(|il| {
                if c.is_recurrent(il) {
                    LayerState::DeltaNet {
                        conv: vec![0.0; (c.conv_kernel - 1) * c.conv_dim()],
                        s: vec![0.0; c.ssm_v_heads * c.ssm_k_dim * c.ssm_v_dim],
                    }
                } else {
                    LayerState::Attention {
                        k: Vec::new(),
                        v: Vec::new(),
                        idx: IndexState::default(),
                    }
                }
            })
            .collect();
        let width = self.streams().map_or(c.n_embd, |s| s.width());
        State {
            pos: 0,
            layers,
            ple: self.ple.as_ref().map(|p| p.new_state(width)),
            id: State::new_id(),
        }
    }

    /// The shape of the hyper-connection residual, if the model has one.
    fn streams(&self) -> Option<Streams> {
        self.cfg.hyper.map(|(count, _)| Streams {
            count,
            n_embd: self.cfg.n_embd,
            eps: self.cfg.eps,
        })
    }

    /// The residual of each token at the start (n × width): its embedding,
    /// copied into every stream when the model has hyper-connections.
    fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let e = self.cfg.n_embd;
        let rb = self.embd.row_bytes();
        let mut x = vec![0.0f32; tokens.len() * e];
        for (&tok, x) in tokens.iter().zip(x.chunks_exact_mut(e)) {
            ensure!(
                (tok as usize) < self.vocab,
                "token {tok} outside the vocabulary"
            );
            let at = tok as usize * rb;
            dequantize_into(&self.embd.data[at..at + rb], self.embd.dtype, x)?;
        }
        Ok(match self.streams() {
            Some(sh) => sh.expand(&x),
            None => x,
        })
    }

    /// The input of a block for `n` tokens (n × n_embd), and the weights
    /// its output is added back with (empty for a plain residual).
    fn block_input(&self, norm: &Norm, x: &[f32], n: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        match norm {
            Norm::Rms(w) => {
                let mut h = x.to_vec();
                h.chunks_exact_mut(self.cfg.n_embd)
                    .for_each(|h| rms_norm(h, w, self.cfg.eps));
                Ok((h, Vec::new()))
            }
            Norm::Hyper(m) => self.streams().expect("hyper-connections").mix(m, x, n),
        }
    }

    /// Add a block's output back into the residual.
    fn block_output(&self, norm: &Norm, x: &mut [f32], out: &[f32], inject: &[f32]) {
        match norm {
            Norm::Rms(_) => add(x, out),
            Norm::Hyper(_) => self
                .streams()
                .expect("hyper-connections")
                .combine(x, out, inject),
        }
    }

    /// Next-token logits from one token's final residual.
    fn logits(&self, x: &[f32]) -> Result<Vec<f32>> {
        let (h, _) = self.block_input(&self.output_norm, x, 1)?;
        Ok(project(true, &[self.output], &h, 1)?.remove(0))
    }

    /// Run the PLE module if `layer` has it.
    fn apply_ple(
        &self,
        layer: usize,
        x: &mut [f32],
        tokens: &[u32],
        state: &mut Option<PleState>,
    ) -> Result<()> {
        match (&self.ple, &self.cfg.ple) {
            (Some(p), Some((at, ..))) if *at == layer => {
                let sh = self.streams().expect("hyper-connections");
                let st = state.as_mut().context("state has no PLE history")?;
                p.apply(&sh, x, tokens, st)
            }
            _ => Ok(()),
        }
    }

    /// Run one token through the model, updating `state`. Returns the
    /// next-token logits when `want_logits` (skipping the 150k-row output
    /// projection for prompt tokens whose logits are not needed).
    pub fn forward(
        &self,
        state: &mut State,
        token: u32,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let mut x = self.embed(&[token])?;
        let pos = state.pos;

        for (il, (layer, ls)) in self.layers.iter().zip(state.layers.iter_mut()).enumerate() {
            self.apply_ple(il, &mut x, &[token], &mut state.ple)?;
            let (h, inject) = self.block_input(&layer.attn_norm, &x, 1)?;
            let mixed = match (&layer.mixer, ls) {
                (Mixer::Attention(a), LayerState::Attention { k, v, idx }) => {
                    self.attention_batch(a, &h, 1, k, v, idx, pos)?
                }
                (Mixer::DeltaNet(d), LayerState::DeltaNet { conv, s }) => {
                    self.delta_net(d, &h, conv, s)?
                }
                _ => bail!("layer state does not match the layer type"),
            };
            self.block_output(&layer.attn_norm, &mut x, &mixed, &inject);

            let (h, inject) = self.block_input(&layer.post_norm, &x, 1)?;
            let out = match &layer.ffn {
                Ffn::Moe(m) => self.moe(m, &h)?,
                Ffn::Dense(d) => d.forward(&h, 1)?,
            };
            self.block_output(&layer.post_norm, &mut x, &out, &inject);
        }
        state.pos += 1;

        if !want_logits {
            return Ok(None);
        }
        Ok(Some(self.logits(&x)?))
    }

    fn delta_net(
        &self,
        d: &DeltaNet,
        h: &[f32],
        conv_state: &mut [f32],
        s: &mut [f32],
    ) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (nk, nv, dk, dv) = (c.ssm_k_heads, c.ssm_v_heads, c.ssm_k_dim, c.ssm_v_dim);
        let r = nv / nk; // value heads per key head
        let key_dim = nk * dk;

        // Project to q, k, v (the conv input, in that order), z, and b/a.
        let mut outs = project(d.gpu, &d.projections(), h, 1)?.into_iter();
        let mut next = || outs.next().expect("projection output");
        let (qkv, z) = match d.qkvz {
            Qkvz::Interleaved(_) => deinterleave_qkvz(&next(), nk, dk, r * dv),
            Qkvz::Split { .. } => (next(), next()),
        };
        let ba = match d.ba {
            Ba::Interleaved(_) => next(),
            Ba::Split { .. } => [next(), next()].concat(),
        };

        let mut mixed = causal_conv_step(&qkv, conv_state, &d.conv, c.conv_kernel);
        self.normalize_qk(&mut mixed);
        let (q, rest) = mixed.split_at(key_dim);
        let (k, v) = rest.split_at(key_dim);
        let (beta, decay) = self.gates(d, &ba);

        let mut out = vec![0.0; nv * dv];
        let mut heads: Vec<(&mut [f32], &mut [f32])> = s
            .chunks_exact_mut(dk * dv)
            .zip(out.chunks_exact_mut(dv))
            .collect();
        par_rows(&mut heads, nv * dk * dv * 4, |first, hs| {
            for (i, (s, o)) in hs.iter_mut().enumerate() {
                let hv = first + i;
                let kh = c.key_head(hv);
                delta_rule_step(
                    s,
                    &q[kh * dk..][..dk],
                    &k[kh * dk..][..dk],
                    &v[hv * dv..][..dv],
                    decay[hv],
                    beta[hv],
                    o,
                );
            }
        });
        drop(heads);

        // Gated RMSNorm per value head: norm(o) * act(z).
        for (o, z) in out.chunks_exact_mut(dv).zip(z.chunks_exact(dv)) {
            rms_norm(o, &d.norm, c.eps);
            for (o, &z) in o.iter_mut().zip(z) {
                *o *= c.out_gate(z);
            }
        }
        Ok(project(d.gpu, &[d.out], &out, 1)?.remove(0))
    }

    fn moe(&self, l: &Moe, h: &[f32]) -> Result<Vec<f32>> {
        let e = self.cfg.n_embd;
        // The shared expert runs on the GPU with the layer, when planned
        // there; routed experts run there when they are in the hot set.
        let gpu = gpu_for(&l.shared()).filter(|_| l.gpu);
        let (mut probs, sh_gu) = if gpu.is_some() {
            (matvec_many(&[(l.router, h)])?.remove(0), None)
        } else {
            let [p, g, u] = take3(matvec_many(&[(l.router, h), (l.gate_sh, h), (l.up_sh, h)])?);
            (p, Some((g, u)))
        };
        let routes = self.route(&mut probs);
        let chosen: Vec<usize> = routes.iter().map(|&(x, _)| x).collect();
        let hot_now: Vec<bool> = match (&gpu, &l.hot) {
            (Some(_), Some(hot)) => {
                let hot = hot.lock().expect("hot experts");
                chosen.iter().map(|&x| hot.is_resident(x)).collect()
            }
            _ => vec![false; chosen.len()],
        };
        let on_gpu: Vec<usize> = (0..chosen.len()).filter(|&i| hot_now[i]).collect();
        let on_cpu: Vec<usize> = (0..chosen.len()).filter(|&i| !hot_now[i]).collect();

        // GPU and CPU experts at the same time. Outputs, indexed like
        // `chosen`, then the shared expert's.
        let mut outs: Vec<Option<Vec<f32>>> = vec![None; chosen.len() + 1];
        let cpu_xs: Vec<usize> = on_cpu.iter().map(|&i| chosen[i]).collect();
        let shared_cpu = sh_gu.as_ref().map(|(g, u)| (g.as_slice(), u.as_slice()));
        let gpu_job = gpu.map(|gpu| {
            let mut mats: Vec<[crate::cuda::QMatrix; 3]> = on_gpu
                .iter()
                .map(|&i| l.expert(chosen[i]).map(QMat::gpu))
                .collect();
            mats.push(l.shared().map(QMat::gpu));
            (gpu, mats)
        });
        let (gpu_out, cpu_out) = crate::parallel::run_beside(
            || {
                let (gpu, mats) = gpu_job.as_ref()?;
                let out = gpu.experts_q(mats, h);
                // Uploads for the hot set overlap with the CPU's experts.
                self.update_hot(gpu, l, std::slice::from_ref(&chosen), MAX_SWAPS);
                out
            },
            || self.experts_cpu(l, &cpu_xs, h, shared_cpu),
        );
        let mut cpu_out = cpu_out?.into_iter();
        for &i in &on_cpu {
            outs[i] = cpu_out.next();
        }
        if sh_gu.is_some() {
            outs[chosen.len()] = cpu_out.next();
        }
        match gpu_out {
            Some(g) => {
                let mut g = g.into_iter();
                for &i in &on_gpu {
                    outs[i] = g.next();
                }
                outs[chosen.len()] = g.next();
            }
            None if gpu.is_some() => {
                // Something the GPU needed was not resident after all (or
                // the backend failed): do its share on the CPU.
                let xs: Vec<usize> = on_gpu.iter().map(|&i| chosen[i]).collect();
                let [g, u] = take2(matvec_many(&[(l.gate_sh, h), (l.up_sh, h)])?);
                let mut late = self.experts_cpu(l, &xs, h, Some((&g, &u)))?.into_iter();
                for &i in &on_gpu {
                    outs[i] = late.next();
                }
                outs[chosen.len()] = late.next();
                if let Some(hot) = &l.hot {
                    let mut hot = hot.lock().expect("hot experts");
                    for &x in &xs {
                        if !gpu.is_some_and(|g| g.is_resident(&l.expert(x).map(QMat::gpu))) {
                            hot.evicted(x);
                        }
                    }
                }
            }
            None => {}
        }

        let mut y = vec![0.0; e];
        for (&(_, w), o) in routes.iter().zip(&outs) {
            for (y, &o) in y.iter_mut().zip(o.as_ref().expect("every expert computed")) {
                *y += w * o;
            }
        }
        let g = sigmoid(dot(&l.sh_gate, h));
        let shared = outs[chosen.len()].as_ref().expect("shared expert output");
        for (y, &o) in y.iter_mut().zip(shared) {
            *y += g * o;
        }
        Ok(y)
    }

    /// The outputs of routed experts `xs` for input `h` (one vector), on the
    /// CPU, followed by the shared expert's when `shared` holds its gate and
    /// up projections.
    fn experts_cpu(
        &self,
        l: &Moe,
        xs: &[usize],
        h: &[f32],
        shared: Option<(&[f32], &[f32])>,
    ) -> Result<Vec<Vec<f32>>> {
        let mut acts: Vec<Vec<f32>> = Vec::with_capacity(xs.len() + 1);
        if !xs.is_empty() {
            let mut jobs = Vec::with_capacity(2 * xs.len());
            for &x in xs {
                let [g, u, _] = l.expert(x);
                jobs.push((g, h));
                jobs.push((u, h));
            }
            let gu = matvec_many(&jobs)?;
            acts.extend(gu.as_chunks::<2>().0.iter().map(|[g, u]| swiglu(g, u)));
        }
        let mut jobs: Vec<(QMat, &[f32])> = xs
            .iter()
            .zip(&acts)
            .map(|(&x, a)| (l.expert(x)[2], a.as_slice()))
            .collect();
        let sh_act = shared.map(|(g, u)| swiglu(g, u));
        if let Some(a) = &sh_act {
            jobs.push((l.down_sh, a));
        }
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        matvec_many(&jobs)
    }

    /// Record the experts each token in `chosen` was routed to, and bring up
    /// to `max_swaps` of them into VRAM if they have become hot.
    fn update_hot(
        &self,
        gpu: &crate::cuda::CudaGpu,
        l: &Moe,
        chosen: &[Vec<usize>],
        max_swaps: usize,
    ) {
        let Some(hot) = &l.hot else {
            return;
        };
        let mut hot = hot.lock().expect("hot experts");
        let mut candidates = Vec::new();
        for c in chosen {
            hot.record(c);
            candidates.extend_from_slice(c);
        }
        for swap in hot.plan(&candidates, max_swaps) {
            if let Some(out) = swap.evict {
                gpu.evict(&l.expert(out).map(QMat::gpu));
                hot.evicted(out);
            }
            if gpu.ensure_resident(&l.expert(swap.admit).map(QMat::gpu)) {
                hot.admitted(swap.admit);
            }
        }
    }

    /// L2-normalize the q and k heads of a conv output [q.., k.., v..] in
    /// place, and scale q by 1/√dk.
    fn normalize_qk(&self, mixed: &mut [f32]) {
        let c = &self.cfg;
        let (dk, key_dim) = (c.ssm_k_dim, c.ssm_k_heads * c.ssm_k_dim);
        let q_scale = 1.0 / (dk as f32).sqrt();
        let (q, rest) = mixed.split_at_mut(key_dim);
        for head in q.chunks_exact_mut(dk) {
            l2_norm(head, c.eps);
            head.iter_mut().for_each(|x| *x *= q_scale);
        }
        for head in rest[..key_dim].chunks_exact_mut(dk) {
            l2_norm(head, c.eps);
        }
    }

    /// Per value head: the write strength β = σ(b) and the state decay
    /// exp(A · softplus(a + dt_bias)). `ba` is interleaved per key-head
    /// group as [b(r), a(r)] for `Ba::Interleaved`, else [b.., a..].
    fn gates(&self, d: &DeltaNet, ba: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let (nk, nv) = (c.ssm_k_heads, c.ssm_v_heads);
        let r = nv / nk;
        let (b, a): (Vec<f32>, Vec<f32>) = match d.ba {
            Ba::Interleaved(_) => (0..nv)
                .map(|hv| {
                    let (g, j) = (hv / r, hv % r);
                    (ba[g * 2 * r + j], ba[g * 2 * r + r + j])
                })
                .unzip(),
            Ba::Split { .. } => (ba[..nv].to_vec(), ba[nv..2 * nv].to_vec()),
        };
        let beta = b.iter().map(|&b| sigmoid(b)).collect();
        let decay = (0..nv)
            .map(|hv| (d.a[hv] * softplus(a[hv] + d.dt_bias[hv])).exp())
            .collect();
        (beta, decay)
    }

    /// Softmax over the router logits, then the top experts with their
    /// probabilities renormalized to sum to 1.
    fn route(&self, logits: &mut [f32]) -> Vec<(usize, f32)> {
        let k = self.cfg.n_expert_used;
        softmax(logits);
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
        let total: f32 = order[..k].iter().map(|&i| logits[i]).sum();
        order[..k].iter().map(|&i| (i, logits[i] / total)).collect()
    }

    /// Run a prompt through the model and return the logits after its last
    /// token. Same result as `forward` per token, but the tokens go through
    /// each layer together: every weight row is decoded once per batch
    /// instead of once per token, and each expert once for all the tokens
    /// routed to it.
    pub fn prefill(&self, state: &mut State, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "nothing to process");
        let mut logits = Vec::new();
        for chunk in tokens.chunks(PREFILL_CHUNK) {
            logits = self.forward_batch(state, chunk)?;
        }
        Ok(logits)
    }

    fn forward_batch(&self, state: &mut State, tokens: &[u32]) -> Result<Vec<f32>> {
        let n = tokens.len();
        let mut x = self.embed(tokens)?;
        let width = x.len() / n;
        let pos = state.pos;

        for (il, (layer, ls)) in self.layers.iter().zip(state.layers.iter_mut()).enumerate() {
            self.apply_ple(il, &mut x, tokens, &mut state.ple)?;
            let (h, inject) = self.block_input(&layer.attn_norm, &x, n)?;
            let mixed = match (&layer.mixer, ls) {
                (Mixer::Attention(a), LayerState::Attention { k, v, idx }) => {
                    self.attention_batch(a, &h, n, k, v, idx, pos)?
                }
                (Mixer::DeltaNet(d), LayerState::DeltaNet { conv, s }) => {
                    self.delta_net_batch(d, &h, n, conv, s)?
                }
                _ => bail!("layer state does not match the layer type"),
            };
            self.block_output(&layer.attn_norm, &mut x, &mixed, &inject);

            let (h, inject) = self.block_input(&layer.post_norm, &x, n)?;
            let out = match &layer.ffn {
                Ffn::Moe(m) => self.moe_batch(m, &h, n)?,
                Ffn::Dense(d) => d.forward(&h, n)?,
            };
            self.block_output(&layer.post_norm, &mut x, &out, &inject);
        }
        state.pos += n;

        self.logits(&x[(n - 1) * width..])
    }

    /// Gated attention for `n` tokens at positions `pos..` (inputs `h`,
    /// n × n_embd), appending their keys and values to the cache. Each token
    /// attends to every earlier position, or with QSA to its selection.
    #[allow(clippy::too_many_arguments)]
    fn attention_batch(
        &self,
        a: &Attention,
        h: &[f32],
        n: usize,
        k_cache: &mut Vec<f32>,
        v_cache: &mut Vec<f32>,
        idx: &mut IndexState,
        pos: usize,
    ) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let hd = c.head_dim;
        let (q_dim, kv_dim) = (c.n_head * hd, c.n_head_kv * hd);
        let [qg, mut k, v] = take3(project(a.gpu, &[a.wq, a.wk, a.wv], h, n)?);

        let mut q = vec![0.0; n * q_dim];
        let mut gate = vec![0.0; n * q_dim];
        for t in 0..n {
            for i in 0..c.n_head {
                let src = &qg[t * 2 * q_dim + 2 * i * hd..];
                q[t * q_dim + i * hd..][..hd].copy_from_slice(&src[..hd]);
                gate[t * q_dim + i * hd..][..hd].copy_from_slice(&src[hd..2 * hd]);
            }
            for head in q[t * q_dim..][..q_dim].chunks_exact_mut(hd) {
                rms_norm(head, &a.q_norm, c.eps);
                rope_neox(head, c.rope_dims, pos + t, c.rope_theta);
            }
            for head in k[t * kv_dim..][..kv_dim].chunks_exact_mut(hd) {
                rms_norm(head, &a.k_norm, c.eps);
                rope_neox(head, c.rope_dims, pos + t, c.rope_theta);
            }
        }
        k_cache.extend_from_slice(&k);
        v_cache.extend_from_slice(&v);
        ensure!(
            k_cache.len() == (pos + n) * kv_dim,
            "KV cache out of step with the position"
        );

        let selection = match (&a.indexer, c.indexer) {
            (Some(ix), Some(shape)) => {
                let rope = Rope {
                    dims: c.rope_dims,
                    theta: c.rope_theta,
                };
                ix.select(shape, rope, c.eps, h, n, pos, idx)?
            }
            _ => None,
        };

        // Causal attention for every (token, head) pair in parallel.
        let group = c.n_head / c.n_head_kv;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0; n * q_dim];
        let (k_cache, v_cache) = (&*k_cache, &*v_cache);
        let work = n * c.n_head * (pos + n) * hd * 2;
        par_rows_by(&mut out, hd, work, |first, o| {
            let mut scores = Vec::new();
            let mut positions_buf = Vec::new();
            for (i, o) in o.chunks_exact_mut(hd).enumerate() {
                let (t, head) = ((first + i) / c.n_head, (first + i) % c.n_head);
                let kv = (head / group) * hd;
                let q = &q[t * q_dim + head * hd..][..hd];
                let all = 0..pos + t + 1;
                let positions: &mut dyn Iterator<Item = usize> = match &selection {
                    Some(sel) => &mut sel[t].iter().copied(),
                    None => &mut all.clone(),
                };
                scores.clear();
                positions_buf.clear();
                for p in positions {
                    positions_buf.push(p);
                    scores.push(dot(q, &k_cache[p * kv_dim + kv..][..hd]) * scale);
                }
                softmax(&mut scores);
                o.fill(0.0);
                for (&p, &w) in positions_buf.iter().zip(&scores) {
                    for (o, &v) in o.iter_mut().zip(&v_cache[p * kv_dim + kv..][..hd]) {
                        *o += w * v;
                    }
                }
            }
        });
        for (o, g) in out.iter_mut().zip(&gate) {
            *o *= sigmoid(*g);
        }
        Ok(project(a.gpu, &[a.wo], &out, n)?.remove(0))
    }

    fn delta_net_batch(
        &self,
        d: &DeltaNet,
        h: &[f32],
        n: usize,
        conv_state: &mut [f32],
        s: &mut [f32],
    ) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (nk, nv, dk, dv) = (c.ssm_k_heads, c.ssm_v_heads, c.ssm_k_dim, c.ssm_v_dim);
        let r = nv / nk;
        let (key_dim, value_dim, conv_dim) = (nk * dk, nv * dv, c.conv_dim());

        let mut outs = project(d.gpu, &d.projections(), h, n)?.into_iter();
        let mut next = || outs.next().expect("projection output");
        let (qkv, z) = match d.qkvz {
            Qkvz::Interleaved(_) => {
                let m = next();
                let width = 2 * key_dim + 2 * value_dim;
                let mut qkv = Vec::with_capacity(n * conv_dim);
                let mut z = Vec::with_capacity(n * value_dim);
                for m in m.chunks_exact(width) {
                    let (a, b) = deinterleave_qkvz(m, nk, dk, r * dv);
                    qkv.extend(a);
                    z.extend(b);
                }
                (qkv, z)
            }
            Qkvz::Split { .. } => (next(), next()),
        };
        // Per token [b.., a..] as `gates` reads it.
        let ba = match d.ba {
            Ba::Interleaved(_) => next(),
            Ba::Split { .. } => {
                let (b, a) = (next(), next());
                b.chunks_exact(nv)
                    .zip(a.chunks_exact(nv))
                    .flat_map(|(b, a)| b.iter().chain(a).copied())
                    .collect()
            }
        };

        // The conv runs token by token (it carries state); it is cheap.
        let mut mixed = Vec::with_capacity(n * conv_dim);
        let mut beta = Vec::with_capacity(n * nv);
        let mut decay = Vec::with_capacity(n * nv);
        for t in 0..n {
            let mut m = causal_conv_step(
                &qkv[t * conv_dim..][..conv_dim],
                conv_state,
                &d.conv,
                c.conv_kernel,
            );
            self.normalize_qk(&mut m);
            mixed.extend(m);
            let (b, g) = self.gates(d, &ba[t * 2 * nv..][..2 * nv]);
            beta.extend(b);
            decay.extend(g);
        }

        // The recurrence: value heads in parallel, each over the tokens in
        // order. Outputs are head-major here.
        let mut out_hm = vec![0.0; nv * n * dv];
        let mut heads: Vec<(&mut [f32], &mut [f32])> = s
            .chunks_exact_mut(dk * dv)
            .zip(out_hm.chunks_exact_mut(n * dv))
            .collect();
        par_rows(&mut heads, n * nv * dk * dv * 4, |first, hs| {
            for (i, (s, o)) in hs.iter_mut().enumerate() {
                let hv = first + i;
                let kh = c.key_head(hv);
                for t in 0..n {
                    let m = &mixed[t * conv_dim..][..conv_dim];
                    delta_rule_step(
                        s,
                        &m[kh * dk..][..dk],
                        &m[key_dim + kh * dk..][..dk],
                        &m[2 * key_dim + hv * dv..][..dv],
                        decay[t * nv + hv],
                        beta[t * nv + hv],
                        &mut o[t * dv..][..dv],
                    );
                }
            }
        });
        drop(heads);

        let mut out = vec![0.0; n * value_dim];
        for t in 0..n {
            for hv in 0..nv {
                let o = &mut out[t * value_dim + hv * dv..][..dv];
                o.copy_from_slice(&out_hm[hv * n * dv + t * dv..][..dv]);
                rms_norm(o, &d.norm, c.eps);
                for (o, &z) in o.iter_mut().zip(&z[t * value_dim + hv * dv..][..dv]) {
                    *o *= c.out_gate(z);
                }
            }
        }
        Ok(project(d.gpu, &[d.out], &out, n)?.remove(0))
    }

    fn moe_batch(&self, l: &Moe, h: &[f32], n: usize) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (ff, e) = (c.n_ff_exp, c.n_embd);
        let [mut logits, sh_g, sh_u] = take3(matmul_many(&[
            (l.router, h, n),
            (l.gate_sh, h, n),
            (l.up_sh, h, n),
        ])?);

        // Group the tokens by the experts they are routed to.
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); c.n_expert];
        let mut chosen: Vec<Vec<usize>> = Vec::with_capacity(n);
        for (t, logits) in logits.chunks_exact_mut(c.n_expert).enumerate() {
            let routes = self.route(logits);
            chosen.push(routes.iter().map(|&(x, _)| x).collect());
            for (x, w) in routes {
                by_expert[x].push((t, w));
            }
        }
        // The prompt's experts warm the hot set for the reply.
        if let Some(gpu) = gpu_for(&l.shared()).filter(|_| l.gpu) {
            self.update_hot(gpu, l, &chosen, PROMPT_SWAPS);
        }
        let used: Vec<usize> = (0..c.n_expert)
            .filter(|&x| !by_expert[x].is_empty())
            .collect();
        let inputs: Vec<Vec<f32>> = used
            .iter()
            .map(|&x| {
                by_expert[x]
                    .iter()
                    .flat_map(|&(t, _)| h[t * e..][..e].iter().copied())
                    .collect()
            })
            .collect();

        let mut jobs = Vec::with_capacity(2 * used.len());
        for (&x, input) in used.iter().zip(&inputs) {
            let m = by_expert[x].len();
            jobs.push((l.gate_exps.rows(x * ff, ff), input.as_slice(), m));
            jobs.push((l.up_exps.rows(x * ff, ff), input.as_slice(), m));
        }
        let gu = matmul_many(&jobs)?;
        let acts: Vec<Vec<f32>> = gu
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[g, u]| swiglu(g, u))
            .collect();
        let sh_act = swiglu(&sh_g, &sh_u);

        let mut jobs: Vec<(QMat, &[f32], usize)> = used
            .iter()
            .zip(&acts)
            .map(|(&x, a)| (l.down_exps.rows(x * e, e), a.as_slice(), by_expert[x].len()))
            .collect();
        jobs.push((l.down_sh, &sh_act, n));
        let outs = matmul_many(&jobs)?;

        let mut y = vec![0.0; n * e];
        for (&x, o) in used.iter().zip(&outs) {
            for (&(t, w), o) in by_expert[x].iter().zip(o.chunks_exact(e)) {
                for (y, &o) in y[t * e..][..e].iter_mut().zip(o) {
                    *y += w * o;
                }
            }
        }
        let shared = outs.last().expect("shared expert output");
        for t in 0..n {
            let g = sigmoid(dot(&l.sh_gate, &h[t * e..][..e]));
            for (y, &o) in y[t * e..][..e].iter_mut().zip(&shared[t * e..][..e]) {
                *y += g * o;
            }
        }
        Ok(y)
    }
}

/// Split the interleaved `ssm_in` output into the conv input [q.., k.., v..]
/// and z. Each of the `nk` key-head groups holds [q(dk), k(dk), v(vg), z(vg)].
fn deinterleave_qkvz(m: &[f32], nk: usize, dk: usize, vg: usize) -> (Vec<f32>, Vec<f32>) {
    let group = 2 * dk + 2 * vg;
    let key_dim = nk * dk;
    let mut qkv = vec![0.0; 2 * key_dim + nk * vg];
    let mut z = vec![0.0; nk * vg];
    for (g, src) in m.chunks_exact(group).enumerate() {
        qkv[g * dk..][..dk].copy_from_slice(&src[..dk]);
        qkv[key_dim + g * dk..][..dk].copy_from_slice(&src[dk..2 * dk]);
        qkv[2 * key_dim + g * vg..][..vg].copy_from_slice(&src[2 * dk..2 * dk + vg]);
        z[g * vg..][..vg].copy_from_slice(&src[2 * dk + vg..]);
    }
    (qkv, z)
}

/// One step of the depthwise causal conv with SiLU. `state` holds the
/// previous `kernel - 1` inputs, oldest first, and is shifted to include `x`.
/// Weight `w[ch * kernel + kernel - 1]` multiplies the current input.
fn causal_conv_step(x: &[f32], state: &mut [f32], w: &[f32], kernel: usize) -> Vec<f32> {
    let ch = x.len();
    let past = kernel - 1;
    let out = (0..ch)
        .map(|i| {
            let w = &w[i * kernel..][..kernel];
            let acc = (0..past).fold(w[past] * x[i], |acc, t| acc + w[t] * state[t * ch + i]);
            silu(acc)
        })
        .collect();
    if past > 0 {
        state.copy_within(ch.., 0);
        state[(past - 1) * ch..].copy_from_slice(x);
    }
    out
}

/// Gated delta rule for one value head: decay the state, write the
/// correction (v − S·k)·β along k, and read the output with q.
/// `s` is dk × dv, row i belonging to key dimension i.
fn delta_rule_step(
    s: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
    out: &mut [f32],
) {
    let dv = v.len();
    let mut kv_mem = vec![0.0f32; dv];
    for (row, &ki) in s.chunks_exact_mut(dv).zip(k) {
        for (m, sv) in kv_mem.iter_mut().zip(row.iter_mut()) {
            *sv *= decay;
            *m += *sv * ki;
        }
    }
    let delta: Vec<f32> = v
        .iter()
        .zip(&kv_mem)
        .map(|(&v, &m)| (v - m) * beta)
        .collect();
    out.fill(0.0);
    for ((row, &ki), &qi) in s.chunks_exact_mut(dv).zip(k).zip(q) {
        for ((sv, &d), o) in row.iter_mut().zip(&delta).zip(out.iter_mut()) {
            *sv += ki * d;
            *o += *sv * qi;
        }
    }
}

/// The GPU, if there is one and it has kernels for every matrix in `ms`.
pub(super) fn gpu_for(ms: &[QMat]) -> Option<&'static crate::cuda::CudaGpu> {
    if !ms.iter().all(|m| crate::cuda::has_quant_kernel(m.dtype)) {
        return None;
    }
    crate::cuda::CudaGpu::global()
}

/// Products of the matrices `ms` (all with the same `cols`) with the same
/// `n` token-major inputs `x`; one token-major output per matrix. They run
/// on the GPU when all of them can be kept in VRAM, else on the CPU.
pub(super) fn project(on_gpu: bool, ms: &[QMat], x: &[f32], n: usize) -> Result<Vec<Vec<f32>>> {
    if let Some(gpu) = gpu_for(ms).filter(|_| on_gpu) {
        let qs: Vec<_> = ms.iter().map(|m| m.gpu()).collect();
        if let Some(ys) = gpu.project_q(&qs, x, n) {
            return Ok(ys);
        }
    }
    project_cpu(ms, x, n)
}

pub(super) fn take2(v: Vec<Vec<f32>>) -> [Vec<f32>; 2] {
    v.try_into().expect("two outputs")
}

fn take3(v: Vec<Vec<f32>>) -> [Vec<f32>; 3] {
    v.try_into().expect("three outputs")
}

pub(super) fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for (x, &w) in x.iter_mut().zip(w) {
        *x *= inv * w;
    }
}

fn l2_norm(x: &mut [f32], eps: f32) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= inv);
}

/// NeoX-style RoPE on the first `dims` values: pairs (i, i + dims/2).
pub(super) fn rope_neox(x: &mut [f32], dims: usize, pos: usize, theta: f32) {
    let half = dims / 2;
    for i in 0..half {
        let freq = (theta as f64).powf(-2.0 * i as f64 / dims as f64);
        let (sin, cos) = (pos as f64 * freq).sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos - b * sin;
        x[i + half] = a * sin + b * cos;
    }
}

pub(super) fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    x.iter_mut().for_each(|v| *v /= sum);
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(super) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn swiglu(g: &[f32], u: &[f32]) -> Vec<f32> {
    g.iter().zip(u).map(|(&g, &u)| silu(g) * u).collect()
}

// ---------------------------------------------------------------------------
// Command-line driver
/// [`Qwen3Next::resume`] for a model given by its fresh state and prefill.
fn resume_with(
    from: Option<Checkpoint>,
    tokens: &[u32],
    new_state: impl FnOnce() -> State,
    prefill: impl Fn(&mut State, &[u32]) -> Result<Vec<f32>>,
) -> Result<(State, Vec<f32>, usize)> {
    ensure!(!tokens.is_empty(), "nothing to process");
    if let Some(cp) = from.filter(|cp| cp.continues_into(tokens)) {
        let reused = cp.tokens.len();
        let mut state = cp.state;
        let logits = match cp.logits {
            Some(logits) if reused == tokens.len() => logits,
            _ => prefill(&mut state, &tokens[reused..])?,
        };
        return Ok((state, logits, reused));
    }
    let mut state = new_state();
    let logits = prefill(&mut state, tokens)?;
    Ok((state, logits, 0))
}

/// A model run by this module: the Qwen3-Next family, Gemma 4 or GLM-4.
pub enum Model<'a> {
    Qwen(Box<Qwen3Next<'a>>),
    Gemma4(Box<Gemma4<'a>>),
    Glm4(Box<Glm4<'a>>),
}

impl<'a> Model<'a> {
    pub fn load(files: &'a SplitModel) -> Result<Self> {
        Ok(match files.gguf.architecture() {
            gemma4::ARCH => Self::Gemma4(Box::new(Gemma4::load(files)?)),
            glm4::ARCH => Self::Glm4(Box::new(Glm4::load(files)?)),
            _ => Self::Qwen(Box::new(Qwen3Next::load(files)?)),
        })
    }

    pub fn new_state(&self) -> State {
        match self {
            Self::Qwen(m) => m.new_state(),
            Self::Gemma4(m) => m.new_state(),
            Self::Glm4(m) => m.new_state(),
        }
    }

    pub fn prefill(&self, state: &mut State, tokens: &[u32]) -> Result<Vec<f32>> {
        match self {
            Self::Qwen(m) => m.prefill(state, tokens),
            Self::Gemma4(m) => m.prefill(state, tokens),
            Self::Glm4(m) => m.prefill(state, tokens),
        }
    }

    pub fn forward(
        &self,
        state: &mut State,
        token: u32,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        match self {
            Self::Qwen(m) => m.forward(state, token, want_logits),
            Self::Gemma4(m) => m.forward(state, token, want_logits),
            Self::Glm4(m) => m.forward(state, token, want_logits),
        }
    }

    /// See [`Qwen3Next::resume`].
    pub fn resume(
        &self,
        from: Option<Checkpoint>,
        tokens: &[u32],
    ) -> Result<(State, Vec<f32>, usize)> {
        resume_with(from, tokens, || self.new_state(), |s, t| self.prefill(s, t))
    }
}

/// How a model's prompts are written: ChatML for Qwen, turns for Gemma 4,
/// role tags for GLM-4.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Template {
    ChatMl,
    Gemma4,
    /// GLM-4: `<|role|>\ntext`, no end tags; a conversation starts with
    /// `[gMASK]<sop>` (see [`Template::prefix`]).
    Glm4,
}

impl Template {
    pub fn for_arch(arch: &str) -> Self {
        match arch {
            gemma4::ARCH => Self::Gemma4,
            glm4::ARCH => Self::Glm4,
            _ => Self::ChatMl,
        }
    }

    /// Special tokens every conversation starts with, besides `<bos>`.
    fn prefix(self) -> &'static [&'static str] {
        match self {
            Self::Glm4 => &["[gMASK]", "<sop>"],
            _ => &[],
        }
    }

    /// One complete turn; `role` is `system`, `user` or `assistant`.
    pub fn turn(self, role: &str, text: &str) -> String {
        match self {
            Self::ChatMl => chatml_turn(role, text),
            Self::Gemma4 => {
                let role = if role == "assistant" { "model" } else { role };
                format!("<|turn>{role}\n{}<turn|>\n", text.trim())
            }
            Self::Glm4 => format!("<|{role}|>\n{text}"),
        }
    }

    /// What starts the model's reply.
    pub fn reply_start(self) -> &'static str {
        match self {
            Self::ChatMl => "<|im_start|>assistant\n",
            Self::Gemma4 => "<|turn>model\n",
            Self::Glm4 => "<|assistant|>\n",
        }
    }

    /// What closes the model's reply (GLM-4's next turn tag does).
    pub fn reply_end(self) -> &'static str {
        match self {
            Self::ChatMl => "<|im_end|>\n",
            Self::Gemma4 => "<turn|>\n",
            Self::Glm4 => "",
        }
    }

    /// Tokens that end a reply, besides the end-of-text token.
    fn stop_tokens(self) -> &'static [&'static str] {
        match self {
            Self::ChatMl => &["<|im_end|>", "<|endoftext|>"],
            Self::Gemma4 => &["<turn|>", "<eos>"],
            Self::Glm4 => &["<|endoftext|>", "<|user|>", "<|observation|>"],
        }
    }

    /// The prompt for one user message, ready for the reply. A prompt that
    /// already contains the template's turn marker is used as it is.
    pub fn prompt(self, system: Option<&str>, prompt: &str) -> String {
        let marker = match self {
            Self::ChatMl => "<|im_start|>",
            Self::Gemma4 => "<|turn>",
            Self::Glm4 => "<|user|>",
        };
        if prompt.contains(marker) {
            return prompt.to_string();
        }
        let system = system.map(|s| self.turn("system", s)).unwrap_or_default();
        format!(
            "{system}{}{}",
            self.turn("user", prompt),
            self.reply_start()
        )
    }

    /// The same format, for formatting a whole conversation.
    pub fn format(self) -> ChatTemplateFormat {
        match self {
            Self::ChatMl => ChatTemplateFormat::ChatML,
            Self::Gemma4 => ChatTemplateFormat::Gemma4,
            Self::Glm4 => ChatTemplateFormat::Glm4,
        }
    }
}

// ---------------------------------------------------------------------------

/// What generation produced, for the summary line.
#[derive(Debug, Clone)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub prefill_secs: f64,
    pub generated: usize,
    pub decode_secs: f64,
}

pub struct Session<'a> {
    pub model: Model<'a>,
    pub tokenizer: ByteBpeTokenizer,
    pub template: Template,
    stop: Vec<u32>,
    /// Tokens every conversation must start with (Gemma 4's `<bos>`,
    /// GLM-4's `[gMASK]<sop>`).
    prefix: Vec<u32>,
}

impl<'a> Session<'a> {
    pub fn new(files: &'a SplitModel) -> Result<Self> {
        let model = Model::load(files)?;
        let tokenizer = ByteBpeTokenizer::from_metadata(&files.gguf.metadata)?;
        let template = Template::for_arch(files.gguf.architecture());
        let mut stop = vec![tokenizer.eos_id];
        stop.extend(
            template
                .stop_tokens()
                .iter()
                .filter_map(|t| tokenizer.token_id(t)),
        );
        // llama.cpp always starts a Gemma 4 prompt with <bos>.
        let mut prefix: Vec<u32> = match template {
            Template::Gemma4 => files
                .gguf
                .metadata
                .get("tokenizer.ggml.bos_token_id")
                .and_then(|v| v.as_u32())
                .into_iter()
                .collect(),
            Template::ChatMl | Template::Glm4 => Vec::new(),
        };
        for t in template.prefix() {
            prefix.push(
                tokenizer
                    .token_id(t)
                    .with_context(|| format!("vocabulary has no {t} token"))?,
            );
        }
        Ok(Self {
            model,
            tokenizer,
            template,
            stop,
            prefix,
        })
    }

    /// Tokens of a prompt that starts a conversation: with the model's
    /// beginning-of-text token in front, if it needs one and lacks it.
    pub fn tokenize_prompt(&self, text: &str) -> Vec<u32> {
        let mut tokens = self.tokenizer.encode(text);
        if !tokens.starts_with(&self.prefix) {
            tokens.splice(0..0, self.prefix.iter().copied());
        }
        tokens
    }

    /// Feed `tokens` and get a [`Generation`] that yields the reply one
    /// token at a time. It owns `state`; [`Generation::finish`] gives it back.
    pub fn start<'s>(
        &'s self,
        mut state: State,
        tokens: &[u32],
        max_tokens: usize,
        sampler: &'s Sampler,
    ) -> Result<Generation<'s, 'a>> {
        ensure!(!tokens.is_empty(), "nothing to process");
        let t0 = Instant::now();
        let logits = self.model.prefill(&mut state, tokens)?;
        Ok(self.generation(state, logits, tokens, 0, t0, max_tokens, sampler))
    }

    /// Like [`start`](Self::start) for a whole prompt, from a fresh state or
    /// continuing from `from` when the prompt starts with its tokens.
    pub fn resume<'s>(
        &'s self,
        from: Option<Checkpoint>,
        tokens: &[u32],
        max_tokens: usize,
        sampler: &'s Sampler,
    ) -> Result<Generation<'s, 'a>> {
        let t0 = Instant::now();
        let (state, logits, reused) = self.model.resume(from, tokens)?;
        Ok(self.generation(state, logits, tokens, reused, t0, max_tokens, sampler))
    }

    #[allow(clippy::too_many_arguments)]
    fn generation<'s>(
        &'s self,
        state: State,
        logits: Vec<f32>,
        tokens: &[u32],
        reused_tokens: usize,
        t0: Instant,
        max_tokens: usize,
        sampler: &'s Sampler,
    ) -> Generation<'s, 'a> {
        Generation {
            session: self,
            state,
            sampler,
            logits,
            history: tokens.to_vec(),
            generated: Vec::new(),
            unfed: None,
            text: Utf8Stream::default(),
            stops: StopSequences::default(),
            max_tokens,
            done: false,
            prompt_tokens: tokens.len(),
            reused_tokens,
            prefill_secs: t0.elapsed().as_secs_f64(),
            decode_start: Instant::now(),
        }
    }

    /// Feed `tokens` and generate until a stop token or `max_tokens`,
    /// streaming the text to `out`. Returns the generated token ids (without
    /// the stop token, which is not fed back).
    pub fn generate(
        &self,
        state: &mut State,
        tokens: &[u32],
        max_tokens: usize,
        sampler: &Sampler,
        out: &mut dyn Write,
    ) -> Result<(Vec<u32>, GenStats)> {
        let mut gen = self.start(std::mem::take(state), tokens, max_tokens, sampler)?;
        let result = (|| -> Result<()> {
            while let Some(text) = gen.next_token()? {
                write!(out, "{text}")?;
                out.flush()?;
            }
            Ok(())
        })();
        let stats = gen.stats();
        let (new_state, generated) = gen.finish()?;
        *state = new_state;
        result?;
        Ok((generated, stats))
    }

    pub fn feed(&self, state: &mut State, tokens: &[u32]) -> Result<()> {
        if !tokens.is_empty() {
            self.model.prefill(state, tokens)?;
        }
        Ok(())
    }
}

/// A reply being generated; see [`Session::start`].
pub struct Generation<'s, 'a> {
    session: &'s Session<'a>,
    state: State,
    sampler: &'s Sampler,
    /// Logits for the next token.
    logits: Vec<f32>,
    /// Prompt and generated tokens, for the repetition penalties.
    history: Vec<u32>,
    generated: Vec<u32>,
    /// The last generated token, when it has not been fed to the model yet.
    unfed: Option<u32>,
    text: Utf8Stream,
    stops: StopSequences,
    max_tokens: usize,
    done: bool,
    prompt_tokens: usize,
    /// Prompt tokens taken from a checkpoint instead of being processed.
    reused_tokens: usize,
    prefill_secs: f64,
    decode_start: Instant,
}

impl Generation<'_, '_> {
    /// End the reply at the first of these strings, which is not returned.
    pub fn stop_at(mut self, stops: &[String]) -> Self {
        self.stops = StopSequences::new(stops);
        self
    }

    /// The next piece of text, or `None` when the reply is complete. A piece
    /// can be empty while a character or a possible stop string is incomplete.
    pub fn next_token(&mut self) -> Result<Option<String>> {
        if self.done {
            return Ok(None);
        }
        if self.generated.len() == self.max_tokens {
            return Ok(self.end());
        }
        if let Some(last) = self.unfed.take() {
            self.logits = self
                .session
                .model
                .forward(&mut self.state, last, true)?
                .expect("logits requested");
        }
        self.sampler
            .apply_penalties(&mut self.logits, &self.history);
        let next = self.sampler.sample(&self.logits);
        if self.session.stop.contains(&next) {
            return Ok(self.end());
        }
        self.generated.push(next);
        self.history.push(next);
        self.unfed = Some(next);
        let piece = self.text.push(&self.session.tokenizer.token_bytes(next));
        match self.stops.push(&piece) {
            StopPush::Continue(text) => Ok(Some(text)),
            StopPush::Stopped(text) => {
                self.done = true;
                Ok(Some(text))
            }
        }
    }

    /// Mark the reply complete; returns any text held back for stop strings.
    fn end(&mut self) -> Option<String> {
        self.done = true;
        let rest = self.stops.flush();
        (!rest.is_empty()).then_some(rest)
    }

    /// The state after the prompt, before anything is generated. `None`
    /// once generation has started.
    pub fn prompt_checkpoint(&self) -> Option<Checkpoint> {
        (self.generated.is_empty() && !self.done).then(|| Checkpoint {
            tokens: self.history.clone(),
            state: self.state.clone(),
            logits: Some(self.logits.clone()),
        })
    }

    pub fn reused_tokens(&self) -> usize {
        self.reused_tokens
    }

    pub fn stats(&self) -> GenStats {
        GenStats {
            prompt_tokens: self.prompt_tokens,
            prefill_secs: self.prefill_secs,
            generated: self.generated.len(),
            decode_secs: self.decode_start.elapsed().as_secs_f64(),
        }
    }

    /// Feed the last generated token, so the state holds the whole reply for
    /// a following turn, and return the state and the generated token ids.
    pub fn finish(mut self) -> Result<(State, Vec<u32>)> {
        if let Some(last) = self.unfed.take() {
            self.session.model.forward(&mut self.state, last, false)?;
        }
        Ok((self.state, self.generated))
    }

    /// Like [`finish`](Self::finish), as a checkpoint after the prompt and
    /// the reply: a following turn that repeats the reply continues from it.
    pub fn finish_checkpoint(mut self) -> Result<Checkpoint> {
        if let Some(last) = self.unfed.take() {
            self.session.model.forward(&mut self.state, last, false)?;
        }
        Ok(Checkpoint {
            tokens: self.history,
            state: self.state,
            // The last logits were changed by the repetition penalties.
            logits: None,
        })
    }
}

/// Holds back generated text that could be the start of a stop string.
#[derive(Default)]
struct StopSequences {
    stops: Vec<String>,
    held: String,
}

enum StopPush {
    Continue(String),
    /// A stop string was found; the text before it.
    Stopped(String),
}

impl StopSequences {
    fn new(stops: &[String]) -> Self {
        Self {
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            held: String::new(),
        }
    }

    fn push(&mut self, piece: &str) -> StopPush {
        self.held.push_str(piece);
        if let Some(at) = self
            .stops
            .iter()
            .filter_map(|s| self.held.find(s.as_str()))
            .min()
        {
            let text = self.held[..at].to_string();
            self.held.clear();
            return StopPush::Stopped(text);
        }
        // Keep the longest tail that is a prefix of some stop string.
        let keep = self
            .stops
            .iter()
            .flat_map(|s| {
                (1..s.len())
                    .filter(|&n| s.is_char_boundary(n) && self.held.ends_with(&s[..n]))
                    .max()
            })
            .max()
            .unwrap_or(0);
        let emit = self.held.len() - keep;
        let text = self.held[..emit].to_string();
        self.held.drain(..emit);
        StopPush::Continue(text)
    }

    fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// The ChatML prompt for one user message, ready for the assistant's reply.
/// A prompt that already contains `<|im_start|>` is used as it is.
pub fn chat_prompt(system: Option<&str>, prompt: &str) -> String {
    Template::ChatMl.prompt(system, prompt)
}

fn chatml_turn(role: &str, text: &str) -> String {
    format!("<|im_start|>{role}\n{text}<|im_end|>\n")
}

fn print_stats(s: &GenStats) {
    println!(
        "Prompt: {} tokens in {:.1}s ({:.1} tok/s) | Generated: {} tokens in {:.1}s ({:.2} tok/s)",
        s.prompt_tokens,
        s.prefill_secs,
        s.prompt_tokens as f64 / s.prefill_secs.max(1e-9),
        s.generated,
        s.decode_secs,
        s.generated as f64 / s.decode_secs.max(1e-9),
    );
}

fn open(path: &std::path::Path) -> Result<SplitModel> {
    let t0 = Instant::now();
    let files = SplitModel::open(path)?;
    println!(
        "Model: {} ({}, {} file{}, {:.1} GB) opened in {:.1}s",
        files
            .gguf
            .metadata
            .get("general.name")
            .and_then(|v| v.as_string())
            .unwrap_or("unnamed"),
        files.gguf.architecture(),
        files.n_files(),
        if files.n_files() == 1 { "" } else { "s" },
        files.total_bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    Ok(files)
}

/// `ssd-llm run` for a Qwen3-Next model. The prompt is wrapped in the chat
/// template unless it already contains `<|im_start|>`.
pub fn run_prompt(
    path: &std::path::Path,
    prompt: &str,
    max_tokens: usize,
    sampler: &Sampler,
) -> Result<()> {
    let files = open(path)?;
    let session = Session::new(&files)?;
    let tokens = session.tokenize_prompt(&session.template.prompt(None, prompt));
    println!("\nPrompt: {prompt}\n---");
    let mut state = session.model.new_state();
    let mut stdout = std::io::stdout();
    let (_, stats) = session.generate(&mut state, &tokens, max_tokens, sampler, &mut stdout)?;
    println!("\n---");
    print_stats(&stats);
    Ok(())
}

/// `ssd-llm chat` for a Qwen3-Next model. The recurrent and KV state carries
/// over between turns, so earlier turns are not recomputed.
pub fn run_chat(
    path: &std::path::Path,
    system: Option<&str>,
    max_tokens: usize,
    sampler: &Sampler,
) -> Result<()> {
    let files = open(path)?;
    let session = Session::new(&files)?;
    let mut state = session.model.new_state();
    let tpl = session.template;
    let mut pending = system.map(|s| tpl.turn("system", s)).unwrap_or_default();
    let reply_end = session.tokenizer.encode(tpl.reply_end());

    println!("Chat started. Type /quit to exit.\n");
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    loop {
        print!("> ");
        stdout.flush()?;
        let mut line = String::new();
        if stdin.read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim_end_matches(['\r', '\n']);
        if line.trim() == "/quit" || line.trim() == "/exit" {
            break;
        }
        if line.trim().is_empty() {
            continue;
        }
        pending.push_str(&tpl.turn("user", line));
        pending.push_str(tpl.reply_start());
        let tokens = if state.pos == 0 {
            session.tokenize_prompt(&pending)
        } else {
            session.tokenizer.encode(&pending)
        };
        pending.clear();
        let (_, stats) = session.generate(&mut state, &tokens, max_tokens, sampler, &mut stdout)?;
        // Close the assistant turn in the state, as the template would.
        session.feed(&mut state, &reply_end)?;
        println!();
        print_stats(&stats);
        println!();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::gguf::GgmlType;

    /// Feed `pieces` through a stop filter; returns the text it let out and
    /// whether it stopped.
    fn run_stops(stops: &[&str], pieces: &[&str]) -> (String, bool) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let mut f = StopSequences::new(&stops);
        let mut out = String::new();
        for p in pieces {
            match f.push(p) {
                StopPush::Continue(t) => out.push_str(&t),
                StopPush::Stopped(t) => {
                    out.push_str(&t);
                    return (out, true);
                }
            }
        }
        out.push_str(&f.flush());
        (out, false)
    }

    #[test]
    fn test_stop_sequences_end_the_text_before_the_stop_string() {
        assert_eq!(
            run_stops(&["END"], &["ab", "cE", "N", "Dzz"]),
            ("abc".into(), true)
        );
        assert_eq!(run_stops(&["\n\n"], &["x\n", "\ny"]), ("x".into(), true));
        // The earliest of several stop strings wins.
        assert_eq!(run_stops(&["cd", "b"], &["abcd"]), ("a".into(), true));
    }

    #[test]
    fn test_stop_sequences_release_held_text_that_was_no_stop() {
        let stops: Vec<String> = vec!["END".into()];
        let mut f = StopSequences::new(&stops);
        // "EN" might start "END", so it is held back...
        assert!(matches!(f.push("abEN"), StopPush::Continue(t) if t == "ab"));
        // ...and let out once it can't.
        assert!(matches!(f.push("x"), StopPush::Continue(t) if t == "ENx"));
        assert_eq!(run_stops(&["END"], &["E", "N"]), ("EN".into(), false));
        assert_eq!(run_stops(&[], &["a", "b"]), ("ab".into(), false));
        assert_eq!(run_stops(&[""], &["a"]), ("a".into(), false));
        assert_eq!(run_stops(&["é!"], &["aé", "b"]), ("aéb".into(), false));
    }

    #[test]
    fn test_chat_prompt_wraps_in_chatml() {
        assert_eq!(
            chat_prompt(None, "hi"),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            chat_prompt(Some("be brief"), "hi"),
            "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
        let raw = "<|im_start|>user\nx<|im_end|>\n";
        assert_eq!(chat_prompt(Some("ignored"), raw), raw);
    }
    use std::collections::HashMap;

    fn f32_mat(v: &[f32], rows: usize, cols: usize) -> (Vec<u8>, usize, usize) {
        (v.iter().flat_map(|x| x.to_le_bytes()).collect(), rows, cols)
    }

    #[test]
    fn test_matvec_many_matches_per_matrix_products() {
        let a: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
        let b: Vec<f32> = (0..8).map(|i| 1.0 - i as f32 * 0.25).collect();
        let (da, ra, ca) = f32_mat(&a, 3, 4);
        let (db, rb, cb) = f32_mat(&b, 4, 2);
        let qa = QMat {
            data: &da,
            dtype: GgmlType::F32,
            rows: ra,
            cols: ca,
        };
        let qb = QMat {
            data: &db,
            dtype: GgmlType::F32,
            rows: rb,
            cols: cb,
        };
        let xa = [1.0, -1.0, 2.0, 0.5];
        let xb = [3.0, -2.0];
        let got = matvec_many(&[(qa, &xa), (qb, &xb), (qa.rows(1, 2), &xa)]).unwrap();
        let mv = |m: &[f32], x: &[f32], cols: usize| -> Vec<f32> {
            m.chunks_exact(cols)
                .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
                .collect()
        };
        assert_eq!(got[0], mv(&a, &xa, 4));
        assert_eq!(got[1], mv(&b, &xb, 2));
        assert_eq!(got[2], mv(&a[4..], &xa, 4));
    }

    fn pseudo(i: u64, seed: u64) -> f32 {
        let h = (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed.wrapping_mul(0xBF58_476D_1CE4_E5B9))
            .rotate_left(17)
            .wrapping_mul(0x94D0_49BB_1331_11EB);
        (h >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }

    fn tiny_config() -> Config {
        Config {
            arch: ARCH.into(),
            n_layer: 4,
            n_embd: 32,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 8,
            rope_dims: 4,
            rope_theta: 10000.0,
            eps: 1e-6,
            n_ff: 0,
            n_expert: 8,
            n_expert_used: 3,
            n_ff_exp: 16,
            n_ff_shexp: 12,
            conv_kernel: 4,
            ssm_k_heads: 2,
            ssm_v_heads: 4,
            ssm_k_dim: 8,
            ssm_v_dim: 6,
            full_attn_interval: 2,
            hyper: None,
            ple: None,
            v_tiled: false,
            sigmoid_out_gate: false,
            indexer: None,
        }
    }

    /// Random F32 tensors with the names and shapes of a Qwen3-Next GGUF.
    fn tiny_tensors(
        c: &Config,
        vocab: usize,
        interleaved: bool,
    ) -> HashMap<String, (Vec<u64>, Vec<u8>)> {
        let mut m = HashMap::new();
        let mut seed = 0;
        let mut put = |name: String, dims: &[usize], offset: f32, scale: f32| {
            seed += 1;
            let n: usize = dims.iter().product();
            let data = (0..n as u64)
                .flat_map(|i| (offset + scale * pseudo(i, seed)).to_le_bytes())
                .collect();
            m.insert(name, (dims.iter().map(|&d| d as u64).collect(), data));
        };
        let e = c.n_embd;
        let (kd, vd) = (c.ssm_k_heads * c.ssm_k_dim, c.ssm_v_heads * c.ssm_v_dim);
        let (qd, kvd) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
        put("token_embd.weight".into(), &[e, vocab], 0.0, 2.0);
        put("output_norm.weight".into(), &[e], 1.0, 0.4);
        put("output.weight".into(), &[e, vocab], 0.0, 1.0);
        for il in 0..c.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            put(n("attn_norm.weight"), &[e], 1.0, 0.4);
            put(n("post_attention_norm.weight"), &[e], 1.0, 0.4);
            if c.n_expert == 0 {
                put(n("ffn_gate.weight"), &[e, c.n_ff], 0.0, 0.6);
                put(n("ffn_up.weight"), &[e, c.n_ff], 0.0, 0.6);
                put(n("ffn_down.weight"), &[c.n_ff, e], 0.0, 0.6);
            } else {
                put(n("ffn_gate_inp.weight"), &[e, c.n_expert], 0.0, 1.0);
                put(
                    n("ffn_gate_exps.weight"),
                    &[e, c.n_ff_exp, c.n_expert],
                    0.0,
                    0.6,
                );
                put(
                    n("ffn_up_exps.weight"),
                    &[e, c.n_ff_exp, c.n_expert],
                    0.0,
                    0.6,
                );
                put(
                    n("ffn_down_exps.weight"),
                    &[c.n_ff_exp, e, c.n_expert],
                    0.0,
                    0.6,
                );
                put(n("ffn_gate_shexp.weight"), &[e, c.n_ff_shexp], 0.0, 0.6);
                put(n("ffn_up_shexp.weight"), &[e, c.n_ff_shexp], 0.0, 0.6);
                put(n("ffn_down_shexp.weight"), &[c.n_ff_shexp, e], 0.0, 0.6);
                put(n("ffn_gate_inp_shexp.weight"), &[e], 0.0, 0.6);
            }
            if c.is_recurrent(il) {
                if interleaved {
                    put(n("ssm_in.weight"), &[e, 2 * kd + 2 * vd], 0.0, 0.8);
                } else {
                    put(n("attn_qkv.weight"), &[e, 2 * kd + vd], 0.0, 0.8);
                    put(n("attn_gate.weight"), &[e, vd], 0.0, 0.8);
                }
                put(n("ssm_ba.weight"), &[e, 2 * c.ssm_v_heads], 0.0, 0.8);
                put(
                    n("ssm_conv1d.weight"),
                    &[c.conv_kernel, c.conv_dim()],
                    0.0,
                    1.0,
                );
                put(n("ssm_dt.bias"), &[c.ssm_v_heads], 0.0, 2.0);
                put(n("ssm_a"), &[c.ssm_v_heads], -0.6, 0.8);
                put(n("ssm_norm.weight"), &[c.ssm_v_dim], 1.0, 0.4);
                put(n("ssm_out.weight"), &[vd, e], 0.0, 0.6);
            } else {
                put(n("attn_q.weight"), &[e, 2 * qd], 0.0, 0.6);
                put(n("attn_k.weight"), &[e, kvd], 0.0, 0.6);
                put(n("attn_v.weight"), &[e, kvd], 0.0, 0.6);
                put(n("attn_output.weight"), &[qd, e], 0.0, 0.6);
                put(n("attn_q_norm.weight"), &[c.head_dim], 1.0, 0.4);
                put(n("attn_k_norm.weight"), &[c.head_dim], 1.0, 0.4);
            }
        }
        m
    }

    fn tiny_model(tensors: &HashMap<String, (Vec<u64>, Vec<u8>)>) -> Qwen3Next<'_> {
        tiny_model_with(tiny_config(), tensors)
    }

    fn tiny_model_with(
        cfg: Config,
        tensors: &HashMap<String, (Vec<u64>, Vec<u8>)>,
    ) -> Qwen3Next<'_> {
        Qwen3Next::build(cfg, |name| {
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

    /// The batched prefill (in two chunks, so the second continues from
    /// cached state) must match running the tokens one at a time, and
    /// decoding must continue identically from both states.
    #[test]
    fn test_prefill_matches_token_by_token() {
        for interleaved in [true, false] {
            let tensors = tiny_tensors(&tiny_config(), 50, interleaved);
            let model = tiny_model(&tensors);
            let prompt = [3u32, 17, 42, 8, 8, 25, 1, 49, 30];

            let mut a = model.new_state();
            let mut want = Vec::new();
            for (i, &t) in prompt.iter().enumerate() {
                if let Some(l) = model.forward(&mut a, t, i + 1 == prompt.len()).unwrap() {
                    want = l;
                }
            }
            let mut b = model.new_state();
            model.prefill(&mut b, &prompt[..4]).unwrap();
            let got = model.prefill(&mut b, &prompt[4..]).unwrap();
            assert_close(&got, &want);
            assert_eq!(a.pos, b.pos);

            for t in [11, 0, 33] {
                let la = model.forward(&mut a, t, true).unwrap().unwrap();
                let lb = model.forward(&mut b, t, true).unwrap().unwrap();
                assert_close(&lb, &la);
            }
        }
    }

    /// Continuing from a checkpoint must give what processing the whole
    /// prompt gives, and a checkpoint that isn't a prefix must be ignored.
    #[test]
    fn test_resume_from_checkpoint_matches_a_fresh_prompt() {
        let tensors = tiny_tensors(&tiny_config(), 50, true);
        let model = tiny_model(&tensors);
        let turn1 = [3u32, 17, 42, 8, 8];
        let turn2 = [3u32, 17, 42, 8, 8, 25, 1, 49, 30];

        let (_, want, reused) = model.resume(None, &turn2).unwrap();
        assert_eq!(reused, 0);

        let (state, logits, _) = model.resume(None, &turn1).unwrap();
        let cp = Checkpoint {
            tokens: turn1.to_vec(),
            state,
            logits: Some(logits.clone()),
        };
        let (mut a, got, reused) = model.resume(Some(cp.clone()), &turn2).unwrap();
        assert_eq!(reused, turn1.len());
        assert_close(&got, &want);
        assert_eq!(a.pos, turn2.len());

        // The same prompt again: nothing to process, the stored logits.
        let (_, same, reused) = model.resume(Some(cp.clone()), &turn1).unwrap();
        assert_eq!((reused, &same), (turn1.len(), &logits));
        // ...unless they are unknown, which needs a longer prompt.
        let no_logits = Checkpoint {
            logits: None,
            ..cp.clone()
        };
        let (_, again, reused) = model.resume(Some(no_logits), &turn1).unwrap();
        assert_eq!(reused, 0);
        assert_close(&again, &logits);

        // A different history is not continued.
        let other = [3u32, 17, 41, 8, 8, 25];
        let (mut b, l, reused) = model.resume(Some(cp), &other).unwrap();
        assert_eq!(reused, 0);
        let (_, fresh, _) = model.resume(None, &other).unwrap();
        assert_close(&l, &fresh);

        // Decoding goes on from the resumed state like from any other.
        let la = model.forward(&mut a, 11, true).unwrap().unwrap();
        let mut c = model.new_state();
        model.prefill(&mut c, &turn2).unwrap();
        let lc = model.forward(&mut c, 11, true).unwrap().unwrap();
        assert_close(&la, &lc);
        model.forward(&mut b, 11, false).unwrap();
    }

    fn checkpoint(tokens: &[u32], logits: bool) -> Checkpoint {
        Checkpoint {
            tokens: tokens.to_vec(),
            state: State {
                pos: tokens.len(),
                layers: vec![LayerState::Attention {
                    k: vec![0.0; 100],
                    v: vec![0.0; 100],
                    idx: IndexState::default(),
                }],
                ple: None,
                id: State::new_id(),
            },
            logits: logits.then(|| vec![0.0; 10]),
        }
    }

    #[test]
    fn test_checkpoint_cache_picks_the_longest_usable_prefix() {
        let mut cache = CheckpointCache::new(usize::MAX);
        cache.insert(checkpoint(&[1, 2], true));
        cache.insert(checkpoint(&[1, 2, 3, 4], false));
        cache.insert(checkpoint(&[9], true));
        assert_eq!(
            cache.take_best(&[1, 2, 3, 4, 5]).unwrap().tokens(),
            [1, 2, 3, 4]
        );
        assert_eq!(cache.len(), 2);
        // Equal length needs logits; [1, 2] has them.
        cache.insert(checkpoint(&[1, 2, 3, 4], false));
        assert_eq!(cache.take_best(&[1, 2, 3, 4]).unwrap().tokens(), [1, 2]);
        assert!(cache.take_best(&[7, 7]).is_none());
        assert!(cache.take_best(&[]).is_none());
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn test_checkpoint_cache_evicts_oldest_beyond_its_limit() {
        let one = checkpoint(&[1], true).bytes();
        let mut cache = CheckpointCache::new(2 * one + one / 2);
        cache.insert(checkpoint(&[1], true));
        cache.insert(checkpoint(&[2], true));
        cache.insert(checkpoint(&[1], true)); // replaces, now newest
        assert_eq!(cache.len(), 2);
        cache.insert(checkpoint(&[3], true));
        assert_eq!(cache.len(), 2);
        assert!(cache.take_best(&[2, 0]).is_none(), "oldest was dropped");
        assert!(cache.take_best(&[1, 0]).is_some());
        // A checkpoint bigger than the whole limit isn't kept.
        let mut small = CheckpointCache::new(one / 2);
        small.insert(checkpoint(&[1], true));
        assert!(small.is_empty());
    }

    /// Logits must actually depend on earlier tokens through both the
    /// recurrent and the attention layers (guards against a state that is
    /// silently never read).
    #[test]
    fn test_context_changes_the_prediction() {
        let tensors = tiny_tensors(&tiny_config(), 50, true);
        let model = tiny_model(&tensors);
        let mut a = model.new_state();
        let mut b = model.new_state();
        let la = model.prefill(&mut a, &[5, 9, 12]).unwrap();
        let lb = model.prefill(&mut b, &[40, 2, 12]).unwrap();
        let diff: f32 = la.iter().zip(&lb).map(|(x, y)| (x - y).abs()).sum();
        assert!(
            diff > 1e-3,
            "same last token, different context, same logits"
        );
    }

    /// A tiny qwen35: a dense feed-forward in every layer and tiled value
    /// heads.
    fn tiny_dense_config() -> Config {
        Config {
            arch: "qwen35".into(),
            n_ff: 20,
            n_expert: 0,
            n_expert_used: 0,
            n_ff_exp: 0,
            n_ff_shexp: 0,
            v_tiled: true,
            ..tiny_config()
        }
    }

    #[test]
    fn test_qwen35_prefill_matches_token_by_token() {
        let tensors = tiny_tensors(&tiny_dense_config(), 50, false);
        let model = tiny_model_with(tiny_dense_config(), &tensors);
        assert!(model.layers.iter().all(|l| matches!(l.ffn, Ffn::Dense(_))));
        let prompt = [3u32, 17, 42, 8, 8, 25, 1, 49, 30];

        let mut a = model.new_state();
        let mut want = Vec::new();
        for (i, &t) in prompt.iter().enumerate() {
            if let Some(l) = model.forward(&mut a, t, i + 1 == prompt.len()).unwrap() {
                want = l;
            }
        }
        let mut b = model.new_state();
        model.prefill(&mut b, &prompt[..4]).unwrap();
        let got = model.prefill(&mut b, &prompt[4..]).unwrap();
        assert_close(&got, &want);

        let mut c = model.new_state();
        let other = model.prefill(&mut c, &[40, 2, 30]).unwrap();
        let diff: f32 = other.iter().zip(&want).map(|(x, y)| (x - y).abs()).sum();
        assert!(
            diff > 1e-3,
            "same last token, different context, same logits"
        );
    }

    /// The dense feed-forward computes down(silu(gate·h) ⊙ up·h), for one
    /// input and for several at once.
    #[test]
    fn test_dense_ffn_matches_reference() {
        let c = tiny_dense_config();
        let tensors = tiny_tensors(&c, 50, false);
        let model = tiny_model_with(c.clone(), &tensors);
        let Ffn::Dense(d) = &model.layers[0].ffn else {
            panic!("layer 0 is not dense");
        };
        let w = |name: &str| -> Vec<f32> {
            let (_, data) = &tensors[name];
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect()
        };
        let (gate, up, down) = (
            w("blk.0.ffn_gate.weight"),
            w("blk.0.ffn_up.weight"),
            w("blk.0.ffn_down.weight"),
        );
        let (e, ff) = (c.n_embd, c.n_ff);
        let n = 3;
        let h: Vec<f32> = (0..n * e).map(|i| pseudo(i as u64, 99)).collect();
        let mut want = vec![0.0f32; n * e];
        for t in 0..n {
            let x = &h[t * e..][..e];
            let act: Vec<f32> = (0..ff)
                .map(|j| {
                    let g: f32 = (0..e).map(|i| gate[j * e + i] * x[i]).sum();
                    let u: f32 = (0..e).map(|i| up[j * e + i] * x[i]).sum();
                    g / (1.0 + (-g).exp()) * u
                })
                .collect();
            for o in 0..e {
                want[t * e + o] = (0..ff).map(|j| down[o * ff + j] * act[j]).sum();
            }
        }
        assert_close(&d.forward(&h, n).unwrap(), &want);
        assert_close(&d.forward(&h[e..2 * e], 1).unwrap(), &want[e..2 * e]);
    }

    /// With CUDA, `project` and the dense feed-forward run quantized
    /// matrices on the GPU; they must agree with the CPU products.
    #[cfg(feature = "cuda")]
    #[test]
    fn test_gpu_projections_match_cpu() {
        use crate::inference::qmatmul::random_quant_matrix;
        if crate::cuda::CudaGpu::global().is_none() {
            eprintln!("no CUDA device, skipping");
            return;
        }
        let (e, ff) = (256, 512);
        let mats: Vec<(Vec<u8>, GgmlType, usize, usize)> = vec![
            (
                random_quant_matrix(GgmlType::Q4K, 384, e, 1),
                GgmlType::Q4K,
                384,
                e,
            ),
            (
                random_quant_matrix(GgmlType::Q6K, 128, e, 2),
                GgmlType::Q6K,
                128,
                e,
            ),
            (
                random_quant_matrix(GgmlType::Q4K, ff, e, 3),
                GgmlType::Q4K,
                ff,
                e,
            ),
            (
                random_quant_matrix(GgmlType::Q4K, ff, e, 4),
                GgmlType::Q4K,
                ff,
                e,
            ),
            (
                random_quant_matrix(GgmlType::Q6K, e, ff, 5),
                GgmlType::Q6K,
                e,
                ff,
            ),
        ];
        let q: Vec<QMat> = mats
            .iter()
            .map(|(data, dtype, rows, cols)| QMat {
                data,
                dtype: *dtype,
                rows: *rows,
                cols: *cols,
            })
            .collect();
        let close = |got: &[f32], want: &[f32], what: &str| {
            assert_eq!(got.len(), want.len(), "{what}");
            let scale = want.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() <= 2e-3 * scale, "{what}: {g} vs {w}");
            }
        };
        for n in [1, 5] {
            let x: Vec<f32> = (0..n * e).map(|i| pseudo(i as u64, 7)).collect();
            let gpu = gpu_for(&q).expect("kernels for Q4_K and Q6_K");
            assert!(
                gpu.project_q(&[q[0].gpu()], &x, n).is_some(),
                "GPU declined"
            );
            let [g0, u0, d0] = [q[2], q[3], q[4]].map(QMat::gpu);
            assert!(gpu.ffn_q(&g0, &u0, &d0, &x, n).is_some(), "GPU declined");
            let got = project(true, &q[..2], &x, n).unwrap();
            let want = matmul_many(&[(q[0], &x, n), (q[1], &x, n)]).unwrap();
            for (g, w) in got.iter().zip(&want) {
                close(g, w, &format!("project, {n} tokens"));
            }
            let dense = Dense {
                gate: q[2],
                up: q[3],
                down: q[4],
                gpu: true,
            };
            let [g, u] = take2(matmul_many(&[(q[2], &x, n), (q[3], &x, n)]).unwrap());
            let want = matmul_many(&[(q[4], &swiglu(&g, &u), n)])
                .unwrap()
                .remove(0);
            close(
                &dense.forward(&x, n).unwrap(),
                &want,
                &format!("dense, {n} tokens"),
            );
        }
    }

    /// A tiny qwen4exp: 3 hyper-connection streams, separate b/a
    /// projections with tiled value heads, a sigmoid output gate, and PLE
    /// on layer 2.
    fn tiny_q4_config() -> Config {
        let hash = NgramHash {
            ngram: 3,
            heads_per_ngram: 2,
            eos: 2,
            multipliers: vec![40503, 2654435761, 97],
            offsets: vec![0, 7, 18, 31],
            vocab_sizes: vec![7, 11, 13, 17],
        };
        Config {
            arch: "qwen4exp".into(),
            hyper: Some((3, 5)),
            ple: Some((2, hash, 3)),
            v_tiled: true,
            sigmoid_out_gate: true,
            // Prompts of more than 4 tokens use the indexer's selection.
            indexer: Some(IndexerShape {
                n_head: 2,
                head_dim: 8,
                top_k: 4,
                block: 2,
            }),
            ..tiny_config()
        }
    }

    /// `tiny_tensors` reshaped into a qwen4exp GGUF: hyper-connection
    /// modules in place of the norms, split b/a, and the PLE tensors.
    type Tensors = HashMap<String, (Vec<u64>, Vec<u8>)>;

    fn tiny_q4_tensors(c: &Config, vocab: usize) -> Tensors {
        let mut m = tiny_tensors(c, vocab, false);
        let (count, rank) = c.hyper.unwrap();
        let (e, nv) = (c.n_embd, c.ssm_v_heads);
        let w = count * e;
        m.remove("output_norm.weight");
        fn put(
            m: &mut Tensors,
            seed: &mut u64,
            name: String,
            dims: &[usize],
            off: f32,
            scale: f32,
        ) {
            *seed += 1;
            let n: usize = dims.iter().product();
            let data = (0..n as u64)
                .flat_map(|i| (off + scale * pseudo(i, *seed)).to_le_bytes())
                .collect();
            m.insert(name, (dims.iter().map(|&d| d as u64).collect(), data));
        }
        let seed = &mut 1000;
        let hyper = |m: &mut Tensors, seed: &mut u64, prefix: &str, inject: bool| {
            put(m, seed, format!("{prefix}_norm.weight"), &[w], 1.0, 0.4);
            put(
                m,
                seed,
                format!("{prefix}_down.weight"),
                &[w, rank],
                0.0,
                1.0,
            );
            put(m, seed, format!("{prefix}_up.weight"), &[rank, w], 0.0, 2.0);
            if inject {
                put(
                    m,
                    seed,
                    format!("{prefix}_inject.weight"),
                    &[w, count],
                    0.0,
                    2.0,
                );
            }
        };
        hyper(&mut m, seed, "output_hc", false);
        for il in 0..c.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            m.remove(&n("attn_norm.weight"));
            m.remove(&n("post_attention_norm.weight"));
            hyper(&mut m, seed, &n("hc_attn"), true);
            hyper(&mut m, seed, &n("hc_ffn"), true);
            if c.is_recurrent(il) {
                m.remove(&n("ssm_ba.weight"));
                put(&mut m, seed, n("ssm_beta.weight"), &[e, nv], 0.0, 0.8);
                put(&mut m, seed, n("ssm_alpha.weight"), &[e, nv], 0.0, 0.8);
            } else if let Some(ix) = c.indexer {
                let qd = ix.n_head * ix.head_dim;
                put(&mut m, seed, n("indexer.q_proj.weight"), &[e, qd], 0.0, 1.0);
                put(
                    &mut m,
                    seed,
                    n("indexer.k_proj.weight"),
                    &[e, ix.head_dim],
                    0.0,
                    1.0,
                );
                put(
                    &mut m,
                    seed,
                    n("indexer.q_norm.weight"),
                    &[ix.head_dim],
                    1.0,
                    0.4,
                );
                put(
                    &mut m,
                    seed,
                    n("indexer.k_norm.weight"),
                    &[ix.head_dim],
                    1.0,
                    0.4,
                );
            }
        }
        let (layer, hash, kernel) = c.ple.clone().unwrap();
        let hd = e / hash.n_heads();
        let rows = (hash.offsets[3] + hash.vocab_sizes[3]) as usize;
        let n = |s: &str| format!("blk.{layer}.{s}");
        put(
            &mut m,
            seed,
            "per_layer_token_embd.weight".into(),
            &[hd, rows],
            0.0,
            2.0,
        );
        put(&mut m, seed, n("ple_key.weight"), &[e, w], 0.0, 1.0);
        put(&mut m, seed, n("ple_value.weight"), &[e, e], 0.0, 1.0);
        put(&mut m, seed, n("ple_norm_key.weight"), &[w], 1.0, 0.4);
        put(&mut m, seed, n("ple_norm_query.weight"), &[w], 1.0, 0.4);
        put(&mut m, seed, n("ple_norm_conv.weight"), &[w], 1.0, 0.4);
        put(&mut m, seed, n("ple_conv1d.weight"), &[kernel, w], 0.0, 1.0);
        m
    }

    /// The qwen4exp extensions keep the batched prefill, the checkpoints and
    /// token-by-token decoding in agreement; the n-gram embeddings and the
    /// PLE conv carry their history across prefill chunks.
    #[test]
    fn test_qwen4exp_prefill_matches_token_by_token() {
        let cfg = tiny_q4_config();
        let tensors = tiny_q4_tensors(&cfg, 50);
        let model = tiny_model_with(cfg, &tensors);
        // Token 2 is EOS for the n-gram hash.
        let prompt = [3u32, 17, 42, 2, 8, 25, 1, 49, 30, 2, 2, 7];

        let mut a = model.new_state();
        let mut want = Vec::new();
        for (i, &t) in prompt.iter().enumerate() {
            if let Some(l) = model.forward(&mut a, t, i + 1 == prompt.len()).unwrap() {
                want = l;
            }
        }
        for split in [1, 4, 5, 11] {
            let mut b = model.new_state();
            model.prefill(&mut b, &prompt[..split]).unwrap();
            let got = model.prefill(&mut b, &prompt[split..]).unwrap();
            assert_close(&got, &want);
            for t in [11, 0, 33] {
                let la = model.forward(&mut a.clone(), t, true).unwrap().unwrap();
                let lb = model.forward(&mut b, t, true).unwrap().unwrap();
                assert_close(&lb, &la);
                model.forward(&mut a, t, false).unwrap();
            }
            a = model.new_state();
            model.prefill(&mut a, &prompt).unwrap();
        }
    }

    /// Each qwen4exp addition must actually reach the output: the n-gram
    /// context, the PLE conv over older tokens, and the hyper-connection
    /// streams.
    #[test]
    fn test_qwen4exp_context_changes_the_prediction() {
        let cfg = tiny_q4_config();
        let tensors = tiny_q4_tensors(&cfg, 50);
        let model = tiny_model_with(cfg, &tensors);
        let logits = |toks: &[u32]| {
            let mut s = model.new_state();
            model.prefill(&mut s, toks).unwrap()
        };
        let differ =
            |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() > 1e-3;
        assert!(differ(&logits(&[5, 9, 12]), &logits(&[40, 2, 12])));
        assert!(differ(&logits(&[5, 1, 9, 12]), &logits(&[6, 1, 9, 12])));
        let s = model.new_state();
        assert!(s.ple.is_some() && s.bytes() > 0);
    }

    /// Up to `top_k` tokens of context QSA is dense attention, to the bit;
    /// beyond it the indexer's selection changes the result.
    #[test]
    fn test_qwen4exp_sparse_attention_is_dense_within_its_budget() {
        let cfg = tiny_q4_config();
        let tensors = tiny_q4_tensors(&cfg, 50);
        let shape = cfg.indexer.unwrap();
        let sparse = tiny_model_with(cfg.clone(), &tensors);
        let dense = tiny_model_with(
            Config {
                indexer: None,
                ..cfg.clone()
            },
            &tensors,
        );
        let wide = tiny_model_with(
            Config {
                indexer: Some(IndexerShape { top_k: 12, ..shape }),
                ..cfg
            },
            &tensors,
        );
        let logits = |m: &Qwen3Next, toks: &[u32]| {
            let mut s = m.new_state();
            m.prefill(&mut s, toks).unwrap()
        };
        let short = [3u32, 17, 42, 8, 25];
        assert_eq!(logits(&sparse, &short), logits(&dense, &short));
        let long = [3u32, 17, 42, 8, 25, 1, 49, 30, 11, 7, 5, 19];
        assert_eq!(logits(&wide, &long), logits(&dense, &long));
        let diff: f32 = logits(&sparse, &long)
            .iter()
            .zip(logits(&dense, &long))
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff > 1e-4, "the selection made no difference");
    }

    #[test]
    fn test_deinterleave_qkvz_layout() {
        // 2 groups, dk = 2, vg = 3: group g = [q q k k v v v z z z]
        let m: Vec<f32> = (0..20).map(|i| i as f32).collect();
        let (qkv, z) = deinterleave_qkvz(&m, 2, 2, 3);
        assert_eq!(
            qkv,
            [0., 1., 10., 11., 2., 3., 12., 13., 4., 5., 6., 14., 15., 16.]
        );
        assert_eq!(z, [7., 8., 9., 17., 18., 19.]);
    }

    #[test]
    fn test_causal_conv_step_matches_full_convolution() {
        // 2 channels, kernel 3; feed 4 steps and compare with the direct sum.
        let w = [0.5, -1.0, 2.0, 1.0, 0.25, -0.5];
        let xs = [[1.0, 2.0], [3.0, -1.0], [0.5, 0.5], [-2.0, 4.0]];
        let mut state = vec![0.0; 2 * 2];
        for (t, x) in xs.iter().enumerate() {
            let got = causal_conv_step(x, &mut state, &w, 3);
            for ch in 0..2 {
                let mut acc = 0.0;
                for j in 0..3 {
                    // input at time t - 2 + j, zero before the start
                    let ti = t as isize - 2 + j as isize;
                    if ti >= 0 {
                        acc += w[ch * 3 + j] * xs[ti as usize][ch];
                    }
                }
                assert!((got[ch] - silu(acc)).abs() < 1e-6, "t={t} ch={ch}");
            }
        }
    }

    /// The fused step must equal the textbook update
    /// S ← S·decay;  S ← S + k ⊗ ((v − Sᵀk)·β);  o = Sᵀq.
    #[test]
    fn test_delta_rule_step_matches_reference() {
        let (dk, dv) = (3, 2);
        let mut s: Vec<f32> = (0..dk * dv).map(|i| 0.1 * i as f32 - 0.2).collect();
        let s0 = s.clone();
        let (q, k, v) = ([0.3, -0.5, 0.8], [0.6, 0.1, -0.7], [1.5, -0.5]);
        let (decay, beta) = (0.9, 0.4);
        let mut out = vec![0.0; dv];
        delta_rule_step(&mut s, &q, &k, &v, decay, beta, &mut out);

        let mut r: Vec<f32> = s0.iter().map(|x| x * decay).collect();
        let kv: Vec<f32> = (0..dv)
            .map(|j| (0..dk).map(|i| r[i * dv + j] * k[i]).sum())
            .collect();
        for i in 0..dk {
            for j in 0..dv {
                r[i * dv + j] += k[i] * (v[j] - kv[j]) * beta;
            }
        }
        let o: Vec<f32> = (0..dv)
            .map(|j| (0..dk).map(|i| r[i * dv + j] * q[i]).sum())
            .collect();
        for (a, b) in s.iter().zip(&r).chain(out.iter().zip(&o)) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn test_rope_neox_rotates_only_leading_dims() {
        let mut x: Vec<f32> = (0..8).map(|i| i as f32 + 1.0).collect();
        let orig = x.clone();
        rope_neox(&mut x, 4, 0, 10000.0);
        assert_eq!(x, orig, "position 0 is the identity");
        rope_neox(&mut x, 4, 7, 10000.0);
        assert_eq!(&x[4..], &orig[4..], "dims past rope_dims untouched");
        // Pairs (0,2) and (1,3) keep their length.
        for (i, j) in [(0, 2), (1, 3)] {
            let before = orig[i].hypot(orig[j]);
            assert!((x[i].hypot(x[j]) - before).abs() < 1e-5);
        }
        // Pair 0 rotates by exactly pos radians (frequency 1).
        let angle = x[2].atan2(x[0]) - orig[2].atan2(orig[0]);
        let wrapped = (angle - 7.0).rem_euclid(std::f32::consts::TAU);
        assert!(wrapped < 1e-4 || wrapped > std::f32::consts::TAU - 1e-4);
    }
}
