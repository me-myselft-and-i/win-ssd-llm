//! NVIDIA CUDA backend (discrete GPUs on Windows and Linux).
//!
//! Built only with `--features cuda`. The CUDA driver and NVRTC are loaded at
//! runtime, so the binary builds without the CUDA Toolkit and still runs (on
//! the CPU) on machines without an NVIDIA GPU.
//!
//! What runs on the GPU: the large matrix-vector products that dominate decode
//! time (Q/K/V, attention output and SwiGLU FFN projections, and the
//! vocabulary projection). A model's first layers, as many as fit in VRAM (or
//! the `--gpu-layers` limit), run there; the rest run on the CPU. For a dense
//! model a decoded token goes through all of its GPU layers in one round trip
//! ([`CudaGpu::decode_token`]), with norms, RoPE and attention there too over
//! a VRAM copy of the KV cache.
//!
//! Weights live in VRAM in a budgeted cache (see `cache.rs`): either as fp16
//! (the `*_f32` entry points, given decoded weights), or in their original
//! GGUF block layout (the [`QMatrix`] entry points), which for a 4-bit model
//! takes about a quarter of the space. Every entry point returns `None` when
//! the GPU can't (or shouldn't) do the work, and the caller falls back to the
//! existing CPU path.
//!
//! With several GPUs, the layers go on the one with the most free VRAM until
//! it is full, then on the next (see `placement.rs`). Every GPU has its own
//! context, kernels and weight cache ([`CudaGpu::all`]).
//!
//! Environment variables:
//! - `SSD_LLM_NO_CUDA=1`      disable the backend
//! - `SSD_LLM_CUDA_DEVICE=N[,N…]` the GPUs to use, in this order (default:
//!   all, the one with the most free VRAM first). Naming a GPU twice treats
//!   it as two, which is how the split is tested on one GPU.
//! - `SSD_LLM_CUDA_VRAM_MB=N[,N…]` weight-cache budget of each GPU (default:
//!   free VRAM − 1 GiB); the last number also applies to any GPUs after it
//! - `SSD_LLM_GPU_LAYERS=N`   run at most the first N layers on the GPU (the
//!   `--gpu-layers` option overrides it)
//! - `SSD_LLM_GPU_BATCH=N`    batches of at least N tokens (default 32) run
//!   the CPU layers' projections on the GPU too, uploading their weights for
//!   the call; 0 turns this off

pub mod cache;
pub mod placement;

use crate::model::gguf::GgmlType;
use std::sync::OnceLock;

static GPU_LAYER_LIMIT: OnceLock<usize> = OnceLock::new();

/// Run at most the first `n` layers of a model on the GPU (`--gpu-layers`).
/// Only the first call has an effect.
pub fn set_gpu_layer_limit(n: usize) {
    let _ = GPU_LAYER_LIMIT.set(n);
}

/// The most leading layers to run on the GPU: `--gpu-layers`, else
/// `SSD_LLM_GPU_LAYERS`, else no limit (`None`: as many as fit).
pub fn gpu_layer_limit() -> Option<usize> {
    GPU_LAYER_LIMIT.get().copied().or_else(|| {
        std::env::var("SSD_LLM_GPU_LAYERS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    })
}

/// A weight matrix exactly as stored in a GGUF file (usually quantized):
/// `rows` outputs × `cols` inputs, rows stored one after another.
#[derive(Clone, Copy, Debug)]
pub struct QMatrix<'a> {
    pub data: &'a [u8],
    pub dtype: GgmlType,
    pub rows: usize,
    pub cols: usize,
}

impl QMatrix<'_> {
    /// Whether `data` holds exactly `rows` rows of `cols` elements.
    pub fn is_well_formed(&self) -> bool {
        let bs = self.dtype.block_size();
        self.rows > 0
            && self.cols > 0
            && bs > 0
            && self.cols.is_multiple_of(bs)
            && crate::model::dequant::row_bytes(self.dtype, self.cols).checked_mul(self.rows)
                == Some(self.data.len())
    }
}

/// One dense Llama-style layer, as stored in the GGUF file, for
/// [`CudaGpu::decode_token`].
#[derive(Clone, Copy, Debug)]
pub struct DecodeLayer<'a> {
    pub q: QMatrix<'a>,
    pub k: QMatrix<'a>,
    pub v: QMatrix<'a>,
    pub o: QMatrix<'a>,
    pub gate: QMatrix<'a>,
    pub up: QMatrix<'a>,
    pub down: QMatrix<'a>,
    /// RMSNorm weights: F32 tensors of one row of `n_embd`.
    pub attn_norm: QMatrix<'a>,
    pub ffn_norm: QMatrix<'a>,
}

impl DecodeLayer<'_> {
    /// Whether the shapes fit a layer with these dimensions.
    pub fn fits(&self, n_embd: usize, q_dim: usize, kv_dim: usize) -> bool {
        let n_ff = self.gate.rows;
        let dims = [
            (self.q, q_dim, n_embd),
            (self.k, kv_dim, n_embd),
            (self.v, kv_dim, n_embd),
            (self.o, n_embd, q_dim),
            (self.gate, n_ff, n_embd),
            (self.up, n_ff, n_embd),
            (self.down, n_embd, n_ff),
            (self.attn_norm, 1, n_embd),
            (self.ffn_norm, 1, n_embd),
        ];
        dims.iter()
            .all(|(m, r, c)| (m.rows, m.cols) == (*r, *c) && m.is_well_formed())
            && [self.attn_norm, self.ffn_norm]
                .iter()
                .all(|m| m.dtype == GgmlType::F32)
    }
}

/// A Llama-style model's output head, for [`CudaGpu::decode_with_head`]:
/// the final RMSNorm (an F32 tensor of one row of `n_embd`) and the
/// vocabulary projection.
#[derive(Clone, Copy, Debug)]
pub struct DecodeHead<'a> {
    pub norm: QMatrix<'a>,
    pub output: QMatrix<'a>,
    pub eps: f32,
}

impl DecodeHead<'_> {
    /// Whether the shapes fit a model with `n_embd` dimensions.
    pub fn fits(&self, n_embd: usize) -> bool {
        (self.norm.rows, self.norm.cols) == (1, n_embd)
            && self.norm.dtype == GgmlType::F32
            && self.norm.is_well_formed()
            && self.output.cols == n_embd
            && self.output.is_well_formed()
    }
}

/// The attention settings [`CudaGpu::decode_token`] needs.
#[derive(Clone, Copy, Debug)]
pub struct DecodeShape {
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub eps: f32,
}

/// One Gemma 4 layer, as stored in the GGUF file, for
/// [`CudaGpu::gemma4_decode`]. Norm weights are F32 tensors of one row.
#[derive(Clone, Copy, Debug)]
pub struct Gemma4Layer<'a> {
    pub attn_norm: QMatrix<'a>,
    pub q: QMatrix<'a>,
    pub q_norm: QMatrix<'a>,
    /// On a layer with its own cache: the key and value projections (the
    /// key matrix again when the values are the keys) and the key norm.
    pub kv: Option<[QMatrix<'a>; 3]>,
    pub o: QMatrix<'a>,
    pub post_attn_norm: QMatrix<'a>,
    pub ffn_norm: QMatrix<'a>,
    pub gate: QMatrix<'a>,
    pub up: QMatrix<'a>,
    pub down: QMatrix<'a>,
    pub post_ffn_norm: QMatrix<'a>,
    /// The per-layer embedding's input gate, projection and norm.
    pub ple: Option<[QMatrix<'a>; 3]>,
    pub out_scale: f32,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// Sliding-window attention (its cache is a ring of `window` rows).
    pub swa: bool,
    /// The layer whose cache it attends to (itself, if it has one).
    pub kv_source: usize,
}

/// A whole Gemma 4 model for [`CudaGpu::gemma4_decode`].
#[derive(Clone, Debug)]
pub struct Gemma4Weights<'a> {
    pub layers: Vec<Gemma4Layer<'a>>,
    pub output_norm: QMatrix<'a>,
    pub output: QMatrix<'a>,
    /// The projection of the embedding to the per-layer inputs, and its
    /// norm (one row of `n_embd_per_layer`).
    pub ple: Option<[QMatrix<'a>; 2]>,
    pub n_embd: usize,
    pub n_embd_per_layer: usize,
    pub eps: f32,
    pub window: usize,
    /// RoPE frequency of each rotated pair: full and sliding-window layers.
    pub freqs: Vec<f64>,
    pub freqs_swa: Vec<f64>,
    pub softcap: Option<f32>,
}

/// Whether the GPU multiplies matrices of this type in their GGUF block
/// layout (`matvec_<fmt>`/`matmul_<fmt>` in `kernels.cu`). Matrices of
/// other types would be converted to fp16, which changes their values.
pub fn has_quant_kernel(dtype: GgmlType) -> bool {
    matches!(
        dtype,
        GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
    )
}

/// The GPU a layer (or another part of a model) is planned on; `None` for the
/// CPU.
pub type GpuSlot = Option<&'static CudaGpu>;

/// Make the matrices in `ms` resident together on the first GPU they fit on.
pub fn place(ms: &[QMatrix]) -> GpuSlot {
    CudaGpu::all().iter().find(|g| g.ensure_resident(ms))
}

/// The fewest tokens of a batch that run the projections of a layer kept on
/// the CPU on the GPU anyway (see [`gpu_for_batch`]), unless
/// `SSD_LLM_GPU_BATCH` says otherwise. llama.cpp uses the same number.
const GPU_BATCH_MIN: usize = 32;

/// The GPU to multiply `ms`, which are not kept in VRAM, with a batch of
/// `n_tok` tokens on, uploading them for that call only. For a large batch
/// the GPU saves far more time than the copy takes: a 274 MB layer of a
/// 30B model takes the CPU over a second for 178 tokens. `None` (use the
/// CPU) for small batches, matrices without a GPU kernel, or `--gpu-layers
/// 0`.
pub fn gpu_for_batch(ms: &[QMatrix], n_tok: usize) -> GpuSlot {
    let on = gpu_batch_min().is_some_and(|min| n_tok >= min);
    if !on || !ms.iter().all(|m| has_quant_kernel(m.dtype)) {
        return None;
    }
    CudaGpu::all().first()
}

/// The GPU for the causal attention of a prompt of `n_tok` tokens
/// ([`CudaGpu::attention_prefill`]): the first one, for batches as large as
/// [`gpu_for_batch`] takes.
pub fn gpu_for_attention(n_tok: usize) -> GpuSlot {
    if !gpu_batch_min().is_some_and(|min| n_tok >= min) {
        return None;
    }
    CudaGpu::all().first()
}

/// The shape of a prompt's causal attention on the GPU
/// ([`CudaGpu::attention_prefill`]).
#[derive(Clone, Copy, Debug)]
pub struct PrefillAttn {
    pub n_head: usize,
    pub n_head_kv: usize,
    /// A multiple of 32, at most 256.
    pub head_dim: usize,
    /// The row of K and V the first query token sits at.
    pub q0: usize,
    /// How many positions a query sees, itself included; 0 for all of them.
    pub window: usize,
    pub scale: f32,
}

/// One Muse Glimmer layer for [`CudaGpu::muse_layer`]: gated attention and
/// a SwiGLU feed-forward, each between an input norm and a post-norm.
#[derive(Clone, Copy, Debug)]
pub struct MuseLayer<'a, 'w> {
    pub attn_norm: &'w [f32],
    /// The query, key and value projections (one fused matrix of q_dim + 2
    /// kv_dim rows, or three), then the attention gate's (q_dim rows).
    pub proj: &'w [QMatrix<'a>],
    pub q_norm: &'w [f32],
    pub k_norm: &'w [f32],
    pub wo: QMatrix<'a>,
    pub attn_post_norm: &'w [f32],
    pub ffn_norm: &'w [f32],
    /// Gate, up and down.
    pub ffn: [QMatrix<'a>; 3],
    pub ffn_post_norm: &'w [f32],
    /// The heads, the cache row of the first token and the window.
    pub attn: PrefillAttn,
    pub eps: f32,
    /// Of the two post-norms.
    pub post_eps: f32,
    /// Whether the matrices are kept in VRAM; else they are uploaded for
    /// the call.
    pub resident: bool,
}

/// The fewest tokens of a batch for [`gpu_for_batch`]; `None` if it is off
/// (`SSD_LLM_GPU_BATCH=0`, or `--gpu-layers 0`).
pub fn gpu_batch_min() -> Option<usize> {
    static MIN: OnceLock<usize> = OnceLock::new();
    let min = *MIN.get_or_init(|| {
        std::env::var("SSD_LLM_GPU_BATCH")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(GPU_BATCH_MIN)
    });
    Some(min).filter(|&m| m > 0 && gpu_layer_limit() != Some(0))
}

/// VRAM a large batch needs beside the weight cache to run a layer kept on
/// the CPU (see [`gpu_for_batch`]), whose matrices are `ms`: all of them
/// (a whole Muse Glimmer layer runs in one call, [`CudaGpu::muse_layer`]),
/// the activations of 512 tokens, the residual of a 2048-token prompt
/// chunk, and a margin for the desktop's own use of the GPU.
pub fn batch_room(ms: &[QMatrix]) -> usize {
    let weights: usize = ms.iter().map(|m| m.data.len()).sum();
    let rows = ms.iter().map(|m| m.rows.max(m.cols)).max().unwrap_or(0);
    let n_embd = ms.iter().map(|m| m.rows.min(m.cols)).max().unwrap_or(0);
    // gate and up outputs, their int8 copy, the input and the output.
    let activations = 512 * 4 * 4 * rows + 2048 * 4 * n_embd;
    weights + activations + (128 << 20)
}

/// Matrices smaller than this many elements stay on the CPU.
#[allow(dead_code)]
pub const MIN_GPU_ELEMENTS: usize = 1 << 16;

#[cfg(feature = "cuda")]
mod backend;
#[cfg(feature = "cuda")]
pub use backend::{CudaGpu, Gemma4Kv, GpuKv};

/// Without CUDA there is no copy of the KV cache to keep.
#[cfg(not(feature = "cuda"))]
#[derive(Default)]
pub struct GpuKv;

/// Without CUDA there is no copy of a Gemma 4 cache to keep.
#[cfg(not(feature = "cuda"))]
#[derive(Default)]
pub struct Gemma4Kv;

#[cfg(not(feature = "cuda"))]
impl Gemma4Kv {
    /// The state whose caches it holds: none without CUDA.
    pub fn state_id(&self) -> u64 {
        0
    }
}

#[cfg(not(feature = "cuda"))]
mod stub {
    /// Placeholder when built without the `cuda` feature: never available.
    pub struct CudaGpu {
        _private: (),
    }

    #[allow(dead_code)]
    impl CudaGpu {
        pub fn global() -> Option<&'static CudaGpu> {
            None
        }
        pub fn all() -> &'static [CudaGpu] {
            &[]
        }
        pub fn index(&self) -> usize {
            unreachable!()
        }
        pub fn name(&self) -> &str {
            unreachable!()
        }
        pub fn init_error() -> Option<String> {
            Some("built without the `cuda` feature".into())
        }
        pub fn description(&self) -> String {
            unreachable!()
        }
        pub fn matvec_f32(&self, _: &[f32], _: &[f32], _: usize, _: usize) -> Option<Vec<f32>> {
            None
        }
        #[allow(clippy::too_many_arguments, clippy::type_complexity)]
        pub fn qkv_f32(
            &self,
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: usize,
            _: usize,
            _: usize,
        ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            None
        }
        pub fn matmul_f32(
            &self,
            _: &[f32],
            _: &[f32],
            _: usize,
            _: usize,
            _: usize,
        ) -> Option<Vec<f32>> {
            None
        }
        pub fn feed_forward_batched_f32(
            &self,
            _: &[f32],
            _: usize,
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: usize,
        ) -> Option<Vec<f32>> {
            None
        }
        pub fn feed_forward_f32(
            &self,
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: usize,
        ) -> Option<Vec<f32>> {
            None
        }
        pub fn ensure_resident(&self, _: &[super::QMatrix]) -> bool {
            false
        }
        pub fn keep_free(&self, _: usize) {}
        pub fn attention_prefill(
            &self,
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: usize,
            _: &super::PrefillAttn,
        ) -> Option<Vec<f32>> {
            None
        }
        pub fn muse_layer(
            &self,
            _: &super::MuseLayer,
            _: Option<&[f32]>,
            _: usize,
            _: (&[f32], &[f32]),
            _: Option<&[f32]>,
        ) -> Option<(Vec<f32>, Vec<f32>)> {
            None
        }
        pub fn take_residual(&self, _: std::ops::Range<usize>, _: usize) -> Option<Vec<f32>> {
            None
        }
        pub fn drop_residual(&self) {}
        pub fn project_q(
            &self,
            _: &[super::QMatrix],
            _: &[f32],
            _: usize,
        ) -> Option<Vec<Vec<f32>>> {
            None
        }
        pub fn ffn_q(
            &self,
            _: &super::QMatrix,
            _: &super::QMatrix,
            _: &super::QMatrix,
            _: &[f32],
            _: usize,
        ) -> Option<Vec<f32>> {
            None
        }
        pub fn project_q_once(
            &self,
            _: &[super::QMatrix],
            _: &[f32],
            _: usize,
        ) -> Option<Vec<Vec<f32>>> {
            None
        }
        pub fn ffn_q_once(
            &self,
            _: &super::QMatrix,
            _: &super::QMatrix,
            _: &super::QMatrix,
            _: &[f32],
            _: usize,
        ) -> Option<Vec<f32>> {
            None
        }
        #[allow(clippy::too_many_arguments)]
        pub fn out_ffn_q(
            &self,
            _: &super::QMatrix,
            _: &super::QMatrix,
            _: &super::QMatrix,
            _: &super::QMatrix,
            _: &[f32],
            _: f32,
            _: &[f32],
            _: &mut [f32],
            _: usize,
        ) -> bool {
            false
        }
        pub fn cache_room(&self) -> usize {
            0
        }
        pub fn is_resident(&self, _: &[super::QMatrix]) -> bool {
            false
        }
        pub fn evict(&self, _: &[super::QMatrix]) {}
        pub fn experts_q(&self, _: &[[super::QMatrix; 3]], _: &[f32]) -> Option<Vec<Vec<f32>>> {
            None
        }
        pub fn decode_token(
            &self,
            _: &[super::DecodeLayer],
            _: &super::DecodeShape,
            _: usize,
            _: &mut crate::inference::kv_cache::KvCache,
            _: &mut [f32],
            _: usize,
        ) -> bool {
            false
        }
        #[allow(clippy::too_many_arguments)]
        pub fn decode_tokens(
            &self,
            _: &[super::DecodeLayer],
            _: &super::DecodeShape,
            _: usize,
            _: &mut crate::inference::kv_cache::KvCache,
            _: &mut [f32],
            _: usize,
            _: usize,
        ) -> bool {
            false
        }
        #[allow(clippy::too_many_arguments)]
        pub fn decode_with_head(
            &self,
            _: &[super::DecodeLayer],
            _: &super::DecodeShape,
            _: usize,
            _: &mut crate::inference::kv_cache::KvCache,
            _: &mut [f32],
            _: usize,
            _: usize,
            _: &super::DecodeHead,
        ) -> Option<Option<Vec<f32>>> {
            None
        }
        #[allow(clippy::too_many_arguments)]
        pub fn gemma4_decode(
            &self,
            _: &super::Gemma4Weights,
            _: &mut super::Gemma4Kv,
            _: u64,
            _: &mut [(&mut Vec<f32>, &mut Vec<f32>)],
            _: &[f32],
            _: &[f32],
            _: usize,
            _: bool,
        ) -> Option<Option<Vec<f32>>> {
            None
        }
    }
}
#[cfg(not(feature = "cuda"))]
pub use stub::CudaGpu;
