//! cudarc-based implementation of the CUDA backend (feature `cuda`).

use super::cache::{weight_key, WeightCache, WeightKey};
use super::{DecodeHead, DecodeLayer, DecodeShape, PrefillAttn, QMatrix, MIN_GPU_ELEMENTS};
use crate::inference::kv_cache::{KvCache, LayerKvCache};
use crate::inference::qmatmul::random_quant_matrix;
use crate::model::gguf::GgmlType;
use cudarc::driver::sys::{CUdevice_attribute, CUgraphInstantiate_flags, CUstreamCaptureMode};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaGraph, CudaModule, CudaSlice, CudaStream, CudaView,
    CudaViewMut, DevicePtr, DeviceRepr, DriverError, LaunchConfig, PinnedHostSlice, PushKernelArg,
};
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
use std::collections::HashSet;
use std::sync::{Arc, Mutex, OnceLock};

#[path = "gemma4_gpu.rs"]
mod gemma4_gpu;
#[path = "layer_gpu.rs"]
mod layer_gpu;
use gemma4_gpu::Gemma4Kernels;
pub use gemma4_gpu::Gemma4Kv;
use layer_gpu::LayerKernels;
use tracing::warn;

const KERNELS: &str = include_str!("kernels.cu");
const THREADS_PER_BLOCK: u32 = 256;
const ROWS_PER_BLOCK: usize = (THREADS_PER_BLOCK / 32) as usize;
/// VRAM left free for activations, the display and other applications.
const VRAM_RESERVE: usize = 1 << 30;
/// Must match TOK_TILE in kernels.cu.
const TOK_TILE: usize = 16;
/// Prompt tokens per batched launch; bounds the activation buffers in VRAM.
const TOKEN_CHUNK: usize = 256;
/// fp16 elements per pinned staging buffer (32 MiB).
const STAGING_ELEMS: usize = 16 << 20;
/// Smallest f32 magnitude that rounds to infinity in fp16.
const F16_OVERFLOW: f32 = 65520.0;

/// Whether the `mmq*_` kernels would multiply one of `ws`, so their input
/// is worth quantizing once for all of them.
fn uses_q8<const K: usize>(ws: [&DevWeight; K]) -> bool {
    ws.iter().any(|w| matches!(w, DevWeight::Quant { .. }))
}
/// Weights per superblock of the quantized kernels; in_dim must be a multiple.
const QK_SUPER: usize = 256;
/// The VRAM copy of the KV cache grows in steps of this many positions.
const KV_CHUNK: usize = 256;
/// VRAM left free when sizing the KV copy, for the driver and scratch.
const KV_HEADROOM: usize = 256 << 20;

/// Quantized formats with GPU kernels, in the order of `QUANT_KERNELS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QFmt {
    Q4_0,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Q5_0,
}

/// Most matrices in one grouped matvec launch (`GROUP_MAX` in kernels.cu).
const GROUP_MAX: usize = 16;

/// `GroupPtrs` in kernels.cu: the device addresses of a grouped matvec's
/// weight matrices, passed to the kernel by value.
#[repr(C)]
#[derive(Clone, Copy)]
struct GroupPtrs([u64; GROUP_MAX]);

// SAFETY: plain old data with the same layout as the CUDA struct (16
// pointers, 8 bytes each).
unsafe impl DeviceRepr for GroupPtrs {}

/// Kernel name suffixes, indexed by `QFmt as usize`.
const QFMT_NAMES: [&str; 6] = ["q4_0", "q8_0", "q4_k", "q5_k", "q6_k", "q5_0"];

impl QFmt {
    /// Output rows each warp of the single-token kernels (`matvec_*`,
    /// `gmatvec_*`) computes: Q4K_ROWS in kernels.cu for Q4_K, else one.
    fn rows_per_warp(self) -> usize {
        match self {
            Self::Q4K => 2,
            _ => 1,
        }
    }

    /// Output rows each warp of the `mmq*_` kernels computes: the ROWS
    /// argument of `QUANT_KERNELS` in kernels.cu.
    fn mmq_rows(self, tile: usize) -> usize {
        match (self, tile) {
            (Self::Q6K, _) | (Self::Q4K, 1) => 1,
            (Self::Q4K, 2 | 4) => 2,
            (Self::Q4K | Self::Q5K, 2..) => 4,
            _ => 2,
        }
    }

    /// What a row's length must be a multiple of for the kernels: whole
    /// blocks for the 32-weight formats (the kernels handle a partial last
    /// superblock), whole superblocks for the others.
    fn row_multiple(self) -> usize {
        match self {
            Self::Q4_0 | Self::Q5_0 | Self::Q8_0 => 32,
            _ => QK_SUPER,
        }
    }

    fn of(dtype: GgmlType) -> Option<Self> {
        Some(match dtype {
            GgmlType::Q4_0 => Self::Q4_0,
            GgmlType::Q8_0 => Self::Q8_0,
            GgmlType::Q4K => Self::Q4K,
            GgmlType::Q5K => Self::Q5K,
            GgmlType::Q6K => Self::Q6K,
            GgmlType::Q5_0 => Self::Q5_0,
            _ => return None,
        })
    }
}

/// The kernels of one quantized format (`QUANT_KERNELS` in kernels.cu).
struct QKernels {
    /// One token with float inputs, for the Gemma 4 decode
    /// ([`Inner::launch_w_float`]).
    matvec: CudaFunction,
    /// One token through several matrices of the same shape.
    gmatvec: CudaFunction,
    /// Integer kernels, for tiles of 1, 2, 4 and 8 tokens.
    mmq: [CudaFunction; 4],
    /// The tensor-core integer kernel (`mmqtc_*`), for prompts; `None`
    /// before compute capability 8.0 or with `SSD_LLM_TENSOR_CORES=0`.
    tc: Option<CudaFunction>,
}

/// Tokens from which a quantized matmul uses the tensor-core kernel. Fewer
/// tokens keep the `mmq*_` kernels, whose results for a token don't depend
/// on how many tokens are in the call, so drafts are checked with the
/// numbers plain decoding computes.
const TC_MIN_TOKENS: usize = 64;
/// Rows and tokens of a tensor-core block (`TC_BM`, `TC_BN` in kernels.cu).
const TC_TILE: usize = 64;
/// Threads of a tensor-core block (`TC_THREADS` in kernels.cu).
const TC_THREADS: u32 = 128;

/// Whether the tensor-core kernels may be used on a GPU of compute
/// capability `cc`: from 8.0 (int8 `mma.sync`), unless
/// `SSD_LLM_TENSOR_CORES=0`.
fn tensor_cores(cc: (i32, i32)) -> bool {
    cc.0 >= 8 && std::env::var("SSD_LLM_TENSOR_CORES").map_or(true, |v| v.trim() != "0")
}

/// Inputs quantized for the `mmq*_` kernels: int8 values and one scale per
/// block of 32.
struct Q8Input {
    q: CudaSlice<i8>,
    d: CudaSlice<f32>,
}

/// A weight in VRAM: fp16, or the original quantized blocks.
enum DevWeight {
    F16(CudaSlice<u16>),
    /// Raw GGUF blocks, held as u16 so they can go through the fp16 staging
    /// buffers (every block size with a kernel is even).
    Quant {
        buf: CudaSlice<u16>,
        fmt: QFmt,
    },
    /// An RMSNorm weight vector, kept as f32.
    Norm(CudaSlice<f32>),
}

/// The weights one call multiplies with: resident in the weight cache, or
/// uploaded for that call only, each just before its first use. Those go
/// on the copy stream, which the compute stream waits for only before the
/// work that reads them: so the CPU's part of uploading the next matrix
/// (filling the pinned buffers) and the copy itself overlap with the GPU's
/// work on the one before.
enum CallWeights<'m> {
    Resident(Vec<WeightKey>),
    Once {
        ms: Vec<QMatrix<'m>>,
        held: Vec<std::cell::OnceCell<DevWeight>>,
        /// The backend's staging buffers, taken for the call (see
        /// [`Self::finish`]).
        staging: std::cell::RefCell<Option<Staging>>,
    },
}

impl<'m> CallWeights<'m> {
    /// The weights of `ms`: resident (uploading them to the cache if they
    /// fit), or with `once`, uploaded as they are used. `Ok(None)` if they
    /// can't all be had.
    fn new(g: &mut Inner, ms: &[QMatrix<'m>], once: bool) -> Result<Option<Self>, DriverError> {
        if once {
            if !ms.iter().all(|m| device_format(m).is_some()) {
                return Ok(None);
            }
            return Ok(Some(Self::Once {
                ms: ms.to_vec(),
                held: ms.iter().map(|_| Default::default()).collect(),
                staging: std::cell::RefCell::new(g.staging.take()),
            }));
        }
        let mut keys = Vec::with_capacity(ms.len());
        for m in ms {
            match g.resident_q(m)? {
                Some(k) => keys.push(k),
                None => return Ok(None),
            }
        }
        Ok(Some(Self::Resident(keys)))
    }

    /// Weight `i`, uploading it first if it is uploaded for the call and
    /// hasn't been yet.
    fn get<'s>(&'s self, g: &'s Inner, i: usize) -> Result<&'s DevWeight, DriverError> {
        let (ms, held, staging) = match self {
            Self::Resident(keys) => return Ok(g.dev(&keys[i])),
            Self::Once { ms, held, staging } => (ms, held, staging),
        };
        if let Some(w) = held[i].get() {
            return Ok(w);
        }
        let m = &ms[i];
        let fmt = device_format(m).expect("checked by `new`");
        let n = m.data.len() / 2;
        // Allocated on the compute stream, so it is freed after the work
        // that reads it; the copy stream waits for the allocation.
        // SAFETY: written in full by the copy below.
        let mut buf = unsafe { g.stream.alloc::<u16>(n) }?;
        let event = || {
            g.ctx.new_event(Some(
                cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING,
            ))
        };
        let allocated = event()?;
        allocated.record(&g.stream)?;
        g.copy.wait(&allocated)?;
        match staging.borrow_mut().as_mut() {
            Some(st) => {
                let fill = |first: usize, dst: &mut [u16]| {
                    bytes_to_u16(&m.data[2 * first..2 * (first + dst.len())], dst);
                    true
                };
                match upload_staged_into(&g.copy, st, &mut buf, fill) {
                    Ok(()) => {}
                    Err(UploadError::Driver(e)) => return Err(e),
                    Err(UploadError::NotFp16) => unreachable!("the fill accepts every value"),
                }
            }
            None => {
                let mut h = vec![0u16; n];
                bytes_to_u16(m.data, &mut h);
                // Waits for the copy: `h` is pageable memory.
                g.copy.memcpy_htod(&h, &mut buf)?;
            }
        }
        let copied = event()?;
        copied.record(&g.copy)?;
        g.stream.wait(&copied)?;
        let _ = held[i].set(DevWeight::Quant { buf, fmt });
        Ok(held[i].get().expect("just set"))
    }

    /// Whether any of the weights takes int8 inputs.
    fn uses_q8(&self, g: &Inner) -> bool {
        match self {
            Self::Resident(keys) => keys.iter().any(|k| uses_q8([g.dev(k)])),
            // Only formats with a quantized kernel are uploaded per call.
            Self::Once { .. } => true,
        }
    }

    /// Give the staging buffers back to the backend. The weights uploaded
    /// for the call are freed (in the compute stream's order).
    fn finish(self, g: &mut Inner) {
        if let Self::Once { staging, .. } = self {
            g.staging = staging.into_inner();
        }
    }
}

/// A copy of a [`KvCache`] in VRAM, owned by the cache itself so it lives and
/// dies with it: for each layer, `cap` rows of K and of V (`kv_dim` floats
/// each). The CPU cache stays authoritative; this holds the first
/// `mirrored[layer]` positions of it.
#[derive(Default)]
pub struct GpuKv {
    k: Option<CudaSlice<f32>>,
    v: Option<CudaSlice<f32>>,
    cap: usize,
    kv_dim: usize,
    /// The model layer its first layer is.
    first: usize,
    mirrored: Vec<usize>,
    /// The decode's buffers, kept so its work can be replayed as a graph.
    work: Option<DecodeWork>,
    /// The decode of n tokens as a graph (at index 2(n - 1), and 2(n - 1) +
    /// 1 with the output head), with the weight cache's eviction count
    /// when it was captured.
    graphs: Vec<Option<(CudaGraph, u64)>>,
    /// Set if capturing failed: the work is then launched kernel by kernel.
    no_graph: bool,
}

// SAFETY: the graphs' handles are only used under the cache owner's `&mut`
// and the backend's lock (CUDA graphs only need external serialization).
unsafe impl Send for GpuKv {}

impl GpuKv {
    /// Whether the decode of `n_tok` tokens is held as a graph.
    #[cfg(test)]
    pub fn graphed(&self, n_tok: usize, head: bool) -> bool {
        let at = 2 * (n_tok - 1) + head as usize;
        self.graphs.get(at).is_some_and(|g| g.is_some())
    }
}

/// Tokens the decode's buffers hold at least, so that checking a few draft
/// tokens doesn't reallocate them.
const DECODE_WORK_TOKENS: usize = 8;

/// The buffers the decode of up to `nt` tokens works in.
struct DecodeWork {
    nt: usize,
    /// `[n_embd, q_dim, kv_dim, n_ff, n_layers]` they were sized for.
    dims: [usize; 5],
    /// The largest vocabulary they hold logits for (0: none).
    vocab: usize,
    x: CudaSlice<f32>,
    xn: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k_new: CudaSlice<f32>,
    v_new: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    tmp: CudaSlice<f32>,
    gy: CudaSlice<f32>,
    uy: CudaSlice<f32>,
    /// Attention scores, `cap` per head.
    scores: CudaSlice<f32>,
    /// The output hidden states, then each layer's new K and V rows, then
    /// the logits if the head ran.
    out: CudaSlice<f32>,
    scratch: Q8Input,
    /// The first token's position and the rows already cached, uploaded
    /// per call and read by the kernels, so one graph serves every call.
    at: CudaSlice<i32>,
}

/// Cache keys of a [`DecodeHead`]'s weights, and its sizes.
struct HeadKeys {
    norm: WeightKey,
    output: WeightKey,
    vocab: usize,
    eps: f32,
}

/// Cache keys of one [`DecodeLayer`]'s weights.
struct DecodeKeys {
    q: WeightKey,
    k: WeightKey,
    v: WeightKey,
    o: WeightKey,
    ffn: [WeightKey; 3],
    attn_norm: WeightKey,
    ffn_norm: WeightKey,
}

/// The format a matrix is kept in on the GPU: its own, when there is a
/// kernel for it and its rows are whole superblocks; otherwise fp16.
fn device_format(m: &QMatrix) -> Option<QFmt> {
    QFmt::of(m.dtype)
        .filter(|f| m.cols.is_multiple_of(f.row_multiple()) && m.data.len().is_multiple_of(2))
}

fn device_bytes(m: &QMatrix) -> usize {
    match device_format(m) {
        Some(_) => m.data.len(),
        None => m.rows * m.cols * 2,
    }
}

/// Cache key of a GGUF matrix: where it is mapped and its shape. Mapped files
/// stay at one address while open, so this is stable across tokens and
/// costs nothing to compute. The tag keeps it apart from `weight_key`'s
/// content hashes of decoded f32 weights.
fn qmatrix_key(m: &QMatrix) -> WeightKey {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    ("gguf-matrix", m.data.as_ptr() as usize, m.data.len()).hash(&mut h);
    (format!("{:?}", m.dtype), m.rows, m.cols).hash(&mut h);
    // Tests free their matrices, and another test's can land at the same
    // address while the old one is still in VRAM.
    #[cfg(test)]
    m.data.hash(&mut h);
    (m.data.len(), h.finish())
}

static GPUS: OnceLock<Result<Vec<CudaGpu>, String>> = OnceLock::new();

/// One GPU's CUDA context, kernels and VRAM weight cache.
pub struct CudaGpu {
    /// Its place in [`CudaGpu::all`].
    index: usize,
    name: String,
    compute_capability: (i32, i32),
    total_mem: usize,
    budget: usize,
    inner: Mutex<Inner>,
}

struct Inner {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    /// Uploads of weights for one call (see [`CallWeights`]), so they
    /// overlap with work on `stream`; synchronized with events.
    copy: Arc<CudaStream>,
    _module: Arc<CudaModule>,
    matvec: CudaFunction,
    gate_up: CudaFunction,
    matmul: CudaFunction,
    silu_mul: CudaFunction,
    add: CudaFunction,
    rms_norm: CudaFunction,
    rope: CudaFunction,
    attn: CudaFunction,
    kv_append: CudaFunction,
    /// Gemma 4's decode (see `gemma4_gpu.rs`).
    g4: Gemma4Kernels,
    /// The kernels of each `QFmt`.
    qkernels: Vec<QKernels>,
    quantize_q8: CudaFunction,
    /// `rms_norm_rows` and `silu_mul` that also quantize their output.
    rms_norm_q8: CudaFunction,
    silu_mul_q8: CudaFunction,
    /// A prompt's causal attention (`attn_prefill_*`), in the order of
    /// [`PREFILL_HEADS`].
    attn_prefill: [CudaFunction; 3],
    /// The same on tensor cores (`attn_prefill_tc_*`), in the order of
    /// [`PREFILL_TC_HEADS`]; `None` on GPUs without them.
    attn_prefill_tc: Option<[CudaFunction; 2]>,
    /// Whether a prompt's attention uses `attn_prefill_tc` where it can:
    /// off with `SSD_LLM_TC_ATTENTION=0`.
    attn_tc: bool,
    /// The kernels only a whole prompt layer uses (see `layer_gpu.rs`).
    layer_k: LayerKernels,
    cache: WeightCache<DevWeight>,
    /// Tensors that overflow fp16; computed on the CPU so they are not
    /// re-converted on every call.
    rejected: HashSet<WeightKey>,
    /// Pinned buffers for weight uploads; `None` if they could not be
    /// allocated, in which case uploads go through an ordinary `Vec`.
    staging: Option<Staging>,
    /// Set after a driver error; the backend then stays off for the process.
    failed: bool,
    /// The residual a whole prompt layer left on the GPU for the next one
    /// (see [`CudaGpu::muse_layer`]).
    resid: Option<CudaSlice<f32>>,
}

/// Two reusable page-locked host buffers that weights are converted into on
/// their way to VRAM. Converting into a fresh multi-GB `Vec` instead spends
/// most of the upload time on page faults, and copies from pageable memory
/// go through an extra driver-side bounce. With two buffers, converting one
/// piece overlaps with the copy of the previous one.
struct Staging {
    bufs: [PinnedHostSlice<u16>; 2],
    /// Recorded after the copy out of the matching buffer was queued.
    copied: [CudaEvent; 2],
}

impl Staging {
    fn new(ctx: &Arc<CudaContext>) -> Result<Self, DriverError> {
        // SAFETY: each buffer is written before the part that is copied
        // to the GPU is read.
        let alloc = || unsafe { ctx.alloc_pinned::<u16>(STAGING_ELEMS) };
        let event = || {
            ctx.new_event(Some(
                cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC,
            ))
        };
        Ok(Self {
            bufs: [alloc()?, alloc()?],
            copied: [event()?, event()?],
        })
    }
}

enum UploadError {
    Driver(DriverError),
    NotFp16,
}

impl CudaGpu {
    /// Every GPU in use, in the order layers are placed on them; initialized
    /// on first use. Empty if no usable NVIDIA GPU / driver / NVRTC was found
    /// (see [`CudaGpu::init_error`]).
    pub fn all() -> &'static [CudaGpu] {
        GPUS.get_or_init(init).as_deref().unwrap_or_default()
    }

    /// The first GPU, which does all work that isn't placed by layer.
    pub fn global() -> Option<&'static CudaGpu> {
        Self::all().first()
    }

    /// Its place in [`CudaGpu::all`].
    pub fn index(&self) -> usize {
        self.index
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Why the backend is unavailable, if it is.
    pub fn init_error() -> Option<String> {
        GPUS.get_or_init(init).as_ref().err().cloned()
    }

    /// Human-readable device summary for the startup banner.
    pub fn description(&self) -> String {
        format!(
            "{} (sm_{}{}, {:.1} GiB VRAM, {:.1} GiB weight cache)",
            self.name,
            self.compute_capability.0,
            self.compute_capability.1,
            self.total_mem as f64 / (1u64 << 30) as f64,
            self.budget as f64 / (1u64 << 30) as f64,
        )
    }

    /// y = W × x with W: (out_dim × in_dim). `None` → compute on CPU.
    pub fn matvec_f32(
        &self,
        w: &[f32],
        x: &[f32],
        out_dim: usize,
        in_dim: usize,
    ) -> Option<Vec<f32>> {
        let n = out_dim.checked_mul(in_dim)?;
        if n < MIN_GPU_ELEMENTS || w.len() < n || x.len() < in_dim {
            return None;
        }
        let w = &w[..n];
        self.run(|g| {
            let Some(kw) = g.resident(w)? else {
                return Ok(None);
            };
            let x_dev = g.stream.clone_htod(&x[..in_dim])?;
            let mut y_dev = g.stream.alloc_zeros::<f32>(out_dim)?;
            g.launch_matvec(g.weight(&kw), &x_dev, &mut y_dev, out_dim, in_dim)?;
            Ok(Some(g.stream.clone_dtoh(&y_dev)?))
        })
    }

    /// Q, K and V projections of one input vector with a single upload and
    /// sync. `None` → compute on CPU.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn qkv_f32(
        &self,
        wq: &[f32],
        wk: &[f32],
        wv: &[f32],
        x: &[f32],
        q_dim: usize,
        kv_dim: usize,
        n_embd: usize,
    ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let nq = q_dim.checked_mul(n_embd)?;
        let nkv = kv_dim.checked_mul(n_embd)?;
        if nq < MIN_GPU_ELEMENTS
            || wq.len() < nq
            || wk.len() < nkv
            || wv.len() < nkv
            || x.len() < n_embd
        {
            return None;
        }
        let (wq, wk, wv) = (&wq[..nq], &wk[..nkv], &wv[..nkv]);
        self.run(|g| {
            let (Some(kq), Some(kk), Some(kv)) =
                (g.resident(wq)?, g.resident(wk)?, g.resident(wv)?)
            else {
                return Ok(None);
            };
            let x_dev = g.stream.clone_htod(&x[..n_embd])?;
            let mut q = g.stream.alloc_zeros::<f32>(q_dim)?;
            let mut k = g.stream.alloc_zeros::<f32>(kv_dim)?;
            let mut v = g.stream.alloc_zeros::<f32>(kv_dim)?;
            g.launch_matvec(g.weight(&kq), &x_dev, &mut q, q_dim, n_embd)?;
            g.launch_matvec(g.weight(&kk), &x_dev, &mut k, kv_dim, n_embd)?;
            g.launch_matvec(g.weight(&kv), &x_dev, &mut v, kv_dim, n_embd)?;
            Ok(Some((
                g.stream.clone_dtoh(&q)?,
                g.stream.clone_dtoh(&k)?,
                g.stream.clone_dtoh(&v)?,
            )))
        })
    }

    /// SwiGLU FFN: W_down × (silu(W_gate × x) ⊙ (W_up × x)). `None` → CPU.
    pub fn feed_forward_f32(
        &self,
        x: &[f32],
        w_gate: &[f32],
        w_up: &[f32],
        w_down: &[f32],
        n_embd: usize,
    ) -> Option<Vec<f32>> {
        if n_embd == 0 {
            return None;
        }
        let n_ff = w_gate.len() / n_embd;
        let n = n_ff.checked_mul(n_embd)?;
        if n < MIN_GPU_ELEMENTS || w_up.len() < n || w_down.len() < n || x.len() < n_embd {
            return None;
        }
        let (wg, wu, wd) = (&w_gate[..n], &w_up[..n], &w_down[..n]);
        self.run(|g| {
            let (Some(kg), Some(ku), Some(kd)) =
                (g.resident(wg)?, g.resident(wu)?, g.resident(wd)?)
            else {
                return Ok(None);
            };
            let x_dev = g.stream.clone_htod(&x[..n_embd])?;
            let mut mid = g.stream.alloc_zeros::<f32>(n_ff)?;
            let mut out = g.stream.alloc_zeros::<f32>(n_embd)?;
            let cfg = rows_cfg(n_ff);
            let (n_ff_i, n_embd_i) = (n_ff as i32, n_embd as i32);
            let mut b = g.stream.launch_builder(&g.gate_up);
            b.arg(g.weight(&kg))
                .arg(g.weight(&ku))
                .arg(&x_dev)
                .arg(&mut mid)
                .arg(&n_ff_i)
                .arg(&n_embd_i);
            // SAFETY: argument types and order match `swiglu_gate_up_f16w`;
            // every buffer holds at least the rows/cols the kernel indexes.
            unsafe { b.launch(cfg) }?;
            g.launch_matvec(g.weight(&kd), &mid, &mut out, n_embd, n_ff)?;
            Ok(Some(g.stream.clone_dtoh(&out)?))
        })
    }

    /// Batched projection for prefill: for each of `n_tok` token vectors in
    /// `xs` (token-major, n_tok × in_dim), y_t = W × x_t. Returns token-major
    /// n_tok × out_dim. `None` → compute on CPU.
    pub fn matmul_f32(
        &self,
        w: &[f32],
        xs: &[f32],
        n_tok: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Option<Vec<f32>> {
        let n = out_dim.checked_mul(in_dim)?;
        if n < MIN_GPU_ELEMENTS || n_tok == 0 || w.len() < n || xs.len() < n_tok * in_dim {
            return None;
        }
        let w = &w[..n];
        self.run(|g| {
            let Some(kw) = g.resident(w)? else {
                return Ok(None);
            };
            let mut y = Vec::with_capacity(n_tok * out_dim);
            for t0 in (0..n_tok).step_by(TOKEN_CHUNK) {
                let nt = TOKEN_CHUNK.min(n_tok - t0);
                let x_dev = g.stream.clone_htod(&xs[t0 * in_dim..(t0 + nt) * in_dim])?;
                let mut y_dev = g.stream.alloc_zeros::<f32>(nt * out_dim)?;
                g.launch_matmul(g.weight(&kw), &x_dev, &mut y_dev, out_dim, in_dim, nt)?;
                y.extend(g.stream.clone_dtoh(&y_dev)?);
            }
            Ok(Some(y))
        })
    }

    /// Batched SwiGLU FFN for prefill: `xs` is token-major n_tok × n_embd;
    /// returns token-major n_tok × n_embd. The n_ff-wide intermediate stays
    /// on the GPU. `None` → CPU.
    pub fn feed_forward_batched_f32(
        &self,
        xs: &[f32],
        n_tok: usize,
        w_gate: &[f32],
        w_up: &[f32],
        w_down: &[f32],
        n_embd: usize,
    ) -> Option<Vec<f32>> {
        if n_embd == 0 || n_tok == 0 || xs.len() < n_tok * n_embd {
            return None;
        }
        let n_ff = w_gate.len() / n_embd;
        let n = n_ff.checked_mul(n_embd)?;
        if n < MIN_GPU_ELEMENTS || w_up.len() < n || w_down.len() < n {
            return None;
        }
        let (wg, wu, wd) = (&w_gate[..n], &w_up[..n], &w_down[..n]);
        self.run(|g| {
            let (Some(kg), Some(ku), Some(kd)) =
                (g.resident(wg)?, g.resident(wu)?, g.resident(wd)?)
            else {
                return Ok(None);
            };
            let mut y = Vec::with_capacity(n_tok * n_embd);
            for t0 in (0..n_tok).step_by(TOKEN_CHUNK) {
                let nt = TOKEN_CHUNK.min(n_tok - t0);
                let x_dev = g.stream.clone_htod(&xs[t0 * n_embd..(t0 + nt) * n_embd])?;
                let mut gate = g.stream.alloc_zeros::<f32>(nt * n_ff)?;
                let mut up = g.stream.alloc_zeros::<f32>(nt * n_ff)?;
                let mut out = g.stream.alloc_zeros::<f32>(nt * n_embd)?;
                g.launch_matmul(g.weight(&kg), &x_dev, &mut gate, n_ff, n_embd, nt)?;
                g.launch_matmul(g.weight(&ku), &x_dev, &mut up, n_ff, n_embd, nt)?;
                g.launch_silu_mul(&mut gate, &up, nt * n_ff)?;
                g.launch_matmul(g.weight(&kd), &gate, &mut out, n_embd, n_ff, nt)?;
                y.extend(g.stream.clone_dtoh(&out)?);
            }
            Ok(Some(y))
        })
    }

    /// Make every matrix in `ms` resident in VRAM, uploading the ones that
    /// aren't. Returns `false`, uploading nothing, if they don't all fit: a
    /// layer is only worth running on the GPU when all of its weights are
    /// there, and a partly uploaded layer would just take space.
    pub fn ensure_resident(&self, ms: &[QMatrix]) -> bool {
        if ms.is_empty() || !ms.iter().all(QMatrix::is_well_formed) {
            return false;
        }
        self.run(|g| {
            let missing: usize = ms
                .iter()
                .filter(|m| !g.cache.contains(&qmatrix_key(m)))
                .map(device_bytes)
                .sum();
            if missing > 0 && !g.cache.can_admit(missing) {
                return Ok(Some(false));
            }
            for m in ms {
                if g.resident_q(m)?.is_none() {
                    return Ok(Some(false));
                }
            }
            Ok(Some(true))
        })
        .unwrap_or(false)
    }

    /// Keep `bytes` of the weight cache's budget free for weights uploaded
    /// for one call ([`Self::project_q_once`], [`Self::ffn_q_once`]): if
    /// they don't fit beside the cache, Windows pages VRAM out to system
    /// memory, and a call that took 0.1 s took 1.5 s. Call it before the
    /// cache fills; the largest request counts.
    pub fn keep_free(&self, bytes: usize) {
        if let Ok(mut g) = self.inner.lock() {
            g.cache.shrink_budget(self.budget.saturating_sub(bytes));
        }
    }

    /// Turn the tensor-core prompt attention on or off (tests).
    #[cfg(test)]
    fn set_tc_attention(&self, on: bool) {
        if let Ok(mut g) = self.inner.lock() {
            g.attn_tc = on;
        }
    }

    /// Bytes the weight cache can still take without evicting anything.
    pub fn cache_room(&self) -> usize {
        self.inner
            .lock()
            .map_or(0, |g| g.cache.budget_bytes() - g.cache.used_bytes())
    }

    /// Whether every matrix in `ms` is resident in VRAM now.
    pub fn is_resident(&self, ms: &[QMatrix]) -> bool {
        self.inner
            .lock()
            .is_ok_and(|g| !g.failed && ms.iter().all(|m| g.cache.contains(&qmatrix_key(m))))
    }

    /// Drop the matrices in `ms` from VRAM, freeing their space.
    pub fn evict(&self, ms: &[QMatrix]) {
        self.run(|g| {
            for m in ms {
                g.cache.remove(&qmatrix_key(m));
            }
            Ok(Some(()))
        });
    }

    /// SwiGLU experts applied to one input vector `x`: for each
    /// `[gate, up, down]`, down × (silu(gate × x) ⊙ (up × x)). One upload
    /// and one download for all of them. Nothing is uploaded: `None` unless
    /// every matrix is already resident (see [`CudaGpu::ensure_resident`]).
    pub fn experts_q(&self, experts: &[[QMatrix; 3]], x: &[f32]) -> Option<Vec<Vec<f32>>> {
        let n_embd = x.len();
        if experts.is_empty()
            || !experts
                .iter()
                .all(|[g, u, d]| g.cols == n_embd && ffn_shapes_ok(g, u, d))
        {
            return None;
        }
        self.run(|g| {
            if !experts
                .iter()
                .flatten()
                .all(|m| g.cache.contains(&qmatrix_key(m)))
            {
                return Ok(None);
            }
            let mut keys = Vec::with_capacity(experts.len());
            for [gate, up, down] in experts {
                // All resident: this only marks them as in use.
                let Some(ks) = g.resident_ffn(gate, up, down)? else {
                    return Ok(None);
                };
                keys.push(ks);
            }
            // Experts whose three matrices have the same formats and shape
            // run together: three launches per group instead of four per
            // expert, which matters because each launch costs more than
            // one small expert's arithmetic.
            let fmts = |ks: &[WeightKey; 3]| -> Option<[QFmt; 3]> {
                let f = |k| match g.dev(k) {
                    DevWeight::Quant { fmt, .. } => Some(*fmt),
                    _ => None,
                };
                Some([f(&ks[0])?, f(&ks[1])?, f(&ks[2])?])
            };
            let mut groups: Vec<(Option<[QFmt; 3]>, usize, Vec<usize>)> = Vec::new();
            for (i, (ks, [gate, ..])) in keys.iter().zip(experts).enumerate() {
                let key = (fmts(ks), gate.rows);
                match groups
                    .iter_mut()
                    .find(|(f, n, v)| (*f, *n) == key && key.0.is_some() && v.len() < GROUP_MAX)
                {
                    Some((_, _, v)) => v.push(i),
                    None => groups.push((key.0, key.1, vec![i])),
                }
            }
            let x_dev = g.stream.clone_htod(x)?;
            // SAFETY: each expert's down projection writes its slice in full.
            let mut out = unsafe { g.stream.alloc::<f32>(experts.len() * n_embd) }?;
            // Output slot of each expert, in group order.
            let mut slot = vec![0; experts.len()];
            let mut next = 0;
            for (f, n_ff, members) in &groups {
                let k = members.len();
                for (j, &i) in members.iter().enumerate() {
                    slot[i] = next + j;
                }
                let mut y = out.slice_mut(next * n_embd..(next + k) * n_embd);
                next += k;
                match f {
                    Some(f) => {
                        let ks: Vec<&[WeightKey; 3]> = members.iter().map(|&i| &keys[i]).collect();
                        g.experts_dev(&ks, *f, &x_dev.slice(..), &mut y, *n_ff, n_embd)?;
                    }
                    None => {
                        let i = members[0];
                        let ws = keys[i].each_ref().map(|k| g.dev(k));
                        g.ffn_dev(ws, &x_dev.slice(..), &mut y, *n_ff, n_embd, 1)?;
                    }
                }
            }
            let y = g.stream.clone_dtoh(&out)?;
            Ok(Some(
                slot.iter()
                    .map(|&s| y[s * n_embd..(s + 1) * n_embd].to_vec())
                    .collect(),
            ))
        })
    }

    /// Several projections of the same inputs: for each matrix in `ms`
    /// (all with the same `cols`), y_t = W × x_t for the `n_tok` token-major
    /// vectors in `xs`. Returns one token-major output per matrix, or `None`
    /// → compute on the CPU. All outputs come back in one copy: on Windows
    /// every round trip to the GPU costs far more than a small kernel.
    pub fn project_q(&self, ms: &[QMatrix], xs: &[f32], n_tok: usize) -> Option<Vec<Vec<f32>>> {
        self.project_with(ms, xs, n_tok, false)
    }

    /// [`Self::project_q`] for matrices that are not kept in VRAM: they are
    /// uploaded for this call only, and freed after it. Worth it for a batch
    /// of many tokens, where the GPU saves more time than the copy takes.
    pub fn project_q_once(
        &self,
        ms: &[QMatrix],
        xs: &[f32],
        n_tok: usize,
    ) -> Option<Vec<Vec<f32>>> {
        self.project_with(ms, xs, n_tok, true)
    }

    /// [`Self::project_q`], or [`Self::project_q_once`] if `once`.
    fn project_with(
        &self,
        ms: &[QMatrix],
        xs: &[f32],
        n_tok: usize,
        once: bool,
    ) -> Option<Vec<Vec<f32>>> {
        let in_dim = ms.first()?.cols;
        if n_tok == 0
            || xs.len() < n_tok * in_dim
            || !ms.iter().all(|m| m.cols == in_dim && m.is_well_formed())
        {
            return None;
        }
        self.run(|g| {
            let Some(src) = CallWeights::new(g, ms, once)? else {
                return Ok(None);
            };
            let result = g.project_dev(&src, ms, xs, n_tok);
            src.finish(g);
            result
        })
    }
}

impl Inner {
    /// [`CudaGpu::project_with`] on device, its weights given by `src`.
    fn project_dev(
        &self,
        src: &CallWeights,
        ms: &[QMatrix],
        xs: &[f32],
        n_tok: usize,
    ) -> Result<Option<Vec<Vec<f32>>>, DriverError> {
        let g = self;
        let in_dim = ms[0].cols;
        let total_rows: usize = ms.iter().map(|m| m.rows).sum();
        let mut outs: Vec<Vec<f32>> = ms
            .iter()
            .map(|m| Vec::with_capacity(n_tok * m.rows))
            .collect();
        for t0 in (0..n_tok).step_by(TOKEN_CHUNK) {
            let nt = TOKEN_CHUNK.min(n_tok - t0);
            let x_dev = g.stream.clone_htod(&xs[t0 * in_dim..(t0 + nt) * in_dim])?;
            // SAFETY: every element is written by the launches below.
            let mut y = unsafe { g.stream.alloc::<f32>(nt * total_rows) }?;
            // The input quantized once for all the matrices.
            let xq = match src.uses_q8(g) {
                true if in_dim.is_multiple_of(32) => {
                    let xq = g.q8_input(nt * in_dim)?;
                    g.quantize(&x_dev.slice(..), &xq, nt * in_dim)?;
                    Some(xq)
                }
                _ => None,
            };
            let mut at = 0;
            for (i, m) in ms.iter().enumerate() {
                let len = nt * m.rows;
                let mut part = y.slice_mut(at..at + len);
                let x = &x_dev.slice(..);
                let w = src.get(g, i)?;
                g.launch_wq(w, x, xq.as_ref(), &mut part, m.rows, in_dim, nt)?;
                at += len;
            }
            let host = g.stream.clone_dtoh(&y)?;
            let mut at = 0;
            for (out, m) in outs.iter_mut().zip(ms) {
                out.extend_from_slice(&host[at..at + nt * m.rows]);
                at += nt * m.rows;
            }
        }
        Ok(Some(outs))
    }
}

/// The head dimensions of the `attn_prefill_*` kernels, with the query rows
/// each of their warps takes (RW in `ATTN_PREFILL`, kernels.cu).
const PREFILL_HEADS: [(usize, usize); 3] = [(64, 4), (128, 4), (256, 1)];
/// Warps of an `attn_prefill_*` block (`PA_THREADS` / 32).
const PA_WARPS: usize = 8;
/// The head dimensions of the `attn_prefill_tc_*` kernels.
const PREFILL_TC_HEADS: [usize; 2] = [64, 128];
/// Warps of an `attn_prefill_tc_*` block (`TA_WARPS`), 16 query rows each.
const TA_WARPS: usize = 4;

/// Whether a prompt's attention with these heads runs on the GPU.
fn prefill_heads_ok(a: &PrefillAttn) -> bool {
    PREFILL_HEADS.iter().any(|&(hd, _)| hd == a.head_dim)
}

/// The launch of a prompt's attention: the kernel (on tensor cores when
/// `tc` and the GPU and head size allow), query heads per block (apb), and
/// the grid.
fn prefill_launch<'a>(
    g: &'a Inner,
    n: usize,
    a: &PrefillAttn,
    tc: bool,
) -> Option<(&'a CudaFunction, usize, LaunchConfig)> {
    let at = PREFILL_HEADS.iter().position(|&(hd, _)| hd == a.head_dim)?;
    let tck = g
        .attn_prefill_tc
        .as_ref()
        .filter(|_| tc && g.attn_tc)
        .and_then(|k| {
            let i = PREFILL_TC_HEADS.iter().position(|&hd| hd == a.head_dim)?;
            Some(&k[i])
        });
    let (f, rows, warps) = match tck {
        Some(f) => (f, 16 * TA_WARPS, TA_WARPS),
        None => (
            &g.attn_prefill[at],
            PA_WARPS * PREFILL_HEADS[at].1,
            PA_WARPS,
        ),
    };
    // Heads of one KV head's group per block: the largest power of two
    // dividing the group, so that it divides the block's rows too.
    let group = a.n_head / a.n_head_kv;
    let apb = [8, 4, 2, 1]
        .into_iter()
        .find(|p| group.is_multiple_of(*p))?;
    let cfg = LaunchConfig {
        grid_dim: (n.div_ceil(rows / apb) as u32, (a.n_head / apb) as u32, 1),
        block_dim: (32 * warps as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    Some((f, apb, cfg))
}

impl CudaGpu {
    /// Causal attention of `n` prompt tokens: `q` holds their queries (n ×
    /// n_head × head_dim), `k` and `v` the rows of the cache from the first
    /// one any of them sees through their own (n_head_kv × head_dim each),
    /// the first token at row `a.q0`. Returns softmax(q·kᵀ × scale)·v, n ×
    /// n_head × head_dim. `None` → compute on the CPU (a shape the kernel
    /// doesn't take, or no GPU).
    pub fn attention_prefill(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n: usize,
        a: &PrefillAttn,
    ) -> Option<Vec<f32>> {
        self.attention_prefill_with(q, k, v, n, a, true)
    }

    /// [`Self::attention_prefill`], on tensor cores only if `tc`.
    fn attention_prefill_with(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n: usize,
        a: &PrefillAttn,
        tc: bool,
    ) -> Option<Vec<f32>> {
        let (hd, nh, nkv) = (a.head_dim, a.n_head, a.n_head_kv);
        let (q_dim, kv_dim) = (nh * hd, nkv * hd);
        if n == 0
            || nkv == 0
            || !nh.is_multiple_of(nkv)
            || q.len() != n * q_dim
            || k.len() != v.len()
            || !k.len().is_multiple_of(kv_dim)
            || k.len() / kv_dim < a.q0 + n
        {
            return None;
        }
        if !prefill_heads_ok(a) {
            return None;
        }
        self.run(|g| {
            let (f, apb, cfg) = prefill_launch(g, n, a, tc).expect("checked above");
            let [n_i, nh_i, nkv_i, q0_i, win_i, apb_i] =
                [n, nh, nkv, a.q0, a.window, apb].map(|x| x as i32);
            let (qd, kd, vd) = (
                g.stream.clone_htod(q)?,
                g.stream.clone_htod(k)?,
                g.stream.clone_htod(v)?,
            );
            // SAFETY: the kernel writes every element.
            let mut out = unsafe { g.stream.alloc::<f32>(q.len()) }?;
            let mut b = g.stream.launch_builder(f);
            b.arg(&qd)
                .arg(&kd)
                .arg(&vd)
                .arg(&mut out)
                .arg(&n_i)
                .arg(&nh_i)
                .arg(&nkv_i)
                .arg(&q0_i)
                .arg(&win_i)
                .arg(&a.scale)
                .arg(&apb_i);
            // SAFETY: argument types and order match `attn_prefill_*`, the
            // kernel for heads of hd; q holds n × n_head × hd floats, k and
            // v at least q0 + n rows of n_head_kv × hd (checked above), out
            // as many as q; apb heads, a power of two up to 8 dividing the
            // group, share a KV head.
            unsafe { b.launch(cfg) }?;
            Ok(Some(g.stream.clone_dtoh(&out)?))
        })
    }

    /// SwiGLU FFN on GGUF matrices: down × (silu(gate × x_t) ⊙ (up × x_t))
    /// for the `n_tok` token-major vectors in `xs`. The intermediate stays on
    /// the GPU. `None` → compute on the CPU.
    pub fn ffn_q(
        &self,
        gate: &QMatrix,
        up: &QMatrix,
        down: &QMatrix,
        xs: &[f32],
        n_tok: usize,
    ) -> Option<Vec<f32>> {
        self.ffn_with([gate, up, down], xs, n_tok, false)
    }

    /// [`Self::ffn_q`] for matrices that are not kept in VRAM, uploaded for
    /// this call only (see [`Self::project_q_once`]).
    pub fn ffn_q_once(
        &self,
        gate: &QMatrix,
        up: &QMatrix,
        down: &QMatrix,
        xs: &[f32],
        n_tok: usize,
    ) -> Option<Vec<f32>> {
        self.ffn_with([gate, up, down], xs, n_tok, true)
    }

    /// [`Self::ffn_q`], or [`Self::ffn_q_once`] if `once`.
    fn ffn_with(
        &self,
        [gate, up, down]: [&QMatrix; 3],
        xs: &[f32],
        n_tok: usize,
        once: bool,
    ) -> Option<Vec<f32>> {
        let (n_ff, n_embd) = (gate.rows, gate.cols);
        if n_tok == 0 || xs.len() < n_tok * n_embd || !ffn_shapes_ok(gate, up, down) {
            return None;
        }
        self.run(|g| {
            let ms = [*gate, *up, *down];
            let Some(src) = CallWeights::new(g, &ms, once)? else {
                return Ok(None);
            };
            let result = (|| {
                let mut y = Vec::with_capacity(n_tok * n_embd);
                for t0 in (0..n_tok).step_by(TOKEN_CHUNK) {
                    let nt = TOKEN_CHUNK.min(n_tok - t0);
                    let x_dev = g.stream.clone_htod(&xs[t0 * n_embd..(t0 + nt) * n_embd])?;
                    // SAFETY: written in full by the FFN's down projection.
                    let mut out = unsafe { g.stream.alloc::<f32>(nt * n_embd) }?;
                    let x = &x_dev.slice(..);
                    let out_v = &mut out.slice_mut(..);
                    if let CallWeights::Resident(_) = &src {
                        let ws = [src.get(g, 0)?, src.get(g, 1)?, src.get(g, 2)?];
                        g.ffn_dev(ws, x, out_v, n_ff, n_embd, nt)?;
                    } else {
                        // Every weight is quantized: the input is too, once
                        // for gate and up, and each weight is uploaded just
                        // before its first use (see `CallWeights`).
                        let scratch = g.q8_input(nt * n_embd.max(n_ff).next_multiple_of(32))?;
                        let xq = match n_embd.is_multiple_of(32) {
                            true => {
                                g.quantize(x, &scratch, nt * n_embd)?;
                                Some(&scratch)
                            }
                            false => None,
                        };
                        // SAFETY: both are written in full by gate and up.
                        let mut gy = unsafe { g.stream.alloc::<f32>(nt * n_ff) }?;
                        let mut uy = unsafe { g.stream.alloc::<f32>(nt * n_ff) }?;
                        let ws = |i| src.get(g, i);
                        let bufs = (&mut gy, &mut uy);
                        g.ffn_dev_in(&ws, x, xq, Some(&scratch), bufs, out_v, (n_ff, n_embd, nt))?;
                    }
                    y.extend(g.stream.clone_dtoh(&out)?);
                }
                Ok(Some(y))
            })();
            src.finish(g);
            result
        })
    }

    /// The second half of a transformer layer in one GPU round trip, for
    /// `n_tok` token-major rows of `hidden` (n_embd each) and of `attn`
    /// (the attention heads' output, `o.cols` each):
    ///
    /// hidden += O × attn;  hidden += FFN(rms_norm(hidden, ffn_norm))
    ///
    /// Returns `false`, leaving `hidden` untouched, if it can't run on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn out_ffn_q(
        &self,
        o: &QMatrix,
        gate: &QMatrix,
        up: &QMatrix,
        down: &QMatrix,
        ffn_norm: &[f32],
        eps: f32,
        attn: &[f32],
        hidden: &mut [f32],
        n_tok: usize,
    ) -> bool {
        let (n_ff, n_embd, q_dim) = (gate.rows, gate.cols, o.cols);
        if n_tok == 0
            || o.rows != n_embd
            || !o.is_well_formed()
            || !ffn_shapes_ok(gate, up, down)
            || ffn_norm.len() != n_embd
            || attn.len() < n_tok * q_dim
            || hidden.len() < n_tok * n_embd
        {
            return false;
        }
        self.run(|g| {
            let Some(ko) = g.resident_q(o)? else {
                return Ok(None);
            };
            let Some(ks) = g.resident_ffn(gate, up, down)? else {
                return Ok(None);
            };
            let mut result = Vec::with_capacity(n_tok * n_embd);
            for t0 in (0..n_tok).step_by(TOKEN_CHUNK) {
                let nt = TOKEN_CHUNK.min(n_tok - t0);
                let (n, na) = (nt * n_embd, nt * q_dim);
                // One upload: every host-device copy is a round trip.
                let mut packed = Vec::with_capacity(n + na + n_embd);
                packed.extend_from_slice(&hidden[t0 * n_embd..t0 * n_embd + n]);
                packed.extend_from_slice(&attn[t0 * q_dim..t0 * q_dim + na]);
                packed.extend_from_slice(ffn_norm);
                let up = g.stream.clone_htod(&packed)?;
                let a = up.slice(n..n + na);
                let norm = up.slice(n + na..);
                let mut h = g.stream.clone_dtod(&up.slice(..n))?;
                // SAFETY: each buffer is written in full before it is read.
                let mut tmp = unsafe { g.stream.alloc::<f32>(n) }?;
                let mut xs = unsafe { g.stream.alloc::<f32>(n) }?;
                g.launch_w(g.dev(&ko), &a, &mut tmp.slice_mut(..), n_embd, q_dim, nt)?;
                g.launch_add(&mut h.slice_mut(..), &tmp.slice(..), n)?;
                // The norm quantizes its output for gate and up, SwiGLU its
                // own for down, if they take int8 inputs.
                let scratch = g.q8_input(nt * n_embd.max(n_ff).next_multiple_of(32))?;
                let ffn_in = [g.dev(&ks[0]), g.dev(&ks[1])];
                let (x, xs_mut) = (&h.slice(..), &mut xs.slice_mut(..));
                let fq =
                    g.launch_rms_norm_for(x, &norm, xs_mut, &scratch, ffn_in, n_embd, nt, eps)?;
                let out = &mut tmp.slice_mut(..);
                g.ffn_dev_q(
                    ks.each_ref().map(|k| g.dev(k)),
                    &xs.slice(..),
                    fq,
                    Some(&scratch),
                    out,
                    n_ff,
                    n_embd,
                    nt,
                )?;
                g.launch_add(&mut h.slice_mut(..), &tmp.slice(..), n)?;
                result.extend(g.stream.clone_dtoh(&h)?);
            }
            Ok(Some(result))
        })
        .map(|r| hidden[..r.len()].copy_from_slice(&r))
        .is_some()
    }

    /// Run one token through `layers`, the model's layers from `first` on
    /// that are on this GPU (all of them, or its part of a split): `hidden`
    /// (the token's embedding, or the output of the layer before) becomes
    /// the last of these layers' output, and the token's K and V are appended
    /// to `kv` for each of them. RoPE uses `position`; the token goes in the
    /// cache after its current contents.
    ///
    /// One upload and one download per token, against two per layer for the
    /// per-layer entry points. The KV cache of these layers is copied to
    /// VRAM once and then kept in step. Returns `false`, changing nothing,
    /// if the layers don't all fit in VRAM (or the shapes don't fit this
    /// path).
    pub fn decode_token(
        &self,
        layers: &[DecodeLayer],
        shape: &DecodeShape,
        first: usize,
        kv: &mut KvCache,
        hidden: &mut [f32],
        position: usize,
    ) -> bool {
        self.decode_tokens(layers, shape, first, kv, hidden, 1, position)
    }

    /// [`CudaGpu::decode_token`] for `n_tok` consecutive tokens at positions
    /// `position..`, in one round trip: `hidden` holds them token-major, and
    /// each attends to the cache and to the tokens before it. Checking
    /// several draft tokens costs about as much as decoding one, since the
    /// weights are read once for all of them.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_tokens(
        &self,
        layers: &[DecodeLayer],
        shape: &DecodeShape,
        first: usize,
        kv: &mut KvCache,
        hidden: &mut [f32],
        n_tok: usize,
        position: usize,
    ) -> bool {
        self.decode_impl(layers, shape, first, kv, hidden, n_tok, position, None)
            .is_some()
    }

    /// [`CudaGpu::decode_tokens`] through the model's last layers, then the
    /// output head on every token's final hidden state in the same round
    /// trip (and the same graph). Returns the tokens' logits, token-major;
    /// `Some(None)` if the layers ran but the head didn't (it isn't resident
    /// on this GPU, or its shapes don't fit), and `None`, changing nothing,
    /// if the layers didn't run.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_with_head(
        &self,
        layers: &[DecodeLayer],
        shape: &DecodeShape,
        first: usize,
        kv: &mut KvCache,
        hidden: &mut [f32],
        n_tok: usize,
        position: usize,
        head: &DecodeHead,
    ) -> Option<Option<Vec<f32>>> {
        self.decode_impl(
            layers,
            shape,
            first,
            kv,
            hidden,
            n_tok,
            position,
            Some(head),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_impl(
        &self,
        layers: &[DecodeLayer],
        shape: &DecodeShape,
        first: usize,
        kv: &mut KvCache,
        hidden: &mut [f32],
        n_tok: usize,
        position: usize,
        head: Option<&DecodeHead>,
    ) -> Option<Option<Vec<f32>>> {
        if n_tok == 0 || !hidden.len().is_multiple_of(n_tok) {
            return None;
        }
        let (n_layers, n_embd) = (layers.len(), hidden.len() / n_tok);
        let DecodeShape {
            n_head,
            n_head_kv,
            head_dim,
            ..
        } = *shape;
        let (q_dim, kv_dim) = (n_head * head_dim, n_head_kv * head_dim);
        if n_layers == 0 || first + n_layers > kv.n_layers() {
            return None;
        }
        let range = first..first + n_layers;
        let head = head.filter(|h| h.fits(n_embd));
        let seq = kv.layer(first).seq_len();
        let max_len = kv.max_seq_len();
        if n_head == 0
            || n_head_kv == 0
            || !head_dim.is_multiple_of(2)
            || seq + n_tok > max_len
            || !layers.iter().all(|l| l.fits(n_embd, q_dim, kv_dim))
            || range.clone().any(|l| kv.layer(l).seq_len() != seq)
        {
            return None;
        }
        let (kv_layers, gpu_kv) = kv.parts_mut(self.index);
        let kv_layers = &mut kv_layers[range];
        if gpu_kv.first != first {
            *gpu_kv = GpuKv::default();
        }
        let out = self.run(|g| {
            let Some(keys) = g.resident_decode(layers)? else {
                return Ok(None);
            };
            if !g.ensure_kv(gpu_kv, n_layers, kv_dim, seq + n_tok, max_len)?
                || !g.sync_kv(gpu_kv, kv_layers)?
            {
                return Ok(None);
            }
            gpu_kv.first = first;
            let head = match head {
                Some(h) => g.resident_head(h)?,
                None => None,
            };
            let out = g.decode_dev(
                layers,
                &keys,
                head.as_ref(),
                gpu_kv,
                hidden,
                n_tok,
                seq,
                position,
                shape,
            )?;
            Ok(Some((out, head.is_some())))
        });
        let (out, with_head) = out?;
        let n = n_tok * n_embd;
        hidden.copy_from_slice(&out[..n]);
        let rows = n_tok * kv_dim;
        for (l, layer) in kv_layers.iter_mut().enumerate() {
            let at = n + l * 2 * rows;
            let (ks, vs) = out[at..at + 2 * rows].split_at(rows);
            for (k, v) in ks.chunks(kv_dim).zip(vs.chunks(kv_dim)) {
                layer.append(k.to_vec(), v.to_vec());
            }
            // The new rows were written to VRAM by the decode.
            gpu_kv.mirrored[l] = layer.seq_len();
            layer.mark_unchanged();
        }
        let logits_at = n + n_layers * 2 * rows;
        Some(with_head.then(|| out[logits_at..].to_vec()))
    }

    /// Lock the context, run `f`, and turn driver errors into a permanent CPU
    /// fallback (with one warning) instead of failing inference.
    fn run<T>(&self, f: impl FnOnce(&mut Inner) -> Result<Option<T>, DriverError>) -> Option<T> {
        let mut g = self.inner.lock().ok()?;
        if g.failed {
            return None;
        }
        g.cache.begin_op();
        let result = g.ctx.bind_to_thread().and_then(|_| f(&mut g));
        match result {
            Ok(v) => v,
            Err(e) => {
                warn!("CUDA error, falling back to CPU for the rest of this run: {e}");
                g.failed = true;
                None
            }
        }
    }
}

impl Inner {
    /// Make `w` resident in VRAM. `Ok(None)` if it can't be cached right now.
    fn resident(&mut self, w: &[f32]) -> Result<Option<WeightKey>, DriverError> {
        let key = weight_key(w);
        if self.rejected.contains(&key) {
            return Ok(None);
        }
        let stream = self.stream.clone();
        let staging = self.staging.as_mut();
        match self.cache.ensure(key, w.len() * 2, || {
            upload_f16(&stream, staging, w).map(DevWeight::F16)
        }) {
            Ok(true) => Ok(Some(key)),
            Ok(false) => Ok(None),
            Err(UploadError::NotFp16) => {
                self.rejected.insert(key);
                Ok(None)
            }
            Err(UploadError::Driver(e)) => Err(e),
        }
    }

    fn weight(&self, key: &WeightKey) -> &CudaSlice<u16> {
        match self.dev(key) {
            DevWeight::F16(b) => b,
            DevWeight::Quant { .. } | DevWeight::Norm(_) => {
                unreachable!("f32 weights are stored as fp16")
            }
        }
    }

    fn dev(&self, key: &WeightKey) -> &DevWeight {
        self.cache
            .get(key)
            .expect("weight resident for the current op")
    }

    /// Make a GGUF matrix resident in VRAM. `Ok(None)` if it can't be cached
    /// right now.
    fn resident_q(&mut self, m: &QMatrix) -> Result<Option<WeightKey>, DriverError> {
        let key = qmatrix_key(m);
        if self.rejected.contains(&key) {
            return Ok(None);
        }
        let stream = self.stream.clone();
        let staging = self.staging.as_mut();
        match self
            .cache
            .ensure(key, device_bytes(m), || upload_q(&stream, staging, m))
        {
            Ok(true) => Ok(Some(key)),
            Ok(false) => Ok(None),
            Err(UploadError::NotFp16) => {
                self.rejected.insert(key);
                Ok(None)
            }
            Err(UploadError::Driver(e)) => Err(e),
        }
    }

    /// y = W × x for `n_tok` token-major inputs, whatever format W is in.
    fn launch_w(
        &self,
        w: &DevWeight,
        x: &CudaView<f32>,
        y: &mut CudaViewMut<f32>,
        out_dim: usize,
        in_dim: usize,
        n_tok: usize,
    ) -> Result<(), DriverError> {
        self.launch_wq(w, x, None, y, out_dim, in_dim, n_tok)
    }

    /// [`Self::launch_w`] for one token, with float inputs for quantized
    /// weights: for the Gemma 4 decode, which is captured as a graph, where
    /// the int8 path would allocate its buffers.
    pub(crate) fn launch_w_float(
        &self,
        w: &DevWeight,
        x: &CudaView<f32>,
        y: &mut CudaViewMut<f32>,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<(), DriverError> {
        match w {
            DevWeight::Quant { buf, fmt } => {
                let matvec = &self.qkernels[*fmt as usize].matvec;
                self.launch_matvec_q((matvec, *fmt), buf, x, y, out_dim, in_dim)
            }
            _ => self.launch_w(w, x, y, out_dim, in_dim, 1),
        }
    }

    /// [`Self::launch_w`], with `x` already quantized into `xq` by
    /// [`Self::quantize`] if given: several matrices that read the same
    /// input then quantize it once.
    #[allow(clippy::too_many_arguments)]
    fn launch_wq(
        &self,
        w: &DevWeight,
        x: &CudaView<f32>,
        xq: Option<&Q8Input>,
        y: &mut CudaViewMut<f32>,
        out_dim: usize,
        in_dim: usize,
        n_tok: usize,
    ) -> Result<(), DriverError> {
        assert!(x.len() >= n_tok * in_dim && y.len() >= n_tok * out_dim);
        match w {
            DevWeight::F16(w) => {
                let (out_i, in_i, nt_i) = (out_dim as i32, in_dim as i32, n_tok as i32);
                if n_tok == 1 {
                    let mut b = self.stream.launch_builder(&self.matvec);
                    b.arg(w).arg(x).arg(y).arg(&out_i).arg(&in_i);
                    // SAFETY: argument types and order match `matvec_f16w`;
                    // w holds out_dim*in_dim elements, x in_dim, y out_dim.
                    unsafe { b.launch(rows_cfg(out_dim)) }?;
                } else {
                    let mut b = self.stream.launch_builder(&self.matmul);
                    b.arg(w).arg(x).arg(y).arg(&out_i).arg(&in_i).arg(&nt_i);
                    // SAFETY: argument types and order match `matmul_f16w`;
                    // w holds out_dim*in_dim elements, x n_tok*in_dim and y
                    // n_tok*out_dim (asserted above).
                    unsafe { b.launch(tiled_cfg(out_dim, n_tok, TOK_TILE)) }?;
                }
                Ok(())
            }
            DevWeight::Quant { buf, fmt } => {
                // Integer dot products with int8 inputs, one token or several:
                // a token gets the same numbers either way.
                let kernels = &self.qkernels[*fmt as usize];
                let [mmq1, mmq2, mmq4, mmq8] = &kernels.mmq;
                let (mmq, tile) = match n_tok {
                    1 => (mmq1, 1),
                    2 => (mmq2, 2),
                    3..=4 => (mmq4, 4),
                    _ => (mmq8, 8),
                };
                let own;
                let xq = match xq {
                    Some(xq) => xq,
                    None => {
                        own = self.q8_input(n_tok * in_dim)?;
                        self.quantize(x, &own, n_tok * in_dim)?;
                        &own
                    }
                };
                match &kernels.tc {
                    Some(tc) if n_tok >= TC_MIN_TOKENS && in_dim.is_multiple_of(QK_SUPER) => {
                        self.launch_mmq_tc(tc, buf, xq, y, out_dim, in_dim, n_tok)
                    }
                    _ => self.launch_mmq((mmq, tile, *fmt), buf, xq, y, out_dim, in_dim, n_tok),
                }
            }
            DevWeight::Norm(_) => unreachable!("norm weights are not matrices"),
        }
    }

    /// y = W × x for one token with float inputs (`matvec_*`).
    #[allow(clippy::too_many_arguments)]
    fn launch_matvec_q(
        &self,
        (matvec, fmt): (&CudaFunction, QFmt),
        buf: &CudaSlice<u16>,
        x: &CudaView<f32>,
        y: &mut CudaViewMut<f32>,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<(), DriverError> {
        let cfg = rows_cfg(out_dim.div_ceil(fmt.rows_per_warp()));
        let (out_i, in_i, nt_i) = (out_dim as i32, in_dim as i32, 1i32);
        let mut b = self.stream.launch_builder(matvec);
        b.arg(buf).arg(x).arg(y).arg(&out_i).arg(&in_i).arg(&nt_i);
        // SAFETY: argument types and order match the `matvec_*` kernels; buf
        // holds out_dim rows of in_dim weights in `fmt` (in_dim %
        // fmt.row_multiple() == 0), x in_dim and y out_dim.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    /// Room for `n` quantized inputs (a multiple of 32).
    fn q8_input(&self, n: usize) -> Result<Q8Input, DriverError> {
        // SAFETY: `quantize` writes what a matmul then reads.
        Ok(Q8Input {
            q: unsafe { self.stream.alloc::<i8>(n) }?,
            d: unsafe { self.stream.alloc::<f32>(n / 32) }?,
        })
    }

    /// The first `n` elements of x (a multiple of 32) into `xq`, as int8
    /// blocks of 32 with a scale each (`quantize_q8`).
    fn quantize(&self, x: &CudaView<f32>, xq: &Q8Input, n: usize) -> Result<(), DriverError> {
        assert!(n.is_multiple_of(32) && x.len() >= n && xq.q.len() >= n);
        let nblk = n / 32;
        let nblk_i = nblk as i32;
        let mut b = self.stream.launch_builder(&self.quantize_q8);
        b.arg(x).arg(&xq.q).arg(&xq.d).arg(&nblk_i);
        // SAFETY: argument types and order match `quantize_q8`; x holds
        // nblk * 32 floats, xq.q as many bytes and xq.d nblk scales.
        unsafe { b.launch(rows_cfg(nblk)) }?;
        Ok(())
    }

    /// y = W × x for `n_tok` tokens with integer dot products: `mmq` (an
    /// `mmq*_` kernel for tiles of `tile` tokens) multiplies with x as
    /// [`Self::quantize`] left it in `xq`.
    #[allow(clippy::too_many_arguments)]
    fn launch_mmq(
        &self,
        (mmq, tile, fmt): (&CudaFunction, usize, QFmt),
        buf: &CudaSlice<u16>,
        xq: &Q8Input,
        y: &mut CudaViewMut<f32>,
        out_dim: usize,
        in_dim: usize,
        n_tok: usize,
    ) -> Result<(), DriverError> {
        assert!(xq.q.len() >= n_tok * in_dim);
        let (out_i, in_i, nt_i) = (out_dim as i32, in_dim as i32, n_tok as i32);
        let mut b = self.stream.launch_builder(mmq);
        b.arg(buf)
            .arg(&xq.q)
            .arg(&xq.d)
            .arg(y)
            .arg(&out_i)
            .arg(&in_i)
            .arg(&nt_i);
        // SAFETY: argument types and order match the `mmq_*` kernels; buf
        // holds out_dim rows of in_dim weights in its format, xq and xd the
        // quantized n_tok x in_dim inputs, y n_tok*out_dim.
        unsafe { b.launch(tiled_cfg(out_dim.div_ceil(fmt.mmq_rows(tile)), n_tok, tile)) }?;
        Ok(())
    }

    /// [`Self::launch_mmq`] with the tensor-core kernel `tc` (an `mmqtc_*`
    /// kernel); in_dim must be a multiple of [`QK_SUPER`].
    #[allow(clippy::too_many_arguments)]
    fn launch_mmq_tc(
        &self,
        tc: &CudaFunction,
        buf: &CudaSlice<u16>,
        xq: &Q8Input,
        y: &mut CudaViewMut<f32>,
        out_dim: usize,
        in_dim: usize,
        n_tok: usize,
    ) -> Result<(), DriverError> {
        assert!(xq.q.len() >= n_tok * in_dim && in_dim.is_multiple_of(QK_SUPER));
        let (out_i, in_i, nt_i) = (out_dim as i32, in_dim as i32, n_tok as i32);
        let cfg = LaunchConfig {
            grid_dim: (
                out_dim.div_ceil(TC_TILE) as u32,
                n_tok.div_ceil(TC_TILE) as u32,
                1,
            ),
            block_dim: (TC_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = self.stream.launch_builder(tc);
        b.arg(buf)
            .arg(&xq.q)
            .arg(&xq.d)
            .arg(y)
            .arg(&out_i)
            .arg(&in_i)
            .arg(&nt_i);
        // SAFETY: argument types and order match the `mmqtc_*` kernels; buf
        // holds out_dim rows of in_dim weights (whole superblocks) in its
        // format, xq the quantized n_tok x in_dim inputs, y n_tok*out_dim.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    fn launch_matvec(
        &self,
        w: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<(), DriverError> {
        let (out_i, in_i) = (out_dim as i32, in_dim as i32);
        let mut b = self.stream.launch_builder(&self.matvec);
        b.arg(w).arg(x).arg(y).arg(&out_i).arg(&in_i);
        // SAFETY: argument types and order match `matvec_f16w`; w holds
        // out_dim*in_dim elements, x in_dim, y out_dim.
        unsafe { b.launch(rows_cfg(out_dim)) }?;
        Ok(())
    }

    fn launch_matmul(
        &self,
        w: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        out_dim: usize,
        in_dim: usize,
        n_tok: usize,
    ) -> Result<(), DriverError> {
        let (out_i, in_i, nt_i) = (out_dim as i32, in_dim as i32, n_tok as i32);
        let mut b = self.stream.launch_builder(&self.matmul);
        b.arg(w).arg(x).arg(y).arg(&out_i).arg(&in_i).arg(&nt_i);
        // SAFETY: argument types and order match `matmul_f16w`; w holds
        // out_dim*in_dim elements, x n_tok*in_dim, y n_tok*out_dim.
        unsafe { b.launch(tiled_cfg(out_dim, n_tok, TOK_TILE)) }?;
        Ok(())
    }
}

/// Gate, up and down of one SwiGLU FFN: n_ff × n_embd, n_ff × n_embd and
/// n_embd × n_ff.
fn ffn_shapes_ok(gate: &QMatrix, up: &QMatrix, down: &QMatrix) -> bool {
    let (n_ff, n_embd) = (gate.rows, gate.cols);
    (up.rows, up.cols) == (n_ff, n_embd)
        && (down.rows, down.cols) == (n_embd, n_ff)
        && [gate, up, down].iter().all(|m| m.is_well_formed())
}

impl Inner {
    fn resident_ffn(
        &mut self,
        gate: &QMatrix,
        up: &QMatrix,
        down: &QMatrix,
    ) -> Result<Option<[WeightKey; 3]>, DriverError> {
        Ok(
            match (
                self.resident_q(gate)?,
                self.resident_q(up)?,
                self.resident_q(down)?,
            ) {
                (Some(g), Some(u), Some(d)) => Some([g, u, d]),
                _ => None,
            },
        )
    }

    /// For each expert in `ks` (at most `GROUP_MAX`, all with formats `fmt`
    /// and `n_ff` rows in gate and up): its row of `out` (k × n_embd) =
    /// down × (silu(gate × x) ⊙ (up × x)), for one input vector `x`.
    fn experts_dev(
        &self,
        ks: &[&[WeightKey; 3]],
        fmt: [QFmt; 3],
        x: &CudaView<f32>,
        out: &mut CudaViewMut<f32>,
        n_ff: usize,
        n_embd: usize,
    ) -> Result<(), DriverError> {
        let k = ks.len();
        // SAFETY: both are written in full by the gate/up projections.
        let mut gy = unsafe { self.stream.alloc::<f32>(k * n_ff) }?;
        let mut uy = unsafe { self.stream.alloc::<f32>(k * n_ff) }?;
        let mats = |m: usize| -> Vec<&CudaSlice<u16>> {
            ks.iter()
                .map(|ks| match self.dev(&ks[m]) {
                    DevWeight::Quant { buf, .. } => buf,
                    _ => unreachable!("grouped experts are quantized"),
                })
                .collect()
        };
        self.launch_group(fmt[0], &mats(0), x, &mut gy.slice_mut(..), n_ff, n_embd, 0)?;
        self.launch_group(fmt[1], &mats(1), x, &mut uy.slice_mut(..), n_ff, n_embd, 0)?;
        self.launch_silu_mul(&mut gy, &uy, k * n_ff)?;
        self.launch_group(fmt[2], &mats(2), &gy.slice(..), out, n_embd, n_ff, n_ff)
    }

    /// One matvec per matrix in `ws` (all `out_dim` × `in_dim` in `fmt`) in
    /// one launch: matrix e reads `x[e * x_stride..]` and writes
    /// `y[e * out_dim..]`.
    #[allow(clippy::too_many_arguments)]
    fn launch_group(
        &self,
        fmt: QFmt,
        ws: &[&CudaSlice<u16>],
        x: &CudaView<f32>,
        y: &mut CudaViewMut<f32>,
        out_dim: usize,
        in_dim: usize,
        x_stride: usize,
    ) -> Result<(), DriverError> {
        let k = ws.len();
        assert!((1..=GROUP_MAX).contains(&k));
        assert!(x.len() >= (k - 1) * x_stride + in_dim && y.len() >= k * out_dim);
        let mut ptrs = GroupPtrs([0; GROUP_MAX]);
        // The guards make the stream wait for earlier writes to the weights;
        // held until the launch is queued.
        let mut guards = Vec::with_capacity(k);
        for (p, w) in ptrs.0.iter_mut().zip(ws) {
            let (ptr, guard) = w.device_ptr(&self.stream);
            *p = ptr;
            guards.push(guard);
        }
        let (out_i, in_i, xs_i) = (out_dim as i32, in_dim as i32, x_stride as i32);
        let mut b = self
            .stream
            .launch_builder(&self.qkernels[fmt as usize].gmatvec);
        b.arg(&ptrs).arg(x).arg(y).arg(&out_i).arg(&in_i).arg(&xs_i);
        let cfg = LaunchConfig {
            grid_dim: (
                out_dim.div_ceil(ROWS_PER_BLOCK * fmt.rows_per_warp()) as u32,
                k as u32,
                1,
            ),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument types and order match the `gmatvec_*` kernels;
        // each of the k matrices holds out_dim rows of in_dim weights in
        // `fmt`, and x and y are large enough (asserted above).
        unsafe { b.launch(cfg) }?;
        drop(guards);
        Ok(())
    }

    /// out = down × (silu(gate × x) ⊙ (up × x)) for `nt` tokens, on device.
    fn ffn_dev(
        &self,
        ws: [&DevWeight; 3],
        x: &CudaView<f32>,
        out: &mut CudaViewMut<f32>,
        n_ff: usize,
        n_embd: usize,
        nt: usize,
    ) -> Result<(), DriverError> {
        if !uses_q8(ws) {
            return self.ffn_dev_q(ws, x, None, None, out, n_ff, n_embd, nt);
        }
        // x quantized once for gate and up; SwiGLU's output for down.
        let scratch = self.q8_input(nt * n_embd.max(n_ff).next_multiple_of(32))?;
        let xq = match uses_q8([ws[0], ws[1]]) && n_embd.is_multiple_of(32) {
            true => {
                self.quantize(x, &scratch, nt * n_embd)?;
                Some(&scratch)
            }
            false => None,
        };
        self.ffn_dev_q(ws, x, xq, Some(&scratch), out, n_ff, n_embd, nt)
    }

    /// [`Self::ffn_dev`], with x already quantized in `xq` if given, and
    /// the down projection's input quantized into `scratch` (room for
    /// `nt * n_ff`, and may be `xq`'s buffer) as SwiGLU computes it.
    #[allow(clippy::too_many_arguments)]
    fn ffn_dev_q(
        &self,
        ws: [&DevWeight; 3],
        x: &CudaView<f32>,
        xq: Option<&Q8Input>,
        scratch: Option<&Q8Input>,
        out: &mut CudaViewMut<f32>,
        n_ff: usize,
        n_embd: usize,
        nt: usize,
    ) -> Result<(), DriverError> {
        // SAFETY: both are written in full by the gate/up projections.
        let mut gy = unsafe { self.stream.alloc::<f32>(nt * n_ff) }?;
        let mut uy = unsafe { self.stream.alloc::<f32>(nt * n_ff) }?;
        let shape = (n_ff, n_embd, nt);
        self.ffn_dev_in(
            &|i| Ok(ws[i]),
            x,
            xq,
            scratch,
            (&mut gy, &mut uy),
            out,
            shape,
        )
    }

    /// [`Self::ffn_dev_q`] in the buffers `gy` and `uy` (room for `nt *
    /// n_ff` each), so it allocates nothing.
    #[allow(clippy::too_many_arguments)]
    fn ffn_dev_in<'w>(
        &'w self,
        ws: &dyn Fn(usize) -> Result<&'w DevWeight, DriverError>,
        x: &CudaView<f32>,
        xq: Option<&Q8Input>,
        scratch: Option<&Q8Input>,
        (gy, uy): (&mut CudaSlice<f32>, &mut CudaSlice<f32>),
        out: &mut CudaViewMut<f32>,
        (n_ff, n_embd, nt): (usize, usize, usize),
    ) -> Result<(), DriverError> {
        // Each weight is asked for just before its first use: one uploaded
        // for the call then copies while the GPU works on the one before.
        self.launch_wq(ws(0)?, x, xq, &mut gy.slice_mut(..), n_ff, n_embd, nt)?;
        self.launch_wq(ws(1)?, x, xq, &mut uy.slice_mut(..), n_ff, n_embd, nt)?;
        let wd = ws(2)?;
        // The projections above are queued before SwiGLU overwrites scratch.
        let gq = scratch.filter(|_| uses_q8([wd]) && n_ff.is_multiple_of(32));
        match gq {
            Some(gq) => self.launch_silu_mul_q8(gy, uy, gq, nt * n_ff)?,
            None => self.launch_silu_mul(gy, uy, nt * n_ff)?,
        }
        self.launch_wq(wd, &gy.slice(..), gq, out, n_embd, n_ff, nt)
    }

    /// y = rms_norm(x) * w for `nt` rows of `n`, and y quantized into `yq`
    /// if some of `ws`, the matrices y goes to, would use it.
    #[allow(clippy::too_many_arguments)]
    fn launch_rms_norm_for<'s, const K: usize>(
        &self,
        x: &CudaView<f32>,
        w: &CudaView<f32>,
        y: &mut CudaViewMut<f32>,
        yq: &'s Q8Input,
        ws: [&DevWeight; K],
        n: usize,
        nt: usize,
        eps: f32,
    ) -> Result<Option<&'s Q8Input>, DriverError> {
        if !uses_q8(ws) || !n.is_multiple_of(32) {
            self.launch_rms_norm(x, w, y, n, nt, eps)?;
            return Ok(None);
        }
        assert!(x.len() >= n * nt && y.len() >= n * nt && w.len() >= n && yq.q.len() >= n * nt);
        let n_i = n as i32;
        let mut b = self.stream.launch_builder(&self.rms_norm_q8);
        b.arg(x)
            .arg(w)
            .arg(y)
            .arg(&yq.q)
            .arg(&yq.d)
            .arg(&n_i)
            .arg(&eps);
        let threads = if n >= 2048 { 1024 } else { THREADS_PER_BLOCK };
        let cfg = LaunchConfig {
            grid_dim: (nt as u32, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument types and order match `rms_norm_rows_q8` (one
        // block of at most 1024 threads, a multiple of 32, per row); n % 32
        // == 0 and the sizes are checked above.
        unsafe { b.launch(cfg) }?;
        Ok(Some(yq))
    }

    /// In place: g = silu(g) ⊙ u over the first `n` elements (a multiple of
    /// 32), and g quantized into `gq`.
    fn launch_silu_mul_q8(
        &self,
        g: &mut CudaSlice<f32>,
        u: &CudaSlice<f32>,
        gq: &Q8Input,
        n: usize,
    ) -> Result<(), DriverError> {
        assert!(n.is_multiple_of(32) && g.len() >= n && u.len() >= n && gq.q.len() >= n);
        let len = n as i32;
        let mut b = self.stream.launch_builder(&self.silu_mul_q8);
        b.arg(g).arg(u).arg(&gq.q).arg(&gq.d).arg(&len);
        // SAFETY: argument types and order match `silu_mul_q8`; sizes checked
        // above, and blocks are whole warps.
        unsafe { b.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    /// In place: h += o over the first `n` elements.
    fn launch_add(
        &self,
        h: &mut CudaViewMut<f32>,
        o: &CudaView<f32>,
        n: usize,
    ) -> Result<(), DriverError> {
        assert!(h.len() >= n && o.len() >= n);
        let len = n as i32;
        let mut b = self.stream.launch_builder(&self.add);
        b.arg(h).arg(o).arg(&len);
        // SAFETY: argument types and order match `add_inplace`; both buffers
        // hold at least `n` elements (checked above).
        unsafe { b.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    /// y = rms_norm(x) * w for `nt` rows of `n`.
    fn launch_rms_norm(
        &self,
        x: &CudaView<f32>,
        w: &CudaView<f32>,
        y: &mut CudaViewMut<f32>,
        n: usize,
        nt: usize,
        eps: f32,
    ) -> Result<(), DriverError> {
        assert!(x.len() >= n * nt && y.len() >= n * nt && w.len() >= n);
        let n_i = n as i32;
        let mut b = self.stream.launch_builder(&self.rms_norm);
        b.arg(x).arg(w).arg(y).arg(&n_i).arg(&eps);
        // A long row gets more threads: one block's loads would otherwise
        // be issued a few at a time.
        let threads = if n >= 2048 { 1024 } else { THREADS_PER_BLOCK };
        let cfg = LaunchConfig {
            grid_dim: (nt as u32, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument types and order match `rms_norm_rows` (one block
        // of at most 1024 threads per row); sizes checked above.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    /// In place: g = silu(g) ⊙ u over the first `n` elements.
    fn launch_silu_mul(
        &self,
        g: &mut CudaSlice<f32>,
        u: &CudaSlice<f32>,
        n: usize,
    ) -> Result<(), DriverError> {
        assert!(g.len() >= n && u.len() >= n);
        let len = n as i32;
        let mut b = self.stream.launch_builder(&self.silu_mul);
        b.arg(g).arg(u).arg(&len);
        // SAFETY: argument types and order match `silu_mul`; both buffers
        // hold at least `n` elements (checked above).
        unsafe { b.launch(elementwise_cfg(n)) }?;
        Ok(())
    }
}

impl Inner {
    /// Make an F32 vector (a GGUF norm weight) resident. `Ok(None)` if it
    /// can't be cached right now.
    fn resident_norm(&mut self, m: &QMatrix) -> Result<Option<WeightKey>, DriverError> {
        let key = qmatrix_key(m);
        let stream = self.stream.clone();
        let upload = || {
            let (words, _) = m.data.as_chunks::<4>();
            let w: Vec<f32> = words.iter().map(|b| f32::from_le_bytes(*b)).collect();
            stream
                .clone_htod(&w)
                .map(DevWeight::Norm)
                .map_err(UploadError::Driver)
        };
        match self.cache.ensure(key, m.data.len(), upload) {
            Ok(true) => Ok(Some(key)),
            Ok(false) | Err(UploadError::NotFp16) => Ok(None),
            Err(UploadError::Driver(e)) => Err(e),
        }
    }

    fn norm(&self, key: &WeightKey) -> CudaView<'_, f32> {
        match self.dev(key) {
            DevWeight::Norm(b) => b.slice(..),
            _ => unreachable!("norm keys hold norm weights"),
        }
    }

    /// Make every weight of `layers` resident, or none if they don't all fit.
    fn resident_decode(
        &mut self,
        layers: &[DecodeLayer],
    ) -> Result<Option<Vec<DecodeKeys>>, DriverError> {
        fn matrices<'a>(l: &DecodeLayer<'a>) -> [QMatrix<'a>; 7] {
            [l.q, l.k, l.v, l.o, l.gate, l.up, l.down]
        }
        let missing: usize = layers
            .iter()
            .flat_map(|l| {
                let norms = [
                    (l.attn_norm, l.attn_norm.data.len()),
                    (l.ffn_norm, l.ffn_norm.data.len()),
                ];
                matrices(l)
                    .map(|m| (m, device_bytes(&m)))
                    .into_iter()
                    .chain(norms)
            })
            .filter(|(m, _)| !self.cache.contains(&qmatrix_key(m)))
            .map(|(_, bytes)| bytes)
            .sum();
        if missing > 0 && !self.cache.can_admit(missing) {
            return Ok(None);
        }
        let mut keys = Vec::with_capacity(layers.len());
        for l in layers {
            let mut q = |m: &QMatrix| self.resident_q(m);
            let (Some(kq), Some(kk), Some(kv), Some(ko)) = (q(&l.q)?, q(&l.k)?, q(&l.v)?, q(&l.o)?)
            else {
                return Ok(None);
            };
            let Some(ffn) = self.resident_ffn(&l.gate, &l.up, &l.down)? else {
                return Ok(None);
            };
            let (Some(attn_norm), Some(ffn_norm)) = (
                self.resident_norm(&l.attn_norm)?,
                self.resident_norm(&l.ffn_norm)?,
            ) else {
                return Ok(None);
            };
            keys.push(DecodeKeys {
                q: kq,
                k: kk,
                v: kv,
                o: ko,
                ffn,
                attn_norm,
                ffn_norm,
            });
        }
        Ok(Some(keys))
    }

    /// The keys of `head`'s weights if its matrix is resident (it was placed
    /// on this GPU); `Ok(None)` if not. Never uploads the matrix: that
    /// could evict others to make room.
    fn resident_head(&mut self, head: &DecodeHead) -> Result<Option<HeadKeys>, DriverError> {
        if !self.cache.contains(&qmatrix_key(&head.output)) {
            return Ok(None);
        }
        let (Some(output), Some(norm)) = (
            self.resident_q(&head.output)?,
            self.resident_norm(&head.norm)?,
        ) else {
            return Ok(None);
        };
        Ok(Some(HeadKeys {
            norm,
            output,
            vocab: head.output.rows,
            eps: head.eps,
        }))
    }

    /// Size `kv` for at least `needed` positions of `n_layers` layers. Growing
    /// it starts a fresh copy, filled again by `sync_kv`. `Ok(false)` if there
    /// isn't enough free VRAM.
    fn ensure_kv(
        &self,
        kv: &mut GpuKv,
        n_layers: usize,
        kv_dim: usize,
        needed: usize,
        max_len: usize,
    ) -> Result<bool, DriverError> {
        if kv.k.is_some()
            && kv.cap >= needed
            && kv.kv_dim == kv_dim
            && kv.mirrored.len() == n_layers
        {
            return Ok(true);
        }
        let cap = needed
            .next_multiple_of(KV_CHUNK)
            .max(kv.cap * 2)
            .min(max_len.max(needed));
        *kv = GpuKv::default();
        let n = n_layers * cap * kv_dim;
        let (free, _) = self.ctx.mem_get_info()?;
        if free < 2 * n * std::mem::size_of::<f32>() + KV_HEADROOM {
            return Ok(false);
        }
        // SAFETY: rows are only read after `sync_kv` or the decode wrote them.
        kv.k = Some(unsafe { self.stream.alloc::<f32>(n) }?);
        kv.v = Some(unsafe { self.stream.alloc::<f32>(n) }?);
        kv.cap = cap;
        kv.kv_dim = kv_dim;
        kv.mirrored = vec![0; n_layers];
        Ok(true)
    }

    /// Upload the rows of `layers` that `kv` doesn't hold yet, or that changed
    /// since it did. `Ok(false)` if a row has the wrong length.
    fn sync_kv(&self, kv: &mut GpuKv, layers: &mut [LayerKvCache]) -> Result<bool, DriverError> {
        let (cap, kv_dim) = (kv.cap, kv.kv_dim);
        let (Some(kb), Some(vb)) = (kv.k.as_mut(), kv.v.as_mut()) else {
            return Ok(false);
        };
        for (l, layer) in layers.iter_mut().enumerate() {
            let len = layer.seq_len();
            let from = kv.mirrored[l].min(layer.unchanged_prefix());
            if from < len {
                let rows = [&layer.keys[from..len], &layer.values[from..len]];
                if rows
                    .iter()
                    .flat_map(|r| r.iter())
                    .any(|r| r.len() != kv_dim)
                {
                    return Ok(false);
                }
                let span = l * cap * kv_dim + from * kv_dim..l * cap * kv_dim + len * kv_dim;
                for (rows, buf) in rows.into_iter().zip([&mut *kb, &mut *vb]) {
                    let host = rows.concat();
                    self.stream
                        .memcpy_htod(&host, &mut buf.slice_mut(span.clone()))?;
                }
            }
            kv.mirrored[l] = len;
            layer.mark_unchanged();
        }
        Ok(true)
    }

    /// The decode of `nt` consecutive tokens through all `layers`, on device.
    /// Returns their output hidden states (token-major), then for each layer
    /// the tokens' new K rows followed by their new V rows.
    ///
    /// The work runs in buffers kept in `kv`, reading the position from
    /// device memory, so it is captured into a CUDA graph the first time
    /// for each token count and replayed after that: one launch instead of
    /// about twenty per layer, which is most of a small model's time. It is
    /// captured again when the weight cache drops anything (a weight could
    /// then live elsewhere) or the buffers are reallocated.
    #[allow(clippy::too_many_arguments)]
    fn decode_dev(
        &self,
        layers: &[DecodeLayer],
        keys: &[DecodeKeys],
        head: Option<&HeadKeys>,
        kv: &mut GpuKv,
        hidden: &[f32],
        nt: usize,
        seq: usize,
        position: usize,
        shape: &DecodeShape,
    ) -> Result<Vec<f32>, DriverError> {
        let (n_embd, n_layers) = (hidden.len() / nt, layers.len());
        let (q_dim, kv_dim) = (
            shape.n_head * shape.head_dim,
            shape.n_head_kv * shape.head_dim,
        );
        let n_ff = layers.iter().map(|l| l.gate.rows).max().unwrap_or(0);
        let dims = [n_embd, q_dim, kv_dim, n_ff, n_layers];
        let vocab = head.map_or(0, |h| h.vocab);
        if kv
            .work
            .as_ref()
            .is_none_or(|w| w.nt < nt || w.dims != dims || w.vocab < vocab)
        {
            kv.graphs.clear();
            kv.work = None;
            let cap_nt = nt.max(DECODE_WORK_TOKENS);
            kv.work = Some(self.decode_work(cap_nt, dims, vocab, kv.cap, shape.n_head)?);
        }
        let evictions = self.cache.evictions();
        let GpuKv {
            k,
            v,
            cap,
            work,
            graphs,
            no_graph,
            ..
        } = kv;
        let (Some(kb), Some(vb)) = (k.as_mut(), v.as_mut()) else {
            unreachable!("ensure_kv allocated both");
        };
        let work = work.as_mut().expect("allocated above");
        let cap = *cap;
        self.stream
            .memcpy_htod(hidden, &mut work.x.slice_mut(..hidden.len()))?;
        self.stream
            .memcpy_htod(&[position as i32, seq as i32], &mut work.at)?;

        if graphs.len() < 2 * nt {
            graphs.resize_with(2 * nt, || None);
        }
        let graph = &mut graphs[2 * (nt - 1) + head.is_some() as usize];
        if graph.as_ref().is_some_and(|(_, n)| *n != evictions) {
            *graph = None;
        }
        if graph.is_none() && !*no_graph {
            self.stream
                .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let encoded = self.decode_encode(layers, keys, head, (kb, vb, cap), work, nt, shape);
            let captured = self.stream.end_capture(CUgraphInstantiate_flags(0));
            match (encoded, captured) {
                (Ok(()), Ok(Some(g))) => *graph = Some((g, evictions)),
                (encoded, captured) => {
                    warn!(
                        "CUDA graph capture of the decode failed ({:?}, {:?}); \
                         launching its kernels one by one",
                        encoded.err(),
                        captured.err()
                    );
                    *no_graph = true;
                }
            }
        }
        match graph {
            Some((g, _)) => g.launch()?,
            None => self.decode_encode(layers, keys, head, (kb, vb, cap), work, nt, shape)?,
        }
        let len = nt * (n_embd + n_layers * 2 * kv_dim + vocab);
        self.stream.clone_dtoh(&work.out.slice(..len))
    }

    /// Buffers for the decode of up to `nt` tokens with the sizes `dims`
    /// (see [`DecodeWork`]), logits of `vocab` and a cache of `cap` rows.
    fn decode_work(
        &self,
        nt: usize,
        dims: [usize; 5],
        vocab: usize,
        cap: usize,
        n_head: usize,
    ) -> Result<DecodeWork, DriverError> {
        let [n_embd, q_dim, kv_dim, n_ff, n_layers] = dims;
        // SAFETY: each buffer is written before it is read.
        let a = |len: usize| unsafe { self.stream.alloc::<f32>(len) };
        let widest = n_embd.max(q_dim).max(n_ff).next_multiple_of(32);
        Ok(DecodeWork {
            nt,
            dims,
            vocab,
            x: a(nt * n_embd)?,
            xn: a(nt * n_embd)?,
            q: a(nt * q_dim)?,
            k_new: a(nt * kv_dim)?,
            v_new: a(nt * kv_dim)?,
            attn: a(nt * q_dim)?,
            tmp: a(nt * n_embd)?,
            gy: a(nt * n_ff)?,
            uy: a(nt * n_ff)?,
            scores: a(n_head * cap)?,
            out: a(nt * (n_embd + n_layers * 2 * kv_dim + vocab))?,
            scratch: self.q8_input(nt * widest)?,
            at: self.stream.alloc_zeros::<i32>(2)?,
        })
    }

    /// Queue the decode of `nt` tokens from `b.x` into `b.out`, and the
    /// output head if given: only launches, reading the position and cache
    /// length from `b.at`, so the queue can be captured as a graph.
    #[allow(clippy::too_many_arguments)]
    fn decode_encode(
        &self,
        layers: &[DecodeLayer],
        keys: &[DecodeKeys],
        head: Option<&HeadKeys>,
        (kb, vb, cap): (&mut CudaSlice<f32>, &mut CudaSlice<f32>, usize),
        b: &mut DecodeWork,
        nt: usize,
        shape: &DecodeShape,
    ) -> Result<(), DriverError> {
        let DecodeShape {
            n_head,
            n_head_kv,
            head_dim,
            rope_theta,
            eps,
        } = *shape;
        let [n_embd, q_dim, kv_dim, _, n_layers] = b.dims;
        let (n, rows, layer_len) = (nt * n_embd, nt * kv_dim, cap * kv_dim);
        let DecodeWork {
            x,
            xn,
            q,
            k_new,
            v_new,
            attn,
            tmp,
            gy,
            uy,
            scores,
            out,
            scratch,
            at,
            ..
        } = b;
        let (posd, seqd) = (at.slice(0..1), at.slice(1..2));
        for (l, (layer, k)) in layers.iter().zip(keys).enumerate() {
            let projections = [
                (self.dev(&k.q), &mut *q, q_dim),
                (self.dev(&k.k), &mut *k_new, kv_dim),
                (self.dev(&k.v), &mut *v_new, kv_dim),
            ];
            let ws = [projections[0].0, projections[1].0, projections[2].0];
            // Inputs quantized once for all the matrices that read them.
            let xq = self.launch_rms_norm_for(
                &x.slice(..),
                &self.norm(&k.attn_norm),
                &mut xn.slice_mut(..),
                scratch,
                ws,
                n_embd,
                nt,
                eps,
            )?;
            for (w, y, rows) in projections {
                self.launch_wq(w, &xn.slice(..), xq, &mut y.slice_mut(..), rows, n_embd, nt)?;
            }
            for t in 0..nt {
                let qt = &mut q.slice_mut(t * q_dim..(t + 1) * q_dim);
                self.launch_rope(qt, n_head, head_dim, t, rope_theta, &posd)?;
                let kt = &mut k_new.slice_mut(t * kv_dim..(t + 1) * kv_dim);
                self.launch_rope(kt, n_head_kv, head_dim, t, rope_theta, &posd)?;
            }
            // The tokens' rows go in the cache after its contents, and out.
            let cached = l * layer_len..(l + 1) * layer_len;
            let new_kv = n + l * 2 * rows;
            self.launch_kv_append(
                (&k_new.slice(..rows), &v_new.slice(..rows)),
                &mut kb.slice_mut(cached.clone()),
                &mut vb.slice_mut(cached.clone()),
                &mut out.slice_mut(new_kv..new_kv + 2 * rows),
                kv_dim,
                &seqd,
            )?;
            // Token t attends to the cache and to tokens 0..=t; the output
            // is quantized there for wo if it takes int8 inputs.
            let wo = self.dev(&k.o);
            let aq = (uses_q8([wo]) && head_dim.is_multiple_of(32)).then_some(&*scratch);
            for t in 0..nt {
                self.launch_attn(
                    &q.slice(t * q_dim..(t + 1) * q_dim),
                    (&kb.slice(cached.clone()), &vb.slice(cached.clone())),
                    &mut attn.slice_mut(t * q_dim..(t + 1) * q_dim),
                    aq.map(|s| (s, t * q_dim)),
                    (&mut scores.slice_mut(..), cap),
                    (t + 1, &seqd),
                    shape,
                )?;
            }
            self.launch_wq(
                wo,
                &attn.slice(..),
                aq,
                &mut tmp.slice_mut(..),
                n_embd,
                q_dim,
                nt,
            )?;
            self.launch_add(&mut x.slice_mut(..), &tmp.slice(..), n)?;
            let ffn_in = [self.dev(&k.ffn[0]), self.dev(&k.ffn[1])];
            let fq = self.launch_rms_norm_for(
                &x.slice(..),
                &self.norm(&k.ffn_norm),
                &mut xn.slice_mut(..),
                scratch,
                ffn_in,
                n_embd,
                nt,
                eps,
            )?;
            let ffn = k.ffn.each_ref().map(|k| self.dev(k));
            self.ffn_dev_in(
                &|i| Ok(ffn[i]),
                &xn.slice(..),
                fq,
                Some(&*scratch),
                (&mut *gy, &mut *uy),
                &mut tmp.slice_mut(..),
                (layer.gate.rows, n_embd, nt),
            )?;
            self.launch_add(&mut x.slice_mut(..), &tmp.slice(..), n)?;
        }
        if let Some(h) = head {
            // The final norm, quantized for the head as the layers' norms
            // are, then the logits after the new cache rows.
            let w = self.dev(&h.output);
            let hq = self.launch_rms_norm_for(
                &x.slice(..),
                &self.norm(&h.norm),
                &mut xn.slice_mut(..),
                scratch,
                [w],
                n_embd,
                nt,
                h.eps,
            )?;
            let at = n + n_layers * 2 * rows;
            let logits = &mut out.slice_mut(at..at + nt * h.vocab);
            self.launch_wq(w, &xn.slice(..), hq, logits, h.vocab, n_embd, nt)?;
        }
        self.stream
            .memcpy_dtod(&x.slice(..n), &mut out.slice_mut(..n))
    }

    /// The new rows `k` and `v` into the layer caches `kc` and `vc` from the
    /// row `*seqd` on, and into `out` as `[k | v]`.
    fn launch_kv_append(
        &self,
        (k, v): (&CudaView<f32>, &CudaView<f32>),
        kc: &mut CudaViewMut<f32>,
        vc: &mut CudaViewMut<f32>,
        out: &mut CudaViewMut<f32>,
        kv_dim: usize,
        seqd: &CudaView<i32>,
    ) -> Result<(), DriverError> {
        let rows = k.len();
        assert!(v.len() == rows && out.len() >= 2 * rows && seqd.len() == 1);
        let (rows_i, kv_dim_i) = (rows as i32, kv_dim as i32);
        let mut b = self.stream.launch_builder(&self.kv_append);
        b.arg(k).arg(v).arg(kc).arg(vc).arg(out);
        b.arg(&rows_i).arg(&kv_dim_i).arg(seqd);
        // SAFETY: argument types and order match `kv_append`; k, v and out
        // sized as asserted, and the caller keeps *seqd * kv_dim + rows
        // within kc and vc (decode_tokens checks seq + n_tok <= cap).
        unsafe { b.launch(elementwise_cfg(rows)) }?;
        Ok(())
    }

    /// RoPE in place on `n_heads` consecutive heads of `x`.
    /// The position is `offset` plus `*posd`.
    fn launch_rope(
        &self,
        x: &mut CudaViewMut<f32>,
        n_heads: usize,
        head_dim: usize,
        offset: usize,
        theta: f32,
        posd: &CudaView<i32>,
    ) -> Result<(), DriverError> {
        let pairs = n_heads * head_dim / 2;
        assert!(x.len() >= n_heads * head_dim && posd.len() == 1);
        let (nh, hd, pos) = (n_heads as i32, head_dim as i32, offset as i32);
        let mut b = self.stream.launch_builder(&self.rope);
        b.arg(x).arg(&nh).arg(&hd).arg(&pos).arg(&theta).arg(posd);
        // SAFETY: argument types and order match `rope_pairs`; x holds
        // n_heads * head_dim elements (asserted).
        unsafe { b.launch(elementwise_cfg(pairs)) }?;
        Ok(())
    }

    /// Attention of the query heads in `q` over the first `offset +
    /// *seqd` rows of the layer caches `k`, `v` (rows `kv_dim` floats),
    /// into `out`, and quantized into `outq` from the offset given too if
    /// given (head_dim a multiple of 32). `scores` holds `stride` floats
    /// per head; the caller keeps the row count within `stride` and the
    /// caches (decode_tokens checks seq + n_tok <= cap).
    #[allow(clippy::too_many_arguments)]
    fn launch_attn(
        &self,
        q: &CudaView<f32>,
        (k, v): (&CudaView<f32>, &CudaView<f32>),
        out: &mut CudaViewMut<f32>,
        outq: Option<(&Q8Input, usize)>,
        (scores, stride): (&mut CudaViewMut<f32>, usize),
        (offset, seqd): (usize, &CudaView<i32>),
        shape: &DecodeShape,
    ) -> Result<(), DriverError> {
        let (n_head, n_head_kv, head_dim) = (shape.n_head, shape.n_head_kv, shape.head_dim);
        let kv_dim = n_head_kv * head_dim;
        assert!(q.len() >= n_head * head_dim && out.len() >= n_head * head_dim);
        assert!(k.len() >= stride * kv_dim && v.len() >= stride * kv_dim);
        assert!(scores.len() >= n_head * stride && seqd.len() == 1);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let (sl, st, nh, nkv, hd) = (
            offset as i32,
            stride as i32,
            n_head as i32,
            n_head_kv as i32,
            head_dim as i32,
        );
        let q_dim = n_head * head_dim;
        let views = outq.map(|(xq, at)| {
            assert!(head_dim.is_multiple_of(32) && xq.q.len() >= at + q_dim);
            (
                xq.q.slice(at..at + q_dim),
                xq.d.slice(at / 32..(at + q_dim) / 32),
            )
        });
        let null = 0u64;
        let mut b = self.stream.launch_builder(&self.attn);
        b.arg(q).arg(k).arg(v).arg(out).arg(scores);
        b.arg(&sl).arg(&st).arg(&nh).arg(&nkv).arg(&hd).arg(&scale);
        match &views {
            Some((oq, od)) => b.arg(oq).arg(od),
            None => b.arg(&null).arg(&null),
        };
        b.arg(seqd);
        let cfg = LaunchConfig {
            grid_dim: (n_head as u32, 1, 1),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument types and order match `attn_decode` (one block per
        // head; outq and outd null or q_dim bytes and q_dim / 32 scales);
        // sizes asserted above, the row count kept within them by the caller.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }
}

/// One thread per element.
fn elementwise_cfg(n: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n.div_ceil(THREADS_PER_BLOCK as usize) as u32, 1, 1),
        block_dim: (THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// One warp per output row, `n_tok.div_ceil(tile)` token tiles in y.
fn tiled_cfg(rows: usize, n_tok: usize, tile: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (
            rows.div_ceil(ROWS_PER_BLOCK) as u32,
            n_tok.div_ceil(tile) as u32,
            1,
        ),
        block_dim: (THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// One warp per output row.
fn rows_cfg(rows: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (rows.div_ceil(ROWS_PER_BLOCK) as u32, 1, 1),
        block_dim: (THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn upload_f16(
    stream: &Arc<CudaStream>,
    staging: Option<&mut Staging>,
    w: &[f32],
) -> Result<CudaSlice<u16>, UploadError> {
    let Some(st) = staging else {
        let mut h = vec![half::f16::ZERO; w.len()];
        if !to_f16(w, &mut h) {
            return Err(UploadError::NotFp16);
        }
        return stream
            .clone_htod(h.reinterpret_cast())
            .map_err(UploadError::Driver);
    };
    upload_staged(stream, st, w.len(), |first, dst| {
        to_f16(&w[first..first + dst.len()], dst.reinterpret_cast_mut())
    })
}

/// Copy `n` u16 values to a new device buffer through the two pinned
/// staging buffers. `fill(first, dst)` writes values `first..first +
/// dst.len()` into pinned memory, so filling one piece overlaps with the
/// copy of the previous one; it returns `false` to abort the upload.
fn upload_staged(
    stream: &Arc<CudaStream>,
    st: &mut Staging,
    n: usize,
    fill: impl Fn(usize, &mut [u16]) -> bool,
) -> Result<CudaSlice<u16>, UploadError> {
    // SAFETY: every element is written by the copies below before use.
    let mut dst = unsafe { stream.alloc::<u16>(n) }.map_err(UploadError::Driver)?;
    upload_staged_into(stream, st, &mut dst, fill)?;
    Ok(dst)
}

/// [`upload_staged`] into `dst`, already allocated (and usable by `stream`).
fn upload_staged_into(
    stream: &Arc<CudaStream>,
    st: &mut Staging,
    dst: &mut CudaSlice<u16>,
    fill: impl Fn(usize, &mut [u16]) -> bool,
) -> Result<(), UploadError> {
    let n = dst.len();
    for (i, at) in (0..n).step_by(STAGING_ELEMS).enumerate() {
        let len = STAGING_ELEMS.min(n - at);
        let slot = i % 2;
        // Wait until the GPU has finished reading this buffer's last piece.
        st.copied[slot].synchronize().map_err(UploadError::Driver)?;
        let buf = st.bufs[slot].as_mut_slice().map_err(UploadError::Driver)?;
        let buf = &mut buf[..len];
        if !fill(at, buf) {
            // Earlier pieces may still be copying out of the staging buffers.
            stream.synchronize().map_err(UploadError::Driver)?;
            return Err(UploadError::NotFp16);
        }
        // Queued without waiting: cudarc's `memcpy_htod` takes a plain slice
        // as pageable memory and waits for the copy, so filling the other
        // buffer would never overlap with it.
        {
            let mut part = dst.slice_mut(at..at + len);
            let (ptr, _guard) = cudarc::driver::DevicePtrMut::device_ptr_mut(&mut part, stream);
            // SAFETY: `buf` is pinned and holds `len` values, `part` has room
            // for them; `buf` is not written again until `copied[slot]`
            // (recorded below) says the copy is done, and the staging
            // buffers live as long as the backend.
            unsafe { cudarc::driver::result::memcpy_htod_async(ptr, &*buf, stream.cu_stream()) }
                .map_err(UploadError::Driver)?;
        }
        st.copied[slot]
            .record(stream)
            .map_err(UploadError::Driver)?;
    }
    Ok(())
}

/// `dst[i]` = little-endian u16 from bytes `2i, 2i + 1` of `src`, in parallel.
fn bytes_to_u16(src: &[u8], dst: &mut [u16]) {
    crate::parallel::par_rows(dst, src.len(), |first, out| {
        let src = &src[2 * first..2 * (first + out.len())];
        for (d, c) in out.iter_mut().zip(src.as_chunks::<2>().0) {
            *d = u16::from_le_bytes(*c);
        }
    });
}

/// Upload a GGUF matrix: its raw blocks when a kernel can read them, else
/// decoded and converted to fp16.
fn upload_q(
    stream: &Arc<CudaStream>,
    staging: Option<&mut Staging>,
    m: &QMatrix,
) -> Result<DevWeight, UploadError> {
    if let Some(fmt) = device_format(m) {
        let n = m.data.len() / 2;
        let buf = match staging {
            Some(st) => upload_staged(stream, st, n, |first, dst| {
                bytes_to_u16(&m.data[2 * first..2 * (first + dst.len())], dst);
                true
            })?,
            None => {
                let mut h = vec![0u16; n];
                bytes_to_u16(m.data, &mut h);
                stream.clone_htod(&h).map_err(UploadError::Driver)?
            }
        };
        return Ok(DevWeight::Quant { buf, fmt });
    }
    let w = crate::model::dequant::dequantize(m.data, m.dtype, m.rows * m.cols)
        .map_err(|_| UploadError::NotFp16)?;
    upload_f16(stream, staging, &w).map(DevWeight::F16)
}

/// Convert `src` to fp16 in `dst`, in parallel. Returns `false` if a finite
/// value is outside the fp16 range. Only `src` is read, so `dst` may be
/// write-combined memory.
fn to_f16(src: &[f32], dst: &mut [half::f16]) -> bool {
    use std::sync::atomic::{AtomicBool, Ordering};
    let overflow = AtomicBool::new(false);
    crate::parallel::par_rows(dst, src.len() * 8, |first, out| {
        let src = &src[first..first + out.len()];
        if src.iter().any(|v| v.is_finite() && v.abs() >= F16_OVERFLOW) {
            overflow.store(true, Ordering::Relaxed);
            return;
        }
        out.convert_from_f32_slice(src);
    });
    !overflow.into_inner()
}

/// A setting given as one number or several separated by commas. `None` if it
/// isn't set.
fn env_list(name: &str) -> Result<Option<Vec<usize>>, String> {
    let Ok(v) = std::env::var(name) else {
        return Ok(None);
    };
    parse_list(&v).map_err(|e| format!("{name}={v}: {e}"))
}

fn parse_list(v: &str) -> Result<Option<Vec<usize>>, String> {
    if v.trim().is_empty() {
        return Ok(None);
    }
    v.split(',')
        .map(|n| {
            n.trim()
                .parse()
                .map_err(|_| format!("{n:?} is not a number"))
        })
        .collect::<Result<_, _>>()
        .map(Some)
}

fn init() -> Result<Vec<CudaGpu>, String> {
    if std::env::var_os("SSD_LLM_NO_CUDA").is_some_and(|v| !v.is_empty() && v != "0") {
        return Err("disabled by SSD_LLM_NO_CUDA".into());
    }
    add_cuda_dll_dirs();
    // cudarc panics when the driver library can't be loaded (no NVIDIA
    // driver installed); treat that as "no GPU" without printing a panic.
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = std::panic::catch_unwind(init_devices);
    std::panic::set_hook(prev_hook);
    let gpus = match result {
        Ok(r) => r?,
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            return Err(format!("CUDA libraries could not be loaded: {msg}"));
        }
    };
    for gpu in &gpus {
        tracing::debug!("CUDA backend ready: {}", gpu.description());
    }
    Ok(gpus)
}

/// The Windows CUDA installer doesn't always put the toolkit's DLL folder on
/// PATH (CUDA 13 moved the DLLs to `bin\x64`), so NVRTC isn't found even
/// though it's installed. Append `%CUDA_PATH%\bin\x64` and `%CUDA_PATH%\bin`
/// (or the newest default install folder) to this process's PATH before
/// cudarc loads the libraries.
fn add_cuda_dll_dirs() {
    #[cfg(windows)]
    {
        // CUDA_PATH is set by the installer, but terminals opened before the
        // install don't have it: fall back to the newest default v13.x folder.
        let root = std::env::var_os("CUDA_PATH")
            .map(std::path::PathBuf::from)
            .or_else(newest_default_cuda_dir);
        let Some(root) = root else {
            return;
        };
        let mut paths: Vec<_> = std::env::var_os("PATH")
            .map(|p| std::env::split_paths(&p).collect())
            .unwrap_or_default();
        for dir in [root.join("bin").join("x64"), root.join("bin")] {
            if dir.is_dir() && !paths.contains(&dir) {
                paths.push(dir);
            }
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            // Windows: the environment is guarded by a process-wide lock, so
            // this is sound even with other threads running.
            std::env::set_var("PATH", joined);
        }
    }
}

#[cfg(windows)]
fn newest_default_cuda_dir() -> Option<std::path::PathBuf> {
    let base = std::path::PathBuf::from(std::env::var_os("ProgramFiles")?)
        .join("NVIDIA GPU Computing Toolkit")
        .join("CUDA");
    let version = |name: &str| -> Option<(u32, u32)> {
        let (major, minor) = name.strip_prefix('v')?.split_once('.')?;
        Some((major.parse().ok()?, minor.parse().ok()?))
    };
    std::fs::read_dir(&base)
        .ok()?
        .filter_map(|e| {
            let name = e.ok()?.file_name().into_string().ok()?;
            let v = version(&name)?;
            (v.0 == 13).then_some((v, name))
        })
        .max()
        .map(|(_, name)| base.join(name))
}

/// Set up the GPUs `SSD_LLM_CUDA_DEVICE` names, or all of them with the most
/// free VRAM first. One that can't be used is left out with a warning; it is
/// an error only if none is left.
fn init_devices() -> Result<Vec<CudaGpu>, String> {
    let count = CudaContext::device_count().map_err(|e| format!("CUDA driver: {e}"))?;
    if count <= 0 {
        return Err("no CUDA devices found".into());
    }
    let count = count as usize;
    let chosen = env_list("SSD_LLM_CUDA_DEVICE")?;
    let budgets = env_list("SSD_LLM_CUDA_VRAM_MB")?;
    if let Some(o) = chosen.iter().flatten().find(|&&o| o >= count) {
        return Err(format!(
            "SSD_LLM_CUDA_DEVICE names GPU {o} but only {count} device(s) present"
        ));
    }
    let mut errors = Vec::new();
    let mut found = Vec::new();
    for ordinal in chosen.clone().unwrap_or_else(|| (0..count).collect()) {
        let ctx = CudaContext::new(ordinal)
            .and_then(|ctx| ctx.mem_get_info().map(|(free, _)| (ordinal, ctx, free)));
        match ctx {
            Ok(c) => found.push(c),
            Err(e) => errors.push(format!("GPU {ordinal}: CUDA context: {e}")),
        }
    }
    if chosen.is_none() {
        found.sort_by_key(|&(_, _, free)| std::cmp::Reverse(free));
    }
    // A GPU named more than once shares its free VRAM between its entries.
    let budget = |i: usize, ordinal: usize, free: usize| match budgets.as_deref() {
        Some(b) => b.get(i).or(b.last()).map_or(0, |mb| mb << 20),
        None => {
            let shares = found.iter().filter(|f| f.0 == ordinal).count();
            free.saturating_sub(VRAM_RESERVE) / shares.max(1)
        }
    };
    // Compiling the kernels takes a while: set the GPUs up side by side.
    let built: Vec<(usize, Result<CudaGpu, String>)> = std::thread::scope(|s| {
        let jobs: Vec<_> = found
            .iter()
            .enumerate()
            .map(|(i, (ordinal, ctx, free))| {
                let budget = budget(i, *ordinal, *free);
                (*ordinal, s.spawn(move || init_device(ctx.clone(), budget)))
            })
            .collect();
        jobs.into_iter()
            .map(|(o, j)| (o, j.join().unwrap_or_else(|p| std::panic::resume_unwind(p))))
            .collect()
    });
    let mut gpus = Vec::new();
    for (ordinal, gpu) in built {
        match gpu {
            Ok(mut gpu) => {
                gpu.index = gpus.len();
                gpus.push(gpu);
            }
            Err(e) => errors.push(format!("GPU {ordinal}: {e}")),
        }
    }
    if gpus.is_empty() {
        return Err(errors.join("; "));
    }
    for e in errors {
        warn!("CUDA: not using {e}");
    }
    Ok(gpus)
}

/// Set up one GPU with `budget` bytes for weights.
fn init_device(ctx: Arc<CudaContext>, budget: usize) -> Result<CudaGpu, String> {
    ctx.bind_to_thread()
        .map_err(|e| format!("CUDA context: {e}"))?;
    let name = ctx.name().unwrap_or_else(|_| "NVIDIA GPU".into());
    let attr = |a| ctx.attribute(a).map_err(|e| format!("device query: {e}"));
    let cc = (
        attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
        attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
    );
    let (_, total) = ctx.mem_get_info().map_err(|e| format!("VRAM query: {e}"))?;

    let module = load_kernels(&ctx, cc)?;
    let load = |n: &str| {
        module
            .load_function(n)
            .map_err(|e| format!("kernel {n}: {e}"))
    };
    let matvec = load("matvec_f16w")?;
    let gate_up = load("swiglu_gate_up_f16w")?;
    let matmul = load("matmul_f16w")?;
    let silu_mul = load("silu_mul")?;
    let add = load("add_inplace")?;
    let rms_norm = load("rms_norm_rows")?;
    let rope = load("rope_pairs")?;
    let attn = load("attn_decode")?;
    let kv_append = load("kv_append")?;
    let g4 = Gemma4Kernels {
        gelu_mul: load("gelu_mul")?,
        rms_plain: load("rms_norm_plain")?,
        rope: load("rope_neox_freqs")?,
        add_norm: load("add_norm_scale")?,
        axpy: load("axpy")?,
        softcap: load("softcap")?,
        kv_store: load("kv_store_at")?,
        attn_split: load("attn_split")?,
        attn_combine: load("attn_combine")?,
    };
    let quantize_q8 = load("quantize_q8")?;
    let rms_norm_q8 = load("rms_norm_rows_q8")?;
    let silu_mul_q8 = load("silu_mul_q8")?;
    let attn_prefill = [
        load("attn_prefill_64")?,
        load("attn_prefill_128")?,
        load("attn_prefill_256")?,
    ];
    let attn_prefill_tc = if tensor_cores(cc) {
        Some([load("attn_prefill_tc_64")?, load("attn_prefill_tc_128")?])
    } else {
        None
    };
    let layer_k = LayerKernels {
        head_norm_rope: load("head_norm_rope")?,
        sigmoid_mul: load("sigmoid_mul")?,
    };
    let qkernels = QFMT_NAMES
        .iter()
        .map(|n| {
            Ok(QKernels {
                matvec: load(&format!("matvec_{n}"))?,
                gmatvec: load(&format!("gmatvec_{n}"))?,
                mmq: [
                    load(&format!("mmq1_{n}"))?,
                    load(&format!("mmq2_{n}"))?,
                    load(&format!("mmq4_{n}"))?,
                    load(&format!("mmq8_{n}"))?,
                ],
                tc: if tensor_cores(cc) {
                    Some(load(&format!("mmqtc_{n}"))?)
                } else {
                    None
                },
            })
        })
        .collect::<Result<Vec<_>, String>>()?;

    // All of this GPU's work goes to this one stream, in order, so cudarc's cross-stream
    // event tracking would only add an event pair to every allocation. A
    // created stream (unlike the legacy default one) can be captured into a
    // CUDA graph, as the Gemma 4 decode does. The one exception, uploads
    // for a single call on `copy`, waits for and is waited for with
    // explicit events (`CallWeights::get`).
    // SAFETY: buffers are shared between the two streams only through those
    // events, and none between GPUs.
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.new_stream().map_err(|e| format!("CUDA stream: {e}"))?;
    let copy = ctx.new_stream().map_err(|e| format!("CUDA stream: {e}"))?;
    let staging = Staging::new(&ctx)
        .map_err(|e| warn!("pinned staging buffers unavailable, uploads will be slower: {e}"))
        .ok();

    let gpu = CudaGpu {
        index: 0, // set by the caller
        name,
        compute_capability: cc,
        total_mem: total,
        budget,
        inner: Mutex::new(Inner {
            ctx,
            stream,
            copy,
            _module: module,
            matvec,
            gate_up,
            matmul,
            silu_mul,
            add,
            rms_norm,
            rope,
            attn,
            kv_append,
            g4,
            qkernels,
            quantize_q8,
            rms_norm_q8,
            silu_mul_q8,
            attn_prefill,
            attn_prefill_tc,
            attn_tc: std::env::var("SSD_LLM_TC_ATTENTION").map_or(true, |v| v.trim() != "0"),
            layer_k,
            cache: WeightCache::new(budget),
            rejected: HashSet::new(),
            staging,
            failed: false,
            resid: None,
        }),
    };
    self_test(&gpu)?;
    Ok(gpu)
}

/// Compile the kernels for this exact GPU. Native code (cubin) is preferred:
/// it loads even when the toolkit's NVRTC is newer than the installed driver,
/// which PTX does not. PTX for the same architecture is the fallback.
fn load_kernels(ctx: &Arc<CudaContext>, cc: (i32, i32)) -> Result<Arc<CudaModule>, String> {
    use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};
    let sm = format!("sm_{}{}", cc.0, cc.1);
    let compute = format!("compute_{}{}", cc.0, cc.1);

    let cubin_err = match compile_cubin(KERNELS, &sm) {
        Ok(bin) => match ctx.load_module(Ptx::from_binary(bin)) {
            Ok(m) => return Ok(m),
            Err(e) => format!("loading {sm} binary: {e}"),
        },
        Err(e) => format!("compiling for {sm}: {e}"),
    };
    warn!("CUDA: {cubin_err}; trying PTX for {compute}");
    let opts = CompileOptions {
        options: vec![format!("--gpu-architecture={compute}"), "-std=c++17".into()],
        ..Default::default()
    };
    match compile_ptx_with_opts(KERNELS, opts) {
        Ok(ptx) => ctx.load_module(ptx).map_err(|e| {
            format!(
                "{cubin_err}; loading {compute} PTX: {e} \
                 (if the PTX version is unsupported, update the NVIDIA driver)"
            )
        }),
        Err(e) => Err(format!("NVRTC: {cubin_err}; compiling for {compute}: {e}")),
    }
}

/// Compile CUDA C to a native cubin for `arch` (e.g. `sm_120`) with NVRTC.
/// cudarc's safe API only returns PTX, so this uses its raw bindings.
fn compile_cubin(src: &str, arch: &str) -> Result<Vec<u8>, String> {
    use cudarc::nvrtc::{result, sys};
    use std::ffi::{CStr, CString};

    let src = CString::new(src).map_err(|e| e.to_string())?;
    let prog = result::create_program(&src, None).map_err(|e| format!("{e:?}"))?;
    let options = [
        format!("--gpu-architecture={arch}"),
        "-std=c++17".to_string(),
    ];
    // SAFETY: `prog` is a live program from create_program; it is destroyed
    // exactly once below, and the buffers passed to NVRTC are sized from the
    // matching *Size queries.
    let out = unsafe {
        let compiled = result::compile_program(prog, &options);
        let out = match compiled {
            Ok(()) => {
                let mut size = 0usize;
                sys::nvrtcGetCUBINSize(prog, &mut size)
                    .result()
                    .map_err(|e| format!("{e:?}"))
                    .and_then(|()| {
                        let mut bin = vec![0u8; size];
                        sys::nvrtcGetCUBIN(prog, bin.as_mut_ptr().cast())
                            .result()
                            .map(|()| bin)
                            .map_err(|e| format!("{e:?}"))
                    })
            }
            Err(e) => {
                let log = result::get_program_log(prog)
                    .map(|l| CStr::from_ptr(l.as_ptr()).to_string_lossy().into_owned())
                    .unwrap_or_default();
                Err(format!("{e:?}: {log}"))
            }
        };
        let _ = result::destroy_program(prog);
        out
    };
    out
}

/// CPU reference for a GGUF matrix: decode it, then a plain f32 matmul.
#[cfg(test)]
fn qmatmul_cpu(m: &QMatrix, xs: &[f32], n_tok: usize) -> Vec<f32> {
    let w = crate::model::dequant::dequantize(m.data, m.dtype, m.rows * m.cols).unwrap();
    crate::metal::compute::matmul_f32_cpu(&w, xs, n_tok, m.rows, m.cols)
}

/// Run a matvec and a SwiGLU block on random data and compare with the CPU,
/// so a broken kernel or driver disables the backend instead of producing
/// garbage tokens.
fn self_test(gpu: &CudaGpu) -> Result<(), String> {
    let (rows, cols) = (96usize, 1032usize); // cols % 8 == 0 → vectorized path
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
    let w2: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
    let w3: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
    let x: Vec<f32> = (0..cols).map(|_| rnd()).collect();
    let close = |a: &[f32], b: &[f32]| {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(p, q)| (p - q).abs() <= 2e-2 + 2e-2 * q.abs())
    };

    let want = crate::metal::compute::matvec_f32_simd(&w, &x, rows, cols);
    let got = gpu
        .matvec_f32(&w, &x, rows, cols)
        .ok_or("self-test: matvec did not run on the GPU")?;
    if !close(&got, &want) {
        return Err("self-test: GPU matvec does not match the CPU".into());
    }

    // FFN with n_embd = cols, n_ff = rows (w3 reshaped as cols × rows).
    let want = crate::inference::feed_forward::feed_forward(&x, &w, &w2, &w3, cols);
    let got = gpu
        .feed_forward_f32(&x, &w, &w2, &w3, cols)
        .ok_or("self-test: FFN did not run on the GPU")?;
    if !close(&got, &want) {
        return Err("self-test: GPU FFN does not match the CPU".into());
    }

    // Every quantized format, one token and a batch.
    let (rows, cols) = (64usize, 512usize);
    let x: Vec<f32> = (0..3 * cols).map(|_| rnd()).collect();
    for (i, dtype) in [
        GgmlType::Q4_0,
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q5_0,
    ]
    .into_iter()
    .enumerate()
    {
        let data = random_quant_matrix(dtype, rows, cols, i as u64 + 1);
        let m = QMatrix {
            data: &data,
            dtype,
            rows,
            cols,
        };
        let w = crate::model::dequant::dequantize(&data, dtype, rows * cols)
            .map_err(|e| format!("self-test: {e}"))?;
        for n_tok in [1, 3] {
            let want =
                crate::metal::compute::matmul_f32_cpu(&w, &x[..n_tok * cols], n_tok, rows, cols);
            let got = gpu
                .project_q(&[m], &x[..n_tok * cols], n_tok)
                .and_then(|mut v| v.pop())
                .ok_or_else(|| format!("self-test: {dtype:?} matmul did not run on the GPU"))?;
            // The inputs are multiplied as int8, whose rounding (under 1% of
            // the output's scale) the CPU doesn't share.
            let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            let ok = got.len() == want.len()
                && got
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| (a - b).abs() <= 2e-2 * scale);
            if !ok {
                return Err(format!(
                    "self-test: GPU {dtype:?} matmul does not match the CPU"
                ));
            }
        }
    }

    // Drop the test tensors from VRAM.
    let mut g = gpu.inner.lock().map_err(|_| "self-test: lock poisoned")?;
    g.cache = WeightCache::new(gpu.budget);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::compute::{fused_qkv_f32_cpu, matvec_f32_simd};

    fn gpu() -> Option<&'static CudaGpu> {
        let g = CudaGpu::global();
        if g.is_none() {
            eprintln!(
                "skipping CUDA test: {}",
                CudaGpu::init_error().unwrap_or_default()
            );
        }
        g
    }

    fn data(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i as u32).wrapping_mul(2_654_435_761) ^ seed) % 1000) as f32 / 1000.0 - 0.5)
            .collect()
    }

    /// Weights as the GPU stores them (rounded to fp16), so the CPU reference
    /// differs from the GPU only in summation order.
    fn f16r(w: &[f32]) -> Vec<f32> {
        w.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
    }

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-3 + 1e-4 * w.abs(),
                "mismatch at {i}: gpu={g} cpu={w}"
            );
        }
    }

    /// GPUs before compute capability 6.1 have no `__dp4a`: the kernels
    /// must still compile there, and the byte-by-byte `dp4a` they use
    /// instead must give the same integers.
    #[test]
    fn test_cuda_dp4a_fallback_matches() {
        use cudarc::nvrtc::Ptx;
        let Some(g) = gpu() else { return };
        let (major, minor) = g.compute_capability;
        let sm = format!("sm_{major}{minor}");
        let fallback_src = |src: &str| format!("#define SSD_LLM_DP4A_FALLBACK\n{src}");
        // Every kernel compiles without __dp4a.
        compile_cubin(&fallback_src(KERNELS), &sm).expect("kernels without __dp4a");

        // The helper alone, both ways, on the same inputs.
        let start = KERNELS.find("__device__ __forceinline__ int dp4a").unwrap();
        let end = start + KERNELS[start..].find("#endif").unwrap();
        let end = end + KERNELS[end..].find('}').unwrap() + 1;
        let src = format!(
            "{}\nextern \"C\" __global__ void dp4a_check(const int* a, const int* b, \
             int* out, int n) {{ int i = blockIdx.x * blockDim.x + threadIdx.x; \
             if (i < n) out[i] = dp4a(a[i], b[i], i - n / 2); }}",
            &KERNELS[start..end]
        );
        let n = 4096usize;
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s as i32
        };
        let a: Vec<i32> = (0..n).map(|_| next()).collect();
        let b: Vec<i32> = (0..n).map(|_| next()).collect();
        let want: Vec<i32> = (0..n)
            .map(|i| {
                let (x, y) = (a[i].to_le_bytes(), b[i].to_le_bytes());
                (0..4).fold(i as i32 - n as i32 / 2, |c, k| {
                    c + (x[k] as i8 as i32) * (y[k] as i8 as i32)
                })
            })
            .collect();
        let inner = g.inner.lock().unwrap();
        for fallback in [false, true] {
            let src = if fallback {
                fallback_src(&src)
            } else {
                src.clone()
            };
            let bin = compile_cubin(&src, &sm).unwrap();
            let module = inner.ctx.load_module(Ptx::from_binary(bin)).unwrap();
            let f = module.load_function("dp4a_check").unwrap();
            let st = &inner.stream;
            let (da, db) = (st.clone_htod(&a).unwrap(), st.clone_htod(&b).unwrap());
            let mut out = st.alloc_zeros::<i32>(n).unwrap();
            let n_arg = n as i32;
            let mut l = st.launch_builder(&f);
            l.arg(&da).arg(&db).arg(&mut out).arg(&n_arg);
            unsafe { l.launch(LaunchConfig::for_num_elems(n as u32)) }.unwrap();
            assert_eq!(st.clone_dtoh(&out).unwrap(), want, "fallback: {fallback}");
        }
    }

    #[test]
    fn test_cuda_matvec_matches_cpu_vectorized_and_scalar_paths() {
        let Some(g) = gpu() else { return };
        // in_dim % 8 == 0 (uint4 path) and in_dim odd (scalar path)
        for (rows, cols) in [(512, 4096), (300, 1001)] {
            let w = data(rows * cols, 1);
            let x = data(cols, 2);
            let got = g.matvec_f32(&w, &x, rows, cols).expect("ran on GPU");
            assert_close(&got, &matvec_f32_simd(&f16r(&w), &x, rows, cols));
        }
    }

    /// A weight larger than one staging buffer, with a partial last piece,
    /// exercises the double-buffered upload.
    #[test]
    fn test_cuda_upload_spanning_staging_buffers() {
        let Some(g) = gpu() else { return };
        let (rows, cols) = (4099, 4104);
        assert!(rows * cols > STAGING_ELEMS && (rows * cols) % STAGING_ELEMS != 0);
        let w = data(rows * cols, 11);
        let x = data(cols, 12);
        let got = g.matvec_f32(&w, &x, rows, cols).expect("ran on GPU");
        assert_close(&got, &matvec_f32_simd(&f16r(&w), &x, rows, cols));
    }

    #[test]
    fn test_to_f16_flags_only_finite_values_out_of_range() {
        let ok = [65504.0, -65519.0, f32::INFINITY, f32::NAN, 1.5];
        let mut out = vec![half::f16::ZERO; ok.len()];
        assert!(to_f16(&ok, &mut out));
        assert_eq!(out[0].to_f32(), 65504.0);
        assert_eq!(out[1].to_f32(), -65504.0);
        assert!(out[2].is_infinite() && out[3].is_nan());
        assert_eq!(out[4].to_f32(), 1.5);
        for bad in [65520.0, -1e6] {
            let mut out = [half::f16::ZERO];
            assert!(!to_f16(&[bad], &mut out), "{bad} should not fit in fp16");
        }
    }

    #[test]
    fn test_cuda_qkv_matches_cpu() {
        let Some(g) = gpu() else { return };
        let (n_embd, q_dim, kv_dim) = (1024, 1024, 256);
        let (wq, wk, wv) = (
            data(q_dim * n_embd, 3),
            data(kv_dim * n_embd, 4),
            data(kv_dim * n_embd, 5),
        );
        let x = data(n_embd, 6);
        let (q, k, v) = g
            .qkv_f32(&wq, &wk, &wv, &x, q_dim, kv_dim, n_embd)
            .expect("ran on GPU");
        let (cq, ck, cv) = fused_qkv_f32_cpu(
            &f16r(&wq),
            &f16r(&wk),
            &f16r(&wv),
            &x,
            q_dim,
            kv_dim,
            n_embd,
        );
        assert_close(&q, &cq);
        assert_close(&k, &ck);
        assert_close(&v, &cv);
    }

    #[test]
    fn test_cuda_ffn_matches_cpu() {
        let Some(g) = gpu() else { return };
        let (n_embd, n_ff) = (512, 1376);
        let (wg, wu, wd) = (
            data(n_ff * n_embd, 7),
            data(n_ff * n_embd, 8),
            data(n_embd * n_ff, 9),
        );
        let x = data(n_embd, 10);
        let got = g
            .feed_forward_f32(&x, &wg, &wu, &wd, n_embd)
            .expect("ran on GPU");
        let want = crate::inference::feed_forward::feed_forward(
            &x,
            &f16r(&wg),
            &f16r(&wu),
            &f16r(&wd),
            n_embd,
        );
        assert_close(&got, &want);
    }

    /// Token counts that are not a multiple of the 16-token tile, and both
    /// the vectorized (in_dim % 8 == 0) and scalar kernel paths.
    #[test]
    fn test_cuda_matmul_matches_cpu() {
        let Some(g) = gpu() else { return };
        for (out_dim, in_dim, n_tok) in [(256, 512, 37), (300, 500, 5), (256, 512, 1)] {
            let w = data(out_dim * in_dim, 11);
            let xs = data(n_tok * in_dim, 12);
            let got = g
                .matmul_f32(&w, &xs, n_tok, out_dim, in_dim)
                .expect("ran on GPU");
            let want =
                crate::metal::compute::matmul_f32_cpu(&f16r(&w), &xs, n_tok, out_dim, in_dim);
            assert_close(&got, &want);
        }
    }

    #[test]
    fn test_cuda_ffn_batched_matches_cpu() {
        let Some(g) = gpu() else { return };
        let (n_embd, n_ff, n_tok) = (512, 1376, 20);
        let (wg, wu, wd) = (
            data(n_ff * n_embd, 7),
            data(n_ff * n_embd, 8),
            data(n_embd * n_ff, 9),
        );
        let xs = data(n_tok * n_embd, 10);
        let got = g
            .feed_forward_batched_f32(&xs, n_tok, &wg, &wu, &wd, n_embd)
            .expect("ran on GPU");
        let want = crate::metal::compute::feed_forward_batched_f32_cpu(
            &xs,
            n_tok,
            &f16r(&wg),
            &f16r(&wu),
            &f16r(&wd),
            n_embd,
        );
        // Outputs reach ~3000 here, so compare relative to their scale:
        // GPU and CPU sum in different orders.
        let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-5 * scale,
                "mismatch at {i}: gpu={g} cpu={w}"
            );
        }
    }

    const QUANT_TYPES: [GgmlType; 6] = [
        GgmlType::Q4_0,
        GgmlType::Q5_0,
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
    ];

    /// GPU vs decode-then-multiply on the CPU; only the summation order
    /// differs, so compare relative to the output scale.
    fn assert_close_scaled(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        let scale = want.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 2e-5 * scale,
                "{what}: mismatch at {i}: gpu={g} cpu={w} (scale {scale})"
            );
        }
    }

    /// Every format, for one token, fewer tokens than a tile, and more than
    /// one tile with a partial last one.
    #[test]
    fn test_cuda_quantized_matmul_matches_cpu() {
        let Some(g) = gpu() else { return };
        // Odd row counts and odd superblock counts too: the single-token
        // kernels take rows and superblocks in pairs.
        for (rows, cols) in [(300, 1024), (301, 1280), (37, 256)] {
            for (i, dtype) in QUANT_TYPES.into_iter().enumerate() {
                let data = random_quant_matrix(dtype, rows, cols, 40 + i as u64);
                let m = QMatrix {
                    data: &data,
                    dtype,
                    rows,
                    cols,
                };
                for n_tok in [1, 2, 3, 5, 13] {
                    let xs = data_n(n_tok * cols, 7 + n_tok as u32);
                    let got = g.project_q(&[m], &xs, n_tok).expect("ran on GPU");
                    // The inputs are multiplied as int8.
                    assert_close_scaled(
                        &got[0],
                        &qmatmul_cpu(&m, &q8_round(&xs), n_tok),
                        &format!("{dtype:?}, {rows}x{cols}, {n_tok} tokens"),
                    );
                }
            }
        }
    }

    /// The inputs the `mmq*_` kernels see: x in blocks of 32 rounded to
    /// int8 steps of max |x| / 127, as `quantize_q8` rounds them.
    fn q8_round(xs: &[f32]) -> Vec<f32> {
        xs.chunks(32)
            .flat_map(|b| {
                let d = b.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
                b.iter().map(move |&v| {
                    if d == 0.0 {
                        0.0
                    } else {
                        (v / d).round_ties_even() * d
                    }
                })
            })
            .collect()
    }

    /// A token's result is the same whatever the number of tokens in the
    /// call, one included, so a draft is checked with the same numbers
    /// however many drafts there are, and as plain decoding computes it.
    #[test]
    fn test_cuda_quantized_batches_agree_exactly() {
        let Some(g) = gpu() else { return };
        let (rows, cols) = (301, 1280);
        for (i, dtype) in QUANT_TYPES.into_iter().enumerate() {
            let data = random_quant_matrix(dtype, rows, cols, 90 + i as u64);
            let m = QMatrix {
                data: &data,
                dtype,
                rows,
                cols,
            };
            let xs = data_n(16 * cols, 11);
            let all = g.project_q(&[m], &xs, 16).expect("ran on GPU").remove(0);
            for n_tok in [1, 2, 3, 4, 7, 8, 9] {
                let part = g
                    .project_q(&[m], &xs[..n_tok * cols], n_tok)
                    .expect("ran on GPU")
                    .remove(0);
                assert_eq!(part[..], all[..n_tok * rows], "{dtype:?}, {n_tok} tokens");
            }
        }
    }

    /// softmax(q·kᵀ × scale)·v of each query, as `attn_prefill` computes it.
    fn attention_prefill_cpu(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n: usize,
        a: &PrefillAttn,
    ) -> Vec<f32> {
        let (hd, nh, nkv) = (a.head_dim, a.n_head, a.n_head_kv);
        let (q_dim, kv_dim) = (nh * hd, nkv * hd);
        let mut out = vec![0.0; n * q_dim];
        for t in 0..n {
            let p = a.q0 + t;
            let lo = if a.window > 0 {
                (p + 1).saturating_sub(a.window)
            } else {
                0
            };
            for h in 0..nh {
                let kv = h / (nh / nkv) * hd;
                let qh = &q[t * q_dim + h * hd..][..hd];
                let s: Vec<f32> = (lo..=p)
                    .map(|j| {
                        let kj = &k[j * kv_dim + kv..][..hd];
                        qh.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * a.scale
                    })
                    .collect();
                let mx = s.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
                let e: Vec<f32> = s.iter().map(|x| (x - mx).exp()).collect();
                let sum: f32 = e.iter().sum();
                let o = &mut out[t * q_dim + h * hd..][..hd];
                for (w, j) in e.iter().zip(lo..=p) {
                    for (o, vj) in o.iter_mut().zip(&v[j * kv_dim + kv..][..hd]) {
                        *o += w / sum * vj;
                    }
                }
            }
        }
        out
    }

    /// A prompt's attention on the GPU against the CPU: heads that fill a
    /// block or not (groups of 16 and 3), head sizes 64 to 256, a cache
    /// before the prompt, sliding windows shorter than the prompt, and
    /// prompts that leave a partial key tile or span several. The float
    /// kernels must agree to 1e-4; the tensor-core ones, whose inputs are
    /// rounded to halves (11 bits), to a small fraction of the values.
    #[test]
    fn test_cuda_attention_prefill_matches_cpu() {
        let Some(g) = gpu() else { return };
        // (n_head, n_head_kv, head_dim, cache rows before, prompt, window)
        for (nh, nkv, hd, q0, n, window) in [
            (32, 2, 128, 0, 77, 0),
            (32, 2, 128, 50, 100, 0),
            (6, 2, 64, 13, 40, 0),
            (8, 4, 256, 5, 33, 0),
            (32, 2, 128, 90, 70, 64),
            (4, 1, 64, 0, 45, 16),
            (32, 2, 128, 300, 200, 0),
            (32, 2, 128, 1000, 130, 512),
            (16, 16, 64, 7, 150, 0),
        ] {
            let a = PrefillAttn {
                n_head: nh,
                n_head_kv: nkv,
                head_dim: hd,
                q0,
                window,
                scale: 1.0 / (hd as f32).sqrt(),
            };
            let rows = q0 + n;
            let q = data(n * nh * hd, 1);
            // Scaled up so the softmax is far from uniform.
            let k: Vec<f32> = data(rows * nkv * hd, 2).iter().map(|x| x * 8.0).collect();
            let v = data(rows * nkv * hd, 3);
            let want = attention_prefill_cpu(&q, &k, &v, n, &a);
            let what = format!("{nh}/{nkv} heads of {hd}, {q0}+{n} rows, window {window}");
            let got = g
                .attention_prefill_with(&q, &k, &v, n, &a, false)
                .expect("ran on GPU");
            for (i, (x, y)) in got.iter().zip(&want).enumerate() {
                assert!((x - y).abs() <= 1e-4, "{what}: at {i}: gpu {x} cpu {y}");
            }
            let got = g.attention_prefill(&q, &k, &v, n, &a).expect("ran on GPU");
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let mut worst = 0.0f32;
            for (i, (x, y)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (x - y).abs() <= 2e-3 * scale,
                    "{what}, tensor cores: at {i}: gpu {x} cpu {y}"
                );
                worst = worst.max((x - y).abs());
            }
            eprintln!("{what}: tensor cores off by at most {worst} (values up to {scale})");
        }
        // Shapes the kernel doesn't take.
        let a = PrefillAttn {
            n_head: 4,
            n_head_kv: 2,
            head_dim: 48,
            q0: 0,
            window: 0,
            scale: 1.0,
        };
        let (q, kv) = (vec![0.0; 2 * 4 * 48], vec![0.0; 2 * 2 * 48]);
        assert!(g.attention_prefill(&q, &kv, &kv, 2, &a).is_none());
    }

    /// Time of a prompt's attention: 512 tokens after 1024 cached, Muse
    /// Glimmer's heads (32 of 128 sharing 2), with copies and without, on
    /// tensor cores and not.
    #[test]
    #[ignore]
    fn bench_attention_prefill() {
        for tc in [false, true] {
            bench_attention_prefill_with(tc);
        }
    }

    fn bench_attention_prefill_with(tc: bool) {
        let Some(g) = gpu() else { return };
        let (nh, nkv, hd, q0, n) = (32, 2, 128, 1024, 512);
        let a = PrefillAttn {
            n_head: nh,
            n_head_kv: nkv,
            head_dim: hd,
            q0,
            window: 0,
            scale: 1.0 / (hd as f32).sqrt(),
        };
        let q = data(n * nh * hd, 1);
        let k = data((q0 + n) * nkv * hd, 2);
        let v = data((q0 + n) * nkv * hd, 3);
        g.attention_prefill_with(&q, &k, &v, n, &a, tc)
            .expect("ran on GPU");
        let t = std::time::Instant::now();
        for _ in 0..5 {
            g.attention_prefill_with(&q, &k, &v, n, &a, tc)
                .expect("ran on GPU");
        }
        let all = t.elapsed().as_secs_f64() * 1e3 / 5.0;
        let kernel = g
            .run(|gi| {
                let (qd, kd, vd) = (
                    gi.stream.clone_htod(&q)?,
                    gi.stream.clone_htod(&k)?,
                    gi.stream.clone_htod(&v)?,
                );
                let mut out = gi.stream.alloc_zeros::<f32>(q.len())?;
                let (f, apb, cfg) =
                    prefill_launch(gi, n, &a, tc).expect("a kernel for these heads");
                let ints = [n, nh, nkv, q0, 0, apb].map(|x| x as i32);
                let launch = |out: &mut CudaSlice<f32>| -> Result<(), DriverError> {
                    let mut b = gi.stream.launch_builder(f);
                    b.arg(&qd).arg(&kd).arg(&vd).arg(out);
                    for i in &ints[..5] {
                        b.arg(i);
                    }
                    b.arg(&a.scale).arg(&ints[5]);
                    // SAFETY: as in attention_prefill, for these sizes.
                    unsafe { b.launch(cfg) }?;
                    Ok(())
                };
                launch(&mut out)?;
                gi.stream.synchronize()?;
                let t = std::time::Instant::now();
                for _ in 0..10 {
                    launch(&mut out)?;
                }
                gi.stream.synchronize()?;
                Ok(Some(t.elapsed().as_secs_f64() * 1e3 / 10.0))
            })
            .expect("ran on GPU");
        eprintln!(
            "attention {n} tokens after {q0} (tensor cores: {tc}): {all:.2} ms with copies, \
             kernel {kernel:.2} ms"
        );
    }

    /// Prompt-sized batches (the tensor-core kernels on GPUs that have
    /// them): every format, row counts that leave a partial row tile, token
    /// counts that leave a partial token tile and that span chunks.
    #[test]
    fn test_cuda_quantized_prompt_batches_match_cpu() {
        let Some(g) = gpu() else { return };
        if !tensor_cores(g.compute_capability) {
            eprintln!("no tensor-core kernels here; checking the mmq kernels");
        }
        for (rows, cols) in [(301, 1280), (37, 256)] {
            for (i, dtype) in QUANT_TYPES.into_iter().enumerate() {
                let data = random_quant_matrix(dtype, rows, cols, 60 + i as u64);
                let m = QMatrix {
                    data: &data,
                    dtype,
                    rows,
                    cols,
                };
                for n_tok in [TC_MIN_TOKENS, 100, TOKEN_CHUNK + 70] {
                    let xs = data_n(n_tok * cols, 3 + n_tok as u32);
                    let got = g.project_q(&[m], &xs, n_tok).expect("ran on GPU");
                    assert_close_scaled(
                        &got[0],
                        &qmatmul_cpu(&m, &q8_round(&xs), n_tok),
                        &format!("{dtype:?}, {rows}x{cols}, {n_tok} tokens"),
                    );
                }
            }
        }
    }

    /// Kernel time of a 30B-sized matrix (19968 x 6656) for 512 tokens,
    /// with the `mmq8_*` and, where there are any, the tensor-core kernels.
    #[test]
    #[ignore]
    fn bench_prompt_matmul() {
        let Some(g) = gpu() else { return };
        let (rows, cols, n_tok) = (19968, 6656, 512);
        for dtype in [GgmlType::Q4K, GgmlType::Q6K] {
            let data = random_quant_matrix(dtype, rows, cols, 5);
            let m = QMatrix {
                data: &data,
                dtype,
                rows,
                cols,
            };
            let xs = data_n(n_tok * cols, 9);
            g.run(|gi| {
                let key = gi.resident_q(&m)?.expect("fits in VRAM");
                let x = gi.stream.clone_htod(&xs)?;
                let xq = gi.q8_input(n_tok * cols)?;
                gi.quantize(&x.slice(..), &xq, n_tok * cols)?;
                let mut y = gi.stream.alloc_zeros::<f32>(n_tok * rows)?;
                let DevWeight::Quant { buf, fmt } = gi.dev(&key) else {
                    panic!("quantized weight")
                };
                let kernels = &gi.qkernels[*fmt as usize];
                let time = |f: &dyn Fn(&mut CudaViewMut<f32>) -> Result<(), DriverError>,
                            y: &mut CudaSlice<f32>|
                 -> Result<f64, DriverError> {
                    f(&mut y.slice_mut(..))?;
                    gi.stream.synchronize()?;
                    let t = std::time::Instant::now();
                    let runs = 10;
                    for _ in 0..runs {
                        f(&mut y.slice_mut(..))?;
                    }
                    gi.stream.synchronize()?;
                    Ok(t.elapsed().as_secs_f64() * 1e3 / runs as f64)
                };
                let mmq = time(
                    &|y| gi.launch_mmq((&kernels.mmq[3], 8, *fmt), buf, &xq, y, rows, cols, n_tok),
                    &mut y,
                )?;
                eprintln!("{dtype:?} {rows}x{cols}, {n_tok} tokens: mmq8 {mmq:.2} ms");
                if let Some(tc) = &kernels.tc {
                    let ms = time(
                        &|y| gi.launch_mmq_tc(tc, buf, &xq, y, rows, cols, n_tok),
                        &mut y,
                    )?;
                    let tops = 2.0 * (rows * cols * n_tok) as f64 / ms / 1e9;
                    eprintln!("  tensor cores {ms:.2} ms ({tops:.1} TOPS)");
                }
                gi.cache.remove(&key);
                Ok(Some(()))
            })
            .expect("ran on GPU");
        }
    }

    fn data_n(n: usize, seed: u32) -> Vec<f32> {
        data(n, seed)
    }

    /// Several matrices with different row counts share one input upload.
    #[test]
    fn test_cuda_project_q_several_matrices() {
        let Some(g) = gpu() else { return };
        let cols = 512;
        let a = random_quant_matrix(GgmlType::Q4K, 512, cols, 1);
        let b = random_quant_matrix(GgmlType::Q6K, 128, cols, 2);
        let ms = [
            QMatrix {
                data: &a,
                dtype: GgmlType::Q4K,
                rows: 512,
                cols,
            },
            QMatrix {
                data: &b,
                dtype: GgmlType::Q6K,
                rows: 128,
                cols,
            },
        ];
        let xs = data(3 * cols, 3);
        let got = g.project_q(&ms, &xs, 3).expect("ran on GPU");
        for (m, y) in ms.iter().zip(&got) {
            let want = qmatmul_cpu(m, &q8_round(&xs), 3);
            assert_close_scaled(y, &want, &format!("{:?}", m.dtype));
        }
    }

    /// Weights uploaded for one call give exactly the results of resident
    /// ones (the same kernels), over more tokens than one chunk, and leave
    /// nothing in the weight cache. The matrices are larger than a staging
    /// buffer, so their copies take several pieces.
    #[test]
    fn test_cuda_once_matches_resident() {
        let Some(g) = gpu() else { return };
        let (e, ff) = (2048, 36864);
        let gd = random_quant_matrix(GgmlType::Q4K, ff, e, 11);
        let ud = random_quant_matrix(GgmlType::Q6K, ff, e, 12);
        let dd = random_quant_matrix(GgmlType::Q4K, e, ff, 13);
        let m = |data, dtype, rows, cols| QMatrix {
            data,
            dtype,
            rows,
            cols,
        };
        let gate = m(&gd, GgmlType::Q4K, ff, e);
        let up = m(&ud, GgmlType::Q6K, ff, e);
        let down = m(&dd, GgmlType::Q4K, e, ff);
        let n = TOKEN_CHUNK + 40;
        let xs = data(n * e, 5);
        let used = g.inner.lock().unwrap().cache.used_bytes();
        let once = g.ffn_q_once(&gate, &up, &down, &xs, n).expect("ran on GPU");
        let p_once = g.project_q_once(&[gate, up], &xs, n).expect("ran on GPU");
        assert_eq!(g.inner.lock().unwrap().cache.used_bytes(), used);
        let resident = g.ffn_q(&gate, &up, &down, &xs, n).expect("ran on GPU");
        let p_resident = g.project_q(&[gate, up], &xs, n).expect("ran on GPU");
        assert_eq!(once, resident);
        assert_eq!(p_once, p_resident);
        g.evict(&[gate, up, down]);
    }

    /// Q4_0, Q5_0 and Q8_0 rows that end in a partial superblock (GLM-4's
    /// feed-forward is 13696 = 53.5 × 256 wide) stay quantized.
    #[test]
    fn test_cuda_32_weight_formats_take_partial_superblocks() {
        let Some(g) = gpu() else { return };
        for (rows, cols) in [(37, 288), (64, 32), (33, 13696)] {
            for dtype in [GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q8_0] {
                let data = random_quant_matrix(dtype, rows, cols, 5);
                let m = QMatrix {
                    data: &data,
                    dtype,
                    rows,
                    cols,
                };
                assert!(device_format(&m).is_some());
                for n_tok in [1, 5] {
                    let xs = data_n(n_tok * cols, 6);
                    let got = g.project_q(&[m], &xs, n_tok).expect("ran on GPU");
                    assert_close_scaled(
                        &got[0],
                        &qmatmul_cpu(&m, &q8_round(&xs), n_tok),
                        &format!("{dtype:?}, {rows}x{cols}, {n_tok} tokens"),
                    );
                }
            }
        }
    }

    /// A format without a quantized kernel is decoded and kept as fp16.
    #[test]
    fn test_cuda_quantized_without_kernel_falls_back_to_fp16() {
        let Some(g) = gpu() else { return };
        let (rows, cols) = (256, 288);
        let w = f16r(&data_n(rows * cols, 5));
        let data: Vec<u8> = w
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect();
        let m = QMatrix {
            data: &data,
            dtype: GgmlType::F16,
            rows,
            cols,
        };
        assert!(device_format(&m).is_none());
        let xs = data_n(2 * cols, 6);
        let got = g.project_q(&[m], &xs, 2).expect("ran on GPU");
        let want = crate::metal::compute::matmul_f32_cpu(&w, &xs, 2, rows, cols);
        assert_close_scaled(&got[0], &want, "fp16 fallback");
    }

    #[test]
    fn test_cuda_quantized_ffn_matches_cpu() {
        let Some(g) = gpu() else { return };
        let (n_embd, n_ff) = (512, 768);
        let gd = random_quant_matrix(GgmlType::Q4K, n_ff, n_embd, 21);
        let ud = random_quant_matrix(GgmlType::Q4K, n_ff, n_embd, 22);
        let dd = random_quant_matrix(GgmlType::Q6K, n_embd, n_ff, 23);
        let gate = QMatrix {
            data: &gd,
            dtype: GgmlType::Q4K,
            rows: n_ff,
            cols: n_embd,
        };
        let up = QMatrix {
            data: &ud,
            dtype: GgmlType::Q4K,
            rows: n_ff,
            cols: n_embd,
        };
        let down = QMatrix {
            data: &dd,
            dtype: GgmlType::Q6K,
            rows: n_embd,
            cols: n_ff,
        };
        // Each projection's input is rounded to int8, which the reference
        // does too; a rounding step that the GPU's and CPU's SiLU put on
        // different sides is all that is left between them.
        for n_tok in [1, 4] {
            let xs = data(n_tok * n_embd, 24);
            let got = g.ffn_q(&gate, &up, &down, &xs, n_tok).expect("ran on GPU");
            let xq = q8_round(&xs);
            let gy = qmatmul_cpu(&gate, &xq, n_tok);
            let uy = qmatmul_cpu(&up, &xq, n_tok);
            let h: Vec<f32> = gy
                .iter()
                .zip(&uy)
                .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let want = qmatmul_cpu(&down, &q8_round(&h), n_tok);
            let scale = want.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-3 * scale,
                    "FFN, {n_tok} tokens, at {i}: {a} vs {b}"
                );
            }
        }
    }

    /// Experts in one call: two groups of the same formats (more than
    /// `GROUP_MAX` of them, so the first splits), one expert with its own
    /// formats and size (like a shared expert), and the outputs in the
    /// order given. Nothing is uploaded by `experts_q` itself.
    #[test]
    fn test_cuda_experts_match_cpu() {
        let Some(g) = gpu() else { return };
        let n_embd = 512;
        // (n_ff, gate/up type, down type) per expert.
        let mut shapes = vec![(256, GgmlType::Q4K, GgmlType::Q6K); GROUP_MAX + 3];
        shapes.insert(5, (512, GgmlType::Q8_0, GgmlType::Q5K));
        let blobs: Vec<[Vec<u8>; 3]> = shapes
            .iter()
            .enumerate()
            .map(|(i, &(n_ff, gu, d))| {
                let seed = 100 + 3 * i as u64;
                [
                    random_quant_matrix(gu, n_ff, n_embd, seed),
                    random_quant_matrix(gu, n_ff, n_embd, seed + 1),
                    random_quant_matrix(d, n_embd, n_ff, seed + 2),
                ]
            })
            .collect();
        let experts: Vec<[QMatrix; 3]> = shapes
            .iter()
            .zip(&blobs)
            .map(|(&(n_ff, gu, d), b)| {
                [
                    QMatrix {
                        data: &b[0],
                        dtype: gu,
                        rows: n_ff,
                        cols: n_embd,
                    },
                    QMatrix {
                        data: &b[1],
                        dtype: gu,
                        rows: n_ff,
                        cols: n_embd,
                    },
                    QMatrix {
                        data: &b[2],
                        dtype: d,
                        rows: n_embd,
                        cols: n_ff,
                    },
                ]
            })
            .collect();
        let x = data(n_embd, 31);
        assert!(g.experts_q(&experts, &x).is_none(), "nothing resident yet");
        for e in &experts {
            assert!(g.ensure_resident(e));
        }
        let got = g.experts_q(&experts, &x).expect("ran on GPU");
        assert_eq!(got.len(), experts.len());
        let dec = |m: &QMatrix| {
            crate::model::dequant::dequantize(m.data, m.dtype, m.rows * m.cols).unwrap()
        };
        for (i, (e, y)) in experts.iter().zip(&got).enumerate() {
            let want = crate::metal::compute::feed_forward_batched_f32_cpu(
                &x,
                1,
                &dec(&e[0]),
                &dec(&e[1]),
                &dec(&e[2]),
                n_embd,
            );
            assert_close_scaled(y, &want, &format!("expert {i}"));
        }
        g.evict(&experts[3]);
        assert!(!g.is_resident(&experts[3]));
        assert!(g.experts_q(&experts, &x).is_none(), "one evicted");
    }

    #[test]
    fn test_cuda_rejects_malformed_or_mismatched_matrices() {
        let Some(g) = gpu() else { return };
        let data = random_quant_matrix(GgmlType::Q4K, 4, 512, 9);
        let short = QMatrix {
            data: &data[..data.len() - 1],
            dtype: GgmlType::Q4K,
            rows: 4,
            cols: 512,
        };
        assert!(!short.is_well_formed());
        assert!(!g.ensure_resident(&[short]));
        assert!(g.project_q(&[short], &data_n(512, 1), 1).is_none());
        let ok = QMatrix {
            data: &data,
            dtype: GgmlType::Q4K,
            rows: 4,
            cols: 512,
        };
        assert!(
            g.project_q(&[ok], &data_n(100, 1), 1).is_none(),
            "input too short"
        );
        assert!(g.ensure_resident(&[ok]));
    }

    /// Throughput of the quantized matvec on a Mistral-sized FFN matrix.
    /// `cargo test --release --features cuda bench_quant -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_quant_matvec() {
        let Some(g) = gpu() else { return };
        for (dtype, rows, cols) in [
            (GgmlType::Q4K, 14336, 4096),
            (GgmlType::Q6K, 14336, 4096),
            (GgmlType::Q4K, 64, 4096),
        ] {
            let data = random_quant_matrix(dtype, rows, cols, 1);
            let m = QMatrix {
                data: &data,
                dtype,
                rows,
                cols,
            };
            let x = data_n(cols, 2);
            g.project_q(&[m], &x, 1).unwrap();
            let n = 50;
            let t = std::time::Instant::now();
            for _ in 0..n {
                g.project_q(&[m], &x, 1).unwrap();
            }
            let per = t.elapsed().as_secs_f64() / n as f64;
            eprintln!(
                "{dtype:?} {rows}x{cols}: {:.3} ms/call, {:.0} GB/s",
                per * 1e3,
                data.len() as f64 / per / 1e9
            );
        }
    }

    /// Time per call of the quantized kernels for 1..16 tokens, relative to
    /// one token.
    /// `cargo test --release --features cuda bench_quant_tokens -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_quant_tokens() {
        let Some(g) = gpu() else { return };
        for (dtype, rows, cols) in [
            (GgmlType::Q4_0, 11008, 4096),
            (GgmlType::Q4K, 14336, 4096),
            (GgmlType::Q6K, 14336, 4096),
            (GgmlType::Q8_0, 4096, 4096),
            (GgmlType::Q5K, 14336, 4096),
            // TinyLlama's shapes.
            (GgmlType::Q4K, 2048, 2048),
            (GgmlType::Q4K, 256, 2048),
            (GgmlType::Q4K, 5632, 2048),
            (GgmlType::Q6K, 2048, 5632),
        ] {
            // Several matrices, more than the L2 cache holds, used in turn
            // as a model's layers are.
            let datas: Vec<_> = (0..8)
                .map(|i| random_quant_matrix(dtype, rows, cols, i + 1))
                .collect();
            let ms: Vec<_> = datas
                .iter()
                .map(|data| QMatrix {
                    data,
                    dtype,
                    rows,
                    cols,
                })
                .collect();
            let mut line = format!("{dtype:?} {rows}x{cols}:");
            let mut one = 0.0;
            // 0: one token with the float kernel.
            for n_tok in [0, 1, 2, 4, 8, 16] {
                let float = n_tok == 0;
                let n_tok = n_tok.max(1);
                let x = data_n(cols * n_tok, 2);
                // Kernels only: project_q would also hash the matrix in a test build.
                let per = g
                    .run(|g| {
                        let mut ks = Vec::new();
                        for m in &ms {
                            ks.push(g.resident_q(m)?.expect("fits"));
                        }
                        let x_dev = g.stream.clone_htod(&x)?;
                        // Quantized once, as decoding does in the norm before.
                        let xq = g.q8_input(n_tok * cols)?;
                        g.quantize(&x_dev.slice(..), &xq, n_tok * cols)?;
                        let mut y = g.stream.alloc_zeros::<f32>(n_tok * rows)?;
                        let mut go = |g: &Inner, i: usize| {
                            let k = &ks[i % ks.len()];
                            let w = g.dev(k);
                            let (x, y) = (&x_dev.slice(..), &mut y.slice_mut(..));
                            match w {
                                DevWeight::Quant { buf, fmt } if float => {
                                    let mv = &g.qkernels[*fmt as usize].matvec;
                                    g.launch_matvec_q((mv, *fmt), buf, x, y, rows, cols)
                                }
                                _ => g.launch_wq(w, x, Some(&xq), y, rows, cols, n_tok),
                            }
                        };
                        go(g, 0)?;
                        g.stream.synchronize()?;
                        let n = 200;
                        let t = std::time::Instant::now();
                        for i in 0..n {
                            go(g, i)?;
                        }
                        g.stream.synchronize()?;
                        Ok(Some(t.elapsed().as_secs_f64() / n as f64))
                    })
                    .unwrap();
                if float {
                    one = per;
                    line += &format!("  f1: {:.3} ms", per * 1e3);
                } else {
                    line += &format!("  {n_tok}: {:.3} ms ({:.2}x)", per * 1e3, per / one);
                }
            }
            eprintln!("{line}");
        }
    }

    #[test]
    fn test_has_quant_kernel_matches_the_kernel_formats() {
        for dtype in [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::Q8_0,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Q2K,
            GgmlType::IQ4NL,
        ] {
            assert_eq!(
                super::super::has_quant_kernel(dtype),
                QFmt::of(dtype).is_some(),
                "{dtype:?}"
            );
        }
    }

    #[test]
    fn test_device_and_budget_lists() {
        assert_eq!(parse_list("1"), Ok(Some(vec![1])));
        assert_eq!(parse_list(" 1, 0 "), Ok(Some(vec![1, 0])));
        assert_eq!(parse_list(""), Ok(None));
        assert!(parse_list("0,x").is_err());
        assert!(parse_list("0,").is_err());
    }

    /// Each GPU keeps its own weights.
    #[test]
    fn test_cuda_gpus_have_separate_caches() {
        for (i, g) in CudaGpu::all().iter().enumerate() {
            assert_eq!(g.index(), i);
        }
        let [a, b, ..] = CudaGpu::all() else {
            eprintln!("skipping: one GPU (SSD_LLM_CUDA_DEVICE=0,0 makes it two)");
            return;
        };
        let data = random_quant_matrix(GgmlType::Q4K, 64, 512, 77);
        let m = QMatrix {
            data: &data,
            dtype: GgmlType::Q4K,
            rows: 64,
            cols: 512,
        };
        assert!(b.ensure_resident(&[m]));
        assert!(b.is_resident(&[m]) && !a.is_resident(&[m]));
        b.evict(&[m]);
        assert!(!b.is_resident(&[m]));
    }

    #[test]
    fn test_cuda_declines_small_or_short_inputs() {
        let Some(g) = gpu() else { return };
        let w = data(64 * 64, 11);
        let x = data(64, 12);
        assert!(g.matvec_f32(&w, &x, 64, 64).is_none(), "tiny → CPU");
        let w = data(1000, 13);
        let x = data(4096, 14);
        assert!(
            g.matvec_f32(&w, &x, 512, 4096).is_none(),
            "short weight → CPU"
        );
    }
}
