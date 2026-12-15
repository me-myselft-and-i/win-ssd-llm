//! cudarc-based implementation of the CUDA backend (feature `cuda`).

use super::cache::{weight_key, WeightCache, WeightKey};
use super::{DecodeLayer, DecodeShape, QMatrix, MIN_GPU_ELEMENTS};
use crate::inference::kv_cache::{KvCache, LayerKvCache};
use crate::inference::qmatmul::random_quant_matrix;
use crate::model::gguf::GgmlType;
use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut,
    DevicePtr, DeviceRepr, DriverError, LaunchConfig, PinnedHostSlice, PushKernelArg,
};
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
use std::collections::HashSet;
use std::sync::{Arc, Mutex, OnceLock};

#[path = "gemma4_gpu.rs"]
mod gemma4_gpu;
use gemma4_gpu::Gemma4Kernels;
pub use gemma4_gpu::Gemma4Kv;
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
/// Must match QTOK_TILE in kernels.cu.
const QTOK_TILE: usize = 8;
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
    mirrored: Vec<usize>,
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
    (m.data.len(), h.finish())
}

static GLOBAL: OnceLock<Result<CudaGpu, String>> = OnceLock::new();

/// Process-wide CUDA context, kernels and VRAM weight cache.
pub struct CudaGpu {
    name: String,
    compute_capability: (i32, i32),
    total_mem: usize,
    budget: usize,
    inner: Mutex<Inner>,
}

struct Inner {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    _module: Arc<CudaModule>,
    matvec: CudaFunction,
    gate_up: CudaFunction,
    matmul: CudaFunction,
    silu_mul: CudaFunction,
    add: CudaFunction,
    rms_norm: CudaFunction,
    rope: CudaFunction,
    kv_store: CudaFunction,
    attn: CudaFunction,
    /// Gemma 4's decode (see `gemma4_gpu.rs`).
    g4: Gemma4Kernels,
    /// `[matvec, matmul, gmatvec]` for each `QFmt`.
    qkernels: Vec<[CudaFunction; 3]>,
    cache: WeightCache<DevWeight>,
    /// Tensors that overflow fp16; computed on the CPU so they are not
    /// re-converted on every call.
    rejected: HashSet<WeightKey>,
    /// Pinned buffers for weight uploads; `None` if they could not be
    /// allocated, in which case uploads go through an ordinary `Vec`.
    staging: Option<Staging>,
    /// Set after a driver error; the backend then stays off for the process.
    failed: bool,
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
    /// The shared CUDA backend, initialized on first use. `None` if no usable
    /// NVIDIA GPU / driver / NVRTC was found (see [`CudaGpu::init_error`]).
    pub fn global() -> Option<&'static CudaGpu> {
        GLOBAL.get_or_init(init).as_ref().ok()
    }

    /// Why the backend is unavailable, if it is.
    pub fn init_error() -> Option<String> {
        GLOBAL.get_or_init(init).as_ref().err().cloned()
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
                        g.ffn_dev(&keys[i], &x_dev.slice(..), &mut y, *n_ff, n_embd, 1)?;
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
        let in_dim = ms.first()?.cols;
        if n_tok == 0
            || xs.len() < n_tok * in_dim
            || !ms.iter().all(|m| m.cols == in_dim && m.is_well_formed())
        {
            return None;
        }
        let total_rows: usize = ms.iter().map(|m| m.rows).sum();
        self.run(|g| {
            let mut keys = Vec::with_capacity(ms.len());
            for m in ms {
                let Some(k) = g.resident_q(m)? else {
                    return Ok(None);
                };
                keys.push(k);
            }
            let mut outs: Vec<Vec<f32>> = ms
                .iter()
                .map(|m| Vec::with_capacity(n_tok * m.rows))
                .collect();
            for t0 in (0..n_tok).step_by(TOKEN_CHUNK) {
                let nt = TOKEN_CHUNK.min(n_tok - t0);
                let x_dev = g.stream.clone_htod(&xs[t0 * in_dim..(t0 + nt) * in_dim])?;
                // SAFETY: every element is written by the launches below.
                let mut y = unsafe { g.stream.alloc::<f32>(nt * total_rows) }?;
                let mut at = 0;
                for (m, k) in ms.iter().zip(&keys) {
                    let len = nt * m.rows;
                    let mut part = y.slice_mut(at..at + len);
                    g.launch_w(g.dev(k), &x_dev.slice(..), &mut part, m.rows, in_dim, nt)?;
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
        let (n_ff, n_embd) = (gate.rows, gate.cols);
        if n_tok == 0 || xs.len() < n_tok * n_embd || !ffn_shapes_ok(gate, up, down) {
            return None;
        }
        self.run(|g| {
            let Some(ks) = g.resident_ffn(gate, up, down)? else {
                return Ok(None);
            };
            let mut y = Vec::with_capacity(n_tok * n_embd);
            for t0 in (0..n_tok).step_by(TOKEN_CHUNK) {
                let nt = TOKEN_CHUNK.min(n_tok - t0);
                let x_dev = g.stream.clone_htod(&xs[t0 * n_embd..(t0 + nt) * n_embd])?;
                // SAFETY: written in full by the FFN's down projection.
                let mut out = unsafe { g.stream.alloc::<f32>(nt * n_embd) }?;
                g.ffn_dev(
                    &ks,
                    &x_dev.slice(..),
                    &mut out.slice_mut(..),
                    n_ff,
                    n_embd,
                    nt,
                )?;
                y.extend(g.stream.clone_dtoh(&out)?);
            }
            Ok(Some(y))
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
                g.launch_rms_norm(&h.slice(..), &norm, &mut xs.slice_mut(..), n_embd, nt, eps)?;
                g.ffn_dev(&ks, &xs.slice(..), &mut tmp.slice_mut(..), n_ff, n_embd, nt)?;
                g.launch_add(&mut h.slice_mut(..), &tmp.slice(..), n)?;
                result.extend(g.stream.clone_dtoh(&h)?);
            }
            Ok(Some(result))
        })
        .map(|r| hidden[..r.len()].copy_from_slice(&r))
        .is_some()
    }

    /// Run one token through `layers`, the model's first `layers.len()`
    /// layers (all of them, or the part of a split that runs on the GPU):
    /// `hidden` (the token's embedding) becomes the last of these layers'
    /// output, and the token's K and V are appended to `kv` for each of
    /// them. RoPE uses `position`; the token goes in the cache after its
    /// current contents.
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
        kv: &mut KvCache,
        hidden: &mut [f32],
        position: usize,
    ) -> bool {
        let (n_layers, n_embd) = (layers.len(), hidden.len());
        let DecodeShape {
            n_head,
            n_head_kv,
            head_dim,
            ..
        } = *shape;
        let (q_dim, kv_dim) = (n_head * head_dim, n_head_kv * head_dim);
        let seq = kv.seq_len();
        let max_len = kv.max_seq_len();
        if n_layers == 0
            || n_layers > kv.n_layers()
            || n_head == 0
            || n_head_kv == 0
            || !head_dim.is_multiple_of(2)
            || !layers.iter().all(|l| l.fits(n_embd, q_dim, kv_dim))
            || (0..n_layers).any(|l| kv.layer(l).seq_len() != seq)
        {
            return false;
        }
        let (kv_layers, gpu_kv) = kv.parts_mut();
        let kv_layers = &mut kv_layers[..n_layers];
        let out = self.run(|g| {
            let Some(keys) = g.resident_decode(layers)? else {
                return Ok(None);
            };
            if !g.ensure_kv(gpu_kv, n_layers, kv_dim, seq + 1, max_len)?
                || !g.sync_kv(gpu_kv, kv_layers)?
            {
                return Ok(None);
            }
            g.decode_dev(layers, &keys, gpu_kv, hidden, seq, position, shape)
                .map(Some)
        });
        let Some(out) = out else {
            return false;
        };
        hidden.copy_from_slice(&out[..n_embd]);
        for (l, layer) in kv_layers.iter_mut().enumerate() {
            let at = n_embd + l * 2 * kv_dim;
            layer.append(
                out[at..at + kv_dim].to_vec(),
                out[at + kv_dim..at + 2 * kv_dim].to_vec(),
            );
            // The new row was written to VRAM by the kernel.
            gpu_kv.mirrored[l] = layer.seq_len();
            layer.mark_unchanged();
        }
        true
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
    #[allow(clippy::too_many_arguments)]
    fn launch_w(
        &self,
        w: &DevWeight,
        x: &CudaView<f32>,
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
                let [matvec, matmul, _] = &self.qkernels[*fmt as usize];
                let (f, cfg) = if n_tok == 1 {
                    (matvec, rows_cfg(out_dim.div_ceil(fmt.rows_per_warp())))
                } else {
                    (matmul, tiled_cfg(out_dim, n_tok, QTOK_TILE))
                };
                let (out_i, in_i, nt_i) = (out_dim as i32, in_dim as i32, n_tok as i32);
                let mut b = self.stream.launch_builder(f);
                b.arg(buf).arg(x).arg(y).arg(&out_i).arg(&in_i).arg(&nt_i);
                // SAFETY: argument types and order match the `QUANT_KERNELS`
                // kernels; buf holds out_dim rows of in_dim weights in `fmt`
                // (in_dim % fmt.row_multiple() == 0), x n_tok*in_dim and y
                // n_tok*out_dim.
                unsafe { b.launch(cfg) }?;
                Ok(())
            }
            DevWeight::Norm(_) => unreachable!("norm weights are not matrices"),
        }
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
        let mut b = self.stream.launch_builder(&self.qkernels[fmt as usize][2]);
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
        [kg, ku, kd]: &[WeightKey; 3],
        x: &CudaView<f32>,
        out: &mut CudaViewMut<f32>,
        n_ff: usize,
        n_embd: usize,
        nt: usize,
    ) -> Result<(), DriverError> {
        // SAFETY: both are written in full by the gate/up projections.
        let mut gy = unsafe { self.stream.alloc::<f32>(nt * n_ff) }?;
        let mut uy = unsafe { self.stream.alloc::<f32>(nt * n_ff) }?;
        self.launch_w(self.dev(kg), x, &mut gy.slice_mut(..), n_ff, n_embd, nt)?;
        self.launch_w(self.dev(ku), x, &mut uy.slice_mut(..), n_ff, n_embd, nt)?;
        self.launch_silu_mul(&mut gy, &uy, nt * n_ff)?;
        self.launch_w(self.dev(kd), &gy.slice(..), out, n_embd, n_ff, nt)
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

    /// The decode of one token through all `layers`, on device. Returns the
    /// output hidden state followed by each layer's new K and V row.
    #[allow(clippy::too_many_arguments)]
    fn decode_dev(
        &self,
        layers: &[DecodeLayer],
        keys: &[DecodeKeys],
        kv: &mut GpuKv,
        hidden: &[f32],
        seq: usize,
        position: usize,
        shape: &DecodeShape,
    ) -> Result<Vec<f32>, DriverError> {
        let DecodeShape {
            n_head,
            n_head_kv,
            head_dim,
            rope_theta,
            eps,
        } = *shape;
        let (n_embd, n_layers) = (hidden.len(), layers.len());
        let (q_dim, kv_dim) = (n_head * head_dim, n_head_kv * head_dim);
        let (seq_len, layer_len) = (seq + 1, kv.cap * kv_dim);
        let (Some(kb), Some(vb)) = (kv.k.as_mut(), kv.v.as_mut()) else {
            unreachable!("ensure_kv allocated both");
        };
        let mut x = self.stream.clone_htod(hidden)?;
        // SAFETY: each buffer is written in full before it is read.
        let mut xn = unsafe { self.stream.alloc::<f32>(n_embd) }?;
        let mut qkv = unsafe { self.stream.alloc::<f32>(q_dim + 2 * kv_dim) }?;
        let mut attn = unsafe { self.stream.alloc::<f32>(q_dim) }?;
        let mut tmp = unsafe { self.stream.alloc::<f32>(n_embd) }?;
        let mut scores = unsafe { self.stream.alloc::<f32>(n_head * seq_len) }?;
        let mut out = unsafe { self.stream.alloc::<f32>(n_embd + n_layers * 2 * kv_dim) }?;
        for (l, (layer, k)) in layers.iter().zip(keys).enumerate() {
            self.launch_rms_norm(
                &x.slice(..),
                &self.norm(&k.attn_norm),
                &mut xn.slice_mut(..),
                n_embd,
                1,
                eps,
            )?;
            let projections = [
                (&k.q, 0..q_dim),
                (&k.k, q_dim..q_dim + kv_dim),
                (&k.v, q_dim + kv_dim..q_dim + 2 * kv_dim),
            ];
            for (key, range) in projections {
                let rows = range.len();
                self.launch_w(
                    self.dev(key),
                    &xn.slice(..),
                    &mut qkv.slice_mut(range),
                    rows,
                    n_embd,
                    1,
                )?;
            }
            self.launch_rope(
                &mut qkv.slice_mut(..q_dim + kv_dim),
                n_head + n_head_kv,
                head_dim,
                position,
                rope_theta,
            )?;
            let row = l * layer_len + seq * kv_dim;
            let new_kv = n_embd + l * 2 * kv_dim;
            self.launch_kv_store(
                &qkv.slice(q_dim..),
                &mut kb.slice_mut(row..row + kv_dim),
                &mut vb.slice_mut(row..row + kv_dim),
                &mut out.slice_mut(new_kv..new_kv + 2 * kv_dim),
                kv_dim,
            )?;
            let cached = l * layer_len..l * layer_len + seq_len * kv_dim;
            self.launch_attn(
                &qkv.slice(..q_dim),
                &kb.slice(cached.clone()),
                &vb.slice(cached),
                &mut attn.slice_mut(..),
                &mut scores.slice_mut(..),
                seq_len,
                shape,
            )?;
            self.launch_w(
                self.dev(&k.o),
                &attn.slice(..),
                &mut tmp.slice_mut(..),
                n_embd,
                q_dim,
                1,
            )?;
            self.launch_add(&mut x.slice_mut(..), &tmp.slice(..), n_embd)?;
            self.launch_rms_norm(
                &x.slice(..),
                &self.norm(&k.ffn_norm),
                &mut xn.slice_mut(..),
                n_embd,
                1,
                eps,
            )?;
            self.ffn_dev(
                &k.ffn,
                &xn.slice(..),
                &mut tmp.slice_mut(..),
                layer.gate.rows,
                n_embd,
                1,
            )?;
            self.launch_add(&mut x.slice_mut(..), &tmp.slice(..), n_embd)?;
        }
        self.stream.memcpy_dtod(&x, &mut out.slice_mut(..n_embd))?;
        self.stream.clone_dtoh(&out)
    }

    /// RoPE in place on `n_heads` consecutive heads of `x`.
    fn launch_rope(
        &self,
        x: &mut CudaViewMut<f32>,
        n_heads: usize,
        head_dim: usize,
        position: usize,
        theta: f32,
    ) -> Result<(), DriverError> {
        let pairs = n_heads * head_dim / 2;
        assert!(x.len() >= n_heads * head_dim);
        let (nh, hd, pos) = (n_heads as i32, head_dim as i32, position as i32);
        let mut b = self.stream.launch_builder(&self.rope);
        b.arg(x).arg(&nh).arg(&hd).arg(&pos).arg(&theta);
        // SAFETY: argument types and order match `rope_pairs`; x holds
        // n_heads * head_dim elements (asserted).
        unsafe { b.launch(elementwise_cfg(pairs)) }?;
        Ok(())
    }

    /// Copy `kv` (K then V) to the cache rows and to `out`.
    fn launch_kv_store(
        &self,
        kv: &CudaView<f32>,
        k_row: &mut CudaViewMut<f32>,
        v_row: &mut CudaViewMut<f32>,
        out: &mut CudaViewMut<f32>,
        kv_dim: usize,
    ) -> Result<(), DriverError> {
        assert!(kv.len() >= 2 * kv_dim && out.len() >= 2 * kv_dim);
        assert!(k_row.len() >= kv_dim && v_row.len() >= kv_dim);
        let d = kv_dim as i32;
        let mut b = self.stream.launch_builder(&self.kv_store);
        b.arg(kv).arg(k_row).arg(v_row).arg(out).arg(&d);
        // SAFETY: argument types and order match `kv_store`; sizes asserted.
        unsafe { b.launch(elementwise_cfg(2 * kv_dim)) }?;
        Ok(())
    }

    /// Attention of the query heads in `q` over `seq_len` rows of `k`, `v`.
    #[allow(clippy::too_many_arguments)]
    fn launch_attn(
        &self,
        q: &CudaView<f32>,
        k: &CudaView<f32>,
        v: &CudaView<f32>,
        out: &mut CudaViewMut<f32>,
        scores: &mut CudaViewMut<f32>,
        seq_len: usize,
        shape: &DecodeShape,
    ) -> Result<(), DriverError> {
        let (n_head, n_head_kv, head_dim) = (shape.n_head, shape.n_head_kv, shape.head_dim);
        let kv_dim = n_head_kv * head_dim;
        assert!(q.len() >= n_head * head_dim && out.len() >= n_head * head_dim);
        assert!(k.len() >= seq_len * kv_dim && v.len() >= seq_len * kv_dim);
        assert!(scores.len() >= n_head * seq_len);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let (sl, nh, nkv, hd) = (
            seq_len as i32,
            n_head as i32,
            n_head_kv as i32,
            head_dim as i32,
        );
        let mut b = self.stream.launch_builder(&self.attn);
        b.arg(q).arg(k).arg(v).arg(out).arg(scores);
        b.arg(&sl).arg(&sl).arg(&nh).arg(&nkv).arg(&hd).arg(&scale);
        let cfg = LaunchConfig {
            grid_dim: (n_head as u32, 1, 1),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument types and order match `attn_decode` (one block per
        // head, scores stride = seq_len); sizes asserted above.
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
        stream
            .memcpy_htod(&*buf, &mut dst.slice_mut(at..at + len))
            .map_err(UploadError::Driver)?;
        st.copied[slot]
            .record(stream)
            .map_err(UploadError::Driver)?;
    }
    Ok(dst)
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

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

fn init() -> Result<CudaGpu, String> {
    if std::env::var_os("SSD_LLM_NO_CUDA").is_some_and(|v| !v.is_empty() && v != "0") {
        return Err("disabled by SSD_LLM_NO_CUDA".into());
    }
    add_cuda_dll_dirs();
    // cudarc panics when the driver library can't be loaded (no NVIDIA
    // driver installed); treat that as "no GPU" without printing a panic.
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = std::panic::catch_unwind(init_device);
    std::panic::set_hook(prev_hook);
    let gpu = match result {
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
    tracing::debug!("CUDA backend ready: {}", gpu.description());
    Ok(gpu)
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

fn init_device() -> Result<CudaGpu, String> {
    let ordinal = env_usize("SSD_LLM_CUDA_DEVICE").unwrap_or(0);
    let count = CudaContext::device_count().map_err(|e| format!("CUDA driver: {e}"))?;
    if count <= 0 {
        return Err("no CUDA devices found".into());
    }
    if ordinal >= count as usize {
        return Err(format!(
            "SSD_LLM_CUDA_DEVICE={ordinal} but only {count} device(s) present"
        ));
    }
    let ctx = CudaContext::new(ordinal).map_err(|e| format!("CUDA context: {e}"))?;
    let name = ctx.name().unwrap_or_else(|_| "NVIDIA GPU".into());
    let attr = |a| ctx.attribute(a).map_err(|e| format!("device query: {e}"));
    let cc = (
        attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
        attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
    );
    let (free, total) = ctx.mem_get_info().map_err(|e| format!("VRAM query: {e}"))?;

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
    let kv_store = load("kv_store")?;
    let attn = load("attn_decode")?;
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
    let qkernels = QFMT_NAMES
        .iter()
        .map(|n| {
            Ok([
                load(&format!("matvec_{n}"))?,
                load(&format!("matmul_{n}"))?,
                load(&format!("gmatvec_{n}"))?,
            ])
        })
        .collect::<Result<Vec<_>, String>>()?;

    let budget = env_usize("SSD_LLM_CUDA_VRAM_MB")
        .map(|mb| mb << 20)
        .unwrap_or_else(|| free.saturating_sub(VRAM_RESERVE));
    // All work goes to this one stream, in order, so cudarc's cross-stream
    // event tracking would only add an event pair to every allocation. A
    // created stream (unlike the legacy default one) can be captured into a
    // CUDA graph, as the Gemma 4 decode does.
    // SAFETY: no other stream of this context is ever used.
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.new_stream().map_err(|e| format!("CUDA stream: {e}"))?;
    let staging = Staging::new(&ctx)
        .map_err(|e| warn!("pinned staging buffers unavailable, uploads will be slower: {e}"))
        .ok();

    let gpu = CudaGpu {
        name,
        compute_capability: cc,
        total_mem: total,
        budget,
        inner: Mutex::new(Inner {
            ctx,
            stream,
            _module: module,
            matvec,
            gate_up,
            matmul,
            silu_mul,
            add,
            rms_norm,
            rope,
            kv_store,
            attn,
            g4,
            qkernels,
            cache: WeightCache::new(budget),
            rejected: HashSet::new(),
            staging,
            failed: false,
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
            if !close(&got, &want) {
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

    /// Every format, for one token (matvec kernel), fewer tokens than a
    /// tile, and more than one tile with a partial last one.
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
                for n_tok in [1, 5, 13] {
                    let xs = data_n(n_tok * cols, 7 + n_tok as u32);
                    let got = g.project_q(&[m], &xs, n_tok).expect("ran on GPU");
                    assert_close_scaled(
                        &got[0],
                        &qmatmul_cpu(&m, &xs, n_tok),
                        &format!("{dtype:?}, {rows}x{cols}, {n_tok} tokens"),
                    );
                }
            }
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
            assert_close_scaled(y, &qmatmul_cpu(m, &xs, 3), &format!("{:?}", m.dtype));
        }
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
                        &qmatmul_cpu(&m, &xs, n_tok),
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
        let dec = |m: &QMatrix| {
            crate::model::dequant::dequantize(m.data, m.dtype, m.rows * m.cols).unwrap()
        };
        for n_tok in [1, 4] {
            let xs = data(n_tok * n_embd, 24);
            let got = g.ffn_q(&gate, &up, &down, &xs, n_tok).expect("ran on GPU");
            let want = crate::metal::compute::feed_forward_batched_f32_cpu(
                &xs,
                n_tok,
                &dec(&gate),
                &dec(&up),
                &dec(&down),
                n_embd,
            );
            assert_close_scaled(&got, &want, &format!("FFN, {n_tok} tokens"));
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
