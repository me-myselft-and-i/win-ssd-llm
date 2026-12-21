//! Mixture-of-experts feed-forwards with an always-on shared expert, as in
//! Qwen3-Next (`qwen3next`), GLM-4.5 (`glm4moe`) and DeepSeek-V2
//! (`deepseek2`), and the dense SwiGLU feed-forward those models use on
//! their other layers.
//!
//! The routed experts are read still quantized from the memory-mapped GGUF
//! files, and only the experts the router picks are decoded. The shared
//! expert runs on the GPU when its layer is planned there; routed experts
//! run on the CPU, or on the GPU while they are in the layer's hot set (see
//! [`HotExperts`]).

use crate::cuda::{CudaGpu, GpuSlot};
use crate::inference::hot_experts::{HotExperts, MAX_SWAPS, PROMPT_SWAPS};
use crate::inference::qmatmul::{matmul_many, matvec_many, QMat};
use crate::inference::qwen3next::{gpu_for, sigmoid, silu, softmax, take2};
use crate::inference::weights::Weights;
use crate::metal::compute::dot_f32_lanes as dot;
use crate::model::split_gguf::TensorRef;
use anyhow::Result;

/// How the router's logits become the chosen experts and their weights.
pub(super) enum Routing {
    /// Softmax over all experts; the top `k`, weighted by their
    /// probabilities, renormalized to sum to 1 when `norm` (Qwen3-Next, not
    /// DeepSeek-V2), then scaled.
    Softmax { norm: bool, scale: f32 },
    /// GLM-4.5 (llama.cpp's sigmoid gating with `exp_probs_b`): a sigmoid
    /// per expert; the top `k` by probability plus `bias`, weighted by
    /// their unbiased probabilities, renormalized when `norm`, then scaled.
    Sigmoid {
        bias: Vec<f32>,
        norm: bool,
        scale: f32,
    },
}

impl Routing {
    /// The `k` chosen experts and their weights for one token's logits.
    pub(super) fn route(&self, logits: &mut [f32], k: usize) -> Vec<(usize, f32)> {
        let mut order: Vec<usize> = (0..logits.len()).collect();
        match self {
            Self::Softmax { norm, scale } => {
                softmax(logits);
                order.select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
                let total = match norm {
                    true => order[..k].iter().map(|&i| logits[i]).sum::<f32>(),
                    false => 1.0,
                };
                order[..k]
                    .iter()
                    .map(|&i| (i, logits[i] / total * scale))
                    .collect()
            }
            Self::Sigmoid { bias, norm, scale } => {
                logits.iter_mut().for_each(|l| *l = sigmoid(*l));
                let sel = |i: usize| logits[i] + bias.get(i).copied().unwrap_or(0.0);
                order.select_nth_unstable_by(k - 1, |&a, &b| sel(b).total_cmp(&sel(a)));
                // llama.cpp clamps the sum to the smallest normal fp16.
                let total = if *norm {
                    order[..k]
                        .iter()
                        .map(|&i| logits[i])
                        .sum::<f32>()
                        .max(6.103_515_6e-5)
                } else {
                    1.0
                };
                order[..k]
                    .iter()
                    .map(|&i| (i, logits[i] / total * scale))
                    .collect()
            }
        }
    }
}

/// A mixture of experts with an always-on shared expert.
pub(super) struct Moe<'a> {
    pub router: QMat<'a>,
    pub routing: Routing,
    /// Experts used per token.
    pub n_used: usize,
    pub gate_exps: QMat<'a>,
    pub up_exps: QMat<'a>,
    pub down_exps: QMat<'a>,
    pub gate_sh: QMat<'a>,
    pub up_sh: QMat<'a>,
    pub down_sh: QMat<'a>,
    /// Input weights of the shared expert's scalar sigmoid gate (Qwen3-Next);
    /// `None` for an ungated shared expert.
    pub sh_gate: Option<Vec<f32>>,
    /// The GPU the shared expert runs on (where the layer is planned).
    pub gpu: GpuSlot,
    /// Which routed experts are kept in VRAM, when there is room for some
    /// (see [`plan_hot_experts`]).
    pub hot: Option<std::sync::Mutex<HotExperts>>,
}

/// The sizes of a mixture of experts.
#[derive(Debug, Clone)]
pub struct MoeSizes {
    pub n_expert: usize,
    /// Experts used per token.
    pub n_used: usize,
    /// Width of each routed expert; the shared expert is `n_shared` times it.
    pub n_ff_exp: usize,
    pub n_shared: usize,
}

impl MoeSizes {
    pub fn is_valid(&self) -> bool {
        self.n_used > 0 && self.n_used <= self.n_expert && self.n_ff_exp > 0 && self.n_shared > 0
    }
}

impl<'a> Moe<'a> {
    /// Layer `il`'s experts with an ungated shared expert, as GLM-4.5 and
    /// DeepSeek store them.
    pub fn load<F: Fn(&str) -> Option<TensorRef<'a>>>(
        w: &Weights<F>,
        il: usize,
        e: usize,
        m: &MoeSizes,
        routing: Routing,
    ) -> Result<Self> {
        let mat = |s: &str, cols, rows| w.mat(&format!("blk.{il}.{s}.weight"), cols, rows);
        let (x, ff, sh) = (m.n_expert, m.n_ff_exp, m.n_ff_exp * m.n_shared);
        Ok(Self {
            router: mat("ffn_gate_inp", e, x)?,
            routing,
            n_used: m.n_used,
            gate_exps: mat("ffn_gate_exps", e, x * ff)?,
            up_exps: mat("ffn_up_exps", e, x * ff)?,
            down_exps: mat("ffn_down_exps", ff, x * e)?,
            gate_sh: mat("ffn_gate_shexp", e, sh)?,
            up_sh: mat("ffn_up_shexp", e, sh)?,
            down_sh: mat("ffn_down_shexp", sh, e)?,
            sh_gate: None,
            gpu: None,
            hot: None,
        })
    }

    fn n_expert(&self) -> usize {
        self.router.rows
    }

    /// Expert `x`'s gate, up and down matrices: rows of the packed tensors.
    pub fn expert(&self, x: usize) -> [QMat<'a>; 3] {
        let (ff, e) = (self.down_exps.cols, self.gate_exps.cols);
        [
            self.gate_exps.rows(x * ff, ff),
            self.up_exps.rows(x * ff, ff),
            self.down_exps.rows(x * e, e),
        ]
    }

    pub fn shared(&self) -> [QMat<'a>; 3] {
        [self.gate_sh, self.up_sh, self.down_sh]
    }

    /// The shared expert's gate for input `h`.
    fn shared_weight(&self, h: &[f32]) -> f32 {
        self.sh_gate.as_ref().map_or(1.0, |g| sigmoid(dot(g, h)))
    }

    /// The output for one token's input `h` (n_embd).
    pub fn forward(&self, h: &[f32]) -> Result<Vec<f32>> {
        let e = self.gate_exps.cols;
        // The shared expert runs on the GPU with the layer, when planned
        // there; routed experts run there when they are in the hot set.
        let gpu = gpu_for(self.gpu, &self.shared());
        let (mut probs, sh_gu) = if gpu.is_some() {
            (matvec_many(&[(self.router, h)])?.remove(0), None)
        } else {
            let [p, g, u] = take3(matvec_many(&[
                (self.router, h),
                (self.gate_sh, h),
                (self.up_sh, h),
            ])?);
            (p, Some((g, u)))
        };
        let routes = self.routing.route(&mut probs, self.n_used);
        let chosen: Vec<usize> = routes.iter().map(|&(x, _)| x).collect();
        let hot_now: Vec<bool> = match (&gpu, &self.hot) {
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
                .map(|&i| self.expert(chosen[i]).map(QMat::gpu))
                .collect();
            mats.push(self.shared().map(QMat::gpu));
            (gpu, mats)
        });
        let (gpu_out, cpu_out) = crate::parallel::run_beside(
            || {
                let (gpu, mats) = gpu_job.as_ref()?;
                let out = gpu.experts_q(mats, h);
                // Uploads for the hot set overlap with the CPU's experts.
                self.update_hot(gpu, std::slice::from_ref(&chosen), MAX_SWAPS);
                out
            },
            || self.experts_cpu(&cpu_xs, h, shared_cpu),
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
                let [g, u] = take2(matvec_many(&[(self.gate_sh, h), (self.up_sh, h)])?);
                let mut late = self.experts_cpu(&xs, h, Some((&g, &u)))?.into_iter();
                for &i in &on_gpu {
                    outs[i] = late.next();
                }
                outs[chosen.len()] = late.next();
                if let Some(hot) = &self.hot {
                    let mut hot = hot.lock().expect("hot experts");
                    for &x in &xs {
                        if !gpu.is_some_and(|g| g.is_resident(&self.expert(x).map(QMat::gpu))) {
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
        let g = self.shared_weight(h);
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
        xs: &[usize],
        h: &[f32],
        shared: Option<(&[f32], &[f32])>,
    ) -> Result<Vec<Vec<f32>>> {
        let mut acts: Vec<Vec<f32>> = Vec::with_capacity(xs.len() + 1);
        if !xs.is_empty() {
            let mut jobs = Vec::with_capacity(2 * xs.len());
            for &x in xs {
                let [g, u, _] = self.expert(x);
                jobs.push((g, h));
                jobs.push((u, h));
            }
            let gu = matvec_many(&jobs)?;
            acts.extend(gu.as_chunks::<2>().0.iter().map(|[g, u]| swiglu(g, u)));
        }
        let mut jobs: Vec<(QMat, &[f32])> = xs
            .iter()
            .zip(&acts)
            .map(|(&x, a)| (self.expert(x)[2], a.as_slice()))
            .collect();
        let sh_act = shared.map(|(g, u)| swiglu(g, u));
        if let Some(a) = &sh_act {
            jobs.push((self.down_sh, a));
        }
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        matvec_many(&jobs)
    }

    /// Record the experts each token in `chosen` was routed to, and bring up
    /// to `max_swaps` of them into VRAM if they have become hot.
    fn update_hot(&self, gpu: &CudaGpu, chosen: &[Vec<usize>], max_swaps: usize) {
        let Some(hot) = &self.hot else {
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
                gpu.evict(&self.expert(out).map(QMat::gpu));
                hot.evicted(out);
            }
            if gpu.ensure_resident(&self.expert(swap.admit).map(QMat::gpu)) {
                hot.admitted(swap.admit);
            }
        }
    }

    /// The output for `n` tokens' inputs `h` (n × n_embd). Each expert runs
    /// once for all the tokens routed to it.
    pub fn forward_batch(&self, h: &[f32], n: usize) -> Result<Vec<f32>> {
        let (ff, e, n_expert) = (self.down_exps.cols, self.gate_exps.cols, self.n_expert());
        let mut logits = matmul_many(&[(self.router, h, n)])?.remove(0);

        // Group the tokens by the experts they are routed to.
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_expert];
        let mut chosen: Vec<Vec<usize>> = Vec::with_capacity(n);
        for (t, logits) in logits.chunks_exact_mut(n_expert).enumerate() {
            let routes = self.routing.route(logits, self.n_used);
            chosen.push(routes.iter().map(|&(x, _)| x).collect());
            for (x, w) in routes {
                by_expert[x].push((t, w));
            }
        }
        // The prompt's experts warm the hot set for the reply.
        let gpu = gpu_for(self.gpu, &self.shared());
        if let Some(gpu) = gpu {
            self.update_hot(gpu, &chosen, PROMPT_SWAPS);
        }
        let used: Vec<usize> = (0..n_expert)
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

        let routed = || -> Result<Vec<Vec<f32>>> {
            let mut jobs = Vec::with_capacity(2 * used.len());
            for (&x, input) in used.iter().zip(&inputs) {
                let m = by_expert[x].len();
                jobs.push((self.gate_exps.rows(x * ff, ff), input.as_slice(), m));
                jobs.push((self.up_exps.rows(x * ff, ff), input.as_slice(), m));
            }
            let gu = matmul_many(&jobs)?;
            let acts: Vec<Vec<f32>> = gu
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[g, u]| swiglu(g, u))
                .collect();
            let jobs: Vec<(QMat, &[f32], usize)> = used
                .iter()
                .zip(&acts)
                .map(|(&x, a)| {
                    let down = self.down_exps.rows(x * e, e);
                    (down, a.as_slice(), by_expert[x].len())
                })
                .collect();
            matmul_many(&jobs)
        };
        // The shared expert runs on the GPU next to the CPU's routed ones.
        let (shared, outs) = match gpu {
            Some(gpu) => {
                let [gate, up, down] = self.shared().map(QMat::gpu);
                crate::parallel::run_beside(|| gpu.ffn_q(&gate, &up, &down, h, n), routed)
            }
            None => (None, routed()),
        };
        let outs = outs?;
        let shared = match shared {
            Some(y) => y,
            None => Dense {
                gate: self.gate_sh,
                up: self.up_sh,
                down: self.down_sh,
                gpu: None,
            }
            .forward(h, n)?,
        };

        let mut y = vec![0.0; n * e];
        for (&x, o) in used.iter().zip(&outs) {
            for (&(t, w), o) in by_expert[x].iter().zip(o.chunks_exact(e)) {
                for (y, &o) in y[t * e..][..e].iter_mut().zip(o) {
                    *y += w * o;
                }
            }
        }
        for t in 0..n {
            let g = self.shared_weight(&h[t * e..][..e]);
            for (y, &o) in y[t * e..][..e].iter_mut().zip(&shared[t * e..][..e]) {
                *y += g * o;
            }
        }
        Ok(y)
    }
}

/// A dense SwiGLU feed-forward: down(silu(gate·h) ⊙ up·h).
pub(super) struct Dense<'a> {
    pub gate: QMat<'a>,
    pub up: QMat<'a>,
    pub down: QMat<'a>,
    /// The GPU it runs on (where its layer is planned).
    pub gpu: GpuSlot,
}

impl Dense<'_> {
    /// The output for `n` inputs `h` (n × n_embd).
    pub fn forward(&self, h: &[f32], n: usize) -> Result<Vec<f32>> {
        let [gate, up, down] = [self.gate, self.up, self.down].map(QMat::gpu);
        if let Some(gpu) = gpu_for(self.gpu, &[self.gate, self.up, self.down]) {
            if let Some(y) = gpu.ffn_q(&gate, &up, &down, h, n) {
                return Ok(y);
            }
        } else if let Some(gpu) = crate::cuda::gpu_for_batch(&[gate, up, down], n) {
            // A large batch: worth uploading the weights for (see `project`).
            if let Some(y) = gpu.ffn_q_once(&gate, &up, &down, h, n) {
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

/// A feed-forward: a mixture of experts or one dense SwiGLU.
pub(super) enum Ffn<'a> {
    Moe(Box<Moe<'a>>),
    Dense(Dense<'a>),
}

impl<'a> Ffn<'a> {
    /// The matrices that run on the GPU when the layer is planned there: a
    /// dense feed-forward, or the shared expert of a mixture of experts. The
    /// routed experts get whatever VRAM is left (see [`plan_hot_experts`]);
    /// the router stays on the CPU.
    pub fn gpu_matrices(&self) -> Vec<QMat<'a>> {
        match self {
            Self::Dense(d) => vec![d.gate, d.up, d.down],
            Self::Moe(m) => m.shared().to_vec(),
        }
    }

    /// The size of the routed experts; 0 for a dense feed-forward.
    pub fn expert_bytes(&self) -> usize {
        match self {
            Self::Dense(_) => 0,
            Self::Moe(m) => [m.gate_exps, m.up_exps, m.down_exps]
                .iter()
                .map(|m| m.data.len())
                .sum(),
        }
    }

    pub fn set_gpu(&mut self, gpu: GpuSlot) {
        match self {
            Self::Dense(d) => d.gpu = gpu,
            Self::Moe(m) => m.gpu = gpu,
        }
    }

    /// The output for `n` tokens' inputs `h` (n × n_embd).
    pub fn forward(&self, h: &[f32], n: usize) -> Result<Vec<f32>> {
        match self {
            Self::Moe(m) if n == 1 => m.forward(h),
            Self::Moe(m) => m.forward_batch(h, n),
            Self::Dense(d) => d.forward(h, n),
        }
    }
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
/// size (the largest, if GPUs differ) and the VRAM the sets may take, or
/// `None` if no layer gets one.
pub(super) fn plan_hot_experts<'a, 'b>(
    ffns: impl Iterator<Item = &'b mut Ffn<'a>>,
) -> Option<(usize, usize)>
where
    'a: 'b,
{
    let setting = hot_experts_setting()?;
    let mut per_gpu: Vec<Vec<&mut Moe>> = CudaGpu::all().iter().map(|_| Vec::new()).collect();
    for f in ffns {
        if let Ffn::Moe(m) = f {
            if let Some(gpu) = m.gpu {
                per_gpu[gpu.index()].push(&mut **m);
            }
        }
    }
    // Each GPU keeps experts of its own layers.
    CudaGpu::all()
        .iter()
        .zip(&mut per_gpu)
        .filter_map(|(gpu, moes)| plan_hot_on(gpu, moes, setting))
        .reduce(|(n, bytes), (m, more)| (n.max(m), bytes + more))
}

/// How many experts per layer `SSD_LLM_HOT_EXPERTS` asks to keep in VRAM.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum HotSetting {
    /// As many as fit.
    Auto,
    /// At most this many (never 0).
    UpTo(usize),
}

/// `SSD_LLM_HOT_EXPERTS`, read once; `None` when experts stay on the CPU (it
/// is unset, 0 or invalid).
pub(super) fn hot_experts_setting() -> Option<HotSetting> {
    static SETTING: std::sync::OnceLock<Option<HotSetting>> = std::sync::OnceLock::new();
    *SETTING.get_or_init(|| {
        let v = std::env::var("SSD_LLM_HOT_EXPERTS").ok()?;
        parse_hot_setting(&v).unwrap_or_else(|| {
            tracing::warn!("ignoring SSD_LLM_HOT_EXPERTS={v}: not \"auto\" or a number");
            None
        })
    })
}

/// `None` if `v` is invalid, `Some(None)` if it turns hot experts off.
fn parse_hot_setting(v: &str) -> Option<Option<HotSetting>> {
    match v.trim() {
        "" => Some(None),
        "auto" => Some(Some(HotSetting::Auto)),
        n => n
            .parse()
            .ok()
            .map(|n| (n > 0).then_some(HotSetting::UpTo(n))),
    }
}

/// [`plan_hot_experts`] for the layers `moes`, which are on `gpu`.
fn plan_hot_on(
    gpu: &CudaGpu,
    moes: &mut [&mut Moe],
    setting: HotSetting,
) -> Option<(usize, usize)> {
    let first = moes.first()?;
    let n_expert = first.n_expert();
    let probe = first.expert(0);
    if !probe.iter().all(|m| crate::cuda::has_quant_kernel(m.dtype)) {
        return None;
    }
    let expert_bytes: usize = probe.iter().map(|m| m.gpu().data.len()).sum();
    let fits = gpu.cache_room().saturating_sub(HOT_EXPERT_SLACK) / (moes.len() * expert_bytes);
    let capacity = match setting {
        HotSetting::Auto => fits,
        HotSetting::UpTo(n) => n,
    }
    .min(n_expert);
    if capacity == 0 {
        return None;
    }
    for m in moes.iter_mut() {
        m.hot = Some(std::sync::Mutex::new(HotExperts::new(n_expert, capacity)));
    }
    Some((capacity, capacity * expert_bytes * moes.len()))
}

fn take3(v: Vec<Vec<f32>>) -> [Vec<f32>; 3] {
    v.try_into().expect("three outputs")
}

pub(super) fn swiglu(g: &[f32], u: &[f32]) -> Vec<f32> {
    g.iter().zip(u).map(|(&g, &u)| silu(g) * u).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hot_experts_setting() {
        use HotSetting::*;
        assert_eq!(parse_hot_setting(" auto "), Some(Some(Auto)));
        assert_eq!(parse_hot_setting("8"), Some(Some(UpTo(8))));
        assert_eq!(parse_hot_setting("0"), Some(None));
        assert_eq!(parse_hot_setting(""), Some(None));
        assert_eq!(parse_hot_setting("lots"), None);
        assert_eq!(parse_hot_setting("-1"), None);
    }

    #[test]
    fn test_softmax_routing_renormalizes_the_top_k() {
        let mut l = [0.0f32, 2.0, 1.0, -1.0];
        let norm = Routing::Softmax {
            norm: true,
            scale: 1.0,
        };
        let r = norm.route(&mut l, 2);
        let mut ids: Vec<usize> = r.iter().map(|&(x, _)| x).collect();
        ids.sort();
        assert_eq!(ids, [1, 2]);
        let total: f32 = r.iter().map(|&(_, w)| w).sum();
        assert!((total - 1.0).abs() < 1e-6);
        let w1 = r.iter().find(|&&(x, _)| x == 1).unwrap().1;
        assert!((w1 - 1.0 / (1.0 + (-1.0f32).exp())).abs() < 1e-6);
    }

    /// DeepSeek-V2 keeps the probabilities over all experts as weights.
    #[test]
    fn test_softmax_routing_without_renormalizing() {
        let logits = [0.0f32, 2.0, 1.0, -1.0];
        let total: f32 = logits.iter().map(|l| l.exp()).sum();
        let plain = Routing::Softmax {
            norm: false,
            scale: 0.5,
        };
        for (x, w) in plain.route(&mut logits.clone(), 2) {
            assert!(x == 1 || x == 2);
            assert!((w - logits[x].exp() / total * 0.5).abs() < 1e-6, "{x}: {w}");
        }
    }

    /// The bias changes which experts are chosen but not their weights.
    #[test]
    fn test_sigmoid_routing_selects_with_bias_and_weighs_without() {
        let routing = Routing::Sigmoid {
            bias: vec![0.0, 0.0, 5.0, 0.0],
            norm: true,
            scale: 2.5,
        };
        let logits = [1.0f32, 3.0, -2.0, 0.5];
        let r = routing.route(&mut logits.clone(), 2);
        let mut ids: Vec<usize> = r.iter().map(|&(x, _)| x).collect();
        ids.sort();
        assert_eq!(ids, [1, 2], "expert 2 wins through its bias");
        let (p1, p2) = (sigmoid(3.0), sigmoid(-2.0));
        for &(x, w) in &r {
            let p = if x == 1 { p1 } else { p2 };
            assert!((w - p / (p1 + p2) * 2.5).abs() < 1e-6, "{x}: {w}");
        }

        let plain = Routing::Sigmoid {
            bias: Vec::new(),
            norm: false,
            scale: 1.0,
        };
        let r = plain.route(&mut logits.clone(), 1);
        assert_eq!(r, [(1, sigmoid(3.0))]);
    }
}
