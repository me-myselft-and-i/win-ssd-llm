//! Gemma 4 decode on the GPU: one token through every layer, the per-layer
//! embeddings and the output head in one upload and one download, as
//! [`CudaGpu::decode_token`] does for Llama-style models.
//!
//! The CPU's per-layer caches stay authoritative; [`Gemma4Kv`] keeps a copy
//! in VRAM for the model's state with a given id, filled from the CPU caches
//! when the state changes and then extended by the kernels. A
//! sliding-window layer only ever reads its last `window` positions, so its
//! copy is a ring of that many rows (attention doesn't depend on the order
//! of the rows it reads, and RoPE is already applied to the keys).
//!
//! The token's work runs from buffers that stay allocated, with the
//! position read from device memory, so it is captured once into a CUDA
//! graph and replayed for every later token: one launch instead of about a
//! thousand. It is captured again when a cache grows or the weight cache
//! drops anything (a weight could then live elsewhere).

use super::*;
use crate::cuda::{Gemma4Layer, Gemma4Weights};
use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
use cudarc::driver::CudaGraph;

/// Rows per block of `attn_split`, and the largest head it handles (as in
/// kernels.cu).
const ATTN_CHUNK: usize = 16;
const ATTN_MAX_HEAD: usize = 512;
/// Threads of an `attn_split` block (32 * ATTN_WARPS in kernels.cu).
const ATTN_THREADS: u32 = 128;

/// The kernels only Gemma 4's decode uses.
pub(super) struct Gemma4Kernels {
    pub gelu_mul: CudaFunction,
    pub rms_plain: CudaFunction,
    pub rope: CudaFunction,
    pub add_norm: CudaFunction,
    pub axpy: CudaFunction,
    pub softcap: CudaFunction,
    pub kv_store: CudaFunction,
    pub attn_split: CudaFunction,
    pub attn_combine: CudaFunction,
}

/// The VRAM copy of one layer's keys and values.
struct KvLayer {
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    /// Rows held: all positions so far, or for a ring the last `cap`.
    cap: usize,
    ring: bool,
    kv_dim: usize,
    /// Positions of the CPU cache copied (or written by the decode).
    mirrored: usize,
}

/// The buffers one token works in, kept between tokens so the work can be
/// replayed as a graph.
struct Work {
    /// `[embedding | per-layer inputs | position]`, uploaded per token (the
    /// position as an int in a float slot).
    inp: CudaSlice<f32>,
    xb: CudaSlice<f32>,
    xn: CudaSlice<f32>,
    tmp: CudaSlice<f32>,
    raw: CudaSlice<f32>,
    qkn: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    gb: CudaSlice<f32>,
    ub: CudaSlice<f32>,
    /// The per-layer input projection and its norm.
    proj: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    /// Attention partials, sized for the caches at allocation.
    part: CudaSlice<f32>,
    /// `[logits | each own-cache layer's key and value rows]`.
    out: CudaSlice<f32>,
}

/// The VRAM copy of a Gemma 4 state's caches, for the layers with their own,
/// and the token's buffers and captured graph.
#[derive(Default)]
pub struct Gemma4Kv {
    /// The state it mirrors (`State::id`); 0 for none.
    id: u64,
    layers: Vec<Option<KvLayer>>,
    /// RoPE frequencies of full and sliding-window layers.
    freqs: Option<(CudaSlice<f64>, CudaSlice<f64>)>,
    work: Option<Work>,
    /// The token's work as a graph, with the weight cache's eviction count
    /// when it was captured.
    graph: Option<(CudaGraph, u64)>,
    /// Set if capturing failed: the work is then launched kernel by kernel.
    no_graph: bool,
}

// SAFETY: the graph's handles are only used under the owner's lock and the
// backend's lock (CUDA graphs only need external serialization).
unsafe impl Send for Gemma4Kv {}

impl Gemma4Kv {
    /// The state whose caches it holds (`State::id`), 0 for none.
    pub fn state_id(&self) -> u64 {
        self.id
    }
}

/// Cache keys of one layer's weights.
struct LayerKeys {
    attn_norm: WeightKey,
    q: WeightKey,
    q_norm: WeightKey,
    kv: Option<[WeightKey; 3]>,
    o: WeightKey,
    post_attn_norm: WeightKey,
    ffn_norm: WeightKey,
    gate: WeightKey,
    up: WeightKey,
    down: WeightKey,
    post_ffn_norm: WeightKey,
    ple: Option<[WeightKey; 3]>,
}

struct Keys {
    layers: Vec<LayerKeys>,
    output_norm: WeightKey,
    output: WeightKey,
    ple: Option<[WeightKey; 2]>,
}

/// Every matrix (`true`) and norm (`false`) of the model.
fn all_weights<'w, 'a>(w: &'w Gemma4Weights<'a>) -> Vec<(&'w QMatrix<'a>, bool)> {
    let mut out = vec![(&w.output_norm, false), (&w.output, true)];
    if let Some([proj, norm]) = &w.ple {
        out.extend([(proj, true), (norm, false)]);
    }
    for l in &w.layers {
        out.extend([
            (&l.attn_norm, false),
            (&l.q, true),
            (&l.q_norm, false),
            (&l.o, true),
            (&l.post_attn_norm, false),
            (&l.ffn_norm, false),
            (&l.gate, true),
            (&l.up, true),
            (&l.down, true),
            (&l.post_ffn_norm, false),
        ]);
        if let Some([k, v, k_norm]) = &l.kv {
            out.extend([(k, true), (v, true), (k_norm, false)]);
        }
        if let Some([gate, proj, norm]) = &l.ple {
            out.extend([(gate, true), (proj, true), (norm, false)]);
        }
    }
    out
}

/// Whether the shapes are consistent with each other.
fn well_shaped(w: &Gemma4Weights) -> bool {
    let (e, pe, n_layer) = (w.n_embd, w.n_embd_per_layer, w.layers.len());
    let is = |m: &QMatrix, rows: usize, cols: usize| {
        (m.rows, m.cols) == (rows, cols) && m.is_well_formed()
    };
    let norm = |m: &QMatrix, len: usize| is(m, 1, len) && m.dtype == GgmlType::F32;
    let layers_ok = w.layers.iter().enumerate().all(|(il, l)| {
        let (hd, ff) = (l.head_dim, l.gate.rows);
        let (q_dim, kv_dim) = (l.n_head * hd, l.n_head_kv * hd);
        let src = l.kv_source;
        let freqs = if l.swa { &w.freqs_swa } else { &w.freqs };
        l.n_head_kv > 0
            && hd <= ATTN_MAX_HEAD
            && l.n_head.is_multiple_of(l.n_head_kv)
            && 2 * freqs.len() <= hd
            && src <= il
            && w.layers[src].kv.is_some()
            && (src == il) == l.kv.is_some()
            && w.layers[src].swa == l.swa
            && w.layers[src].n_head_kv * w.layers[src].head_dim == kv_dim
            && norm(&l.attn_norm, e)
            && is(&l.q, q_dim, e)
            && norm(&l.q_norm, hd)
            && l.kv
                .is_none_or(|[k, v, kn]| is(&k, kv_dim, e) && is(&v, kv_dim, e) && norm(&kn, hd))
            && is(&l.o, e, q_dim)
            && norm(&l.post_attn_norm, e)
            && norm(&l.ffn_norm, e)
            && is(&l.gate, ff, e)
            && is(&l.up, ff, e)
            && is(&l.down, e, ff)
            && norm(&l.post_ffn_norm, e)
            && (pe == 0) == l.ple.is_none()
            && l.ple
                .is_none_or(|[g, p, n]| is(&g, pe, e) && is(&p, e, pe) && norm(&n, e))
    });
    n_layer > 0
        && w.window > 0
        && layers_ok
        && norm(&w.output_norm, e)
        && w.output.cols == e
        && w.output.is_well_formed()
        && (pe == 0) == w.ple.is_none()
        && w.ple
            .is_none_or(|[p, n]| is(&p, n_layer * pe, e) && norm(&n, pe))
}

impl CudaGpu {
    /// Run one token at position `pos` through the whole model. `x` is its
    /// scaled embedding, `ple_tok` its per-layer token embeddings (already
    /// scaled, empty without PLE), and `caches[l]` the CPU keys and values
    /// of layer `l`, for the layers with their own (`pos` rows each). The
    /// token's keys and values are appended to them. Returns the soft-capped
    /// logits if `want_logits`; `None`, changing nothing, if the model
    /// doesn't fit in VRAM or the shapes don't fit this path.
    #[allow(clippy::too_many_arguments)]
    pub fn gemma4_decode(
        &self,
        w: &Gemma4Weights,
        kv: &mut Gemma4Kv,
        state_id: u64,
        caches: &mut [(&mut Vec<f32>, &mut Vec<f32>)],
        x: &[f32],
        ple_tok: &[f32],
        pos: usize,
        want_logits: bool,
    ) -> Option<Option<Vec<f32>>> {
        let own: Vec<usize> = (0..w.layers.len())
            .filter(|&il| w.layers[il].kv.is_some())
            .collect();
        let kv_dim = |il: usize| w.layers[il].n_head_kv * w.layers[il].head_dim;
        if x.len() != w.n_embd
            || ple_tok.len() != w.layers.len() * w.n_embd_per_layer
            || own != (0..caches.len()).collect::<Vec<_>>()
            || own.iter().any(|&il| {
                caches[il].0.len() != pos * kv_dim(il) || caches[il].1.len() != pos * kv_dim(il)
            })
            || pos >= i32::MAX as usize / 2
            || !well_shaped(w)
        {
            return None;
        }
        let out = self.run(|g| {
            let Some(keys) = g.gemma4_resident(w)? else {
                return Ok(None);
            };
            if !g.gemma4_sync(w, kv, state_id, caches, pos)? {
                return Ok(None);
            }
            g.gemma4_token(w, &keys, kv, x, ple_tok, pos, want_logits)
                .map(Some)
        });
        let Some(out) = out else {
            // Whatever was copied may not match a state any more.
            kv.id = 0;
            return None;
        };
        let vocab = if want_logits { w.output.rows } else { 0 };
        let mut at = vocab;
        for (il, (k, v)) in caches.iter_mut().enumerate() {
            let d = kv_dim(il);
            k.extend_from_slice(&out[at..at + d]);
            v.extend_from_slice(&out[at + d..at + 2 * d]);
            at += 2 * d;
            if let Some(l) = kv.layers[il].as_mut() {
                l.mirrored = pos + 1;
            }
        }
        kv.id = state_id;
        Some(want_logits.then(|| out[..vocab].to_vec()))
    }
}

/// Chunks of `attn_split` for a cache of `cap` rows.
fn attn_chunks(cap: usize) -> usize {
    cap.div_ceil(ATTN_CHUNK)
}

impl Inner {
    /// Make every weight resident, or none if they don't all fit.
    fn gemma4_resident(&mut self, w: &Gemma4Weights) -> Result<Option<Keys>, DriverError> {
        let weights = all_weights(w);
        let missing: usize = weights
            .iter()
            .filter(|(m, _)| !self.cache.contains(&qmatrix_key(m)))
            .map(|(m, quant)| {
                if *quant {
                    device_bytes(m)
                } else {
                    m.data.len()
                }
            })
            .sum();
        if missing > 0 && !self.cache.can_admit(missing) {
            return Ok(None);
        }
        macro_rules! q {
            ($m:expr) => {
                match self.resident_q(&$m)? {
                    Some(k) => k,
                    None => return Ok(None),
                }
            };
        }
        macro_rules! n {
            ($m:expr) => {
                match self.resident_norm(&$m)? {
                    Some(k) => k,
                    None => return Ok(None),
                }
            };
        }
        let mut layers = Vec::with_capacity(w.layers.len());
        for l in &w.layers {
            let kv = match l.kv {
                Some([k, v, kn]) => Some([q!(k), q!(v), n!(kn)]),
                None => None,
            };
            let ple = match l.ple {
                Some([g, p, pn]) => Some([q!(g), q!(p), n!(pn)]),
                None => None,
            };
            layers.push(LayerKeys {
                attn_norm: n!(l.attn_norm),
                q: q!(l.q),
                q_norm: n!(l.q_norm),
                kv,
                o: q!(l.o),
                post_attn_norm: n!(l.post_attn_norm),
                ffn_norm: n!(l.ffn_norm),
                gate: q!(l.gate),
                up: q!(l.up),
                down: q!(l.down),
                post_ffn_norm: n!(l.post_ffn_norm),
                ple,
            });
        }
        let ple = match w.ple {
            Some([p, n]) => Some([q!(p), n!(n)]),
            None => None,
        };
        Ok(Some(Keys {
            layers,
            output_norm: n!(w.output_norm),
            output: q!(w.output),
            ple,
        }))
    }

    /// Bring the VRAM caches up to the CPU's `pos` rows: copy the rows not
    /// mirrored yet (all of them for another state), growing full-attention
    /// copies as needed. `Ok(false)` if there isn't enough free VRAM.
    fn gemma4_sync(
        &self,
        w: &Gemma4Weights,
        kv: &mut Gemma4Kv,
        state_id: u64,
        caches: &[(&mut Vec<f32>, &mut Vec<f32>)],
        pos: usize,
    ) -> Result<bool, DriverError> {
        if kv.layers.len() != caches.len() {
            kv.graph = None;
            kv.layers = (0..caches.len()).map(|_| None).collect();
        }
        if kv.id != state_id {
            kv.layers.iter_mut().flatten().for_each(|l| l.mirrored = 0);
        }
        if kv.freqs.is_none() {
            kv.freqs = Some((
                self.stream.clone_htod(&w.freqs)?,
                self.stream.clone_htod(&w.freqs_swa)?,
            ));
        }
        // Allocate what's missing or too small, after checking it fits.
        let mut plan = Vec::new();
        for (il, slot) in kv.layers.iter().enumerate() {
            let l = &w.layers[il];
            let kv_dim = l.n_head_kv * l.head_dim;
            let ok = slot
                .as_ref()
                .is_some_and(|s| s.kv_dim == kv_dim && s.ring == l.swa && (s.ring || s.cap > pos));
            if !ok {
                let cap = if l.swa {
                    w.window
                } else {
                    let old = slot.as_ref().map_or(0, |s| s.cap);
                    (pos + 1).next_multiple_of(KV_CHUNK).max(2 * old)
                };
                plan.push((il, cap, kv_dim));
            }
        }
        if !plan.is_empty() {
            let bytes: usize = plan.iter().map(|&(_, cap, d)| 2 * cap * d * 4).sum();
            let (free, _) = self.ctx.mem_get_info()?;
            if free < bytes + KV_HEADROOM {
                return Ok(false);
            }
            // The graph and the attention partials are sized for the old
            // caches.
            kv.graph = None;
            kv.work = None;
            for (il, cap, kv_dim) in plan {
                kv.layers[il] = None;
                // SAFETY: rows are only read after the sync below or the
                // decode wrote them.
                let (k, v) = unsafe {
                    (
                        self.stream.alloc::<f32>(cap * kv_dim)?,
                        self.stream.alloc::<f32>(cap * kv_dim)?,
                    )
                };
                kv.layers[il] = Some(KvLayer {
                    k,
                    v,
                    cap,
                    ring: w.layers[il].swa,
                    kv_dim,
                    mirrored: 0,
                });
            }
        }
        for (slot, (k_cpu, v_cpu)) in kv.layers.iter_mut().zip(caches) {
            let s = slot.as_mut().expect("allocated above");
            let d = s.kv_dim;
            let mut from = s.mirrored.min(pos);
            if s.ring {
                from = from.max(pos.saturating_sub(s.cap));
            }
            // Rows from..pos, split where the ring wraps.
            let mut p = from;
            while p < pos {
                let slot_at = if s.ring { p % s.cap } else { p };
                let n = (pos - p).min(s.cap - slot_at);
                let (src, dst) = (p * d..(p + n) * d, slot_at * d..(slot_at + n) * d);
                self.stream
                    .memcpy_htod(&k_cpu[src.clone()], &mut s.k.slice_mut(dst.clone()))?;
                self.stream
                    .memcpy_htod(&v_cpu[src], &mut s.v.slice_mut(dst))?;
                p += n;
            }
            s.mirrored = pos;
        }
        Ok(true)
    }

    /// Allocate the token's buffers for the current caches.
    fn gemma4_work(&self, w: &Gemma4Weights, kv: &[Option<KvLayer>]) -> Result<Work, DriverError> {
        let (e, pe, n_layer) = (w.n_embd, w.n_embd_per_layer, w.layers.len());
        let max = |f: &dyn Fn(&Gemma4Layer) -> usize| w.layers.iter().map(f).max().unwrap_or(0);
        let q_max = max(&|l| l.n_head * l.head_dim);
        let kv_max = max(&|l| l.n_head_kv * l.head_dim);
        let ff_max = max(&|l| l.gate.rows).max(pe);
        let part = max(&|l| {
            let cap = kv[l.kv_source].as_ref().map_or(0, |s| s.cap);
            l.n_head * attn_chunks(cap) * (l.head_dim + 2)
        });
        let kv_out: usize = w
            .layers
            .iter()
            .filter(|l| l.kv.is_some())
            .map(|l| 2 * l.n_head_kv * l.head_dim)
            .sum();
        // SAFETY: each buffer is written before it is read (the input by
        // the upload of every token).
        let a = |n: usize| unsafe { self.stream.alloc::<f32>(n.max(1)) };
        Ok(Work {
            inp: a(e + n_layer * pe + 1)?,
            xb: a(e)?,
            xn: a(e)?,
            tmp: a(e)?,
            raw: a(q_max + 2 * kv_max)?,
            qkn: a(q_max + 2 * kv_max)?,
            attn: a(q_max)?,
            gb: a(ff_max)?,
            ub: a(ff_max)?,
            proj: a(n_layer * pe)?,
            normed: a(n_layer * pe)?,
            part: a(part)?,
            out: a(w.output.rows + kv_out)?,
        })
    }

    /// Upload the token, run it (from the captured graph when there is one,
    /// capturing it if not) and download the logits (if wanted) followed by
    /// each own-cache layer's new key and value rows.
    #[allow(clippy::too_many_arguments)]
    fn gemma4_token(
        &self,
        w: &Gemma4Weights,
        keys: &Keys,
        kv: &mut Gemma4Kv,
        x: &[f32],
        ple_tok: &[f32],
        pos: usize,
        want_logits: bool,
    ) -> Result<Vec<f32>, DriverError> {
        if kv.work.is_none() {
            kv.graph = None;
            kv.work = Some(self.gemma4_work(w, &kv.layers)?);
        }
        let evictions = self.cache.evictions();
        if kv.graph.as_ref().is_some_and(|(_, n)| *n != evictions) {
            kv.graph = None;
        }
        let Gemma4Kv {
            layers,
            freqs,
            work,
            graph,
            no_graph,
            ..
        } = kv;
        let work = work.as_mut().expect("allocated above");
        let freqs = freqs.as_ref().expect("uploaded by gemma4_sync");

        let mut host = Vec::with_capacity(x.len() + ple_tok.len() + 1);
        host.extend_from_slice(x);
        host.extend_from_slice(ple_tok);
        host.push(f32::from_bits(pos as u32));
        self.stream
            .memcpy_htod(&host, &mut work.inp.slice_mut(..host.len()))?;

        if graph.is_none() && !*no_graph {
            self.stream
                .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let encoded = self.gemma4_encode(w, keys, layers, freqs, work);
            let captured = self.stream.end_capture(CUgraphInstantiate_flags(0));
            match (encoded, captured) {
                (Ok(()), Ok(Some(g))) => *graph = Some((g, evictions)),
                (encoded, captured) => {
                    warn!(
                        "CUDA graph capture of the Gemma 4 decode failed ({:?}, {:?}); \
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
            None => self.gemma4_encode(w, keys, layers, freqs, work)?,
        }
        let vocab = w.output.rows;
        let from = if want_logits { 0 } else { vocab };
        self.stream.clone_dtoh(&work.out.slice(from..))
    }

    /// Queue the token's kernels: only launches and device copies, reading
    /// the position from the input, so the queue can be captured as a
    /// graph.
    fn gemma4_encode(
        &self,
        w: &Gemma4Weights,
        keys: &Keys,
        kv: &mut [Option<KvLayer>],
        freqs: &(CudaSlice<f64>, CudaSlice<f64>),
        b: &mut Work,
    ) -> Result<(), DriverError> {
        let (e, pe, n_layer, eps) = (w.n_embd, w.n_embd_per_layer, w.layers.len(), w.eps);
        let vocab = w.output.rows;
        let pos_at = e + n_layer * pe;
        self.stream
            .memcpy_dtod(&b.inp.slice(..e), &mut b.xb.slice_mut(..))?;

        // Per-layer inputs: the token's rows plus the normed projection of
        // its embedding, scaled by 1/√2 (llama.cpp folds the 1/√n_embd
        // scale of the projection into the norm's epsilon).
        if let (Some([kp, kn]), true) = (&keys.ple, pe > 0) {
            let n = n_layer * pe;
            self.launch_w(
                self.dev(kp),
                &b.inp.slice(..e),
                &mut b.proj.slice_mut(..n),
                n,
                e,
                1,
            )?;
            self.launch_rms_norm(
                &b.proj.slice(..n),
                &self.norm(kn),
                &mut b.normed.slice_mut(..n),
                pe,
                n_layer,
                eps * e as f32,
            )?;
            let normed = b.normed.slice(..n);
            self.g4_axpy(
                &mut b.inp.slice_mut(e..e + n),
                &normed,
                std::f32::consts::FRAC_1_SQRT_2,
                n,
            )?;
        }

        let mut kv_at = vocab;
        for (il, (l, k)) in w.layers.iter().zip(&keys.layers).enumerate() {
            let hd = l.head_dim;
            let (q_dim, kv_dim) = (l.n_head * hd, l.n_head_kv * hd);
            let f = if l.swa { &freqs.1 } else { &freqs.0 };
            let half = if l.swa {
                w.freqs_swa.len()
            } else {
                w.freqs.len()
            };
            let posv = b.inp.slice(pos_at..pos_at + 1);

            self.launch_rms_norm(
                &b.xb.slice(..),
                &self.norm(&k.attn_norm),
                &mut b.xn.slice_mut(..),
                e,
                1,
                eps,
            )?;
            self.launch_w(
                self.dev(&k.q),
                &b.xn.slice(..),
                &mut b.raw.slice_mut(..q_dim),
                q_dim,
                e,
                1,
            )?;
            self.launch_rms_norm(
                &b.raw.slice(..q_dim),
                &self.norm(&k.q_norm),
                &mut b.qkn.slice_mut(..q_dim),
                hd,
                l.n_head,
                eps,
            )?;
            self.g4_rope(
                &mut b.qkn.slice_mut(..q_dim),
                l.n_head,
                hd,
                &f.slice(..),
                half,
                &posv,
            )?;

            if let Some([kk, kvv, kkn]) = &k.kv {
                let (ks, vs) = (q_dim..q_dim + kv_dim, q_dim + kv_dim..q_dim + 2 * kv_dim);
                self.launch_w(
                    self.dev(kk),
                    &b.xn.slice(..),
                    &mut b.raw.slice_mut(ks.clone()),
                    kv_dim,
                    e,
                    1,
                )?;
                self.launch_w(
                    self.dev(kvv),
                    &b.xn.slice(..),
                    &mut b.raw.slice_mut(vs.clone()),
                    kv_dim,
                    e,
                    1,
                )?;
                self.launch_rms_norm(
                    &b.raw.slice(ks.clone()),
                    &self.norm(kkn),
                    &mut b.qkn.slice_mut(ks.clone()),
                    hd,
                    l.n_head_kv,
                    eps,
                )?;
                self.g4_rope(
                    &mut b.qkn.slice_mut(ks),
                    l.n_head_kv,
                    hd,
                    &f.slice(..),
                    half,
                    &posv,
                )?;
                self.g4_rms_plain(
                    &b.raw.slice(vs.clone()),
                    &mut b.qkn.slice_mut(vs),
                    hd,
                    l.n_head_kv,
                    eps,
                )?;
                let c = kv[il].as_mut().expect("synced");
                self.g4_kv_store(
                    &b.qkn.slice(q_dim..q_dim + 2 * kv_dim),
                    c,
                    &mut b.out.slice_mut(kv_at..kv_at + 2 * kv_dim),
                    &posv,
                )?;
                kv_at += 2 * kv_dim;
            }

            let src = kv[l.kv_source].as_ref().expect("synced");
            self.g4_attn(
                &b.qkn.slice(..q_dim),
                src,
                &mut b.attn,
                &mut b.part,
                l,
                &posv,
            )?;
            self.launch_w(
                self.dev(&k.o),
                &b.attn.slice(..q_dim),
                &mut b.tmp.slice_mut(..),
                e,
                q_dim,
                1,
            )?;
            self.g4_add_norm(&mut b.xb, &b.tmp, &k.post_attn_norm, e, eps, 1.0)?;

            let ff = l.gate.rows;
            // The layer's output scale goes with its last residual add.
            let (ffn_scale, ple_scale) = match k.ple {
                Some(_) => (1.0, l.out_scale),
                None => (l.out_scale, 1.0),
            };
            self.launch_rms_norm(
                &b.xb.slice(..),
                &self.norm(&k.ffn_norm),
                &mut b.xn.slice_mut(..),
                e,
                1,
                eps,
            )?;
            self.launch_w(
                self.dev(&k.gate),
                &b.xn.slice(..),
                &mut b.gb.slice_mut(..ff),
                ff,
                e,
                1,
            )?;
            self.launch_w(
                self.dev(&k.up),
                &b.xn.slice(..),
                &mut b.ub.slice_mut(..ff),
                ff,
                e,
                1,
            )?;
            self.g4_gelu_mul(&mut b.gb.slice_mut(..ff), &b.ub.slice(..ff), ff)?;
            self.launch_w(
                self.dev(&k.down),
                &b.gb.slice(..ff),
                &mut b.tmp.slice_mut(..),
                e,
                ff,
                1,
            )?;
            self.g4_add_norm(&mut b.xb, &b.tmp, &k.post_ffn_norm, e, eps, ffn_scale)?;

            if let Some([kg, kp, kn]) = &k.ple {
                self.launch_w(
                    self.dev(kg),
                    &b.xb.slice(..),
                    &mut b.gb.slice_mut(..pe),
                    pe,
                    e,
                    1,
                )?;
                let at = e + il * pe;
                self.g4_gelu_mul(&mut b.gb.slice_mut(..pe), &b.inp.slice(at..at + pe), pe)?;
                self.launch_w(
                    self.dev(kp),
                    &b.gb.slice(..pe),
                    &mut b.tmp.slice_mut(..),
                    e,
                    pe,
                    1,
                )?;
                self.g4_add_norm(&mut b.xb, &b.tmp, kn, e, eps, ple_scale)?;
            }
        }

        self.launch_rms_norm(
            &b.xb.slice(..),
            &self.norm(&keys.output_norm),
            &mut b.xn.slice_mut(..),
            e,
            1,
            eps,
        )?;
        self.launch_w(
            self.dev(&keys.output),
            &b.xn.slice(..),
            &mut b.out.slice_mut(..vocab),
            vocab,
            e,
            1,
        )?;
        if let Some(cap) = w.softcap {
            self.g4_softcap(&mut b.out.slice_mut(..vocab), cap, vocab)?;
        }
        Ok(())
    }

    /// x = (x + rms_norm(y) * w) * s.
    fn g4_add_norm(
        &self,
        x: &mut CudaSlice<f32>,
        y: &CudaSlice<f32>,
        w: &WeightKey,
        e: usize,
        eps: f32,
        s: f32,
    ) -> Result<(), DriverError> {
        let norm = self.norm(w);
        assert!(x.len() >= e && y.len() >= e && norm.len() >= e);
        let n = e as i32;
        let mut b = self.stream.launch_builder(&self.g4.add_norm);
        b.arg(x).arg(y).arg(&norm).arg(&n).arg(&eps).arg(&s);
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1024, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument types and order match `add_norm_scale` (one
        // block); sizes asserted.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    fn g4_gelu_mul(
        &self,
        g: &mut CudaViewMut<f32>,
        u: &CudaView<f32>,
        n: usize,
    ) -> Result<(), DriverError> {
        assert!(g.len() >= n && u.len() >= n);
        let len = n as i32;
        let mut b = self.stream.launch_builder(&self.g4.gelu_mul);
        b.arg(g).arg(u).arg(&len);
        // SAFETY: argument types and order match `gelu_mul`; sizes asserted.
        unsafe { b.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    fn g4_rms_plain(
        &self,
        x: &CudaView<f32>,
        y: &mut CudaViewMut<f32>,
        n: usize,
        rows: usize,
        eps: f32,
    ) -> Result<(), DriverError> {
        assert!(x.len() >= n * rows && y.len() >= n * rows);
        let n_i = n as i32;
        let mut b = self.stream.launch_builder(&self.g4.rms_plain);
        b.arg(x).arg(y).arg(&n_i).arg(&eps);
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument types and order match `rms_norm_plain` (one
        // 256-thread block per row); sizes asserted.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    fn g4_axpy(
        &self,
        y: &mut CudaViewMut<f32>,
        x: &CudaView<f32>,
        a: f32,
        n: usize,
    ) -> Result<(), DriverError> {
        assert!(y.len() >= n && x.len() >= n);
        let len = n as i32;
        let mut b = self.stream.launch_builder(&self.g4.axpy);
        b.arg(y).arg(x).arg(&a).arg(&len);
        // SAFETY: argument types and order match `axpy`; sizes asserted.
        unsafe { b.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    fn g4_softcap(&self, x: &mut CudaViewMut<f32>, cap: f32, n: usize) -> Result<(), DriverError> {
        assert!(x.len() >= n);
        let len = n as i32;
        let mut b = self.stream.launch_builder(&self.g4.softcap);
        b.arg(x).arg(&cap).arg(&len);
        // SAFETY: argument types and order match `softcap`.
        unsafe { b.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    fn g4_rope(
        &self,
        x: &mut CudaViewMut<f32>,
        n_heads: usize,
        head_dim: usize,
        freqs: &CudaView<f64>,
        half: usize,
        pos: &CudaView<f32>,
    ) -> Result<(), DriverError> {
        assert!(x.len() >= n_heads * head_dim && freqs.len() >= half && 2 * half <= head_dim);
        let (nh, hd, hf) = (n_heads as i32, head_dim as i32, half as i32);
        let mut b = self.stream.launch_builder(&self.g4.rope);
        b.arg(x).arg(&nh).arg(&hd).arg(freqs).arg(&hf).arg(pos);
        // SAFETY: argument types and order match `rope_neox_freqs`; sizes
        // asserted, `pos` holds the position.
        unsafe { b.launch(elementwise_cfg(n_heads * half)) }?;
        Ok(())
    }

    /// The token's rows (`kv` = `[k | v]`) into the cache at the device
    /// position, and into `out`.
    fn g4_kv_store(
        &self,
        kv: &CudaView<f32>,
        c: &mut KvLayer,
        out: &mut CudaViewMut<f32>,
        pos: &CudaView<f32>,
    ) -> Result<(), DriverError> {
        let d = c.kv_dim;
        assert!(kv.len() >= 2 * d && out.len() >= 2 * d);
        assert!(c.k.len() >= c.cap * d && c.v.len() >= c.cap * d);
        let (d_i, cap, ring) = (d as i32, c.cap as i32, c.ring as i32);
        let mut b = self.stream.launch_builder(&self.g4.kv_store);
        b.arg(kv)
            .arg(&mut c.k)
            .arg(&mut c.v)
            .arg(out)
            .arg(&d_i)
            .arg(&cap)
            .arg(&ring)
            .arg(pos);
        // SAFETY: argument types and order match `kv_store_at`; the row it
        // writes is below `cap` (a ring wraps, a full cache was grown past
        // the position by gemma4_sync).
        unsafe { b.launch(elementwise_cfg(2 * d)) }?;
        Ok(())
    }

    /// Unscaled attention of `l`'s query heads over the rows of `src` filled
    /// at the device position, split into chunks of `ATTN_CHUNK` rows.
    fn g4_attn(
        &self,
        q: &CudaView<f32>,
        src: &KvLayer,
        out: &mut CudaSlice<f32>,
        part: &mut CudaSlice<f32>,
        l: &Gemma4Layer,
        pos: &CudaView<f32>,
    ) -> Result<(), DriverError> {
        let (n_head, n_head_kv, hd) = (l.n_head, l.n_head_kv, l.head_dim);
        let chunks = attn_chunks(src.cap);
        assert!(hd <= ATTN_MAX_HEAD && src.kv_dim == n_head_kv * hd);
        assert!(q.len() >= n_head * hd && out.len() >= n_head * hd);
        assert!(src.k.len() >= src.cap * src.kv_dim && src.v.len() >= src.cap * src.kv_dim);
        assert!(part.len() >= n_head * chunks * (hd + 2));
        let (nh, nkv, hdi, scale) = (n_head as i32, n_head_kv as i32, hd as i32, 1.0f32);
        let (cap, ring, nc) = (src.cap as i32, src.ring as i32, chunks as i32);
        let mut b = self.stream.launch_builder(&self.g4.attn_split);
        b.arg(q).arg(&src.k).arg(&src.v).arg(&mut *part);
        b.arg(&nh)
            .arg(&nkv)
            .arg(&hdi)
            .arg(&scale)
            .arg(&cap)
            .arg(&ring)
            .arg(pos);
        let cfg = LaunchConfig {
            grid_dim: (n_head as u32, chunks as u32, 1),
            block_dim: (ATTN_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument types and order match `attn_split`; the rows it
        // reads are below `cap` and the partials fit (asserted).
        unsafe { b.launch(cfg) }?;
        let mut b = self.stream.launch_builder(&self.g4.attn_combine);
        b.arg(&*part)
            .arg(out)
            .arg(&hdi)
            .arg(&nc)
            .arg(&cap)
            .arg(&ring)
            .arg(pos);
        let cfg = LaunchConfig {
            grid_dim: (n_head as u32, 1, 1),
            block_dim: (ATTN_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument types and order match `attn_combine`; reads the
        // partials `attn_split` wrote.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }
}
