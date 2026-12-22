//! A whole prompt layer on the GPU: [`CudaGpu::muse_layer`] takes a Muse
//! Glimmer layer through its norms, projections, per-head norms and RoPE,
//! attention, gate, output projection and feed-forward with one upload of
//! the residual, where running each step on its own copied the activations
//! to the GPU and back about eight times per layer and left the norms and
//! the gate to the CPU. The residual stays on the GPU for the next layer's
//! call, until [`CudaGpu::take_residual`] fetches it.
//!
//! The CPU's KV cache stays authoritative: the rows the tokens see are
//! copied over for the call, and the new keys and values come back with
//! the residual.

use super::*;
use crate::cuda::MuseLayer;

/// Tokens of a layer's call that go through it together: bounds the VRAM
/// its activations take. Later tokens see the keys and values of earlier
/// ones, written into the cache rows on the GPU before they are needed.
const LAYER_TOKENS: usize = 512;
/// Heads per `head_norm_rope` block (a warp each).
const HNR_HEADS: usize = 8;

/// The kernels only a whole prompt layer uses.
pub(super) struct LayerKernels {
    pub head_norm_rope: CudaFunction,
    pub sigmoid_mul: CudaFunction,
}

impl CudaGpu {
    /// One Muse Glimmer layer for the `n` tokens whose residual `x` holds
    /// (n × n_embd), or, for `None`, the residual the last call left on this
    /// GPU; the layer's result is left on the GPU in its place, for the next
    /// call or [`CudaGpu::take_residual`]. The tokens are at cache rows
    /// `l.attn.q0..`: the cache rows before them that they see are `k_old`
    /// and `v_old` (q0 rows each). `rope`: for each token, the (cos, sin) of
    /// the first `n_rot` pairs of a head, or `None` for a layer without
    /// RoPE. Returns the tokens' keys and values (n × kv_dim each) for the
    /// cache. `None` → run it step by step (a shape this doesn't take, or no
    /// GPU), with a residual on the GPU still there unless the GPU failed.
    pub fn muse_layer(
        &self,
        l: &MuseLayer,
        x: Option<&[f32]>,
        n: usize,
        (k_old, v_old): (&[f32], &[f32]),
        rope: Option<&[f32]>,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let a = &l.attn;
        let (hd, nh, nkv) = (a.head_dim, a.n_head, a.n_head_kv);
        let (q_dim, kv_dim) = (nh * hd, nkv * hd);
        let e = l.wo.rows;
        let [gate, up, down] = &l.ffn;
        let proj_ok = match l.proj {
            [qkv, g] => qkv.rows == q_dim + 2 * kv_dim && g.rows == q_dim,
            [q, k, v, g] => {
                q.rows == q_dim && k.rows == kv_dim && v.rows == kv_dim && g.rows == q_dim
            }
            _ => false,
        };
        let n_rot = rope.map_or(0, |r| r.len() / (2 * n.max(1)));
        let norms = [l.attn_norm, l.attn_post_norm, l.ffn_norm, l.ffn_post_norm];
        if n == 0
            || nkv == 0
            || !nh.is_multiple_of(nkv)
            || !proj_ok
            || l.proj.iter().any(|m| m.cols != e || !m.is_well_formed())
            || l.wo.cols != q_dim
            || !l.wo.is_well_formed()
            || gate.cols != e
            || !ffn_shapes_ok(gate, up, down)
            || !e.is_multiple_of(32)
            || !q_dim.is_multiple_of(32)
            || x.is_some_and(|x| x.len() != n * e)
            || k_old.len() != a.q0 * kv_dim
            || v_old.len() != k_old.len()
            || norms.iter().any(|w| w.len() != e)
            || l.q_norm.len() != hd
            || l.k_norm.len() != hd
            || rope.is_some_and(|r| n_rot == 0 || n_rot > hd / 2 || r.len() != n * n_rot * 2)
        {
            return None;
        }
        // The attention kernel takes this head size (checked once for all
        // the sub-batches: only the grid depends on their size).
        if !prefill_heads_ok(a) {
            return None;
        }
        let mut ms: Vec<QMatrix> = l.proj.to_vec();
        ms.push(l.wo);
        ms.extend([*gate, *up, *down]);
        self.run(|g| {
            let xd = match x {
                Some(x) => g.stream.clone_htod(x)?,
                None => match g.resid.take() {
                    Some(d) if d.len() == n * e => d,
                    other => {
                        g.resid = other;
                        return Ok(None);
                    }
                },
            };
            let Some(src) = CallWeights::new(g, &ms, !l.resident)? else {
                // A residual that was here stays, for the step-by-step path
                // to fetch.
                if x.is_none() {
                    g.resid = Some(xd);
                }
                return Ok(None);
            };
            let r = g.muse_layer_dev(&src, l, xd, n, (k_old, v_old), rope.map(|r| (r, n_rot)));
            src.finish(g);
            let (xd, k, v) = r?;
            g.resid = Some(xd);
            Ok(Some((k, v)))
        })
    }

    /// Rows `rows` (of `width` floats) of the residual a whole prompt layer
    /// left on this GPU, which is then freed. `None`: there is none, or the
    /// GPU failed.
    pub fn take_residual(&self, rows: std::ops::Range<usize>, width: usize) -> Option<Vec<f32>> {
        self.run(|g| {
            let Some(d) = g.resid.take() else {
                return Ok(None);
            };
            if rows.end * width > d.len() {
                return Ok(None);
            }
            let out = g
                .stream
                .clone_dtoh(&d.slice(rows.start * width..rows.end * width))?;
            Ok(Some(out))
        })
    }

    /// Free the residual a whole prompt layer left on this GPU, if any.
    pub fn drop_residual(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.resid = None;
        }
    }
}

impl Inner {
    /// [`CudaGpu::muse_layer`] on device, its weights given by `src` (the
    /// projections, the output projection, then gate, up and down).
    /// `xd` is the residual, updated and given back with the tokens' keys
    /// and values.
    #[allow(clippy::type_complexity)]
    fn muse_layer_dev(
        &self,
        src: &CallWeights,
        l: &MuseLayer,
        mut xd: CudaSlice<f32>,
        n: usize,
        (k_old, v_old): (&[f32], &[f32]),
        rope: Option<(&[f32], usize)>,
    ) -> Result<(CudaSlice<f32>, Vec<f32>, Vec<f32>), DriverError> {
        let s = &self.stream;
        let a = &l.attn;
        let (hd, nh, nkv) = (a.head_dim, a.n_head, a.n_head_kv);
        let (q_dim, kv_dim) = (nh * hd, nkv * hd);
        let e = l.wo.rows;
        let n_ff = l.ffn[0].rows;
        let p = l.proj.len();
        let fused = p == 2;

        let w_an = s.clone_htod(l.attn_norm)?;
        let w_qn = s.clone_htod(l.q_norm)?;
        let w_kn = s.clone_htod(l.k_norm)?;
        let w_apn = s.clone_htod(l.attn_post_norm)?;
        let w_fn = s.clone_htod(l.ffn_norm)?;
        let w_fpn = s.clone_htod(l.ffn_post_norm)?;
        let rope_d = match rope {
            Some((r, n_rot)) => Some((s.clone_htod(r)?, n_rot)),
            None => None,
        };
        // The cache rows the tokens see, then theirs.
        let rows = a.q0 + n;
        // SAFETY: the first q0 rows are copied in below, the rest written by
        // `head_norm_rope` before attention reads them.
        let mut kc = unsafe { s.alloc::<f32>(rows * kv_dim) }?;
        let mut vc = unsafe { s.alloc::<f32>(rows * kv_dim) }?;
        if a.q0 > 0 {
            s.memcpy_htod(k_old, &mut kc.slice_mut(..a.q0 * kv_dim))?;
            s.memcpy_htod(v_old, &mut vc.slice_mut(..a.q0 * kv_dim))?;
        }

        let nb = LAYER_TOKENS.min(n);
        // SAFETY: each is written before it is read, for each sub-batch.
        let mut h = unsafe { s.alloc::<f32>(nb * e) }?;
        let mut o = unsafe { s.alloc::<f32>(nb * e) }?;
        let mut outs = l
            .proj
            .iter()
            .map(|m| unsafe { s.alloc::<f32>(nb * m.rows) })
            .collect::<Result<Vec<_>, _>>()?;
        let mut qd = unsafe { s.alloc::<f32>(nb * q_dim) }?;
        let mut att = unsafe { s.alloc::<f32>(nb * q_dim) }?;
        let mut gy = unsafe { s.alloc::<f32>(TOKEN_CHUNK.min(nb) * n_ff) }?;
        let mut uy = unsafe { s.alloc::<f32>(TOKEN_CHUNK.min(nb) * n_ff) }?;
        let xq = self.q8_input(nb * e.max(q_dim))?;
        let fq = self.q8_input(TOKEN_CHUNK.min(nb) * e.max(n_ff).next_multiple_of(32))?;

        for t0 in (0..n).step_by(nb) {
            let nt = nb.min(n - t0);
            let xs = t0 * e..(t0 + nt) * e;

            // Attention input: h = norm(x), quantized once for every
            // projection.
            self.launch_rms_norm(
                &xd.slice(xs.clone()),
                &w_an.slice(..),
                &mut h.slice_mut(..),
                e,
                nt,
                l.eps,
            )?;
            self.quantize(&h.slice(..), &xq, nt * e)?;
            for (i, (m, y)) in l.proj.iter().zip(&mut outs).enumerate() {
                let w = src.get(self, i)?;
                self.launch_wq(
                    w,
                    &h.slice(..),
                    Some(&xq),
                    &mut y.slice_mut(..),
                    m.rows,
                    e,
                    nt,
                )?;
            }

            // Queries, and the keys and values straight into their cache
            // rows: per-head norms and RoPE for the first two.
            let row0 = (a.q0 + t0) * kv_dim;
            // (projection, offset in its row, row length) of each.
            let [qs, ks, vs] = match fused {
                true => {
                    let r = q_dim + 2 * kv_dim;
                    [(0, 0, r), (0, q_dim, r), (0, q_dim + kv_dim, r)]
                }
                false => [(0, 0, q_dim), (1, 0, kv_dim), (2, 0, kv_dim)],
            };
            let rope_v = rope_d.as_ref().map(|(r, k)| (r.slice(t0 * k * 2..), *k));
            let (qi, qo, qstride) = qs;
            self.launch_head_norm_rope(
                &outs[qi].slice(qo..),
                qstride,
                &mut qd.slice_mut(..),
                q_dim,
                (nh, hd, nt),
                Some((&w_qn, l.eps)),
                rope_v.as_ref(),
            )?;
            let (ki, ko, kstride) = ks;
            self.launch_head_norm_rope(
                &outs[ki].slice(ko..),
                kstride,
                &mut kc.slice_mut(row0..),
                kv_dim,
                (nkv, hd, nt),
                Some((&w_kn, l.eps)),
                rope_v.as_ref(),
            )?;
            let (vi, vo, vstride) = vs;
            self.launch_head_norm_rope(
                &outs[vi].slice(vo..),
                vstride,
                &mut vc.slice_mut(row0..),
                kv_dim,
                (nkv, hd, nt),
                None,
                None,
            )?;

            // Attention over the rows before them and their own, then the
            // gate and the output projection.
            let sub = PrefillAttn {
                q0: a.q0 + t0,
                ..*a
            };
            let (f, apb, cfg) =
                prefill_launch(self, nt, &sub, true).expect("checked by `muse_layer`");
            let [n_i, nh_i, nkv_i, q0_i, win_i, apb_i] =
                [nt, nh, nkv, sub.q0, sub.window, apb].map(|v| v as i32);
            let mut b = s.launch_builder(f);
            b.arg(&qd)
                .arg(&kc)
                .arg(&vc)
                .arg(&mut att)
                .arg(&n_i)
                .arg(&nh_i)
                .arg(&nkv_i)
                .arg(&q0_i)
                .arg(&win_i)
                .arg(&sub.scale)
                .arg(&apb_i);
            // SAFETY: as in `CudaGpu::attention_prefill`: qd holds nt query
            // rows, kc and vc q0 + t0 + nt cache rows, att room for nt rows.
            unsafe { b.launch(cfg) }?;
            let gate_out = &outs[p - 1];
            let len_i = (nt * q_dim) as i32;
            let mut b = s.launch_builder(&self.layer_k.sigmoid_mul);
            b.arg(&mut att).arg(gate_out).arg(&len_i);
            // SAFETY: argument types and order match `sigmoid_mul`; both
            // hold at least nt * q_dim floats.
            unsafe { b.launch(elementwise_cfg(nt * q_dim)) }?;
            self.quantize(&att.slice(..), &xq, nt * q_dim)?;
            let w = src.get(self, p)?;
            self.launch_wq(
                w,
                &att.slice(..),
                Some(&xq),
                &mut o.slice_mut(..),
                e,
                q_dim,
                nt,
            )?;

            // x += post_norm(o); h = norm(x).
            let mut xv = xd.slice_mut(xs.clone());
            self.launch_rms_norm(
                &o.slice(..),
                &w_apn.slice(..),
                &mut h.slice_mut(..),
                e,
                nt,
                l.post_eps,
            )?;
            self.launch_add(&mut xv, &h.slice(..), nt * e)?;
            self.launch_rms_norm(
                &xd.slice(xs.clone()),
                &w_fn.slice(..),
                &mut h.slice_mut(..),
                e,
                nt,
                l.eps,
            )?;

            // The feed-forward, TOKEN_CHUNK tokens at a time (its
            // intermediates are the largest), into o.
            for f0 in (0..nt).step_by(TOKEN_CHUNK) {
                let ft = TOKEN_CHUNK.min(nt - f0);
                let hv = h.slice(f0 * e..(f0 + ft) * e);
                self.quantize(&hv, &fq, ft * e)?;
                let ws = |i: usize| src.get(self, p + 1 + i);
                self.ffn_dev_in(
                    &ws,
                    &hv,
                    Some(&fq),
                    Some(&fq),
                    (&mut gy, &mut uy),
                    &mut o.slice_mut(f0 * e..(f0 + ft) * e),
                    (n_ff, e, ft),
                )?;
            }
            // x += post_norm(o).
            let mut xv = xd.slice_mut(xs.clone());
            self.launch_rms_norm(
                &o.slice(..),
                &w_fpn.slice(..),
                &mut h.slice_mut(..),
                e,
                nt,
                l.post_eps,
            )?;
            self.launch_add(&mut xv, &h.slice(..), nt * e)?;
        }

        let k_new = s.clone_dtoh(&kc.slice(a.q0 * kv_dim..))?;
        let v_new = s.clone_dtoh(&vc.slice(a.q0 * kv_dim..))?;
        Ok((xd, k_new, v_new))
    }

    /// `head_norm_rope` for `nt` tokens of `heads` heads of `hd`: rows of x
    /// `x_stride` floats apart into rows of y `y_stride` apart, normed with
    /// `norm` (weights, eps) if given and rotated with `rope` (the table
    /// from the batch's first token, pairs per token) if given.
    #[allow(clippy::too_many_arguments)]
    fn launch_head_norm_rope(
        &self,
        x: &CudaView<f32>,
        x_stride: usize,
        y: &mut CudaViewMut<f32>,
        y_stride: usize,
        (heads, hd, nt): (usize, usize, usize),
        norm: Option<(&CudaSlice<f32>, f32)>,
        rope: Option<&(CudaView<f32>, usize)>,
    ) -> Result<(), DriverError> {
        let span = |stride: usize| (nt - 1) * stride + heads * hd;
        assert!(x.len() >= span(x_stride) && y.len() >= span(y_stride));
        assert!(norm.is_none_or(|(w, _)| w.len() >= hd));
        assert!(rope.is_none_or(|(r, k)| r.len() >= nt * k * 2 && *k <= hd / 2));
        let null = 0u64;
        let [xs_i, ys_i, h_i, hd_i, nt_i] = [x_stride, y_stride, heads, hd, nt].map(|v| v as i32);
        let eps = norm.map_or(0.0, |(_, e)| e);
        let n_rot = rope.map_or(0, |(_, k)| *k as i32);
        let mut b = self.stream.launch_builder(&self.layer_k.head_norm_rope);
        b.arg(x).arg(&xs_i).arg(y).arg(&ys_i).arg(&h_i).arg(&hd_i);
        match norm {
            Some((w, _)) => b.arg(w),
            None => b.arg(&null),
        };
        b.arg(&eps);
        match rope {
            Some((r, _)) => b.arg(r),
            None => b.arg(&null),
        };
        b.arg(&n_rot).arg(&nt_i);
        let cfg = LaunchConfig {
            grid_dim: (heads.div_ceil(HNR_HEADS) as u32, nt as u32, 1),
            block_dim: (32 * HNR_HEADS as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument types and order match `head_norm_rope`; x and y
        // hold nt rows of `heads` heads at their strides, w hd weights and
        // the table nt rows of n_rot pairs (asserted above); null pointers
        // skip the norm or RoPE.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::qmatmul::random_quant_matrix;
    use crate::model::gguf::GgmlType;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i as u32).wrapping_mul(2_654_435_761) ^ seed) % 1000) as f32 / 1000.0 - 0.5)
            .collect()
    }

    fn rms_rows(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let mut y = x.to_vec();
        for r in y.chunks_exact_mut(w.len()) {
            let ms = r.iter().map(|v| v * v).sum::<f32>() / r.len() as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            r.iter_mut().zip(w).for_each(|(v, &w)| *v *= inv * w);
        }
        y
    }

    /// Per-head norm, then RoPE on adjacent pairs with the token's table.
    fn heads(
        x: &[f32],
        hd: usize,
        w: &[f32],
        eps: f32,
        rope: Option<(&[f32], usize)>,
        t: usize,
    ) -> Vec<f32> {
        let mut y = rms_rows(x, w, eps);
        if let Some((r, k)) = rope {
            for head in y.chunks_exact_mut(hd) {
                for p in 0..k {
                    let (c, s) = (r[(t * k + p) * 2], r[(t * k + p) * 2 + 1]);
                    let (a, b) = (head[2 * p], head[2 * p + 1]);
                    head[2 * p] = a * c - b * s;
                    head[2 * p + 1] = a * s + b * c;
                }
            }
        }
        y
    }

    /// The whole layer in one call gives what its steps give, each run on
    /// the GPU as before with the norms, RoPE and gate on the CPU: fused and
    /// separate projections, cache rows before the tokens, a sliding window
    /// with RoPE, and more tokens than one sub-batch. With the float
    /// attention kernels the steps' numbers must agree closely; with the
    /// tensor-core ones, which round q, k and v to halves, an input that
    /// differs from the steps' in its last bits can round to the other
    /// half, so only the looser per-token bound holds.
    #[test]
    fn test_cuda_muse_layer_matches_steps() {
        let Some(g) = CudaGpu::global() else { return };
        g.set_tc_attention(false);
        muse_layer_matches_steps(g, true);
        g.set_tc_attention(true);
        muse_layer_matches_steps(g, false);
    }

    fn muse_layer_matches_steps(g: &CudaGpu, exact: bool) {
        let (e, nh, nkv, hd, n_ff) = (512, 4, 2, 64, 768);
        let (q_dim, kv_dim) = (nh * hd, nkv * hd);
        let qm = |rows, cols, dtype, seed| {
            (
                random_quant_matrix(dtype, rows, cols, seed),
                rows,
                cols,
                dtype,
            )
        };
        let mats = [
            qm(q_dim + 2 * kv_dim, e, GgmlType::Q4K, 1),
            qm(q_dim, e, GgmlType::Q4K, 2),
            qm(kv_dim, e, GgmlType::Q6K, 3),
            qm(kv_dim, e, GgmlType::Q4K, 4),
            qm(q_dim, e, GgmlType::Q4K, 5),
            qm(e, q_dim, GgmlType::Q6K, 6),
            qm(n_ff, e, GgmlType::Q4K, 7),
            qm(n_ff, e, GgmlType::Q4K, 8),
            qm(e, n_ff, GgmlType::Q6K, 9),
        ];
        let m: Vec<QMatrix> = mats
            .iter()
            .map(|(d, rows, cols, dtype)| QMatrix {
                data: d,
                dtype: *dtype,
                rows: *rows,
                cols: *cols,
            })
            .collect();
        let norm = |seed| data(e, seed).iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
        let (an, apn, fnw, fpn) = (norm(11), norm(12), norm(13), norm(14));
        let (qn, kn): (Vec<f32>, Vec<f32>) = (
            data(hd, 15).iter().map(|v| 1.0 + v).collect(),
            data(hd, 16).iter().map(|v| 1.0 + v).collect(),
        );
        let (eps, post_eps) = (1e-5, 1e-6);
        let fused = [m[0], m[4]];
        let split = [m[1], m[2], m[3], m[4]];
        // (projections, cache rows before, tokens, window, RoPE pairs)
        for (proj, q0, n, window, n_rot) in [
            (&fused[..], 0, LAYER_TOKENS + 70, 0, 0),
            (&split[..], 30, 90, 0, 0),
            (&fused[..], 20, 100, 48, hd / 2),
            (&split[..], 0, 40, 0, 24),
        ] {
            let x0: Vec<f32> = data(n * e, 21).iter().map(|v| v * 4.0).collect();
            let (k_old, v_old) = (data(q0 * kv_dim, 22), data(q0 * kv_dim, 23));
            let rope: Vec<f32> = (0..n * n_rot)
                .flat_map(|i| {
                    let a = (i as f32) * 0.37;
                    [a.cos(), a.sin()]
                })
                .collect();
            let rope = (n_rot > 0).then_some(&rope[..]);
            let attn = PrefillAttn {
                n_head: nh,
                n_head_kv: nkv,
                head_dim: hd,
                q0,
                window,
                scale: 1.0 / (hd as f32).sqrt(),
            };
            let layer = MuseLayer {
                attn_norm: &an,
                proj,
                q_norm: &qn,
                k_norm: &kn,
                wo: m[5],
                attn_post_norm: &apn,
                ffn_norm: &fnw,
                ffn: [m[6], m[7], m[8]],
                ffn_post_norm: &fpn,
                attn,
                eps,
                post_eps,
                resident: false,
            };
            let (k, v) = g
                .muse_layer(&layer, Some(&x0), n, (&k_old, &v_old), rope)
                .expect("ran on GPU");
            let x = g.take_residual(0..n, e).expect("residual left on the GPU");
            // The layer applied twice, the second time to the residual the
            // first left on the GPU: the same numbers as from that residual
            // downloaded and uploaded again.
            g.muse_layer(&layer, Some(&x), n, (&k_old, &v_old), rope)
                .expect("ran on GPU");
            let up = g.take_residual(0..n, e).unwrap();
            g.muse_layer(&layer, Some(&x), n, (&k_old, &v_old), rope)
                .expect("ran on GPU");
            let kept = g
                .muse_layer(&layer, None, n, (&k_old, &v_old), rope)
                .expect("ran from the residual on the GPU");
            let kept_x = g.take_residual(n - 1..n, e).unwrap();
            let uploaded = g
                .muse_layer(&layer, Some(&up), n, (&k_old, &v_old), rope)
                .unwrap();
            let uploaded_x = g.take_residual(n - 1..n, e).unwrap();
            assert!(kept == uploaded, "keys and values from the kept residual");
            assert_eq!(kept_x, uploaded_x, "residual from the kept residual");
            g.drop_residual();
            assert!(g.take_residual(0..1, e).is_none());

            // The steps.
            let h = rms_rows(&x0, &an, eps);
            let mut outs = g.project_q_once(proj, &h, n).unwrap();
            let gate = outs.pop().unwrap();
            let (mut q, mut kw, mut vw) = (Vec::new(), k_old.clone(), v_old.clone());
            for t in 0..n {
                let row = |o: &Vec<f32>, w: usize, off: usize| {
                    o[t * w + off..][..o.len() / n - off].to_vec()
                };
                let (qr, kr, vr) = match outs.len() {
                    1 => {
                        let r = &outs[0][t * (q_dim + 2 * kv_dim)..][..q_dim + 2 * kv_dim];
                        (
                            r[..q_dim].to_vec(),
                            r[q_dim..q_dim + kv_dim].to_vec(),
                            r[q_dim + kv_dim..].to_vec(),
                        )
                    }
                    _ => (
                        row(&outs[0], q_dim, 0),
                        row(&outs[1], kv_dim, 0),
                        row(&outs[2], kv_dim, 0),
                    ),
                };
                let rr = rope.map(|r| (r, n_rot));
                q.extend(heads(&qr, hd, &qn, eps, rr, t));
                kw.extend(heads(&kr, hd, &kn, eps, rr, t));
                vw.extend(vr);
            }
            assert_eq!(k.len(), n * kv_dim);
            // The norms sum in another order than the CPU's, so now and then
            // an input on the edge between two int8 values is rounded the
            // other way, moving that token's later values by up to a few
            // percent: about one token in fifty, here, of the ~2000 inputs a
            // token's matrices quantize. Every other token must agree closely.
            let close = |got: &[f32], want: &[f32], what: &str| {
                assert_eq!(got.len(), want.len(), "{what}");
                let scale = want.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
                let width = got.len() / n;
                let mut odd = 0;
                for (t, (gr, wr)) in got.chunks(width).zip(want.chunks(width)).enumerate() {
                    let worst = gr
                        .iter()
                        .zip(wr)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    assert!(
                        worst <= 2e-2 * scale,
                        "{what}: token {t} off by {worst} (scale {scale})"
                    );
                    odd += usize::from(worst > 2e-4 * scale);
                }
                assert!(
                    !exact || odd <= 1 + n / 20,
                    "{what}: {odd} of {n} tokens off"
                );
            };
            close(&k, &kw[q0 * kv_dim..], "keys");
            close(&v, &vw[q0 * kv_dim..], "values");
            let mut att = g.attention_prefill(&q, &kw, &vw, n, &attn).unwrap();
            for (a, gv) in att.iter_mut().zip(&gate) {
                *a *= 1.0 / (1.0 + (-gv).exp());
            }
            let o = g.project_q_once(&[m[5]], &att, n).unwrap().remove(0);
            let mut want = x0.clone();
            want.iter_mut()
                .zip(rms_rows(&o, &apn, post_eps))
                .for_each(|(x, y)| *x += y);
            let h = rms_rows(&want, &fnw, eps);
            let f = g.ffn_q_once(&m[6], &m[7], &m[8], &h, n).unwrap();
            want.iter_mut()
                .zip(rms_rows(&f, &fpn, post_eps))
                .for_each(|(x, y)| *x += y);
            close(
                &x,
                &want,
                &format!("residual, q0 {q0}, n {n}, window {window}, rope {n_rot}"),
            );
        }
    }
}
