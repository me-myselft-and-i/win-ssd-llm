//! Dot products computed straight from quantized rows, without decoding the
//! row into an f32 buffer first. For the formats large models are stored in,
//! decoding dominates the cost of a matrix-vector product.
//!
//! The kernels are written with AVX2 intrinsics and chosen at runtime (the
//! default x86-64 target only allows SSE2). Elsewhere `dot` declines and
//! callers decode the row instead: a portable version of these kernels was
//! measured slower than that.

use crate::metal::compute::dot_f32_lanes;
use crate::model::gguf::GgmlType;

/// An input vector plus what the kernels precompute from it once: the sum
/// of each 32-value sub-block (Q4_K's per-sub-block minimums multiply it),
/// and the vector rounded to int8 in blocks of 32 with a scale each, as the
/// GPU's kernels take it (Q4_K's integer dot products read it).
pub struct Prepared<'a> {
    x: &'a [f32],
    sums32: Vec<f32>,
    q8: Vec<i8>,
    d8: Vec<f32>,
}

impl<'a> Prepared<'a> {
    pub fn new(x: &'a [f32]) -> Self {
        let (mut q8, mut d8) = (Vec::new(), Vec::new());
        if x.len().is_multiple_of(32) {
            q8.reserve(x.len());
            for c in x.as_chunks::<32>().0 {
                let amax = c.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                q8.extend(c.iter().map(|v| (v * inv).round() as i8));
                d8.push(d);
            }
        }
        Self {
            x,
            sums32: x.chunks(32).map(|c| c.iter().sum()).collect(),
            q8,
            d8,
        }
    }
}

/// Whether `dot` has a kernel for `dtype` on this CPU.
pub fn supports(dtype: GgmlType) -> bool {
    block(dtype).is_some() && has_avx2()
}

/// Values and bytes per block of the types `dot` has kernels for.
fn block(dtype: GgmlType) -> Option<(usize, usize)> {
    match dtype {
        GgmlType::Q4K => Some((256, 144)),
        GgmlType::Q6K => Some((256, 210)),
        GgmlType::Q8_0 => Some((32, 34)),
        GgmlType::Q5_0 => Some((32, 22)),
        _ => None,
    }
}

/// `row · x` for one row of `dtype` covering `x.len()` values (a whole
/// number of the type's blocks), or `None` if there is no kernel for the
/// type on this CPU.
pub fn dot(dtype: GgmlType, row: &[u8], p: &Prepared) -> Option<f32> {
    let (values, _) = block(dtype)?;
    if !has_avx2() || !p.x.len().is_multiple_of(values) {
        return None;
    }
    let blocks = p.x.len() / values;
    #[cfg(target_arch = "x86_64")]
    {
        match dtype {
            GgmlType::Q4K => {
                assert!(row.len() >= blocks * 144);
                // SAFETY: AVX2/FMA/F16C are present (`supports`), `row` holds
                // `blocks` Q4_K blocks and q8 / d8 / sums32 cover them (x
                // is a whole number of blocks, so of 32 values).
                return Some(unsafe { avx2::q4k(&row[..blocks * 144], p) });
            }
            GgmlType::Q6K => {
                assert!(row.len() >= blocks * 210);
                // SAFETY: as above, for `blocks` Q6_K blocks.
                return Some(unsafe { avx2::q6k(&row[..blocks * 210], p.x) });
            }
            GgmlType::Q8_0 => {
                assert!(row.len() >= blocks * 34);
                // SAFETY: as above, for `blocks` Q8_0 blocks.
                return Some(unsafe { avx2::q8_0(&row[..blocks * 34], p.x) });
            }
            GgmlType::Q5_0 => {
                assert!(row.len() >= blocks * 22);
                // SAFETY: as above, for `blocks` Q5_0 blocks.
                return Some(unsafe { avx2::q5_0(&row[..blocks * 22], p.x) });
            }
            _ => {}
        }
    }
    let _ = (row, blocks);
    None
}

/// `row` · each of the `out.len()` vectors stored one after another in `xs`.
pub fn dots_f32(row: &[f32], xs: &[f32], out: &mut [f32]) {
    let n = row.len();
    assert!(xs.len() >= n * out.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && n > 0 {
        let (fours, rest) = out.as_chunks_mut::<4>();
        for (o, x) in fours.iter_mut().zip(xs.chunks_exact(4 * n)) {
            // SAFETY: AVX2/FMA are present and `x` holds 4 × `row.len()`.
            *o = unsafe { avx2::dot4_f32(row, x) };
        }
        let xs = &xs[4 * n * fours.len()..];
        for (o, x) in rest.iter_mut().zip(xs.chunks_exact(n)) {
            // SAFETY: AVX2/FMA are present and `x` is as long as `row`.
            *o = unsafe { avx2::dot_f32(row, x) };
        }
        return;
    }
    for (t, o) in out.iter_mut().enumerate() {
        *o = dot_f32_lanes(row, &xs[t * n..][..n]);
    }
}

/// For each of the `ws.len()` rows of `out` (each as long as `v`, one
/// after another): row g += ws[g] · v. Attention's weighted sum of values.
pub fn add_scaled_rows(out: &mut [f32], ws: &[f32], v: &[f32]) {
    let n = v.len();
    assert!(out.len() >= n * ws.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && n > 0 {
        // SAFETY: AVX2/FMA are present and `out` holds ws.len() × n.
        unsafe { avx2::add_scaled_rows(out, ws, v) };
        return;
    }
    for (o, &w) in out.chunks_exact_mut(n).zip(ws) {
        o.iter_mut().zip(v).for_each(|(o, &v)| *o += w * v);
    }
}

fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *AVX2.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

fn f16_at(b: &[u8], off: usize) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::f16_at;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    /// `a` · `b`.
    ///
    /// # Safety
    /// AVX2 and FMA must be available; `b` is at least as long as `a`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let wide = a.len() / 32 * 32;
        let mut acc = [_mm256_setzero_ps(); 4];
        for i in (0..wide).step_by(32) {
            for (k, acc) in acc.iter_mut().enumerate() {
                // SAFETY: i + 8k + 8 <= wide <= both lengths.
                unsafe {
                    let va = _mm256_loadu_ps(a.as_ptr().add(i + 8 * k));
                    let vb = _mm256_loadu_ps(b.as_ptr().add(i + 8 * k));
                    *acc = _mm256_fmadd_ps(va, vb, *acc);
                }
            }
        }
        let [p, q, r, s] = acc;
        let sum = hsum(_mm256_add_ps(_mm256_add_ps(p, q), _mm256_add_ps(r, s)));
        let tail = a[wide..].iter().zip(&b[wide..]).map(|(a, b)| a * b);
        sum + tail.sum::<f32>()
    }

    /// `a` · each of the four vectors stored one after another in `xs`,
    /// reading `a` once.
    ///
    /// # Safety
    /// AVX2 and FMA must be available; `xs` holds 4 × `a.len()` values.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot4_f32(a: &[f32], xs: &[f32]) -> [f32; 4] {
        let n = a.len();
        let wide = n / 16 * 16;
        let mut acc = [[_mm256_setzero_ps(); 2]; 4];
        for i in (0..wide).step_by(16) {
            // SAFETY: i + 16 <= wide <= n, and xs holds 4·n values.
            unsafe {
                let v0 = _mm256_loadu_ps(a.as_ptr().add(i));
                let v1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
                for (t, acc) in acc.iter_mut().enumerate() {
                    let x = xs.as_ptr().add(t * n + i);
                    acc[0] = _mm256_fmadd_ps(v0, _mm256_loadu_ps(x), acc[0]);
                    acc[1] = _mm256_fmadd_ps(v1, _mm256_loadu_ps(x.add(8)), acc[1]);
                }
            }
        }
        let mut out = [0.0; 4];
        for (t, (o, [p, q])) in out.iter_mut().zip(acc).enumerate() {
            let tail = a[wide..].iter().zip(&xs[t * n + wide..]);
            *o = hsum(_mm256_add_ps(p, q)) + tail.map(|(a, x)| a * x).sum::<f32>();
        }
        out
    }

    /// [`super::add_scaled_rows`].
    ///
    /// # Safety
    /// AVX2 and FMA must be available; `out` holds ws.len() × v.len().
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn add_scaled_rows(out: &mut [f32], ws: &[f32], v: &[f32]) {
        let n = v.len();
        let wide = n / 8 * 8;
        for (g, &w) in ws.iter().enumerate() {
            let o = &mut out[g * n..][..n];
            let wv = _mm256_set1_ps(w);
            for i in (0..wide).step_by(8) {
                // SAFETY: i + 8 <= wide <= n for both rows.
                unsafe {
                    let p = o.as_mut_ptr().add(i);
                    let x = _mm256_loadu_ps(v.as_ptr().add(i));
                    _mm256_storeu_ps(p, _mm256_fmadd_ps(wv, x, _mm256_loadu_ps(p)));
                }
            }
            for (o, &x) in o[wide..].iter_mut().zip(&v[wide..]) {
                *o += w * x;
            }
        }
    }

    /// 8 bytes at `p` as 8 i32 lanes.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn bytes8(p: *const u8) -> __m256i {
        // SAFETY: the caller guarantees 8 readable bytes at `p`.
        unsafe { _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i)) }
    }

    /// Q4_K block (144 B): d, dmin, 12 bytes of 6-bit scales/mins, 128 bytes
    /// of nibbles. Byte group g (32 bytes) holds sub-block 2g in its low
    /// nibbles and 2g+1 in its high nibbles; value = d·scale·q − dmin·min.
    /// The nibbles are multiplied with the int8 input in integers
    /// (`maddubs`); the eight sub-blocks' sums are then scaled together in
    /// float (each by its scale and its input block's), and the minimums
    /// take the float input's sums.
    ///
    /// # Safety
    /// AVX2, FMA and F16C must be available; `row` is whole Q4_K blocks, and
    /// `p`'s q8 covers 256 values, d8 and sums32 8, per block.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn q4k(row: &[u8], p: &super::Prepared) -> f32 {
        let (q8, d8, sums32) = (&p.q8, &p.d8, &p.sums32);
        let blocks = row.len() / 144;
        assert!(q8.len() >= blocks * 256 && d8.len() >= blocks * 8 && sums32.len() >= blocks * 8);
        let (mut acc, mut mins) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let low = _mm256_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        for (bi, b) in row.as_chunks::<144>().0.iter().enumerate() {
            let at = bi * 8;
            // SAFETY: b has 144 bytes, q8 256 values per block and d8 and
            // sums32 8: the offsets stay inside.
            unsafe {
                // d and dmin, converted together.
                let dd = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from_le_bytes([
                    b[0], b[1], b[2], b[3],
                ])));
                let (d, dmin) = (_mm_cvtss_f32(dd), _mm_cvtss_f32(_mm_movehdup_ps(dd)));
                let [sc, mn] = scales_mins(&b[4..16]);
                // The eight sub-blocks' integer dot products, one vector each.
                let mut v = [_mm256_setzero_si256(); 8];
                for g in 0..4 {
                    let q = _mm256_loadu_si256(b.as_ptr().add(16 + g * 32) as *const __m256i);
                    let x = q8.as_ptr().add((at + 2 * g) * 32);
                    let xl = _mm256_loadu_si256(x as *const __m256i);
                    let xh = _mm256_loadu_si256(x.add(32) as *const __m256i);
                    let ql = _mm256_and_si256(q, low);
                    let qh = _mm256_and_si256(_mm256_srli_epi16(q, 4), low);
                    v[2 * g] = _mm256_madd_epi16(_mm256_maddubs_epi16(ql, xl), ones);
                    v[2 * g + 1] = _mm256_madd_epi16(_mm256_maddubs_epi16(qh, xh), ones);
                }
                // Lane j = sub-block j's sum.
                let u0 =
                    _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
                let u1 =
                    _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]), _mm256_hadd_epi32(v[6], v[7]));
                let sums = _mm256_add_epi32(
                    _mm256_permute2x128_si256(u0, u1, 0x20),
                    _mm256_permute2x128_si256(u0, u1, 0x31),
                );
                let scale = _mm256_mul_ps(
                    _mm256_mul_ps(bytes8_ps(sc), _mm256_loadu_ps(d8.as_ptr().add(at))),
                    _mm256_set1_ps(d),
                );
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums), scale, acc);
                let m = _mm256_mul_ps(bytes8_ps(mn), _mm256_set1_ps(dmin));
                mins = _mm256_fmadd_ps(m, _mm256_loadu_ps(sums32.as_ptr().add(at)), mins);
            }
        }
        hsum(_mm256_sub_ps(acc, mins))
    }

    /// Q4_K's 6-bit scales and minimums of the 8 sub-blocks, unpacked from
    /// their 12 bytes with whole-word operations (as llama.cpp does): the
    /// same values as `scale_min_k4`.
    #[inline(always)]
    pub(super) fn scales_mins(s: &[u8]) -> [u64; 2] {
        let w = |i: usize| u32::from_le_bytes([s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]]);
        let (u0, u1, u2) = (w(0), w(1), w(2));
        const M1: u32 = 0x3f3f_3f3f;
        const M2: u32 = 0x0f0f_0f0f;
        const M3: u32 = 0x0303_0303;
        let sc_hi = (u2 & M2) | (((u0 >> 6) & M3) << 4);
        let mn_hi = ((u2 >> 4) & M2) | (((u1 >> 6) & M3) << 4);
        [
            (u0 & M1) as u64 | (sc_hi as u64) << 32,
            (u1 & M1) as u64 | (mn_hi as u64) << 32,
        ]
    }

    /// The 8 bytes of `v` (little-endian) as 8 float lanes.
    #[target_feature(enable = "avx2")]
    fn bytes8_ps(v: u64) -> __m256 {
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(v as i64)))
    }

    /// Q6_K block (210 B): ql[128] low nibbles, qh[64] high 2-bit pairs, 16
    /// signed 8-bit scales (one per 16 values), d. Each half of 128 values
    /// has four quarters of 32: quarter j takes its low nibble from
    /// ql[(j & 1)·32 + l] shifted by 4·(j >> 1), and its high bits from
    /// qh[l] shifted by 2·j. Value = d·scale·(q − 32).
    ///
    /// # Safety
    /// AVX2 and FMA must be available; `row` is whole Q6_K blocks and `x`
    /// covers 256 values per block.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn q6k(row: &[u8], x: &[f32]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let (m4, m2, off) = (
            _mm256_set1_epi32(0x0F),
            _mm256_set1_epi32(0x03),
            _mm256_set1_epi32(32),
        );
        for (bi, b) in row.as_chunks::<210>().0.iter().enumerate() {
            let d = f16_at(b, 208);
            let scales = &b[192..208];
            for half in 0..2 {
                let ql = &b[half * 64..][..64];
                let qh = &b[128 + half * 32..][..32];
                for j in 0..4 {
                    let lo_bytes = &ql[(j & 1) * 32..][..32];
                    let lo_shift = _mm_cvtsi32_si128(4 * (j as i32 >> 1));
                    let hi_shift = _mm_cvtsi32_si128(2 * j as i32);
                    let xq = &x[bi * 256 + half * 128 + j * 32..][..32];
                    for part in 0..2 {
                        let mut a = _mm256_setzero_ps();
                        for c in 0..2 {
                            let l = part * 16 + c * 8;
                            // SAFETY: lo_bytes and qh have 32 bytes, xq 32
                            // values; l + 8 <= 32.
                            unsafe {
                                let lo = _mm256_and_si256(
                                    _mm256_srl_epi32(bytes8(lo_bytes.as_ptr().add(l)), lo_shift),
                                    m4,
                                );
                                let hi = _mm256_and_si256(
                                    _mm256_srl_epi32(bytes8(qh.as_ptr().add(l)), hi_shift),
                                    m2,
                                );
                                let q = _mm256_sub_epi32(
                                    _mm256_or_si256(lo, _mm256_slli_epi32(hi, 4)),
                                    off,
                                );
                                let xv = _mm256_loadu_ps(xq.as_ptr().add(l));
                                a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), xv, a);
                            }
                        }
                        let s = d * scales[half * 8 + j * 2 + part] as i8 as f32;
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(s), a, acc);
                    }
                }
            }
        }
        hsum(acc)
    }

    /// Q8_0 block (34 B): d, 32 signed bytes. Value = d·q.
    ///
    /// # Safety
    /// AVX2 and FMA must be available; `row` is whole Q8_0 blocks and `x`
    /// covers 32 values per block.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn q8_0(row: &[u8], x: &[f32]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for (bi, b) in row.as_chunks::<34>().0.iter().enumerate() {
            let xb = &x[bi * 32..][..32];
            let mut a = _mm256_setzero_ps();
            for c in 0..4 {
                // SAFETY: b has 34 bytes and xb 32 values; offsets stay inside.
                unsafe {
                    let q = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        b.as_ptr().add(2 + c * 8) as *const __m128i
                    ));
                    let xv = _mm256_loadu_ps(xb.as_ptr().add(c * 8));
                    a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), xv, a);
                }
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(f16_at(b, 0)), a, acc);
        }
        hsum(acc)
    }

    /// Q5_0 block (22 B): d, qh (bit i is the 5th bit of value i), 16 bytes
    /// whose low nibbles are values 0..16 and high nibbles 16..32.
    /// Value = d·(q − 16).
    ///
    /// # Safety
    /// AVX2 and FMA must be available; `row` is whole Q5_0 blocks and `x`
    /// covers 32 values per block.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn q5_0(row: &[u8], x: &[f32]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let (m4, one, off) = (
            _mm256_set1_epi32(0x0F),
            _mm256_set1_epi32(1),
            _mm256_set1_epi32(16),
        );
        let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        for (bi, b) in row.as_chunks::<22>().0.iter().enumerate() {
            let qh = _mm256_set1_epi32(i32::from_le_bytes([b[2], b[3], b[4], b[5]]));
            let xb = &x[bi * 32..][..32];
            let mut a = _mm256_setzero_ps();
            for c in 0..2 {
                // SAFETY: b has 22 bytes (6 + c·8 + 8 <= 22) and xb 32 values.
                unsafe {
                    let v = bytes8(b.as_ptr().add(6 + c * 8));
                    for (nib, hbit) in [
                        (_mm256_and_si256(v, m4), c * 8),
                        (_mm256_srli_epi32(v, 4), 16 + c * 8),
                    ] {
                        let shift = _mm256_add_epi32(lanes, _mm256_set1_epi32(hbit as i32));
                        let h = _mm256_and_si256(_mm256_srlv_epi32(qh, shift), one);
                        let q =
                            _mm256_sub_epi32(_mm256_or_si256(nib, _mm256_slli_epi32(h, 4)), off);
                        let xv = _mm256_loadu_ps(xb.as_ptr().add(hbit));
                        a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), xv, a);
                    }
                }
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(f16_at(b, 0)), a, acc);
        }
        hsum(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::dequant::fixtures::FIXTURES;
    use crate::model::dequant::test_util::matrix;
    use crate::model::dequant::{dequantize, row_bytes};

    #[test]
    fn test_dots_f32_matches_plain_dot_products() {
        for n in [1usize, 15, 16, 47, 256, 1408] {
            for count in [0usize, 1, 3, 4, 9] {
                let f = |i: usize| ((i * 37 % 101) as f32 - 50.0) / 64.0;
                let row: Vec<f32> = (0..n).map(f).collect();
                let xs: Vec<f32> = (0..n * count).map(|i| f(i * 7 + 3)).collect();
                let mut out = vec![0.0; count];
                dots_f32(&row, &xs, &mut out);
                for (t, got) in out.iter().enumerate() {
                    let want: f32 = row.iter().zip(&xs[t * n..]).map(|(a, b)| a * b).sum();
                    assert!((got - want).abs() < 1e-3, "{n} {t}: {got} vs {want}");
                }
            }
        }
    }

    #[test]
    fn test_add_scaled_rows_matches_plain_loop() {
        for n in [1usize, 7, 8, 128, 133] {
            for count in [0usize, 1, 16] {
                let f = |i: usize| ((i * 37 % 101) as f32 - 50.0) / 64.0;
                let v: Vec<f32> = (0..n).map(f).collect();
                let ws: Vec<f32> = (0..count).map(|i| f(i * 11 + 5)).collect();
                let start: Vec<f32> = (0..n * count).map(|i| f(i * 7 + 3)).collect();
                let mut got = start.clone();
                add_scaled_rows(&mut got, &ws, &v);
                for (i, (g, s)) in got.iter().zip(&start).enumerate() {
                    let want = s + ws[i / n] * v[i % n];
                    assert!((g - want).abs() < 1e-6, "{n} {i}: {g} vs {want}");
                }
            }
        }
    }

    /// Fused dots must match decoding the row and taking the dot product, on
    /// blocks quantized by llama.cpp's reference implementation.
    #[test]
    fn test_fused_dot_matches_dequantize_then_dot() {
        if !supports(GgmlType::Q4K) {
            eprintln!("skipping: no AVX2 on this CPU");
            return;
        }
        let mut checked = 0;
        for f in FIXTURES
            .iter()
            .filter(|f| matches!(f.dtype, "Q4K" | "Q6K" | "Q8_0" | "Q5_0"))
        {
            let (dtype, w, x, cols) = matrix(f, 3);
            let rb = row_bytes(dtype, cols);
            let p = Prepared::new(&x);
            for r in 0..3 {
                let row = &w[r * rb..(r + 1) * rb];
                let want: f32 = dequantize(row, dtype, cols)
                    .unwrap()
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| a * b)
                    .sum();
                let got = dot(dtype, row, &p).unwrap();
                // Q4_K takes the input rounded to int8 (blocks of 32): within
                // half a step of each value's scale.
                let tol = match dtype {
                    GgmlType::Q4K => {
                        let dq = dequantize(row, dtype, cols).unwrap();
                        let err: f32 = dq
                            .iter()
                            .zip(&x)
                            .enumerate()
                            .map(|(i, (w, _))| w.abs() * p.d8[i / 32] * 0.5)
                            .sum();
                        err.max(1e-4 * want.abs().max(1.0))
                    }
                    _ => 1e-4 * want.abs().max(1.0),
                };
                assert!(
                    (got - want).abs() <= tol,
                    "{dtype:?} row {r}: {got} vs {want}"
                );
                checked += 1;
            }
        }
        assert!(checked >= 12, "expected Q4_K, Q6_K, Q8_0 and Q5_0 fixtures");
    }

    /// The word-wise unpacking of Q4_K's scales agrees with the plain one.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_scales_mins_match() {
        use crate::model::dequant::scale_min_k4;
        for seed in 0..200u32 {
            let s: Vec<u8> = (0..12)
                .map(|i| (seed.wrapping_mul(2654435761) >> (i % 24)) as u8 ^ (i as u8 * 37))
                .collect();
            let (sc, mn) = scale_min_k4(&s);
            let [a, b] = avx2::scales_mins(&s);
            assert_eq!(a.to_le_bytes(), sc, "scales of {s:?}");
            assert_eq!(b.to_le_bytes(), mn, "mins of {s:?}");
        }
    }

    #[test]
    fn test_unsupported_types_decline() {
        let x = [0.0f32; 256];
        assert!(dot(GgmlType::Q4_0, &[0; 144], &Prepared::new(&x)).is_none());
        assert!(!supports(GgmlType::F32));
    }
}
