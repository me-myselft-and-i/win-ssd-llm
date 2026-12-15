//! CPU products of quantized matrices with f32 vectors, reading the
//! weights straight from their GGUF blocks (memory-mapped), so a layer
//! never has to be decoded to f32 in RAM. Shared by the Llama and Qwen
//! paths.

use crate::metal::compute::dot_f32_lanes as dot;
use crate::model::dequant::{dequantize_into, row_bytes};
use crate::model::gguf::GgmlType;
use crate::model::qdot;
use crate::parallel::par_rows;
use anyhow::{ensure, Result};

/// Up to this many inputs per matrix, rows are dotted straight from the
/// quantized data instead of being decoded once and reused.
pub const FUSED_MAX_INPUTS: usize = 2;

/// A row-major quantized matrix borrowed from the model file.
#[derive(Clone, Copy)]
pub struct QMat<'a> {
    pub data: &'a [u8],
    pub dtype: GgmlType,
    pub rows: usize,
    pub cols: usize,
}

impl<'a> QMat<'a> {
    pub fn row_bytes(&self) -> usize {
        row_bytes(self.dtype, self.cols)
    }

    pub fn gpu(self) -> crate::cuda::QMatrix<'a> {
        crate::cuda::QMatrix {
            data: &self.data[..self.rows * self.row_bytes()],
            dtype: self.dtype,
            rows: self.rows,
            cols: self.cols,
        }
    }

    /// Rows `first..first + n`, e.g. one expert of a packed expert tensor.
    pub fn rows(&self, first: usize, n: usize) -> QMat<'a> {
        let rb = self.row_bytes();
        QMat {
            data: &self.data[first * rb..(first + n) * rb],
            rows: n,
            ..*self
        }
    }
}

/// Products of the matrices `ms` (all with the same `cols`) with the same
/// `n` token-major inputs `x`, on the CPU; one token-major output per
/// matrix.
pub fn project_cpu(ms: &[QMat], x: &[f32], n: usize) -> Result<Vec<Vec<f32>>> {
    if n == 1 {
        let jobs: Vec<_> = ms.iter().map(|&m| (m, x)).collect();
        matvec_many(&jobs)
    } else {
        let jobs: Vec<_> = ms.iter().map(|&m| (m, x, n)).collect();
        matmul_many(&jobs)
    }
}

/// Matrix-vector products for several matrices at once, spreading all their
/// rows over the worker threads in one go. Rows are decoded from the
/// quantized data one at a time.
pub fn matvec_many(jobs: &[(QMat, &[f32])]) -> Result<Vec<Vec<f32>>> {
    let mut starts = Vec::with_capacity(jobs.len() + 1);
    let (mut total, mut work, mut max_cols) = (0, 0, 0);
    for (w, x) in jobs {
        ensure!(
            x.len() >= w.cols,
            "matvec input has {} values, need {}",
            x.len(),
            w.cols
        );
        starts.push(total);
        total += w.rows;
        work += w.rows * w.cols;
        max_cols = max_cols.max(w.cols);
    }
    starts.push(total);

    let prepared: Vec<qdot::Prepared> = jobs
        .iter()
        .map(|(w, x)| qdot::Prepared::new(&x[..w.cols]))
        .collect();
    let mut flat = vec![0.0f32; total];
    let error = std::sync::OnceLock::new();
    par_rows(&mut flat, work, |first, ys| {
        let mut buf = vec![0.0f32; max_cols];
        let mut j = starts.partition_point(|&s| s <= first) - 1;
        for (i, y) in ys.iter_mut().enumerate() {
            let r = first + i;
            while r >= starts[j + 1] {
                j += 1;
            }
            let (w, x) = &jobs[j];
            let rb = w.row_bytes();
            let row = r - starts[j];
            let data = &w.data[row * rb..(row + 1) * rb];
            if let Some(v) = qdot::dot(w.dtype, data, &prepared[j]) {
                *y = v;
                continue;
            }
            let buf = &mut buf[..w.cols];
            if let Err(e) = dequantize_into(data, w.dtype, buf) {
                let _ = error.set(e);
                return;
            }
            *y = dot(buf, &x[..w.cols]);
        }
    });
    if let Some(e) = error.into_inner() {
        return Err(e);
    }
    Ok(starts
        .windows(2)
        .map(|s| flat[s[0]..s[1]].to_vec())
        .collect())
}

/// Products of several matrices with several inputs each: job `(w, x, n)`
/// multiplies `w` by `n` token-major vectors in `x` (n × cols). Every weight
/// row is decoded once and dotted with all `n` vectors. Outputs are
/// token-major (n × rows).
pub fn matmul_many(jobs: &[(QMat, &[f32], usize)]) -> Result<Vec<Vec<f32>>> {
    let mut work = 0;
    let mut max_cols = 0;
    for (w, x, n) in jobs {
        ensure!(
            x.len() >= n * w.cols,
            "matmul input has {} values, need {n} × {}",
            x.len(),
            w.cols
        );
        work += w.rows * w.cols * n;
        max_cols = max_cols.max(w.cols);
    }
    // Row-major (rows × n) while computing, so each row's results are
    // contiguous; transposed at the end.
    let mut outs: Vec<Vec<f32>> = jobs.iter().map(|(w, _, n)| vec![0.0; w.rows * n]).collect();
    let mut rows: Vec<(usize, usize, &mut [f32])> = Vec::new();
    for (j, out) in outs.iter_mut().enumerate() {
        let n = jobs[j].2;
        if n > 0 {
            rows.extend(out.chunks_exact_mut(n).enumerate().map(|(r, o)| (j, r, o)));
        }
    }
    // With few inputs, dotting straight from the quantized row is cheaper
    // than decoding it; with many, decoding once and reusing it wins.
    let prepared: Vec<Vec<qdot::Prepared>> = jobs
        .iter()
        .map(|(w, x, n)| {
            if *n <= FUSED_MAX_INPUTS && qdot::supports(w.dtype) {
                (0..*n)
                    .map(|t| qdot::Prepared::new(&x[t * w.cols..][..w.cols]))
                    .collect()
            } else {
                Vec::new()
            }
        })
        .collect();
    let error = std::sync::OnceLock::new();
    par_rows(&mut rows, work, |_, rows| {
        let mut buf = vec![0.0f32; max_cols];
        for (j, r, o) in rows.iter_mut() {
            let (w, x, _) = &jobs[*j];
            let rb = w.row_bytes();
            let data = &w.data[*r * rb..(*r + 1) * rb];
            if !prepared[*j].is_empty() {
                for (o, p) in o.iter_mut().zip(&prepared[*j]) {
                    *o = qdot::dot(w.dtype, data, p).expect("supported type");
                }
                continue;
            }
            let buf = &mut buf[..w.cols];
            if let Err(e) = dequantize_into(data, w.dtype, buf) {
                let _ = error.set(e);
                return;
            }
            for (t, o) in o.iter_mut().enumerate() {
                *o = dot(buf, &x[t * w.cols..][..w.cols]);
            }
        }
    });
    drop(rows);
    if let Some(e) = error.into_inner() {
        return Err(e);
    }
    Ok(outs
        .into_iter()
        .zip(jobs)
        .map(|(o, (w, _, n))| {
            let mut t = vec![0.0; o.len()];
            for (r, row) in o.chunks_exact((*n).max(1)).enumerate().take(w.rows) {
                for (i, &v) in row.iter().enumerate() {
                    t[i * w.rows + r] = v;
                }
            }
            t
        })
        .collect())
}

/// `rows` × `cols` of random `dtype` blocks for testing kernels: arbitrary
/// quant bits, with every fp16 scale a small finite number so the weights
/// decode to sane values. Only formats with GPU kernels are supported.
#[cfg(any(test, feature = "cuda"))]
pub(crate) fn random_quant_matrix(dtype: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let (block, scales): (usize, &[usize]) = match dtype {
        GgmlType::Q4_0 => (18, &[0]),
        GgmlType::Q5_0 => (22, &[0]),
        GgmlType::Q8_0 => (34, &[0]),
        GgmlType::Q4K => (144, &[0, 2]),
        GgmlType::Q5K => (176, &[0, 2]),
        GgmlType::Q6K => (210, &[208]),
        other => panic!("no test blocks for {other:?}"),
    };
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let n = crate::model::dequant::row_bytes(dtype, cols) * rows;
    let mut bytes: Vec<u8> = (0..n).map(|_| next() as u8).collect();
    for b in bytes.chunks_exact_mut(block) {
        for &at in scales {
            let v = 0.002 + (next() % 1000) as f32 * 1e-5;
            b[at..at + 2].copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
    }
    bytes
}
