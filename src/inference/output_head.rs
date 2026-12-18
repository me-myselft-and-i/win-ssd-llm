//! The model's output head (final RMSNorm + vocabulary projection), loaded
//! once per generation instead of once per token.
//!
//! The vocabulary projection is the largest single matrix in most models
//! (vocab × n_embd). Dequantizing it for every token cost more than the
//! projection itself. It is now kept as f32 when that fits comfortably in the
//! memory budget; otherwise the quantized bytes are used straight from the
//! mmap and decoded row by row during the matvec, which costs no extra RAM
//! (a 128k-vocabulary 8B model's head is over 2 GB as f32).
//!
//! With CUDA, the quantized weights go in the VRAM of the first GPU with room
//! for them, when there is a kernel for their type. The layers are placed
//! before the head is loaded, so with several GPUs that is often not the
//! first one.

use crate::cuda::{CudaGpu, DecodeHead};
use crate::inference::qmatmul::{project_cpu, QMat};
use crate::inference::qwen3next::place_output;
use crate::metal::compute::{
    fused_rmsnorm_linear_f32_cpu, matvec_f32_simd, matvec_quantized_cpu, rmsnorm_f32_fast,
    MetalCompute,
};
use crate::model::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::ssd::streamer::SsdStreamer;
use tracing::{debug, info, warn};

/// Keep the head as f32 only if it uses at most this fraction of the budget.
const F32_BUDGET_FRACTION: usize = 4;

enum Weight<'a> {
    F32(Vec<f32>),
    Quantized(&'a [u8], GgmlType),
    /// Kept quantized in this GPU's VRAM.
    Gpu(QMat<'a>, &'static CudaGpu),
    Missing,
}

pub struct OutputHead<'a> {
    norm: Option<Vec<f32>>,
    weight: Weight<'a>,
    vocab_size: usize,
    n_embd: usize,
}

/// The head's weights `t` in VRAM, if a GPU has a kernel and room for them.
/// Call it after the layers were placed: they come first.
fn gpu_weight<'a>(
    streamer: &'a SsdStreamer,
    t: &TensorInfo,
    vocab_size: usize,
    n_embd: usize,
) -> Option<Weight<'a>> {
    if t.dimensions != [n_embd as u64, vocab_size as u64] {
        return None;
    }
    let m = QMat {
        data: streamer.tensor_bytes(t).ok()?,
        dtype: t.dtype,
        rows: vocab_size,
        cols: n_embd,
    };
    let gpu = streamer.output_gpu(|| {
        let gpu = place_output(m);
        if let Some(gpu) = gpu {
            debug!("Output head {} on GPU {}", t.name, gpu.index());
        }
        gpu
    })?;
    Some(Weight::Gpu(m, gpu))
}

/// The head for the GPU decode ([`CudaGpu::decode_with_head`]), and the
/// GPU it is kept on: `None` if it isn't kept in VRAM or has no F32 norm.
/// The decode computes what [`OutputHead::logits`] does, with the norm's
/// output rounded to int8 as for every other matrix there.
pub fn decode_head<'a>(
    gguf: &GgufFile,
    streamer: &'a SsdStreamer,
    vocab_size: usize,
    n_embd: usize,
) -> Option<(DecodeHead<'a>, &'static CudaGpu)> {
    let t = gguf
        .find_tensor("output.weight")
        .or_else(|| gguf.find_tensor("token_embd.weight"))?;
    let Weight::Gpu(m, gpu) = gpu_weight(streamer, t, vocab_size, n_embd)? else {
        return None;
    };
    let nt = gguf.find_tensor("output_norm.weight")?;
    if nt.dimensions != [n_embd as u64] || nt.dtype != GgmlType::F32 {
        return None;
    }
    let norm = crate::cuda::QMatrix {
        data: streamer.tensor_bytes(nt).ok()?,
        dtype: GgmlType::F32,
        rows: 1,
        cols: n_embd,
    };
    let head = DecodeHead {
        norm,
        output: m.gpu(),
        eps: NORM_EPS,
    };
    Some((head, gpu))
}

/// Epsilon of the final RMSNorm.
const NORM_EPS: f32 = 1e-5;

impl<'a> OutputHead<'a> {
    pub fn load(
        gguf: &GgufFile,
        streamer: &'a SsdStreamer,
        vocab_size: usize,
        n_embd: usize,
    ) -> Self {
        let norm = streamer
            .load_named_tensor_f32(gguf, "output_norm.weight")
            .ok();
        // Models with tied embeddings have no output.weight.
        let tensor = gguf
            .find_tensor("output.weight")
            .or_else(|| gguf.find_tensor("token_embd.weight"));
        let on_gpu = tensor.and_then(|t| gpu_weight(streamer, t, vocab_size, n_embd));
        let weight = on_gpu.unwrap_or_else(|| match tensor {
            None => Weight::Missing,
            Some(t) => {
                let f32_bytes = vocab_size * n_embd * 4;
                let fits = f32_bytes <= streamer.budget() / F32_BUDGET_FRACTION;
                let raw = streamer.tensor_bytes(t);
                match raw {
                    Ok(raw) if !fits && t.dtype != GgmlType::F32 => {
                        info!(
                            "Output head {} ({:?}, {:.2} GB as f32) kept quantized",
                            t.name,
                            t.dtype,
                            f32_bytes as f64 / 1e9
                        );
                        Weight::Quantized(raw, t.dtype)
                    }
                    _ => match streamer.load_tensor_f32(t) {
                        Ok(w) => Weight::F32(w),
                        Err(e) => {
                            warn!("Could not load {}: {e}", t.name);
                            Weight::Missing
                        }
                    },
                }
            }
        });
        Self {
            norm,
            weight,
            vocab_size,
            n_embd,
        }
    }

    /// A head that is cheap to build per call, for code paths that have
    /// nowhere to keep a loaded one: it runs on the GPU if it has room there
    /// (uploaded once per model), else it reads the weights straight from the
    /// mmap and decodes them during each matvec. Nothing is copied in RAM.
    pub fn streaming(
        gguf: &GgufFile,
        streamer: &'a SsdStreamer,
        vocab_size: usize,
        n_embd: usize,
    ) -> Self {
        let norm = streamer
            .load_named_tensor_f32(gguf, "output_norm.weight")
            .ok();
        let weight = gguf
            .find_tensor("output.weight")
            .or_else(|| gguf.find_tensor("token_embd.weight"))
            .and_then(|t| {
                gpu_weight(streamer, t, vocab_size, n_embd).or_else(|| {
                    let raw = streamer.tensor_bytes(t).ok()?;
                    Some(Weight::Quantized(raw, t.dtype))
                })
            })
            .unwrap_or(Weight::Missing);
        Self {
            norm,
            weight,
            vocab_size,
            n_embd,
        }
    }

    /// Logits for `hidden`: `W_out × rmsnorm(hidden)`.
    pub fn logits(&self, hidden: &[f32], compute: Option<&MetalCompute>) -> Vec<f32> {
        let (vocab, n_embd) = (self.vocab_size, self.n_embd);
        match (&self.weight, &self.norm) {
            (Weight::F32(w), Some(nw)) => match compute {
                Some(c) => c.fused_rmsnorm_linear_f32(hidden, nw, w, vocab, n_embd),
                None => fused_rmsnorm_linear_f32_cpu(hidden, nw, w, vocab, n_embd),
            },
            (Weight::F32(w), None) => matvec_f32_simd(w, hidden, vocab, n_embd),
            (Weight::Quantized(raw, dtype), norm) => {
                let mut x = hidden.to_vec();
                if let Some(nw) = norm {
                    rmsnorm_f32_fast(&mut x, nw, NORM_EPS);
                }
                let y = match compute {
                    Some(c) => c.matvec_quantized(raw, &x, vocab, n_embd, *dtype),
                    None => matvec_quantized_cpu(raw, &x, vocab, n_embd, *dtype),
                };
                y.unwrap_or_else(|e| {
                    warn!("Output projection failed: {e}");
                    vec![0.0; vocab]
                })
            }
            (Weight::Gpu(m, gpu), norm) => {
                let mut x = hidden.to_vec();
                if let Some(nw) = norm {
                    rmsnorm_f32_fast(&mut x, nw, NORM_EPS);
                }
                gpu.project_q(&[m.gpu()], &x, 1)
                    .map_or_else(|| project_cpu(&[*m], &x, 1), Ok)
                    .map(|mut ys| ys.remove(0))
                    .unwrap_or_else(|e| {
                        warn!("Output projection failed: {e}");
                        vec![0.0; vocab]
                    })
            }
            (Weight::Missing, _) => vec![0.0; vocab],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::qmatmul::random_quant_matrix;

    /// The head gives the CPU's logits on whichever GPU it was placed.
    #[test]
    fn test_gpu_head_matches_cpu() {
        let (vocab_size, n_embd) = (512, 256);
        let data = random_quant_matrix(GgmlType::Q6K, vocab_size, n_embd, 91);
        let m = QMat {
            data: &data,
            dtype: GgmlType::Q6K,
            rows: vocab_size,
            cols: n_embd,
        };
        let hidden: Vec<f32> = (0..n_embd).map(|i| (i as f32 * 0.37).sin()).collect();
        let head = |weight| OutputHead {
            norm: Some(vec![0.5; n_embd]),
            weight,
            vocab_size,
            n_embd,
        };
        let want = head(Weight::Quantized(&data, GgmlType::Q6K)).logits(&hidden, None);
        let scale = want.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
        for gpu in CudaGpu::all() {
            assert!(gpu.ensure_resident(&[m.gpu()]));
            let got = head(Weight::Gpu(m, gpu)).logits(&hidden, None);
            assert_eq!(got.len(), want.len());
            // The GPU multiplies with int8 inputs: under 1% of the scale.
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() <= 1e-2 * scale, "{g} vs {w}");
            }
        }
    }
}
