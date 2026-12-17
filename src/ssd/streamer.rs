//! Async SSD → RAM streaming engine with prefetching

use crate::cuda::GpuSlot;
use crate::model::cache::CachedLayer;
use crate::model::gguf::{GgufFile, TensorInfo};
use crate::model::loader::MmapLoader;
use anyhow::Result;
use std::collections::HashMap;
use std::path::Path;

use tracing::{debug, info};

/// SSD streaming engine that loads tensor data on-demand via mmap
pub struct SsdStreamer {
    loader: MmapLoader,
    budget: usize,
    /// Which GPU each of the model's first layers runs on, planned on first
    /// use.
    gpu_layers: std::sync::OnceLock<Vec<usize>>,
    /// The GPU the output head runs on, planned on first use.
    output_gpu: std::sync::OnceLock<GpuSlot>,
}

impl SsdStreamer {
    pub fn new(path: &Path, budget: usize) -> Result<Self> {
        // We need to parse the GGUF header to get data_offset
        let gguf = GgufFile::open(path)?;
        let loader = MmapLoader::new(path, gguf.data_offset)?;

        info!(
            "SSD Streamer initialized: file={:.2}GB, budget={:.2}GB",
            loader.file_size() as f64 / (1024.0 * 1024.0 * 1024.0),
            budget as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        Ok(Self {
            loader,
            budget,
            gpu_layers: std::sync::OnceLock::new(),
            output_gpu: std::sync::OnceLock::new(),
        })
    }

    /// Load a specific tensor's data and dequantize to f32
    pub fn load_tensor_f32(&self, tensor: &TensorInfo) -> Result<Vec<f32>> {
        let data = self
            .loader
            .get_tensor_data(tensor.offset, tensor.size_bytes)?;
        let n_elements: u64 = tensor.dimensions.iter().product();
        crate::model::dequant::dequantize(data, tensor.dtype, n_elements as usize)
            .map_err(|e| anyhow::anyhow!("tensor {}: {e}", tensor.name))
    }

    /// Load all tensors for a given layer
    pub fn load_layer(&self, gguf: &GgufFile, layer_idx: u32) -> Result<CachedLayer> {
        let tensors_info = gguf.layer_tensors(layer_idx);
        let mut tensors = HashMap::new();
        let mut total_size = 0usize;

        for ti in &tensors_info {
            let data = self.load_tensor_f32(ti)?;
            total_size += data.len() * std::mem::size_of::<f32>();
            tensors.insert(ti.name.clone(), data);
        }

        debug!(
            "Loaded layer {} ({} tensors, {:.2} MB)",
            layer_idx,
            tensors.len(),
            total_size as f64 / (1024.0 * 1024.0)
        );

        Ok(CachedLayer {
            layer_idx,
            tensors,
            size_bytes: total_size,
        })
    }

    /// Prefetch a layer — issue madvise WILLNEED for all its tensors
    pub fn prefetch_layer(&self, gguf: &GgufFile, layer_idx: u32) {
        for tensor in gguf.layer_tensors(layer_idx) {
            self.loader.prefetch(tensor.offset, tensor.size_bytes);
        }
        debug!("Prefetched layer {} from SSD", layer_idx);
    }

    /// Evict a layer's pages from OS cache
    pub fn evict_layer(&self, gguf: &GgufFile, layer_idx: u32) {
        for tensor in gguf.layer_tensors(layer_idx) {
            self.loader.evict(tensor.offset, tensor.size_bytes);
        }
    }

    /// Which GPU each of the model's first layers runs on (the rest run on
    /// the CPU): `plan`'s answer, computed on the first call and kept for the
    /// model's lifetime.
    pub fn gpu_layers(&self, plan: impl FnOnce() -> Vec<usize>) -> &[usize] {
        self.gpu_layers.get_or_init(plan)
    }

    /// The GPU the output head runs on (`None`: the CPU): `plan`'s answer,
    /// computed on the first call and kept for the model's lifetime.
    pub fn output_gpu(&self, plan: impl FnOnce() -> GpuSlot) -> GpuSlot {
        *self.output_gpu.get_or_init(plan)
    }

    /// Memory budget in bytes (the `--memory-budget` setting).
    pub fn budget(&self) -> usize {
        self.budget
    }

    /// Raw (still quantized) bytes of a tensor, straight from the mmap.
    pub fn tensor_bytes(&self, tensor: &TensorInfo) -> Result<&[u8]> {
        self.loader
            .get_tensor_data(tensor.offset, tensor.size_bytes)
    }

    /// Dequantize a single row of a 2-D tensor, e.g. one token's embedding,
    /// without decoding the rest of the matrix.
    pub fn load_tensor_row_f32(&self, gguf: &GgufFile, name: &str, row: usize) -> Result<Vec<f32>> {
        let tensor = gguf
            .find_tensor(name)
            .ok_or_else(|| anyhow::anyhow!("Tensor not found: {}", name))?;
        let row_len = *tensor.dimensions.first().unwrap_or(&0) as usize;
        let n_rows: u64 = tensor.dimensions.iter().skip(1).product();
        anyhow::ensure!(
            (row as u64) < n_rows,
            "{name}: row {row} out of range ({n_rows} rows)"
        );
        let rb = crate::model::dequant::row_bytes(tensor.dtype, row_len) as u64;
        let data = self
            .loader
            .get_tensor_data(tensor.offset + row as u64 * rb, rb)?;
        crate::model::dequant::dequantize(data, tensor.dtype, row_len)
            .map_err(|e| anyhow::anyhow!("tensor {name}: {e}"))
    }

    /// Load a named tensor directly
    pub fn load_named_tensor_f32(&self, gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
        let tensor = gguf
            .find_tensor(name)
            .ok_or_else(|| anyhow::anyhow!("Tensor not found: {}", name))?;
        self.load_tensor_f32(tensor)
    }
}
