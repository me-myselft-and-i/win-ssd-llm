//! Looking up a model's tensors by name, with their shapes checked.

use crate::inference::qmatmul::QMat;
use crate::model::dequant::dequantize;
use crate::model::split_gguf::TensorRef;
use anyhow::{ensure, Context, Result};

/// A model's tensors, found through `get`.
pub(super) struct Weights<F> {
    pub get: F,
}

impl<'a, F: Fn(&str) -> Option<TensorRef<'a>>> Weights<F> {
    pub fn has(&self, name: &str) -> bool {
        (self.get)(name).is_some()
    }

    pub fn tensor(&self, name: &str) -> Result<TensorRef<'a>> {
        (self.get)(name).with_context(|| format!("model has no tensor {name}"))
    }

    /// A matrix of `rows` rows of `cols`, still quantized. Tensors with more
    /// dimensions (e.g. packed experts) count all but the first as rows.
    pub fn mat(&self, name: &str, cols: usize, rows: usize) -> Result<QMat<'a>> {
        let t = self.tensor(name)?;
        let n: u64 = t.dims.iter().product();
        ensure!(
            t.dims.first() == Some(&(cols as u64)) && n == (rows * cols) as u64,
            "{name} has shape {:?}, expected {cols} × {rows}",
            t.dims
        );
        let m = QMat {
            data: t.data,
            dtype: t.dtype,
            rows,
            cols,
        };
        ensure!(
            cols.is_multiple_of(t.dtype.block_size()) && t.data.len() >= rows * m.row_bytes(),
            "{name}: {:?} rows of {cols} do not fit its data",
            t.dtype
        );
        Ok(m)
    }

    /// A vector of `len` values, decoded.
    pub fn vec(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        let n: u64 = t.dims.iter().product();
        ensure!(
            n == len as u64,
            "{name} has shape {:?}, expected {len}",
            t.dims
        );
        dequantize(t.data, t.dtype, len)
    }
}
