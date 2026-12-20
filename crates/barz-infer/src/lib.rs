//! Pure inference, below any notion of text: load a model, see its signatures and tensors,
//! run it. Every runtime barz supports offers this, and models that are not language
//! models stop here.
//!
//! A [`Runtime`] loads a model onto a [`Device`] and returns a [`LoadedModel`], which
//! describes the model ([`ModelInfo`]) and runs its signatures on owned [`Tensor`]s.
//!
//! ```no_run
//! use barz_infer::{Device, Runtime, Tensor};
//! # fn main() -> barz_infer::Result<()> {
//! let runtime = barz_infer::litert::LiteRt::new()?;
//! let mut model = runtime.load("simple_model.tflite".as_ref(), Device::Gpu)?;
//! let a = Tensor::new(vec![2], vec![1.0f32, 2.0])?;
//! let b = Tensor::new(vec![2], vec![10.0f32, 20.0])?;
//! let out = model.run(0, &[a, b])?;
//! assert_eq!(out[0].as_slice::<f32>(), Some(&[11.0, 22.0][..]));
//! # Ok(()) }
//! ```
//!
//! This layer copies tensors in and out of the runtime's own buffers on every run. The
//! generation layer drives runtimes through a lower seam of its own (docs/design.md,
//! "Inference and generation") that keeps state such as the KV cache on the device.

mod error;
mod info;
mod tensor;

#[cfg(feature = "litert")]
pub mod litert;

pub use error::{Error, Result};
pub use info::{ModelInfo, SignatureInfo, TensorSpec};
pub use tensor::{DType, Tensor, TensorData, TensorElement};

use std::path::Path;

/// Where a model runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Device {
    /// The CPU only.
    Cpu,
    /// The GPU, with the CPU for what the GPU cannot run.
    Gpu,
}

/// Something that loads models: one per inference library barz runs on.
pub trait Runtime {
    /// The runtime's name, as errors and logs give it.
    fn name(&self) -> &'static str;

    /// Loads the model at `path` to run on `device`.
    fn load(&self, path: &Path, device: Device) -> Result<Box<dyn LoadedModel>>;
}

/// A model loaded by a runtime, ready to run.
pub trait LoadedModel {
    /// The model's signatures and their tensors.
    fn info(&self) -> &ModelInfo;

    /// Runs signature `signature` on `inputs`, in the signature's input order, and returns
    /// its outputs in the signature's output order.
    fn run(&mut self, signature: usize, inputs: &[Tensor]) -> Result<Vec<Tensor>>;

    /// Runs the signature named `key` on inputs given by name, in any order, and returns its
    /// outputs by name, in the signature's order.
    fn run_named(&mut self, key: &str, inputs: &[(&str, Tensor)]) -> Result<Vec<(String, Tensor)>> {
        let index = self.info().signature_index(key)?;
        let signature = &self.info().signatures[index];
        if inputs.len() != signature.inputs.len() {
            return Err(Error::Invalid(format!(
                "signature {key:?} takes {} inputs, given {}",
                signature.inputs.len(),
                inputs.len()
            )));
        }
        let ordered = signature
            .inputs
            .iter()
            .map(|spec| {
                inputs
                    .iter()
                    .find(|(name, _)| *name == spec.name)
                    .map(|(_, tensor)| tensor.clone())
                    .ok_or_else(|| Error::Invalid(format!("signature {key:?} needs input {:?}", spec.name)))
            })
            .collect::<Result<Vec<_>>>()?;
        let names: Vec<String> = signature.outputs.iter().map(|o| o.name.clone()).collect();
        Ok(names.into_iter().zip(self.run(index, &ordered)?).collect())
    }
}
