use crate::error::{Error, Result};
use crate::tensor::DType;

/// What a model offers: its signatures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub signatures: Vec<SignatureInfo>,
}

/// An entry point of a model, with its inputs and outputs in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignatureInfo {
    pub key: String,
    pub inputs: Vec<TensorSpec>,
    pub outputs: Vec<TensorSpec>,
}

/// A signature's input or output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    /// The element type, or `None` for one barz cannot carry yet (int4, strings, …),
    /// described in `runtime_type`.
    pub dtype: Option<DType>,
    /// The runtime's own name for the element type.
    pub runtime_type: String,
    /// Each dimension, `None` where it is dynamic.
    pub shape: Vec<Option<usize>>,
}

impl ModelInfo {
    /// The index of the signature named `key`.
    pub fn signature_index(&self, key: &str) -> Result<usize> {
        self.signatures
            .iter()
            .position(|s| s.key == key)
            .ok_or_else(|| Error::Invalid(format!("the model has no signature {key:?}")))
    }

    /// The signature at `index`.
    pub fn signature(&self, index: usize) -> Result<&SignatureInfo> {
        self.signatures
            .get(index)
            .ok_or_else(|| Error::Invalid(format!("signature {index} of a model with {}", self.signatures.len())))
    }
}
