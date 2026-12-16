use crate::environment::Environment;
use crate::error::{Error, Result, call};
use crate::types::TensorType;
use barz_litert_sys as sys;
use std::ffi::{CStr, CString};
use std::ops::Range;
use std::path::Path;
use std::ptr;
use std::sync::Arc;

/// A model loaded into an environment, not yet compiled for an accelerator. It keeps its
/// environment alive; compiling it hands it to the [`CompiledModel`](crate::CompiledModel).
#[derive(Debug)]
pub struct Model {
    pub(crate) raw: sys::LiteRtModel,
    // What holds the bytes LiteRT reads from, for a model made from memory: kept alive with
    // the model.
    _bytes: Option<Box<dyn std::any::Any>>,
    pub(crate) env: Environment,
}

/// One of a model's signatures: an entry point, with named inputs and outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signature {
    pub key: String,
    pub inputs: Vec<TensorInfo>,
    pub outputs: Vec<TensorInfo>,
}

/// A signature's input or output tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub ty: TensorType,
}

impl Model {
    /// Loads a model from a `.tflite` file.
    pub fn from_file(env: &Environment, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let c_path = CString::new(path.as_os_str().as_encoded_bytes())
            .map_err(|_| Error::Invalid(format!("model path {} holds a NUL byte", path.display())))?;
        let mut raw = ptr::null_mut();
        unsafe { call!(LiteRtCreateModelFromFile(env.raw(), c_path.as_ptr(), &mut raw))? };
        Ok(Model {
            raw,
            _bytes: None,
            env: env.clone(),
        })
    }

    /// Loads a model from its bytes, which the model keeps.
    pub fn from_bytes(env: &Environment, bytes: Vec<u8>) -> Result<Self> {
        let mut raw = ptr::null_mut();
        unsafe {
            call!(LiteRtCreateModelFromBuffer(
                env.raw(),
                bytes.as_ptr().cast(),
                bytes.len(),
                &mut raw
            ))?
        };
        Ok(Model {
            raw,
            _bytes: Some(Box::new(bytes)),
            env: env.clone(),
        })
    }

    /// Loads a model from `range` of bytes that `owner` holds, without copying them: a
    /// section of a memory-mapped LiteRT-LM bundle, say. The model keeps `owner` alive; what
    /// `owner.as_ref()` returns must stay at the same place, unchanged, while it lives (as a
    /// memory map of a file nobody writes to does).
    pub fn from_shared<O: AsRef<[u8]> + 'static>(
        env: &Environment,
        owner: Arc<O>,
        range: Range<usize>,
    ) -> Result<Self> {
        let bytes = (*owner)
            .as_ref()
            .get(range.clone())
            .ok_or_else(|| Error::Invalid(format!("model bytes {range:?} of {}", (*owner).as_ref().len())))?;
        let mut raw = ptr::null_mut();
        unsafe {
            call!(LiteRtCreateModelFromBuffer(
                env.raw(),
                bytes.as_ptr().cast(),
                bytes.len(),
                &mut raw
            ))?
        };
        Ok(Model {
            raw,
            _bytes: Some(Box::new(owner)),
            env: env.clone(),
        })
    }

    /// The number of signatures.
    pub fn signature_count(&self) -> Result<usize> {
        let mut n = 0;
        unsafe { call!(LiteRtGetNumModelSignatures(self.raw, &mut n))? };
        Ok(n)
    }

    /// The signature at `index`, with its inputs and outputs.
    pub fn signature(&self, index: usize) -> Result<Signature> {
        let raw = self.raw_signature(index)?;
        let mut key = ptr::null();
        let (mut n_in, mut n_out) = (0, 0);
        unsafe {
            call!(LiteRtGetSignatureKey(raw, &mut key))?;
            call!(LiteRtGetNumSignatureInputs(raw, &mut n_in))?;
            call!(LiteRtGetNumSignatureOutputs(raw, &mut n_out))?;
        }
        let inputs = (0..n_in).map(|i| tensor_info(raw, i, true)).collect::<Result<_>>()?;
        let outputs = (0..n_out).map(|i| tensor_info(raw, i, false)).collect::<Result<_>>()?;
        Ok(Signature {
            key: unsafe { string(key) },
            inputs,
            outputs,
        })
    }

    /// Every signature, in order.
    pub fn signatures(&self) -> Result<Vec<Signature>> {
        (0..self.signature_count()?).map(|i| self.signature(i)).collect()
    }

    /// The index of the signature named `key`.
    pub fn signature_index(&self, key: &str) -> Result<usize> {
        for index in 0..self.signature_count()? {
            let mut name = ptr::null();
            unsafe { call!(LiteRtGetSignatureKey(self.raw_signature(index)?, &mut name))? };
            if unsafe { CStr::from_ptr(name) }.to_bytes() == key.as_bytes() {
                return Ok(index);
            }
        }
        Err(Error::Invalid(format!("the model has no signature {key:?}")))
    }

    /// The raw type of a signature's input or output, as buffers are made for it.
    pub(crate) fn raw_tensor_type(
        &self,
        signature: usize,
        index: usize,
        input: bool,
    ) -> Result<sys::LiteRtRankedTensorType> {
        raw_tensor_type(self.raw_signature(signature)?, index, input)
    }

    fn raw_signature(&self, index: usize) -> Result<sys::LiteRtSignature> {
        let count = self.signature_count()?;
        if index >= count {
            return Err(Error::Invalid(format!("signature {index} of a model with {count}")));
        }
        let mut raw = ptr::null_mut();
        unsafe { call!(LiteRtGetModelSignature(self.raw, index, &mut raw))? };
        Ok(raw)
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { sys::LiteRtDestroyModel(self.raw) }
    }
}

fn raw_tensor_type(signature: sys::LiteRtSignature, index: usize, input: bool) -> Result<sys::LiteRtRankedTensorType> {
    let count = unsafe {
        let mut n = 0;
        if input {
            call!(LiteRtGetNumSignatureInputs(signature, &mut n))?;
        } else {
            call!(LiteRtGetNumSignatureOutputs(signature, &mut n))?;
        }
        n
    };
    if index >= count {
        let side = if input { "input" } else { "output" };
        return Err(Error::Invalid(format!("{side} {index} of a signature with {count}")));
    }
    let mut tensor = ptr::null_mut();
    let mut ty = unsafe { std::mem::zeroed::<sys::LiteRtRankedTensorType>() };
    unsafe {
        if input {
            call!(LiteRtGetSignatureInputTensorByIndex(signature, index, &mut tensor))?;
        } else {
            call!(LiteRtGetSignatureOutputTensorByIndex(signature, index, &mut tensor))?;
        }
        call!(LiteRtGetRankedTensorType(tensor, &mut ty))?;
    }
    Ok(ty)
}

fn tensor_info(signature: sys::LiteRtSignature, index: usize, input: bool) -> Result<TensorInfo> {
    let mut name = ptr::null();
    unsafe {
        if input {
            call!(LiteRtGetSignatureInputName(signature, index, &mut name))?;
        } else {
            call!(LiteRtGetSignatureOutputName(signature, index, &mut name))?;
        }
    }
    let ty = TensorType::from_raw(&raw_tensor_type(signature, index, input)?);
    Ok(TensorInfo {
        name: unsafe { string(name) },
        ty,
    })
}

/// Copies a C string LiteRT owns; null reads as empty.
unsafe fn string(s: *const std::ffi::c_char) -> String {
    if s.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    }
}
