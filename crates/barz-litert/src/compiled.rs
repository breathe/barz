use crate::buffer::TensorBuffer;
use crate::environment::Environment;
use crate::error::{Error, Result, call};
use crate::model::Model;
use barz_litert_sys as sys;
use std::marker::PhantomData;
use std::ops::BitOr;
use std::ptr;

/// The hardware a compiled model may run on. Combine with `|`; LiteRT picks among them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Accelerators(sys::LiteRtHwAcceleratorSet);

impl Accelerators {
    pub const CPU: Self = Self(sys::LiteRtHwAccelerators::kLiteRtHwAcceleratorCpu);
    pub const GPU: Self = Self(sys::LiteRtHwAccelerators::kLiteRtHwAcceleratorGpu);
    pub const NPU: Self = Self(sys::LiteRtHwAccelerators::kLiteRtHwAcceleratorNpu);
}

impl BitOr for Accelerators {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// A model compiled for its accelerators, ready to run.
#[derive(Debug)]
pub struct CompiledModel<'a> {
    raw: sys::LiteRtCompiledModel,
    env: &'a Environment,
    model: &'a Model<'a>,
}

impl<'a> CompiledModel<'a> {
    /// Compiles `model` to run on `accelerators`.
    pub fn new(env: &'a Environment, model: &'a Model<'a>, accelerators: Accelerators) -> Result<Self> {
        let mut options = ptr::null_mut();
        unsafe { call!(LiteRtCreateOptions(&mut options))? };
        // The options stay the caller's: destroyed whether or not compiling succeeds.
        let compiled = (|| {
            let mut raw = ptr::null_mut();
            unsafe {
                call!(LiteRtSetOptionsHardwareAccelerators(options, accelerators.0))?;
                call!(LiteRtCreateCompiledModel(env.raw, model.raw, options, &mut raw))?;
            }
            Ok(raw)
        })();
        unsafe { sys::LiteRtDestroyOptions(options) };
        Ok(CompiledModel {
            raw: compiled?,
            env,
            model,
        })
    }

    /// The model this was compiled from.
    pub fn model(&self) -> &'a Model<'a> {
        self.model
    }

    /// A buffer for input `index` of `signature`, laid out as this compiled model needs it.
    pub fn input_buffer(&self, signature: usize, index: usize) -> Result<TensorBuffer<'a>> {
        self.buffer(signature, index, true)
    }

    /// A buffer for output `index` of `signature`, laid out as this compiled model needs it.
    pub fn output_buffer(&self, signature: usize, index: usize) -> Result<TensorBuffer<'a>> {
        self.buffer(signature, index, false)
    }

    /// A buffer for every input of `signature`, in order.
    pub fn input_buffers(&self, signature: usize) -> Result<Vec<TensorBuffer<'a>>> {
        let n = self.model.signature(signature)?.inputs.len();
        (0..n).map(|i| self.input_buffer(signature, i)).collect()
    }

    /// A buffer for every output of `signature`, in order.
    pub fn output_buffers(&self, signature: usize) -> Result<Vec<TensorBuffer<'a>>> {
        let n = self.model.signature(signature)?.outputs.len();
        (0..n).map(|i| self.output_buffer(signature, i)).collect()
    }

    /// Runs `signature`, reading `inputs` and writing `outputs`, each in the signature's order.
    pub fn run(
        &self,
        signature: usize,
        inputs: &[&TensorBuffer<'_>],
        outputs: &mut [&mut TensorBuffer<'_>],
    ) -> Result<()> {
        let sig = self.model.signature(signature)?;
        if inputs.len() != sig.inputs.len() || outputs.len() != sig.outputs.len() {
            return Err(Error::Invalid(format!(
                "signature {:?} takes {} inputs and {} outputs, given {} and {}",
                sig.key,
                sig.inputs.len(),
                sig.outputs.len(),
                inputs.len(),
                outputs.len()
            )));
        }
        let mut ins: Vec<_> = inputs.iter().map(|b| b.raw).collect();
        let mut outs: Vec<_> = outputs.iter().map(|b| b.raw).collect();
        unsafe {
            call!(LiteRtRunCompiledModel(
                self.raw,
                signature,
                ins.len(),
                ins.as_mut_ptr(),
                outs.len(),
                outs.as_mut_ptr(),
            ))
        }
    }

    fn buffer(&self, signature: usize, index: usize, input: bool) -> Result<TensorBuffer<'a>> {
        let ty = self.model.raw_tensor_type(signature, index, input)?;
        // The requirements stay the compiled model's.
        let mut requirements = ptr::null_mut();
        let mut raw = ptr::null_mut();
        unsafe {
            if input {
                call!(LiteRtGetCompiledModelInputBufferRequirements(
                    self.raw,
                    signature,
                    index,
                    &mut requirements
                ))?;
            } else {
                call!(LiteRtGetCompiledModelOutputBufferRequirements(
                    self.raw,
                    signature,
                    index,
                    &mut requirements
                ))?;
            }
            call!(LiteRtCreateManagedTensorBufferFromRequirements(
                self.env.raw,
                &ty,
                requirements,
                &mut raw
            ))?;
        }
        Ok(TensorBuffer { raw, _env: PhantomData })
    }
}

impl Drop for CompiledModel<'_> {
    fn drop(&mut self) {
        unsafe { sys::LiteRtDestroyCompiledModel(self.raw) }
    }
}
