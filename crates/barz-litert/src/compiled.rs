use crate::buffer::TensorBuffer;
use crate::error::{Error, Result, call};
use crate::model::Model;
use crate::options::{CpuOptions, GpuOptions};
use crate::weights::ExternalWeights;
use barz_litert_sys as sys;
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

/// How to compile a model.
#[derive(Debug, Clone)]
pub struct CompileOptions<'a> {
    pub accelerators: Accelerators,
    /// Where the model's external weights are, if it has any.
    pub external_weights: Option<&'a ExternalWeights>,
    /// Whether the model may name the Gated Delta Net operations (`gated_delta_update`,
    /// `gdn_tril_inv`), custom ones LiteRT keeps out of its library: with it they are
    /// registered, on the CPU (`nix/litert/barz_custom_ops.cc`).
    pub gated_delta_net: bool,
    pub cpu: CpuOptions,
    pub gpu: GpuOptions,
}

impl Default for CompileOptions<'_> {
    /// The CPU, no external weights, LiteRT's defaults for each accelerator.
    fn default() -> Self {
        CompileOptions {
            accelerators: Accelerators::CPU,
            external_weights: None,
            gated_delta_net: false,
            cpu: CpuOptions::default(),
            gpu: GpuOptions::default(),
        }
    }
}

/// A model compiled for its accelerators, ready to run. It owns the model, which LiteRT
/// reads from as long as the compiled model lives (fields drop in order: this one first).
#[derive(Debug)]
pub struct CompiledModel {
    raw: sys::LiteRtCompiledModel,
    model: Model,
}

impl CompiledModel {
    /// Compiles `model` to run on `accelerators`.
    pub fn new(model: Model, accelerators: Accelerators) -> Result<Self> {
        Self::with_options(
            model,
            &CompileOptions {
                accelerators,
                ..CompileOptions::default()
            },
        )
    }

    /// Compiles `model` to run on `accelerators`, reading its external weights (the groups
    /// its tensors name) from `weights`: LiteRT maps those sections of the file rather than
    /// copying them, and one section can serve several models.
    pub fn with_external_weights(model: Model, accelerators: Accelerators, weights: &ExternalWeights) -> Result<Self> {
        Self::with_options(
            model,
            &CompileOptions {
                accelerators,
                external_weights: Some(weights),
                gated_delta_net: false,
                ..CompileOptions::default()
            },
        )
    }

    /// Compiles `model` as `options` say.
    pub fn with_options(model: Model, options: &CompileOptions) -> Result<Self> {
        let CompileOptions {
            accelerators,
            external_weights,
            gated_delta_net,
            cpu,
            gpu,
        } = options;
        let (accelerators, external_weights) = (*accelerators, *external_weights);
        let mut options = ptr::null_mut();
        unsafe { call!(LiteRtCreateOptions(&mut options))? };
        // The options stay the caller's: destroyed whether or not compiling succeeds. A
        // weight file set on them passes to the compiled model, which closes it.
        let compiled = (|| {
            let mut raw = ptr::null_mut();
            unsafe {
                call!(LiteRtSetOptionsHardwareAccelerators(options, accelerators.0))?;
                if let Some(weights) = external_weights {
                    weights.set_on(options)?;
                }
                if *gated_delta_net {
                    call!(LiteRtBarzAddGatedDeltaNetOps(options))?;
                }
                cpu.add_to(options)?;
                gpu.add_to(options)?;
                call!(LiteRtCreateCompiledModel(model.env.raw(), model.raw, options, &mut raw))?;
            }
            Ok(raw)
        })();
        unsafe { sys::LiteRtDestroyOptions(options) };
        Ok(CompiledModel { raw: compiled?, model })
    }

    /// The model this was compiled from.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// A buffer for input `index` of `signature`, laid out as this compiled model needs it.
    pub fn input_buffer(&self, signature: usize, index: usize) -> Result<TensorBuffer> {
        self.buffer(signature, index, true)
    }

    /// A buffer for output `index` of `signature`, laid out as this compiled model needs it.
    pub fn output_buffer(&self, signature: usize, index: usize) -> Result<TensorBuffer> {
        self.buffer(signature, index, false)
    }

    /// A buffer for every input of `signature`, in order.
    pub fn input_buffers(&self, signature: usize) -> Result<Vec<TensorBuffer>> {
        let n = self.model.signature(signature)?.inputs.len();
        (0..n).map(|i| self.input_buffer(signature, i)).collect()
    }

    /// A buffer for every output of `signature`, in order.
    pub fn output_buffers(&self, signature: usize) -> Result<Vec<TensorBuffer>> {
        let n = self.model.signature(signature)?.outputs.len();
        (0..n).map(|i| self.output_buffer(signature, i)).collect()
    }

    /// Runs `signature`, reading `inputs` and writing `outputs`, each in the signature's order.
    pub fn run(&self, signature: usize, inputs: &[&TensorBuffer], outputs: &mut [&mut TensorBuffer]) -> Result<()> {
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

    /// Runs `signature` like [`CompiledModel::run`], but a buffer may be both an input and an
    /// output (a KV cache that the model reads and updates in place), which `run`'s borrows
    /// forbid, and an input may be `None`: no buffer, for a tensor the accelerator keeps
    /// itself (a GPU delegate's external tensors, bound through the outputs).
    ///
    /// # Safety
    ///
    /// No lock ([`TensorBuffer::read`], [`TensorBuffer::write`]) on any of these buffers may be
    /// alive during the call: the runtime writes the outputs.
    pub unsafe fn run_aliased(
        &self,
        signature: usize,
        inputs: &[Option<&TensorBuffer>],
        outputs: &[&TensorBuffer],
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
        let mut ins: Vec<_> = inputs.iter().map(|b| b.map_or(ptr::null_mut(), |b| b.raw)).collect();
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

    fn buffer(&self, signature: usize, index: usize, input: bool) -> Result<TensorBuffer> {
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
                self.model.env.raw(),
                &ty,
                requirements,
                &mut raw
            ))?;
        }
        Ok(TensorBuffer {
            raw,
            _env: self.model.env.clone(),
        })
    }
}

impl Drop for CompiledModel {
    fn drop(&mut self) {
        unsafe { sys::LiteRtDestroyCompiledModel(self.raw) }
    }
}
