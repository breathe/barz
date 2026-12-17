//! The LiteRT runtime: `.tflite` models, on the CPU (XNNPACK) or the GPU (Metal on macOS).

use crate::error::{Error, Result};
use crate::info::{ModelInfo, SignatureInfo, TensorSpec};
use crate::tensor::{DType, Tensor, TensorData};
use crate::{Device, LoadedModel, Runtime};
use barz_litert as lrt;
use std::collections::HashMap;
use std::path::Path;

/// LiteRT, with one environment shared by every model it loads.
#[derive(Debug, Clone)]
pub struct LiteRt {
    env: lrt::Environment,
}

impl LiteRt {
    /// LiteRT with the accelerators the flake installs beside it.
    pub fn new() -> Result<Self> {
        Ok(LiteRt {
            env: lrt::Environment::new().map_err(runtime_error)?,
        })
    }

    /// LiteRT on an environment the caller made (an application's own accelerator directory).
    pub fn with_environment(env: lrt::Environment) -> Self {
        LiteRt { env }
    }

    /// Loads the model at `path` compiled as `options` say: for what [`Runtime::load`]'s
    /// device alone does not say, such as the GPU's precision. LiteRT's default on Metal is
    /// half precision, which a model whose outputs are compared or thresholded may not bear.
    pub fn load_with(&self, path: &Path, options: &lrt::CompileOptions) -> Result<Box<dyn LoadedModel>> {
        let model = lrt::Model::from_file(&self.env, path).map_err(runtime_error)?;
        let info = ModelInfo {
            signatures: model
                .signatures()
                .map_err(runtime_error)?
                .into_iter()
                .map(signature_info)
                .collect(),
        };
        let compiled = lrt::CompiledModel::with_options(model, options).map_err(runtime_error)?;
        Ok(Box::new(LiteRtModel {
            compiled,
            info,
            buffers: HashMap::new(),
        }))
    }
}

impl Runtime for LiteRt {
    fn name(&self) -> &'static str {
        "litert"
    }

    fn load(&self, path: &Path, device: Device) -> Result<Box<dyn LoadedModel>> {
        let accelerators = match device {
            Device::Cpu => lrt::Accelerators::CPU,
            Device::Gpu => lrt::Accelerators::GPU | lrt::Accelerators::CPU,
        };
        self.load_with(
            path,
            &lrt::CompileOptions {
                accelerators,
                ..Default::default()
            },
        )
    }
}

/// A compiled model, with the buffers of each signature it has run, made once and reused.
#[derive(Debug)]
struct LiteRtModel {
    // Each signature's input and output buffers, made on its first run.
    buffers: HashMap<usize, (Vec<lrt::TensorBuffer>, Vec<lrt::TensorBuffer>)>,
    compiled: lrt::CompiledModel,
    info: ModelInfo,
}

impl LoadedModel for LiteRtModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn run(&mut self, signature: usize, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let sig = self.info.signature(signature)?;
        if inputs.len() != sig.inputs.len() {
            return Err(Error::Invalid(format!(
                "signature {:?} takes {} inputs, given {}",
                sig.key,
                sig.inputs.len(),
                inputs.len()
            )));
        }
        for (spec, tensor) in sig.inputs.iter().zip(inputs) {
            check_input(&sig.key, spec, tensor)?;
        }

        if !self.buffers.contains_key(&signature) {
            let ins = self.compiled.input_buffers(signature).map_err(runtime_error)?;
            let outs = self.compiled.output_buffers(signature).map_err(runtime_error)?;
            self.buffers.insert(signature, (ins, outs));
        }
        let (ins, outs) = self.buffers.get_mut(&signature).expect("made above");

        for (buffer, tensor) in ins.iter_mut().zip(inputs) {
            write(buffer, tensor.data())?;
        }
        let ins: Vec<&lrt::TensorBuffer> = ins.iter().collect();
        let mut outs_mut: Vec<&mut lrt::TensorBuffer> = outs.iter_mut().collect();
        self.compiled
            .run(signature, &ins, &mut outs_mut)
            .map_err(runtime_error)?;
        outs.iter().map(read).collect()
    }
}

fn check_input(key: &str, spec: &TensorSpec, tensor: &Tensor) -> Result<()> {
    if spec.dtype != Some(tensor.dtype()) {
        return Err(Error::Invalid(format!(
            "input {:?} of {key:?} is {}, given {:?}",
            spec.name,
            spec.runtime_type,
            tensor.dtype()
        )));
    }
    let fits = spec.shape.len() == tensor.shape().len()
        && spec
            .shape
            .iter()
            .zip(tensor.shape())
            .all(|(want, &got)| *want == Some(got));
    if !fits {
        let dynamic = spec.shape.iter().any(Option::is_none);
        return Err(Error::Invalid(format!(
            "input {:?} of {key:?} has shape {:?}, given {:?}{}",
            spec.name,
            spec.shape,
            tensor.shape(),
            if dynamic {
                " (resizing dynamic inputs is not supported yet)"
            } else {
                ""
            }
        )));
    }
    Ok(())
}

/// Copies a tensor into a buffer whose type `check_input` already matched.
fn write(buffer: &mut lrt::TensorBuffer, data: &TensorData) -> Result<()> {
    fn copy<T: Copy, E: lrt::Element>(buffer: &mut lrt::TensorBuffer, values: &[T], f: impl Fn(T) -> E) -> Result<()> {
        let mut lock = buffer.write::<E>().map_err(runtime_error)?;
        for (slot, &value) in lock.iter_mut().zip(values) {
            *slot = f(value);
        }
        Ok(())
    }
    fn id<T>(x: T) -> T {
        x
    }
    match data {
        TensorData::F16(v) => copy(buffer, v, lrt::F16),
        TensorData::BF16(v) => copy(buffer, v, lrt::BF16),
        TensorData::F32(v) => copy(buffer, v, id),
        TensorData::F64(v) => copy(buffer, v, id),
        TensorData::I8(v) => copy(buffer, v, id),
        TensorData::I16(v) => copy(buffer, v, id),
        TensorData::I32(v) => copy(buffer, v, id),
        TensorData::I64(v) => copy(buffer, v, id),
        TensorData::U8(v) => copy(buffer, v, id),
        TensorData::U16(v) => copy(buffer, v, id),
        TensorData::U32(v) => copy(buffer, v, id),
        TensorData::U64(v) => copy(buffer, v, id),
    }
}

/// Reads a whole output buffer into a tensor of its own type and shape.
fn read(buffer: &lrt::TensorBuffer) -> Result<Tensor> {
    fn all<E: lrt::Element, T>(buffer: &lrt::TensorBuffer, f: impl Fn(E) -> T) -> Result<Vec<T>> {
        let lock = buffer.read::<E>().map_err(runtime_error)?;
        Ok(lock.iter().map(|&e| f(e)).collect())
    }
    fn id<T>(x: T) -> T {
        x
    }
    let ty = buffer.tensor_type().map_err(runtime_error)?;
    let shape = ty
        .dims
        .iter()
        .map(|&d| usize::try_from(d))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| Error::Invalid(format!("an output of dynamic shape {:?}", ty.dims)))?;
    use lrt::ElementType as E;
    let data = match ty.element {
        E::Float16 => TensorData::F16(all(buffer, |h: lrt::F16| h.0)?),
        E::BFloat16 => TensorData::BF16(all(buffer, |h: lrt::BF16| h.0)?),
        E::Float32 => TensorData::F32(all(buffer, id::<f32>)?),
        E::Float64 => TensorData::F64(all(buffer, id::<f64>)?),
        E::Int8 => TensorData::I8(all(buffer, id::<i8>)?),
        E::Int16 => TensorData::I16(all(buffer, id::<i16>)?),
        E::Int32 => TensorData::I32(all(buffer, id::<i32>)?),
        E::Int64 => TensorData::I64(all(buffer, id::<i64>)?),
        E::UInt8 => TensorData::U8(all(buffer, id::<u8>)?),
        E::UInt16 => TensorData::U16(all(buffer, id::<u16>)?),
        E::UInt32 => TensorData::U32(all(buffer, id::<u32>)?),
        E::UInt64 => TensorData::U64(all(buffer, id::<u64>)?),
        other => {
            return Err(Error::Invalid(format!(
                "an output of type {other:?}, which barz cannot carry yet"
            )));
        }
    };
    Tensor::from_data(shape, data)
}

fn signature_info(sig: lrt::Signature) -> SignatureInfo {
    let spec = |t: lrt::TensorInfo| TensorSpec {
        dtype: dtype(t.ty.element),
        runtime_type: format!("{:?}", t.ty.element),
        shape: t.ty.dims.iter().map(|&d| usize::try_from(d).ok()).collect(),
        name: t.name,
    };
    SignatureInfo {
        key: sig.key,
        inputs: sig.inputs.into_iter().map(spec).collect(),
        outputs: sig.outputs.into_iter().map(spec).collect(),
    }
}

fn dtype(element: lrt::ElementType) -> Option<DType> {
    use lrt::ElementType as E;
    Some(match element {
        E::Float16 => DType::F16,
        E::BFloat16 => DType::BF16,
        E::Float32 => DType::F32,
        E::Float64 => DType::F64,
        E::Int8 => DType::I8,
        E::Int16 => DType::I16,
        E::Int32 => DType::I32,
        E::Int64 => DType::I64,
        E::UInt8 => DType::U8,
        E::UInt16 => DType::U16,
        E::UInt32 => DType::U32,
        E::UInt64 => DType::U64,
        _ => return None,
    })
}

fn runtime_error(e: lrt::Error) -> Error {
    Error::Runtime {
        runtime: "litert",
        source: Box::new(e),
    }
}
