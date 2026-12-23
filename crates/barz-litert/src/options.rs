//! Options for an accelerator, which LiteRT takes as "opaque options": each accelerator's
//! own object, serialized and added to the compile options.

use crate::error::{Error, Result, call};
use barz_litert_sys as sys;
use std::ffi::{CString, c_char, c_void};
use std::ops::BitOr;
use std::ptr;

/// Flags for XNNPACK, the CPU's kernels (TFLite's `TFLITE_XNNPACK_DELEGATE_FLAG_*`, from
/// `tflite/delegates/xnnpack/xnnpack_delegate.h`, which LiteRT does not install). Setting
/// them replaces the defaults, so a set starts from [`XnnpackFlags::DEFAULT`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct XnnpackFlags(pub u32);

impl XnnpackFlags {
    /// Signed 8-bit quantized operators.
    pub const QS8: Self = Self(0x1);
    /// Unsigned 8-bit quantized operators.
    pub const QU8: Self = Self(0x2);
    /// Only kernels that give the same numbers as every other kernel the same model could
    /// run, at some cost in speed. Without it XNNPACK may pick, say, one kernel for one row
    /// and another for many, so a model's prefill and its decode disagree.
    pub const SLOW_CONSISTENT_ARITHMETIC: Self = Self(0x200);
    /// No dynamically quantized operators: activations stay float instead of being quantized
    /// to int8 on the fly for operators with int8 weights. Slower, and more accurate.
    pub const DISABLE_DYNAMICALLY_QUANTIZED_OPS: Self = Self(0x800);
    /// LiteRT's defaults as the flake builds it: TFLite's CMake defines
    /// `XNNPACK_DELEGATE_ENABLE_QS8` and `_QU8` (`tflite/CMakeLists.txt`), which
    /// `TfLiteXNNPackDelegateOptionsDefault` turns into these.
    pub const DEFAULT: Self = Self(Self::QS8.0 | Self::QU8.0);
}

impl BitOr for XnnpackFlags {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// How a model runs on the CPU. `None` leaves LiteRT's default.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CpuOptions {
    pub xnnpack_flags: Option<XnnpackFlags>,
    pub num_threads: Option<u32>,
    /// A file for XNNPACK's packed weights: XNNPACK repacks a model's weights into its own
    /// layout, and with a cache file it does so once, writes them there and maps them, so
    /// every signature of the model (and every later run) shares one copy. Without one, each
    /// signature it runs holds its own.
    pub xnnpack_weight_cache: Option<std::path::PathBuf>,
}

impl CpuOptions {
    /// Adds these to `options`, as the opaque options LiteRT's CPU accelerator reads.
    pub(crate) unsafe fn add_to(&self, options: sys::LiteRtOptions) -> Result<()> {
        if *self == CpuOptions::default() {
            return Ok(());
        }
        let cache = self
            .xnnpack_weight_cache
            .as_ref()
            .map(|p| CString::new(p.as_os_str().as_encoded_bytes()))
            .transpose()
            .map_err(|_| Error::Invalid("the XNNPACK weight cache path holds a NUL byte".into()))?;
        let mut cpu = ptr::null_mut();
        unsafe { call!(LrtCreateCpuOptions(&mut cpu))? };
        // Serialized into the opaque options' payload; the object is ours to destroy.
        let added = (|| unsafe {
            if let Some(flags) = self.xnnpack_flags {
                call!(LrtSetCpuOptionsXNNPackFlags(cpu, flags.0))?;
            }
            if let Some(n) = self.num_threads {
                call!(LrtSetCpuOptionsNumThread(cpu, n as i32))?;
            }
            if let Some(path) = &cache {
                call!(LrtSetCpuOptionsXnnPackWeightCachePath(cpu, path.as_ptr()))?;
            }
            let (mut identifier, mut payload, mut deleter) = (ptr::null(), ptr::null_mut(), None);
            call!(LrtGetOpaqueCpuOptionsData(
                cpu,
                &mut identifier,
                &mut payload,
                &mut deleter
            ))?;
            add_opaque(options, identifier, payload, deleter)
        })();
        unsafe { sys::LrtDestroyCpuOptions(cpu) };
        added
    }
}

/// The precision a GPU computes in (LiteRT's `LiteRtDelegatePrecision`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuPrecision {
    Fp16 = 1,
    Fp32 = 2,
    /// fp16 values, accumulated in fp32.
    Fp16WithFp32Accumulation = 3,
}

/// How a model runs on the GPU. `None`, or an empty list, leaves LiteRT's default.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GpuOptions {
    pub precision: Option<GpuPrecision>,
    /// Tensors, by name prefix, that live in buffers the caller binds on each run rather than
    /// in the delegate's own storage: state that several signatures share, as a KV cache.
    pub external_tensor_patterns: Vec<String>,
    /// Tensors, by name prefix, kept as buffers (not textures) on the GPU.
    pub buffer_storage_tensor_patterns: Vec<String>,
    /// Whether signatures of one model share their constant tensors (the weights) rather
    /// than each holding a copy.
    pub constant_tensors_sharing: Option<bool>,
    /// Whether infinities are capped to the largest finite float.
    pub infinite_float_capping: Option<bool>,
    /// Whether mapped (external) weights are converted to the GPU's layout on the GPU. The
    /// delegate accepts mapped weights only with it.
    pub convert_weights_on_gpu: Option<bool>,
    /// Whether large fully connected and convolution operators over 8- or 4-bit weights round
    /// their input to 8 bits as they run, by each position's own range, to multiply integers:
    /// faster, and less exact. LiteRT's default is not to.
    pub allow_src_quantized_fc_conv_ops: Option<bool>,
    pub prefer_texture_weights: Option<bool>,
    pub use_metal_argument_buffers: Option<bool>,
    /// A hint that one delegate runs the whole model.
    pub hint_fully_delegated_to_single_delegate: Option<bool>,
    /// A folder the delegate keeps its own form of the model in, under `model_cache_key`:
    /// its compiled programs, and for a model whose weights it converts (Qwen4's, 18 GB of
    /// them) the converted weights, written at the first load and mapped at the next. A
    /// model that needs it does not load on the GPU without both.
    pub serialization_dir: Option<std::path::PathBuf>,
    /// What names a model's entries in `serialization_dir`: of the model and of nothing
    /// else, since the delegate reads back whatever it finds under it.
    pub model_cache_key: Option<String>,
}

impl GpuOptions {
    /// Adds these to `options`, as the opaque options LiteRT's GPU accelerator reads.
    pub(crate) unsafe fn add_to(&self, options: sys::LiteRtOptions) -> Result<()> {
        if *self == GpuOptions::default() {
            return Ok(());
        }
        let cstrings = |patterns: &[String]| {
            patterns
                .iter()
                .map(|p| CString::new(p.as_str()))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|_| Error::Invalid("a GPU tensor pattern holds a NUL byte".into()))
        };
        let (external, buffer_storage) = (
            cstrings(&self.external_tensor_patterns)?,
            cstrings(&self.buffer_storage_tensor_patterns)?,
        );
        let nul = |_| Error::Invalid("a GPU cache's folder or key holds a NUL byte".into());
        let serialization_dir = self
            .serialization_dir
            .as_ref()
            .map(|dir| CString::new(dir.as_os_str().as_encoded_bytes()))
            .transpose()
            .map_err(nul)?;
        let model_cache_key = self
            .model_cache_key
            .as_ref()
            .map(|key| CString::new(key.as_str()))
            .transpose()
            .map_err(nul)?;
        let mut gpu = ptr::null_mut();
        unsafe { call!(LrtCreateGpuOptions(&mut gpu))? };
        // Serialized into the opaque options' payload; the object is ours to destroy.
        let added = (|| unsafe {
            if let Some(p) = self.precision {
                call!(LrtSetGpuAcceleratorCompilationOptionsPrecision(gpu, p as _))?;
            }
            if !external.is_empty() {
                // Only the tensors the patterns name are external, not every input.
                call!(LrtSetGpuOptionsExternalTensorsMode(gpu, false))?;
            }
            for p in &external {
                call!(LrtAddGpuOptionsExternalTensorPattern(gpu, p.as_ptr()))?;
            }
            for p in &buffer_storage {
                call!(LrtAddGpuOptionsBufferStorageTensorPattern(gpu, p.as_ptr()))?;
            }
            macro_rules! set {
                ($field:ident, $f:ident) => {
                    if let Some(value) = self.$field {
                        call!($f(gpu, value))?;
                    }
                };
            }
            set!(constant_tensors_sharing, LrtSetGpuOptionsConstantTensorsSharing);
            set!(infinite_float_capping, LrtSetGpuOptionsInfiniteFloatCapping);
            set!(
                convert_weights_on_gpu,
                LrtSetGpuAcceleratorRuntimeOptionsConvertWeightsOnGpu
            );
            set!(
                allow_src_quantized_fc_conv_ops,
                LrtSetGpuAcceleratorCompilationOptionsAllowSrcQuantizedFcConvOps
            );
            set!(
                prefer_texture_weights,
                LrtSetGpuAcceleratorCompilationOptionsPreferTextureWeights
            );
            set!(use_metal_argument_buffers, LrtSetGpuOptionsUseMetalArgumentBuffers);
            set!(
                hint_fully_delegated_to_single_delegate,
                LrtSetGpuOptionsHintFullyDelegatedToSingleDelegate
            );
            if let Some(dir) = &serialization_dir {
                call!(LrtSetGpuAcceleratorCompilationOptionsSerializationDir(
                    gpu,
                    dir.as_ptr()
                ))?;
            }
            if let Some(key) = &model_cache_key {
                call!(LrtSetGpuAcceleratorCompilationOptionsModelCacheKey(gpu, key.as_ptr()))?;
            }
            let (mut identifier, mut payload, mut deleter) = (ptr::null(), ptr::null_mut(), None);
            call!(LrtGetOpaqueGpuOptionsData(
                gpu,
                &mut identifier,
                &mut payload,
                &mut deleter
            ))?;
            add_opaque(options, identifier, payload, deleter)
        })();
        unsafe { sys::LrtDestroyGpuOptions(gpu) };
        added
    }
}

/// Wraps one accelerator's serialized options as opaque options and adds them to `options`,
/// which then owns them. The payload is freed here if wrapping it fails.
unsafe fn add_opaque(
    options: sys::LiteRtOptions,
    identifier: *const c_char,
    payload: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut c_void)>,
) -> Result<()> {
    let mut opaque = ptr::null_mut();
    unsafe {
        if let Err(e) = call!(LiteRtCreateOpaqueOptions(identifier, payload, deleter, &mut opaque)) {
            if let Some(delete) = deleter {
                delete(payload);
            }
            return Err(e);
        }
        // Owned by `options` once added; ours until then.
        call!(LiteRtAddOpaqueOptions(options, opaque)).inspect_err(|_| sys::LiteRtDestroyOpaqueOptions(opaque))
    }
}
