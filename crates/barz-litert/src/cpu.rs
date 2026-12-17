use crate::error::{Result, call};
use barz_litert_sys as sys;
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuOptions {
    pub xnnpack_flags: Option<XnnpackFlags>,
    pub num_threads: Option<u32>,
}

impl CpuOptions {
    /// Adds these to `options`, as the opaque options LiteRT's CPU accelerator reads.
    pub(crate) unsafe fn add_to(&self, options: sys::LiteRtOptions) -> Result<()> {
        if *self == CpuOptions::default() {
            return Ok(());
        }
        let mut cpu = ptr::null_mut();
        unsafe { call!(LrtCreateCpuOptions(&mut cpu))? };
        // The CPU options are serialized into the opaque options' payload, which `options`
        // then owns; the CPU options object is ours to destroy either way.
        let added = (|| unsafe {
            if let Some(flags) = self.xnnpack_flags {
                call!(LrtSetCpuOptionsXNNPackFlags(cpu, flags.0))?;
            }
            if let Some(n) = self.num_threads {
                call!(LrtSetCpuOptionsNumThread(cpu, n as i32))?;
            }
            let (mut identifier, mut payload, mut deleter) = (ptr::null(), ptr::null_mut(), None);
            call!(LrtGetOpaqueCpuOptionsData(
                cpu,
                &mut identifier,
                &mut payload,
                &mut deleter
            ))?;
            let mut opaque = ptr::null_mut();
            if let Err(e) = call!(LiteRtCreateOpaqueOptions(identifier, payload, deleter, &mut opaque)) {
                if let Some(delete) = deleter {
                    delete(payload);
                }
                return Err(e);
            }
            // Owned by `options` once added; ours until then.
            call!(LiteRtAddOpaqueOptions(options, opaque)).inspect_err(|_| sys::LiteRtDestroyOpaqueOptions(opaque))
        })();
        unsafe { sys::LrtDestroyCpuOptions(cpu) };
        added
    }
}
