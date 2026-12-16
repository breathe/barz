use crate::error::{Error, Result, call};
use barz_litert_sys as sys;
use std::ffi::CString;
use std::path::Path;
use std::ptr;
use std::rc::Rc;

/// LiteRT's runtime environment: the accelerators it registered and the state they share.
///
/// A handle: clones share one environment, and every model, compiled model and buffer made
/// in it holds one, so the environment outlives them all.
#[derive(Debug, Clone)]
pub struct Environment(Rc<Inner>);

#[derive(Debug)]
struct Inner {
    raw: sys::LiteRtEnvironment,
    // Kept for the environment's life, in case LiteRT holds on to the pointer.
    _runtime_library_dir: CString,
}

impl Environment {
    /// An environment whose accelerators are those beside the libLiteRt barz was linked
    /// against, where the flake installs them.
    pub fn new() -> Result<Self> {
        Self::with_runtime_library_dir(sys::LITERT_LIB_DIR)
    }

    /// An environment that loads its accelerators (the GPU's, on macOS
    /// `libLiteRtMetalAccelerator.dylib`) from `dir`, as an application that ships LiteRT
    /// in its own layout needs. Without a directory LiteRT finds them only by the calling
    /// binary's library search path.
    pub fn with_runtime_library_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let c_dir = CString::new(dir.as_os_str().as_encoded_bytes())
            .map_err(|_| Error::Invalid(format!("runtime library directory {} holds a NUL byte", dir.display())))?;
        let option = sys::LiteRtEnvOption {
            tag: sys::LiteRtEnvOptionTag::kLiteRtEnvOptionTagRuntimeLibraryDir,
            value: sys::LiteRtAny {
                type_: sys::LiteRtAnyType::kLiteRtAnyTypeString,
                __bindgen_anon_1: sys::LiteRtAny__bindgen_ty_1 {
                    str_value: c_dir.as_ptr(),
                },
            },
        };
        let mut raw = ptr::null_mut();
        unsafe { call!(LiteRtCreateEnvironment(1, &option, &mut raw))? };
        Ok(Environment(Rc::new(Inner {
            raw,
            _runtime_library_dir: c_dir,
        })))
    }

    pub(crate) fn raw(&self) -> sys::LiteRtEnvironment {
        self.0.raw
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        unsafe { sys::LiteRtDestroyEnvironment(self.raw) }
    }
}
