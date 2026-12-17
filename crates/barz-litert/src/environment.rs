use crate::error::{Error, Result, call};
use barz_litert_sys as sys;
use std::ffi::CString;
use std::path::{Path, PathBuf};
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

/// The least severe LiteRT log message printed (LiteRT's `LiteRtLogSeverity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogSeverity {
    Debug = -1,
    Verbose = 0,
    Info = 1,
    Warning = 2,
    Error = 3,
    Silent = 4,
}

/// How to make an [`Environment`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvironmentOptions {
    /// Where LiteRT loads its accelerators from (the GPU's, on macOS
    /// `libLiteRtMetalAccelerator.dylib`). Without one LiteRT finds them only by the calling
    /// binary's library search path.
    pub runtime_library_dir: PathBuf,
    /// LiteRT's log level. It is the process's: LiteRT sets it on its default logger. `None`
    /// leaves it as it is.
    pub min_log_severity: Option<LogSeverity>,
}

impl Default for EnvironmentOptions {
    /// The accelerators beside the libLiteRt barz was linked against, where the flake
    /// installs them; LiteRT's log level as it is.
    fn default() -> Self {
        EnvironmentOptions {
            runtime_library_dir: PathBuf::from(sys::LITERT_LIB_DIR),
            min_log_severity: None,
        }
    }
}

impl Environment {
    /// An environment with the default options.
    pub fn new() -> Result<Self> {
        Self::with_options(EnvironmentOptions::default())
    }

    /// An environment that loads its accelerators from `dir`, as an application that ships
    /// LiteRT in its own layout needs.
    pub fn with_runtime_library_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::with_options(EnvironmentOptions {
            runtime_library_dir: dir.as_ref().to_path_buf(),
            ..EnvironmentOptions::default()
        })
    }

    pub fn with_options(options: EnvironmentOptions) -> Result<Self> {
        let dir = &options.runtime_library_dir;
        let c_dir = CString::new(dir.as_os_str().as_encoded_bytes())
            .map_err(|_| Error::Invalid(format!("runtime library directory {} holds a NUL byte", dir.display())))?;
        let mut raw_options = vec![sys::LiteRtEnvOption {
            tag: sys::LiteRtEnvOptionTag::kLiteRtEnvOptionTagRuntimeLibraryDir,
            value: sys::LiteRtAny {
                type_: sys::LiteRtAnyType::kLiteRtAnyTypeString,
                __bindgen_anon_1: sys::LiteRtAny__bindgen_ty_1 {
                    str_value: c_dir.as_ptr(),
                },
            },
        }];
        if let Some(severity) = options.min_log_severity {
            raw_options.push(sys::LiteRtEnvOption {
                tag: sys::LiteRtEnvOptionTag::kLiteRtEnvOptionTagMinLoggerSeverity,
                value: sys::LiteRtAny {
                    type_: sys::LiteRtAnyType::kLiteRtAnyTypeInt,
                    __bindgen_anon_1: sys::LiteRtAny__bindgen_ty_1 {
                        int_value: severity as i64,
                    },
                },
            });
        }
        let mut raw = ptr::null_mut();
        unsafe {
            call!(LiteRtCreateEnvironment(
                raw_options.len() as _,
                raw_options.as_ptr(),
                &mut raw
            ))?
        };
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
