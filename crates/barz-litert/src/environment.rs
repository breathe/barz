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
    // Kept for the environment's life, in case LiteRT holds on to the pointers.
    _runtime_library_dir: CString,
    _magic_numbers: Option<(Vec<u64>, Vec<CString>)>,
}

/// A size a model was exported with as a placeholder (a "magic number", such as a prime
/// for the KV cache's length), and the size to compile it with instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MagicNumber {
    pub magic: i64,
    pub target: i64,
    /// Only signatures whose names start with this; every signature where `None`.
    pub signature_prefix: Option<String>,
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
    /// Placeholder sizes to replace when models compile in this environment.
    pub magic_numbers: Vec<MagicNumber>,
}

impl Default for EnvironmentOptions {
    /// The accelerators beside the libLiteRt this process loaded, where the flake installs
    /// them, and where an app bundles them (an iOS app's `Frameworks`); LiteRT's log level as
    /// it is.
    fn default() -> Self {
        EnvironmentOptions {
            runtime_library_dir: loaded_library_dir().unwrap_or_else(|| PathBuf::from(sys::LITERT_LIB_DIR)),
            min_log_severity: None,
            magic_numbers: Vec::new(),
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
        let magic_numbers = (!options.magic_numbers.is_empty())
            .then(|| magic_number_configs(&options.magic_numbers))
            .transpose()?;
        if let Some((configs, _)) = &magic_numbers {
            raw_options.push(sys::LiteRtEnvOption {
                tag: sys::LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberConfigs,
                value: sys::LiteRtAny {
                    type_: sys::LiteRtAnyType::kLiteRtAnyTypeVoidPtr,
                    __bindgen_anon_1: sys::LiteRtAny__bindgen_ty_1 {
                        ptr_value: configs.as_ptr().cast(),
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
            _magic_numbers: magic_numbers,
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

/// LiteRT's `LiteRtMagicNumberConfigs`: a count, then that many configs (a flexible array
/// member), laid out in a buffer of `u64`s so it is 8-byte aligned. Returns it with the
/// prefix strings its configs point to.
fn magic_number_configs(numbers: &[MagicNumber]) -> Result<(Vec<u64>, Vec<CString>)> {
    use std::mem::{align_of, size_of};
    const _: () = assert!(align_of::<sys::LiteRtMagicNumberConfig>() <= align_of::<u64>());
    let prefixes = numbers
        .iter()
        .map(|n| n.signature_prefix.as_deref().map(CString::new).transpose())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| Error::Invalid("a magic number's signature prefix holds a NUL byte".into()))?;
    let header = std::mem::offset_of!(sys::LiteRtMagicNumberConfigs, configs);
    let bytes = header + numbers.len() * size_of::<sys::LiteRtMagicNumberConfig>();
    let mut buffer = vec![0u64; bytes.div_ceil(size_of::<u64>())];
    let base = buffer.as_mut_ptr().cast::<u8>();
    // Safety: the buffer holds `bytes` bytes, 8-byte aligned, which the header and every
    // config fit at the offsets the struct's layout gives.
    unsafe {
        let configs = base.cast::<sys::LiteRtMagicNumberConfigs>();
        (*configs).num_configs = numbers.len() as i64;
        let first = base.add(header).cast::<sys::LiteRtMagicNumberConfig>();
        for (i, (n, prefix)) in numbers.iter().zip(&prefixes).enumerate() {
            first.add(i).write(sys::LiteRtMagicNumberConfig {
                magic_number: n.magic,
                target_number: n.target,
                signature_prefix: prefix.as_ref().map_or(ptr::null(), |p| p.as_ptr()),
            });
        }
    }
    Ok((buffer, prefixes.into_iter().flatten().collect()))
}

/// The directory of the libLiteRt this process loaded, asked of the dynamic linker: the one
/// barz was linked against when it runs where it was built, an app's own copy when it runs
/// in one. `None` where the linker cannot say (libLiteRt linked statically).
fn loaded_library_dir() -> Option<PathBuf> {
    // Safety: dladdr only reads the linker's tables for an address in a loaded image, and the
    // name it gives is a C string the linker owns for as long as the image is loaded.
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        let symbol = sys::LiteRtCreateEnvironment as *const libc::c_void;
        if libc::dladdr(symbol, &mut info) == 0 || info.dli_fname.is_null() {
            return None;
        }
        let path = std::ffi::CStr::from_ptr(info.dli_fname).to_str().ok()?;
        Path::new(path).parent().map(Path::to_path_buf)
    }
}
