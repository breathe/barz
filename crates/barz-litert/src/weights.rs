use crate::error::{Error, Result, call};
use barz_litert_sys as sys;
use std::ffi::CString;
use std::path::PathBuf;

/// Where a model's external weights are: a file, and the named groups of it the model's
/// tensors refer to (TFLite external buffer groups), each a byte range of the file.
///
/// LiteRT maps these ranges rather than copying them, so the file must not change while a
/// model compiled with them lives (a Nix store path cannot). Several models can name the
/// same range: a weight they share is then mapped once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalWeights {
    pub path: PathBuf,
    pub groups: Vec<WeightGroup>,
}

/// One external buffer group: its name, as the model's tensors refer to it, and its bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightGroup {
    pub name: String,
    pub offset: u64,
    pub length: u64,
}

impl ExternalWeights {
    /// Sets these weights on `options`, through barz's entry point in libLiteRt
    /// (`nix/litert/barz_external_weights.cc`). The file is opened here.
    pub(crate) unsafe fn set_on(&self, options: sys::LiteRtOptions) -> Result<()> {
        let path = CString::new(self.path.as_os_str().as_encoded_bytes())
            .map_err(|_| Error::Invalid(format!("weight file {} holds a NUL byte", self.path.display())))?;
        let names = self
            .groups
            .iter()
            .map(|g| {
                CString::new(g.name.as_str())
                    .map_err(|_| Error::Invalid(format!("weight group {:?} holds a NUL byte", g.name)))
            })
            .collect::<Result<Vec<_>>>()?;
        let name_ptrs: Vec<_> = names.iter().map(|n| n.as_ptr()).collect();
        let offsets: Vec<u64> = self.groups.iter().map(|g| g.offset).collect();
        let lengths: Vec<u64> = self.groups.iter().map(|g| g.length).collect();
        unsafe {
            call!(LiteRtBarzSetOptionsExternalWeights(
                options,
                path.as_ptr(),
                name_ptrs.len(),
                name_ptrs.as_ptr(),
                offsets.as_ptr(),
                lengths.as_ptr(),
            ))
        }
    }
}
