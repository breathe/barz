//! Pure-Rust Momentum Human Rig (MHR) parametric 3D human body evaluator.
//!
//! Loads official Apache-2.0 `facebookresearch/MHR` per-LOD asset files
//! (`rig.npz` and `lod<N>.npz`, kept local and never packaged in this
//! repository) and evaluates posed mesh vertices, 3D world-space joint
//! transforms, triangle faces, and vertex normals with zero external crate
//! dependencies.

pub mod mhr;
pub mod npz;

use std::fmt;
use std::io;

pub use mhr::{
    MhrModel, MhrParams, NUM_FACE_EXPRESSION_BLENDSHAPES, NUM_IDENTITY_BLENDSHAPES, PARAMETERS_PER_JOINT, PosedMesh,
    RIG_SCHEMA_VERSION, SKIN_WEIGHT_THRESHOLD, SUPPORTED_LODS, compute_vertex_normals,
};

/// Errors produced while loading or evaluating an MHR rig.
#[derive(Debug)]
pub enum Error {
    /// Filesystem read error.
    Io(io::Error),
    /// Invalid or unsupported `.npz`/`.npy` container or MHR asset schema.
    Format(String),
    /// Invalid evaluation parameters (wrong dimension, unsupported LOD, or non-finite value).
    Input(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Format(msg) => write!(f, "invalid MHR asset format: {msg}"),
            Self::Input(msg) => write!(f, "invalid MHR input: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Format(_) | Self::Input(_) => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Convenience result alias for `barz-body`.
pub type Result<T> = std::result::Result<T, Error>;
