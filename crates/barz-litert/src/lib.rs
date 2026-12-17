//! Safe wrappers over LiteRT's C API: an [`Environment`], a [`Model`] loaded in it, a
//! [`CompiledModel`] made from it for a set of [`Accelerators`], and [`TensorBuffer`]s
//! that carry its inputs and outputs.
//!
//! Ownership follows the C API's own rules. The environment is a shared handle: each model
//! and buffer holds one, so it outlives them. A compiled model takes ownership of its model,
//! which LiteRT reads from for as long as the compiled model lives.
//!
//! Locking a buffer yields a guard that derefs to a typed slice; writing needs `&mut`, and
//! [`CompiledModel::run`] takes its outputs as `&mut`, so no slice of an output can be alive
//! while the runtime writes it.
//!
//! None of these types is `Send` or `Sync` yet: the C API does not say which of its objects
//! may move between threads, and barz decides that when it needs to.
//!
//! ```no_run
//! use barz_litert::{Accelerators, CompiledModel, Environment, Model};
//! # fn main() -> barz_litert::Result<()> {
//! let env = Environment::new()?;
//! let model = Model::from_file(&env, "simple_model.tflite")?;
//! let compiled = CompiledModel::new(model, Accelerators::GPU)?;
//! let mut a = compiled.input_buffer(0, 0)?;
//! let mut b = compiled.input_buffer(0, 1)?;
//! let mut out = compiled.output_buffer(0, 0)?;
//! a.write::<f32>()?.copy_from_slice(&[1.0, 2.0]);
//! b.write::<f32>()?.copy_from_slice(&[10.0, 20.0]);
//! compiled.run(0, &[&a, &b], &mut [&mut out])?;
//! assert_eq!(&*out.read::<f32>()?, &[11.0, 22.0]);
//! # Ok(()) }
//! ```

mod buffer;
mod compiled;
mod environment;
mod error;
mod model;
mod options;
mod types;
mod weights;

pub use buffer::{ReadLock, TensorBuffer, WriteLock};
pub use compiled::{Accelerators, CompileOptions, CompiledModel};
pub use environment::{Environment, EnvironmentOptions, LogSeverity, MagicNumber};
pub use error::{Error, Result};
pub use model::{Model, Signature, TensorInfo};
pub use options::{CpuOptions, GpuOptions, GpuPrecision, XnnpackFlags};
pub use types::{BF16, Bool, Element, ElementType, F16, TensorType};
pub use weights::{ExternalWeights, WeightGroup};
