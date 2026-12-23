//! Model families: what a model means on any runtime (its chat format, so far), each
//! checked against the model's own reference implementation.

pub mod gemma4;
#[cfg(all(feature = "mlx", target_os = "macos"))]
pub(crate) mod mlx;
pub(crate) mod py;
pub mod qwen4;
