//! Generation over a causal language model: the tokenizer (pure Rust), the causal LM seam, sampling, and the
//! session that keeps a causal LM's cache in step with the tokens it should hold. Chat
//! templates, image preprocessing, grammar-constrained decoding and the model families come
//! next (docs/design.md, "Inference and generation").

#[cfg(feature = "litert")]
pub mod bundle;
pub mod causal_lm;
pub mod chat;
pub mod constraint;
pub mod context;
pub mod grammar;
pub mod image;
pub mod lockstep;
pub mod models;
pub mod sampler;
pub mod session;
pub mod tokenizer;
// PyTorch, in a process of its own: where development happens, not on a phone.
#[cfg(not(any(target_os = "ios", target_os = "android")))]
pub mod transformers;
