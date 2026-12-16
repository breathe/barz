//! Generation over a causal language model: the tokenizer (pure Rust), the causal LM seam, sampling, and the
//! session that keeps a causal LM's cache in step with the tokens it should hold. Chat
//! templates, image preprocessing, grammar-constrained decoding and the model families come
//! next (docs/design.md, "Generation").

pub mod causal_lm;
pub mod context;
pub mod sampler;
pub mod session;
pub mod tokenizer;
