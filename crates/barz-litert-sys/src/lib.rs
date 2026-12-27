//! Raw declarations of the LiteRT C API functions barz calls, and the types they name.
//!
//! Generated, not written: `nix run .#barz-dev -- regen litert` runs bindgen over the headers of the
//! flake's LiteRT for exactly the functions in `scripts/functions.txt`, and the output is
//! committed, so a LiteRT update shows up as a reviewed diff. Bindgen's layout tests check
//! the structs (`LiteRtLayout` has C bitfields) against the compiler's own layout.
//!
//! Linked against the LiteRT that `LITERT_LIB_DIR` names (see `build.rs`).

#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    missing_debug_implementations
)]
#![allow(clippy::all)]

include!("bindings.rs");

/// The directory of the libLiteRt this crate was linked against, where the flake also
/// installs LiteRT's accelerators. An application that ships LiteRT elsewhere names its own.
pub const LITERT_LIB_DIR: &str = env!("LITERT_LIB_DIR");
