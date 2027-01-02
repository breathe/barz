//! Raw declarations of the MLX C API (mlx-c) functions barz calls, and the types they name.
//! macOS only: elsewhere the crate is empty.
//!
//! Generated, not written: `nix run .#barz-dev -- regen mlx` runs bindgen over the headers of the
//! flake's MLX for exactly the functions in `scripts/functions.txt`, and the output is
//! committed, so an MLX update shows up as a reviewed diff.
//!
//! Linked against the MLX that `MLX_LIB_DIR` names (see `build.rs`).

#![cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64")))]
#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    missing_debug_implementations
)]
#![allow(clippy::all)]

include!("bindings.rs");
