//! Raw declarations of the MLX C API (mlx-c) functions barz calls, and the types they name.
//! macOS only: elsewhere the crate is empty.
//!
//! Generated, not written: `nix run .#barz-dev -- regen mlx` runs bindgen over the headers of the
//! flake's MLX for exactly the functions in `scripts/functions.txt`, and the output is
//! committed, so an MLX update shows up as a reviewed diff.
//!
//! Linked against the MLX that `MLX_LIB_DIR` names (see `build.rs`).

#![cfg(target_os = "macos")]
#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    missing_debug_implementations
)]
#![allow(clippy::all)]

include!("bindings.rs");

/// Check the actual stream, since Metal availability alone also holds for CPU streams.
///
/// # Safety
/// The caller must supply a live MLX stream for the duration of this call.
pub unsafe fn is_metal_stream(stream: mlx_stream) -> bool {
    let mut kind = mlx_device_type_::MLX_CPU;
    let mut available = false;
    let mut metal = false;
    // SAFETY: MLX initializes the device handle, which we release on either outcome.
    unsafe {
        let mut dev = mlx_device_new();
        let ok = mlx_stream_get_device(&mut dev, stream) == 0
            && mlx_device_get_type(&mut kind, dev) == 0
            && kind == mlx_device_type_::MLX_GPU
            && mlx_device_is_available(&mut available, dev) == 0
            && available
            && mlx_metal_is_available(&mut metal) == 0
            && metal;
        mlx_device_free(dev);
        ok
    }
}
