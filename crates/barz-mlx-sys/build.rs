//! Links libmlxc from the directory the flake's development shell names, on macOS and
//! x86_64-linux. On any other system the crate is empty and links nothing.

fn main() {
    println!("cargo::rerun-if-env-changed=MLX_LIB_DIR");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if os != "macos" && !(os == "linux" && arch == "x86_64") {
        return;
    }
    let dir = std::env::var("MLX_LIB_DIR").expect(
        "MLX_LIB_DIR names the directory holding libmlxc; \
         the flake's development shell sets it (nix develop, or provable shell)",
    );
    println!("cargo::rustc-link-search=native={dir}");
    // macOS finds libmlxc by its install name, an absolute store path; libmlx and its Metal
    // kernels (mlx.metallib) are beside it. On Linux, the flake's shell sets an rpath via
    // RUSTFLAGS (matching barz-litert-sys).
    println!("cargo::rustc-link-lib=dylib=mlxc");
}
