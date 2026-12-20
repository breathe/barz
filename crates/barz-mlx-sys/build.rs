//! Links libmlxc from the directory the flake's development shell names, on macOS. On any
//! other system the crate is empty and links nothing.

fn main() {
    println!("cargo::rerun-if-env-changed=MLX_LIB_DIR");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let dir = std::env::var("MLX_LIB_DIR").expect(
        "MLX_LIB_DIR names the directory holding libmlxc; \
         the flake's development shell sets it (nix develop, or provable shell)",
    );
    println!("cargo::rustc-link-search=native={dir}");
    // libmlxc is found at run time by its install name, an absolute store path; libmlx and
    // its Metal kernels (mlx.metallib) are beside it.
    println!("cargo::rustc-link-lib=dylib=mlxc");
}
