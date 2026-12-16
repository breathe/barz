//! Links libLiteRt from the directory the flake's development shell names.

fn main() {
    println!("cargo::rerun-if-env-changed=LITERT_LIB_DIR");
    let dir = std::env::var("LITERT_LIB_DIR").expect(
        "LITERT_LIB_DIR names the directory holding libLiteRt; \
         the flake's development shell sets it (nix develop, or provable shell)",
    );
    println!("cargo::rustc-link-search=native={dir}");
    // Exported as `LITERT_LIB_DIR`: the accelerators sit beside the library, and LiteRT
    // finds them only through a directory it is given.
    println!("cargo::rustc-env=LITERT_LIB_DIR={dir}");
    println!("cargo::rustc-link-lib=dylib=LiteRt");
    // macOS finds libLiteRt by its install name, an absolute store path. On Linux a binary
    // needs an rpath, and link arguments here reach only this crate's own targets, so the
    // flake's shell gives every binary one (RUSTFLAGS).
}
