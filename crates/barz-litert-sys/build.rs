//! Links libLiteRt from the directory the flake's development shell names.

fn main() {
    println!("cargo::rerun-if-env-changed=LITERT_LIB_DIR");
    let dir = std::env::var("LITERT_LIB_DIR").expect(
        "LITERT_LIB_DIR names the directory holding libLiteRt; \
         the flake's development shell sets it (nix develop, or provable shell)",
    );
    println!("cargo::rustc-link-search=native={dir}");
    println!("cargo::rustc-link-lib=dylib=LiteRt");
    // Found at run time without an environment: the library's own directory is recorded.
    // macOS already finds it by its install name; Linux needs the rpath.
    println!("cargo::rustc-link-arg=-Wl,-rpath,{dir}");
}
