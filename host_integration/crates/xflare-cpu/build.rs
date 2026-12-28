use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=DS41_ASM_BUILD_DIR");
    let build_dir = env::var("DS41_ASM_BUILD_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"))
                .join("../../../build")
        });
    let resolved = build_dir.canonicalize().unwrap_or(build_dir);
    println!("cargo:rustc-link-search=native={}", resolved.display());
    println!("cargo:rustc-link-lib=dylib=ds41_asm");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", resolved.display());
}
