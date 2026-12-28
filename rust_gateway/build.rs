// SPDX-License-Identifier: Apache-2.0
// Build script linking libds41_asm.so when DS41_ASM_LIB_DIR is provided at build time,
// while also allowing runtime dlopen via DS41_ASM_LIB_PATH or standard LD_LIBRARY_PATH.
use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=DS41_ASM_LIB_DIR");
    println!("cargo:rerun-if-changed=../include/ds41_asm_abi.h");

    let candidate_dir = env::var("DS41_ASM_LIB_DIR")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.join("libds41_asm.so").is_file())
        .or_else(|| {
            let rel = PathBuf::from("../build");
            rel.join("libds41_asm.so").is_file().then_some(rel)
        });

    if let Some(dir) = candidate_dir {
        let abs = dir.canonicalize().unwrap_or(dir);
        println!("cargo:rustc-link-search=native={}", abs.display());
        println!("cargo:rustc-link-lib=dylib=ds41_asm");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", abs.display());
    }
}
