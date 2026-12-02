fn main() {
    #[cfg(target_os = "macos")]
    {
        if let Ok(output) = std::process::Command::new("clang")
            .arg("--print-resource-dir")
            .output()
        {
            if output.status.success() {
                let dir = String::from_utf8_lossy(&output.stdout).trim().to_string();
                let darwin_lib = std::path::Path::new(&dir).join("lib/darwin");
                if darwin_lib.join("libclang_rt.osx.a").exists() {
                    println!("cargo:rustc-link-search=native={}", darwin_lib.display());
                    println!("cargo:rustc-link-lib=static=clang_rt.osx");
                }
            }
        }
    }
}
