use std::{env, path::PathBuf, process::Command};
fn main() {
    let src = PathBuf::from("shaders/rt");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=shaders/rt");
    for stage in ["path.rgen", "miss.rmiss", "sphere.rint", "surface.rchit"] {
        let status = Command::new("glslc")
            .arg("--target-env=vulkan1.2")
            .arg(src.join(stage))
            .arg("-o")
            .arg(out.join(format!("{stage}.spv")))
            .status()
            .expect("glslc must be on PATH (Vulkan SDK)");
        assert!(status.success(), "Failed compiling {stage}");
    }
}
