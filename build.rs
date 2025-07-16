use std::io;
use std::process::{Command, Output};

fn main() -> Result<()> {
    // // Tell the build script to only run again if we change our source shaders
    // println!("cargo:rerun-if-changed=shaders");

    // // Create destination path if necessary
    // for entry in std::fs::read_dir("shaders")? {
    //     let entry = entry?;

    //     if entry.file_type()?.is_file() {
    //         let in_path = entry.path();
    //         let path_str = in_path.to_str().unwrap();
    //         let filename = entry.file_name().into_string().unwrap();
    //         let stat = Command::new("glslc")
    //             .args([path_str, "--target-env=vulkan1.3", "-o"])
    //             .arg(&format!("../../../spv/{}.spv",))
    //             .arg("-c")
    //             .output();

    //         handle_program_result(stat);
    //     }
    // }

    Ok(())
}

use io::Result;
fn handle_program_result(result: Result<Output>) {
    match result {
        Ok(output) => {
            if output.status.success() {
                println!("Shader compilation succedeed.");
                print!(
                    "stdout: {}",
                    String::from_utf8(output.stdout)
                        .unwrap_or_else(|_| "Failed to print program stdout".to_string())
                );
            } else {
                eprintln!("Shader compilation failed. Status: {}", output.status);
                eprint!(
                    "stdout: {}",
                    String::from_utf8(output.stdout)
                        .unwrap_or_else(|_| "Failed to print program stdout".to_string())
                );
                eprint!(
                    "stderr: {}",
                    String::from_utf8(output.stderr)
                        .unwrap_or_else(|_| "Failed to print program stderr".to_string())
                );
                panic!("Shader compilation failed. Status: {}", output.status);
            }
        }
        Err(error) => {
            panic!("Failed to compile shader. Cause: {error}");
        }
    }
}
