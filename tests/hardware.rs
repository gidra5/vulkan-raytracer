//! Opt-in end-to-end test for a Vulkan ray tracing device.
use std::{fs, process::Command};

#[test]
#[ignore = "requires a Vulkan 1.2 GPU with KHR ray tracing"]
fn glass_snapshot() {
    let file = std::env::temp_dir().join(format!("vulkan-rt-{}-glass.png", std::process::id()));
    // Nine samples exercises an eight-sample batch and an additional single sample.
    let output = Command::new(env!("CARGO_BIN_EXE_vulkan-raytracer"))
        .arg("--snapshot")
        .arg(&file)
        .args(["4", "9"])
        .output()
        .unwrap();
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.status.success() && log.contains("9 spp") && !log.contains("VUID-"),
        "{log}"
    );
    let bytes = fs::read(&file).unwrap();
    fs::remove_file(file).unwrap();
    let mut decoder = png::Decoder::new(bytes.as_slice()).read_info().unwrap();
    let mut data = vec![0; decoder.output_buffer_size()];
    let info = decoder.next_frame(&mut data).unwrap();
    assert_eq!(
        (info.width, info.height, info.color_type),
        (1120, 700, png::ColorType::Rgb)
    );
    // Broad image checks tolerate different ray intersection and floating-point implementations.
    let average =
        |c: usize| data.chunks_exact(3).map(|p| p[c] as f64).sum::<f64>() / (1120. * 700.);
    assert!((80.0..150.0).contains(&average(0)));
    assert!(average(1) > average(0) + 30. && average(1) > average(2) + 20.);
}
