# Vulkan Raytracer

Install Rust with rustup and a GPU driver with Vulkan support. On Windows, use the
MSVC Rust toolchain and Visual Studio's C++ build tools. The app loads Vulkan at
runtime, so building the window does not require a separate Vulkan SDK.

```sh
cargo run --locked
```

The window presents a dark blue frame and shows the GPU and Vulkan version in
the title. Resize it to redraw, or press Escape to quit. The ray-tracing shaders
and scene assets are not connected to the window yet.

Run `cargo test --locked` for the swapchain sizing tests. With a display and
Vulkan driver available, `cargo run --locked -- --smoke-test` opens the window
and exits after the first successful presentation.
