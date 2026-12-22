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

## Shared scenes

The downloaded models from `assets/models` now live in `E:\Scenes` on this PC.
Read `manifest.json` there and resolve each scene's `path` from the library root.
The IDs are `cornell-box`, `cornell-box-lucy`, `default-chief`,
`lamborghini-centenario`, `reflections` and `shadows`. Default Chief also has a
`gltf` field for the unpacked model with its textures.

```powershell
$root = 'E:\Scenes'
$library = Get-Content -LiteralPath "$root\manifest.json" -Raw | ConvertFrom-Json
Join-Path $root $library.scenes.'cornell-box-lucy'.path
```

This example locates a model for a loader. The current window demo does not load
models. The reference list in `assets/models/models.txt` also names models
absent from this checkout.

The former `assets/skyboxes` directories are now `skybox-basic` and
`skybox-yokohama` in the same library. Read the six paths from each entry's
`faces` map under `environments`. For example,
`Join-Path $root $library.environments.'skybox-yokohama'.faces.posx` locates
the positive X face. Retain the Yokohama attribution when redistributing it.
