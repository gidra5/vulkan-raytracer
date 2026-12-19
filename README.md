# Vulkan raytracer • compute edition

Run **Vulkan-Raytracer.exe** from the parent folder. The executable embeds its shaders and needs a working Vulkan driver. The first image will be grainy. Watch the samples per pixel (spp) in the title bar increase as the image clears. Sampling pauses at 2,048 spp and starts over when you move the camera or resize the window.

| Input | Action |
| --- | --- |
| 1 / 2 / 3 / 4 | Front / raised / room / glass views |
| Left drag | Look around |
| W A S D | Move horizontally |
| Space / Left Shift | Rise / descend |
| Wheel | Zoom |
| R / F / Esc | Reset / toggle borderless fullscreen / quit |

## Render a PNG

In PowerShell, from this directory, choose a new filename. The two numbers select a view (1–4) and sample count (1–65,536). The default is view 1 with 512 samples. A snapshot uses the same Vulkan compute pipeline as the window. It reads the result back to the CPU and saves a tone-mapped 1120 × 700 PNG.

~~~powershell
..\Vulkan-Raytracer.exe --snapshot glass-test.png 4 1024
~~~

## How it works

1. **src/app.rs** turns camera movement into a view matrix. Changes to the view or target reset accumulation.
2. **src/ray_pipeline.rs** dispatches one 8 × 8 workgroup per tile. The last tile may extend beyond the window, so the shader checks the pixel bounds.
3. **assets/shaders/raytrace/raytrace.comp** contains the analytic sphere, plane and box scene. Each pixel traces a jittered camera ray. The shader samples the ceiling light, tests its visibility, and follows diffuse, glossy or refractive paths for up to seven intersections. The unusual signed glass indices come from the original test grid. The glossy and signed refraction models are experimental approximations.
4. Each new sample updates a floating-point average in GPU memory. **src/pixels_draw_pipeline.rs** applies the fitted ACES curve for display. **src/snapshot.rs** implements the corresponding PNG output.

## Source history

This local restore-compute branch starts at 82ed63e. The complete Vulkano host and scene came from ea9f3c4, before the restart. The repair corrects dispatch size and input handling, replaces the unfinished sampling loop, and adds camera presets, progressive rendering and PNG capture. The restored scene uses the original sphere layout with a closed side wall and a thin ceiling emitter. The old experimental atmospheric scatter branch is inactive.

The unfinished ash / winit rewrite is preserved in restart/. Its hardware raytracing shaders remain under shaders/ and glTF models under assets/models/. That separate backend still has no App implementation. The executable uses Vulkan compute and analytic intersections. It does not load the glTF models or use the hardware ray tracing pipeline.

## Rebuild on this PC

Tested with Rust 1.77.2 for MSVC, VS 2022 Build Tools and Vulkan SDK 1.3.211.0. The SDK provides shaderc. The installed Rust binaries are outside the normal PATH. From this directory in PowerShell run

~~~powershell
$env:Path = "$HOME\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;$env:Path"
$env:SHADERC_LIB_DIR = "$env:VULKAN_SDK\Lib"
$env:CARGO_PROFILE_DEV_DEBUG = "0"
cargo build --locked
cargo test --locked
.\target\debug\vulkan-raytracer.exe
~~~
