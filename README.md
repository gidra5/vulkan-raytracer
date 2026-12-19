# Vulkan hardware raytracer

Explore a room of diffuse, glossy and refractive spheres with a progressive path tracer. The hardware branch uses **VK_KHR_ray_tracing_pipeline**. The [compute version](https://github.com/gidra5/vulkan-raytracer/tree/restore-compute) remains available for GPUs without the ray tracing extensions.

## Build and run

Use a Vulkan 1.2 or newer device with buffer device addresses, acceleration structures, ray tracing pipelines and deferred host operations. The build uses the Vulkan SDK's `glslc` for the RT stages and shaderc for the screen pass. The executable embeds the compiled shaders.

Tested on Windows with an RTX 3070, Rust 1.77.2 (MSVC), VS 2022 Build Tools and Vulkan SDK 1.3.211.0. From a PowerShell session with Cargo on PATH, run

~~~powershell
$env:Path = "$env:VULKAN_SDK\Bin;$env:Path"
$env:SHADERC_LIB_DIR = "$env:VULKAN_SDK\Lib"
cargo build --locked
.\target\debug\vulkan-raytracer.exe
~~~

| Input | Action |
|---|---|
| 1, 2, 3, 4 | Front, raised, room, glass |
| Left drag | Look around |
| W A S D | Move horizontally |
| Space / Left Shift | Rise / descend |
| Wheel | Zoom |
| R / F / Esc | Reset camera / toggle borderless fullscreen / quit |

The title bar shows accumulated samples per pixel. Moving the camera or resizing resets accumulation. The interactive view pauses at 2,048 samples.

### Capture a PNG

Choose an unused filename, camera 1–4 and sample count 1–65,536. Defaults are camera 1 and 512 samples. This path runs the same ray generation shader at 1120 × 700 with up to eight samples per dispatch.

~~~powershell
.\target\debug\vulkan-raytracer.exe --snapshot glass.png 4 2048
~~~

## Rendering path

- [Scene](src/ray_pipeline/scene.rs) describes seven room and emitter faces and 83 analytic spheres. Only the interior faces of the former wall boxes are modeled. The camera presets are inside this room.
- [Acceleration structures](src/ray_pipeline/accel.rs) build one bottom-level structure for 14 triangles and another for sphere bounds. Two top-level instances select distinct hit records in the [shader binding table](src/ray_pipeline/program.rs).
- [Ray generation](shaders/rt/path.rgen) issues primary, secondary and visibility rays. Each bounce returns to the ray-generation loop, keeping pipeline recursion depth at one. Shadow rays terminate on the first hit. The GPU handles traversal and triangle intersections. [The sphere intersection shader](shaders/rt/sphere.rint) tests both roots only for candidate boxes identified during traversal.
- [The closest-hit shader](shaders/rt/surface.rchit) returns a surface normal, distance and material index. Camera sampling, ceiling light sampling, Russian roulette and the experimental signed refraction model follow the compute version. Traversal precision and accumulation order can change individual paths.
- [The Vulkan boundary](src/ray_pipeline/gpu.rs) uses ash on the same device and queue as Vulkano. After a trace dispatch finishes, the program copies the floating-point accumulation buffer to the display or capture image on the GPU. Capture reads back the image and applies the same tone mapping as the screen pass.

This branch ports the restored scene. The earlier unfinished glTF experiment in `restart/`, its model files and its top-level shaders remain separate. The active RT shaders are under `shaders/rt/`. There is no automatic switch to compute.

## Checks

~~~powershell
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
# With a supported GPU and the SDK validation layer installed
$env:VK_INSTANCE_LAYERS = 'VK_LAYER_KHRONOS_validation'
cargo test --locked --test hardware -- --ignored --nocapture
~~~

The GPU test renders the glass view across two dispatches, checks its PNG dimensions and colors, and checks for Vulkan validation IDs. To compare against compute, render each camera at 64 samples on both branches and compare the decoded RGB values. On the test RTX 3070 the mean absolute error per channel ranged from 0.034 to 0.057 on the 0–255 scale.
