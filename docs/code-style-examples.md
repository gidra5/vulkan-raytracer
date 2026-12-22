# Code Style Examples

Companion Good/Bad Rust walkthroughs for [code-style.md](code-style.md). Consult this file when a rule's application is non-obvious or during a polish pass ([1.5](code-style.md#15-maintenance-trade-offs-and-review-discipline)).

---

## 1.3 Single source of truth

```rust
// Bad: mirrored offset and exposed derived field that callers can silently desync.
const CAMERA_FOV_OFFSET: usize = 128; // breaks silently if `CameraUniform` gains a field
struct Viewport { pub width: u32, pub height: u32, pub aspect: f32 }

// Good (cheap derivation): compute directly from the single authoritative source.
const CAMERA_FOV_OFFSET: usize = std::mem::offset_of!(CameraUniform, position_and_fov);
struct Viewport { pub width: u32, pub height: u32 }
impl Viewport {
    pub fn aspect(&self) -> f32 { self.width as f32 / self.height.max(1) as f32 }
}

// Good (expensive derivation): maintain an incremental cache privately via mutation methods.
struct LightSet {
    lights: Vec<AreaLight>,
    total_power: f32,
}
impl LightSet {
    pub fn push(&mut self, light: AreaLight) {
        self.total_power += light.power;
        self.lights.push(light);
    }
    pub fn total_power(&self) -> f32 { self.total_power }
}
```

---

## 1.4 Native-first and minimal dependencies

```rust
// Bad: pulling an entire utility crate just for one 6-line Morton/hash helper.
// Cargo.toml: some-bit-utils = "0.8"
use some_bit_utils::expand_bits_3d;

// Good: copy/adapt the small self-contained algorithm with attribution, keeping Cargo.toml lean.
// Adapted from Tero Karras, "Thinking Parallel, Part III: Tree Construction on the GPU" (2012).
pub fn expand_bits(mut v: u32) -> u32 {
    v = (v * 0x0001_0001) & 0xFF00_00FF;
    v = (v * 0x0000_0101) & 0x0F00_F00F;
    v = (v * 0x0000_0011) & 0xC30C_30C3;
    (v * 0x0000_0005) & 0x4924_9249
}
```

---

## 2.1 Compact formatting and meaningful intermediate values

```rust
// Bad: deep branches + long expression force sparse vertical wrapping.
fn resolve_exposure(cfg: &ExposureConfig, auto: Option<f32>, hit_sky: bool) -> f32 {
    if cfg.enabled {
        if let Some(ev) = auto {
            if !hit_sky {
                return (cfg.manual_ev
                    + (ev - cfg.manual_ev)
                        .clamp(-cfg.max_step, cfg.max_step))
                    .exp2();
            } else {
                return cfg.sky_ev.exp2();
            }
        }
    }
    cfg.manual_ev.exp2()
}

// Good: flat early returns + meaningful intermediate value keep every line compact and clear.
fn resolve_exposure(cfg: &ExposureConfig, auto: Option<f32>, hit_sky: bool) -> f32 {
    if !cfg.enabled { return cfg.manual_ev.exp2(); }
    let Some(ev) = auto else { return cfg.manual_ev.exp2(); };
    if hit_sky { return cfg.sky_ev.exp2(); }

    let delta = (ev - cfg.manual_ev).clamp(-cfg.max_step, cfg.max_step);
    (cfg.manual_ev + delta).exp2()
}

// Bad: two-line closure without an explicit body.
let weights: Vec<f32> = lights.iter().map(|light|
    light.power * light.area * inv_total_flux
).collect();

// Good: keep the closure on one line, or wrap multi-line closures in `{ ... }`.
let weights: Vec<f32> = lights.iter().map(|light| {
    light.power * light.area * inv_total_flux
}).collect();
```

---

## 2.2 Naming and type-encoded distinctions

```rust
// Bad: cryptic abbreviations, untyped raw primitives requiring suffixes everywhere,
// and double-negated booleans.
fn calc_exp(t_ms: f32, fov_deg: f32, not_vis: bool) -> f32 {
    if !not_vis { /* ... */ }
    ...
}

// Good (value type vs. assert criteria):
// - `Radians` / `Degrees`: confusable domain units + low unwrap tax -> value type.
// - `UnitVec3`: normalized direction threaded across 3+ modules with low unwrap tax -> value type.
// - `effective_samples >= 0.0`: local numeric predicate with raw arithmetic -> `debug_assert!`.
pub struct Radians(pub f32);
pub struct Degrees(pub f32);

impl Degrees {
    pub fn to_radians(self) -> Radians { Radians(self.0.to_radians()) }
}

fn exposure(shutter: Duration, fov: Radians, visible: bool) -> f32 {
    if !visible { return 0.0; }
    ...
}

// Good (single-use branch condition): name for the positive trigger to avoid `!`.
let occluded = shadow_t < light_distance;
if occluded { return Vec3::ZERO; }

// Good (multiple polarities): keep the positive connotation (`visible`) for shared state.
if visible { shade_surface(hit) } else { sample_sky(ray.dir) }
```

---

## 2.3 Variable scope, shadowing, and code blocks

```rust
// Good (short, same-screen steps): flat code with shadowing; `info` is an explicit clutter
// fallback because `uniform_buffer_create_info` adds no signal right above `let ubo = ...`.
let info = vk::BufferCreateInfo::default().size(ubo_bytes).usage(vk::BufferUsageFlags::UNIFORM_BUFFER);
let ubo = create_buffer(device, allocator, &info, MemoryLocation::CpuToGpu)?;

let info = vk::BufferCreateInfo::default().size(idx_bytes).usage(vk::BufferUsageFlags::INDEX_BUFFER);
let indices = create_buffer(device, allocator, &info, MemoryLocation::GpuOnly)?;

// Good (value-returning block): keeps setup locals bundled for readability/formatting.
let hdr_view = {
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
    let info = vk::ImageViewCreateInfo::default()
        .image(hdr_image).view_type(vk::ImageViewType::TYPE_2D).subresource_range(range);
    unsafe { device.create_image_view(&info, None)? }
};

// Good (multi-screen phase): `{ ... }` bounds long-lived temporaries (`staging`, `cmd`, `mesh`)
// so they cannot collide with later phases of the same function.
{
    let staging = create_staging_buffer(device, allocator, &mesh_bytes)?;
    let cmd = begin_one_shot(device, upload_pool)?;
    for mesh in &scene.meshes {
        record_mesh_copy(device, cmd, staging.handle, mesh);
    }
    // ... additional staging copies, mip blits, and layout transitions ...
    submit_and_wait(device, queue, cmd)?;
    destroy_buffer(device, allocator, staging);
}
```

---

## 2.4 Comments on contracts and deviations

```rust
// Bad: narrates obvious code.
// Add incoming and outgoing directions and normalize to get the half vector.
let h = (wi + wo).normalize();

// Good: brief justifications for non-obvious precision and performance deviations.
fn triangle_area(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    // Cast to f64 before subtracting: small triangles far from the origin lose
    // mantissa bits in f32 and produce zero-area false rejections.
    let e1 = b.as_dvec3() - a.as_dvec3();
    let e2 = c.as_dvec3() - a.as_dvec3();
    (0.5 * e1.cross(e2).length()) as f32
}

fn find_material_bucket(buckets: &[u32], id: u32) -> Option<usize> {
    // Linear scan beats binary search here: bucket counts are <= 16 and branchless scan stays in L1.
    buckets.iter().position(|&b| b == id)
}
```

---

## 3.1 Semantic compression

```rust
// Bad: premature abstraction merging coincidental barrier cases via boolean flags.
fn transition_image(cmd: vk::CommandBuffer, img: vk::Image, is_depth: bool, to_present: bool) {
    let aspect = if is_depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
    let dst = if to_present { vk::ImageLayout::PRESENT_SRC_KHR } else { vk::ImageLayout::GENERAL };
    record_barrier(cmd, img, aspect, dst);
}

// Good: group fields that always travel together, and compress only the shared barrier mechanism.
#[derive(Clone, Copy)]
pub struct ImageUse {
    pub stage: vk::PipelineStageFlags2,
    pub access: vk::AccessFlags2,
    pub layout: vk::ImageLayout,
}

pub fn transition_image(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    src: ImageUse,
    dst: ImageUse,
) {
    let range = vk::ImageSubresourceRange {
        aspect_mask: aspect, level_count: 1, layer_count: 1, ..Default::default()
    };
    let barrier = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src.stage).src_access_mask(src.access).old_layout(src.layout)
        .dst_stage_mask(dst.stage).dst_access_mask(dst.access).new_layout(dst.layout)
        .image(image).subresource_range(range);
    let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
    unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
}
```

```rust
// Good (LUT for declarative data + priority ordering enums/bitflags omit):
struct SurfaceFormatSpec { format: vk::Format, bytes_per_pixel: u32, srgb: bool }

const PREFERRED_FORMATS: [SurfaceFormatSpec; 2] = [
    SurfaceFormatSpec { format: vk::Format::B8G8R8A8_SRGB, bytes_per_pixel: 4, srgb: true },
    SurfaceFormatSpec { format: vk::Format::R8G8B8A8_SRGB, bytes_per_pixel: 4, srgb: true },
];

const COMPOSITE_ALPHA_PRIORITY: [vk::CompositeAlphaFlagsKHR; 4] = [
    vk::CompositeAlphaFlagsKHR::OPAQUE, vk::CompositeAlphaFlagsKHR::INHERIT,
    vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED, vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
];

fn preferred_alpha(supported: vk::CompositeAlphaFlagsKHR) -> Option<vk::CompositeAlphaFlagsKHR> {
    COMPOSITE_ALPHA_PRIORITY.into_iter().find(|&mode| supported.contains(mode))
}
```

```text
// Bad: edits to area-light sampling keep jumping between two deep branches.
src/scene/lights/area.rs  <--->  src/renderer/sampling/lights.rs

// Good: move shared light/sampling code up to their common parent.
src/lights/area.rs
src/lights/sampling.rs
```

---

## 3.2 Cohesion, coupling, and dependency flow

```rust
// Bad (disjoint import/usage clusters in one file):
// `load_mesh_positions` only uses `gltf`; `build_camera` only uses `glam`.
use glam::{Mat4, Quat, Vec3};
use gltf::Gltf;

pub fn load_mesh_positions(path: &Path) -> Result<Vec<[f32; 3]>, AssetError> {
    let doc = Gltf::open(path)?;
    let mesh = doc.meshes().next().ok_or(AssetError::EmptyScene)?;
    read_positions(&doc, mesh)
}

pub fn build_camera(pos: Vec3, rot: Quat, fov_y: f32, aspect: f32, near: f32) -> CameraMatrices {
    let view = Mat4::from_rotation_translation(rot, pos).inverse();
    let proj = Mat4::perspective_infinite_reverse_rh(fov_y, aspect, near);
    CameraMatrices { view, proj, inv_view_proj: (proj * view).inverse() }
}
// Good: split into `assets/gltf.rs` and `camera.rs` along the disjoint cluster cut.
```

```rust
// Bad (sparse one-off import): `camera.rs` imports `scene` solely for one framing helper.
use glam::{Mat4, Vec3};
use crate::scene::Scene;

pub fn look_at(eye: Vec3, target: Vec3) -> Mat4 { Mat4::look_at_rh(eye, target, Vec3::Y) }
pub fn fit_distance(scene: &Scene, fov_y: f32) -> f32 { scene.bounds().radius() / (0.5 * fov_y).sin() }

// Good: take the scalar directly, removing the `camera -> scene` edge.
pub fn fit_distance(bounding_radius: f32, fov_y: f32) -> f32 { bounding_radius / (0.5 * fov_y).sin() }
```

---

## 3.3 Separate noisy definitions and data

```rust
// Bad (`config.rs`): schema structs and noisy default/preset instances mixed in one file.
pub struct CameraConfig { pub fov_y: f32, pub near: f32, pub aperture_radius: f32, pub focus_dist: f32 }
pub struct ShutterConfig { pub angle_deg: f32, pub time: f32, pub samples: u32, pub curve: ShutterCurve }
pub struct GiConfig { pub bounces: u32, pub russian_roulette_start: u32, pub clamp_radiance: f32 }
pub struct AppConfig { pub camera: CameraConfig, pub shutter: ShutterConfig, pub gi: GiConfig }

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            camera: CameraConfig { fov_y: 60f32.to_radians(), near: 0.05, aperture_radius: 0.0, focus_dist: 5.0 },
            shutter: ShutterConfig { angle_deg: 180.0, time: 0.0, samples: 1, curve: ShutterCurve::Box },
            gi: GiConfig { bounces: 4, russian_roulette_start: 2, clamp_radiance: 20.0 },
        }
    }
}
pub fn preset_reference() -> AppConfig {
    let mut cfg = AppConfig::default();
    cfg.shutter.samples = 16;
    cfg.gi = GiConfig { bounces: 8, russian_roulette_start: 4, clamp_radiance: 0.0 };
    cfg
}

// Good: clean interface definitions in `config/mod.rs`, noisy instances in `config/defaults.rs`.
// --- config/mod.rs ---
pub mod defaults;
pub struct CameraConfig { pub fov_y: f32, pub near: f32, pub aperture_radius: f32, pub focus_dist: f32 }
pub struct ShutterConfig { pub angle_deg: f32, pub time: f32, pub samples: u32, pub curve: ShutterCurve }
pub struct GiConfig { pub bounces: u32, pub russian_roulette_start: u32, pub clamp_radiance: f32 }
pub struct AppConfig { pub camera: CameraConfig, pub shutter: ShutterConfig, pub gi: GiConfig }

// --- config/defaults.rs ---
use super::*;
impl Default for AppConfig {
    fn default() -> Self {
        Self {
            camera: CameraConfig { fov_y: 60f32.to_radians(), near: 0.05, aperture_radius: 0.0, focus_dist: 5.0 },
            shutter: ShutterConfig { angle_deg: 180.0, time: 0.0, samples: 1, curve: ShutterCurve::Box },
            gi: GiConfig { bounces: 4, russian_roulette_start: 2, clamp_radiance: 20.0 },
        }
    }
}
```

---

## 3.4 Canonical module declaration order

```rust
// 1. Submodules and grouped imports (`std`, external crates, `crate`/`super`).
use std::path::Path;

use glam::Vec3;

use crate::camera::CameraUniform;

// 2. Constants and lookup tables.
const MAX_BOUNCES: u32 = 8;

// 3. Type, trait, and error definitions.
pub struct FrameStats { pub bounces: u32 }

// 4. Public entrypoints (`impl` blocks, `pub fn`).
pub fn summarize(camera: &CameraUniform, bounces: u32) -> FrameStats {
    FrameStats { bounces: clamp_bounces(bounces) }
}

// 5. Private helpers.
fn clamp_bounces(bounces: u32) -> u32 { bounces.min(MAX_BOUNCES) }

// 6. Inline unit tests.
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clamps_bounces_to_limit() { assert_eq!(clamp_bounces(16), MAX_BOUNCES); }
}
```

---

## 4.1 Functional Core, Imperative Shell

```rust
// Bad: hidden call-order coupling via mutable state.
// Calling `encode()` before `update_matrices()` silently uploads stale matrices.
struct CameraPass {
    pose: Pose,
    matrices: CameraUniform,
}
impl CameraPass {
    fn set_pose(&mut self, pose: Pose) { self.pose = pose; }
    fn update_matrices(&mut self, aspect: f32) {
        self.matrices = build_uniform(&self.pose, aspect);
    }
    fn encode(&self, device: &ash::Device, cmd: vk::CommandBuffer, layout: vk::PipelineLayout) {
        let bytes = bytemuck::bytes_of(&self.matrices);
        unsafe { device.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, bytes) };
    }
}

// Good: pure function produces the exact value consumed by the imperative API call.
pub fn compute_camera(pose: &Pose, cfg: &CameraConfig, aspect: f32) -> CameraUniform {
    let inv_view = Mat4::from_rotation_translation(pose.rot, pose.pos).to_cols_array_2d();
    let inv_proj = Mat4::perspective_infinite_reverse_rh(cfg.fov_y, aspect, cfg.near)
        .inverse()
        .to_cols_array_2d();
    CameraUniform { inv_view, inv_proj, position_and_fov: pose.pos.extend(cfg.fov_y).to_array() }
}

pub fn push_camera(device: &ash::Device, cmd: vk::CommandBuffer, layout: vk::PipelineLayout, camera: &CameraUniform) {
    let bytes = bytemuck::bytes_of(camera);
    unsafe { device.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, bytes) };
}
```

---

## 4.2 Two-tier discipline

```rust
// Cold / orchestration path: optimize for readability and intent.
pub fn active_light_names(lights: &[AreaLight]) -> Vec<&str> {
    lights.iter().filter(|light| light.enabled).map(|light| light.name.as_str()).collect()
}

// Hot / system path: caller-owned output slice, zero per-call allocation, flat indexed loop.
pub fn fill_light_weights(powers: &[f32], areas: &[f32], inv_total_flux: f32, out: &mut [f32]) {
    debug_assert_eq!(powers.len(), areas.len());
    debug_assert_eq!(powers.len(), out.len());

    for i in 0..powers.len() {
        out[i] = powers[i] * areas[i] * inv_total_flux;
    }
}
```

---

## 4.3 Least power: parameters, visibility, and mutability

```rust
// Bad (too wide): shutter silently couples to GI config via `&AppConfig`.
fn shutter_step(cfg: &AppConfig, frame_dt: f32) -> ShutterStep {
    let open = frame_dt * (cfg.shutter.angle_deg / 360.0);
    ShutterStep { open, samples: cfg.shutter.samples, max_bounces: cfg.gi.bounces }
}

// Bad (cluttered plumbing): unpacking cohesive fields forces a sparse multi-line signature.
fn shutter_step(
    angle_deg: f32,
    samples: u32,
    curve: ShutterCurve,
    shutter_time: f32,
    frame_dt: f32,
    max_bounces: u32,
) -> ShutterStep {
    let base_dt = if shutter_time > 0.0 { shutter_time } else { frame_dt };
    ShutterStep { open: base_dt * (angle_deg / 360.0), samples, curve, max_bounces }
}

// Good: pass the existing sub-struct and make any cross-domain input explicit.
fn shutter_step(shutter: &ShutterConfig, frame_dt: f32, max_bounces: u32) -> ShutterStep {
    let base_dt = if shutter.time > 0.0 { shutter.time } else { frame_dt };
    ShutterStep { open: base_dt * (shutter.angle_deg / 360.0), samples: shutter.samples, curve: shutter.curve, max_bounces }
}
```

```rust
// Bad: trivial getters/setters that add noise without enforcing any invariant.
pub struct Viewport { width: u32, height: u32 }
impl Viewport {
    pub fn width(&self) -> u32 { self.width }
    pub fn set_width(&mut self, width: u32) { self.width = width; }
}

// Good: plain `pub` fields when no invariant exists; keep private only when methods enforce one (1.3).
pub struct Viewport { pub width: u32, pub height: u32 }
```

---

## 5. Invariants and Error Handling

```rust
// Bad: opaque error drops root cause and context.
pub fn load_shader(path: &Path) -> Result<Vec<u32>, ()> {
    let bytes = std::fs::read(path).map_err(|_| ())?;
    parse_spirv(&bytes).map_err(|_| ())
}

// Good: structured, traceable error preserving both context and underlying source.
#[derive(Debug, thiserror::Error)]
pub enum ShaderError {
    #[error("failed to read shader `{path}`")]
    Read { path: PathBuf, #[source] source: std::io::Error },
    #[error("invalid SPIR-V in `{path}`: {reason}")]
    InvalidSpirv { path: PathBuf, reason: String },
}

pub fn load_shader(path: &Path) -> Result<Vec<u32>, ShaderError> {
    let bytes = std::fs::read(path)
        .map_err(|source| ShaderError::Read { path: path.to_path_buf(), source })?;
    parse_spirv(&bytes)
        .map_err(|reason| ShaderError::InvalidSpirv { path: path.to_path_buf(), reason })
}
```

```rust
// Host/hardware hazard guard (`assert!` stays active in release).
pub fn write_gpu_slice<T: bytemuck::Pod>(buf: &mut GpuBuffer, offset_bytes: u64, data: &[T]) {
    let bytes = bytemuck::cast_slice(data);
    assert!(offset_bytes.is_multiple_of(align_of::<T>() as u64), "misaligned GPU write");
    assert!(offset_bytes + bytes.len() as u64 <= buf.size(), "GPU buffer write out of bounds");
    buf.copy_bytes(offset_bytes, bytes);
}

// Math-domain internal invariant (`debug_assert!` checked in tests and verification builds).
pub fn eval_lambert(albedo: Vec3, n: Vec3, wi: Vec3) -> Vec3 {
    debug_assert!(n.is_normalized() && wi.is_normalized());
    debug_assert!(albedo.min_element() >= 0.0 && albedo.max_element() <= 1.0);

    let ndl = n.dot(wi).max(0.0);
    albedo * (ndl * std::f32::consts::FRAC_1_PI)
}
```

---

## 6. Conventions

```rust
// Bad: raw magic EMA constant in config hides the effective averaging window.
pub struct TemporalConfig { pub alpha: f32 } // 0.05 = ??? samples

// Good: store effective sample count N as the authoritative parameter and derive alpha.
pub struct TemporalConfig { pub effective_samples: f32 }

pub fn ema_alpha(effective_samples: f32) -> f32 {
    debug_assert!(effective_samples >= 0.0);
    1.0 / (effective_samples + 1.0)
}

pub fn blend_temporal(history: Vec3, current: Vec3, cfg: &TemporalConfig) -> Vec3 {
    history.lerp(current, ema_alpha(cfg.effective_samples))
}
```

```rust
// Controlled generics: small generic shell over a non-generic inner helper.
pub fn upload_slice<T: bytemuck::Pod>(buf: &mut GpuBuffer, offset_bytes: u64, data: &[T]) {
    upload_bytes(buf, offset_bytes, align_of::<T>() as u64, bytemuck::cast_slice(data));
}

fn upload_bytes(buf: &mut GpuBuffer, offset_bytes: u64, align_bytes: u64, bytes: &[u8]) {
    assert!(offset_bytes.is_multiple_of(align_bytes), "misaligned GPU write");
    assert!(offset_bytes + bytes.len() as u64 <= buf.size(), "GPU buffer write out of bounds");
    buf.copy_bytes(offset_bytes, bytes);
}
```

---

## 7. Testing Style

```rust
// Bad: vague name, asserts on private field, copy-pasted boundary cases.
#[test]
fn test_ema() {
    let cfg = TemporalConfig { effective_samples: 0.0 };
    assert!((ema_alpha(cfg.effective_samples) - 1.0).abs() < 1e-6);
    let cfg2 = TemporalConfig { effective_samples: 1.0 };
    assert!((ema_alpha(cfg2.effective_samples) - 0.5).abs() < 1e-6);
    let cfg3 = TemporalConfig { effective_samples: 9.0 };
    assert!((ema_alpha(cfg3.effective_samples) - 0.1).abs() < 1e-6);
}

// Good: behavior-stating name, flat table-driven boundary cases, observable contract.
#[test]
fn ema_alpha_maps_effective_samples_to_blend_weight() {
    let cases = [(0.0, 1.0), (1.0, 0.5), (9.0, 0.1), (19.0, 0.05)];
    for (samples, expected) in cases {
        assert!((ema_alpha(samples) - expected).abs() < 1e-6, "samples={samples}");
    }
}
```
