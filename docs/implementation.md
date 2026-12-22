# Implementation & Build Conventions

Prerequisites: [Code Style & Structural Guidelines](code-style.md) (specifically [1.3 Single source of truth](code-style.md#13-single-source-of-truth), [5. Invariants & Error Handling](code-style.md#5-invariants--error-handling), and [6. Conventions](code-style.md#6-conventions)).

---

## 1. CPU/GPU Data Layouts

Define shared CPU/GPU structs once using `#[repr(C)]`, `bytemuck::Pod`, and `bytemuck::Zeroable`, paired with `const` size and field-offset assertions matching the Slang shader layout (cross-checked against SPIR-V reflection in tests).

```rust
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CameraUniform {
    pub inv_view: [[f32; 4]; 4],
    pub inv_proj: [[f32; 4]; 4],
    pub position_and_fov: [f32; 4],
}
const _: () = assert!(size_of::<CameraUniform>() == 144);
const _: () = assert!(std::mem::offset_of!(CameraUniform, position_and_fov) == 128);
```

---

## 2. Build-Performance Hygiene (Rust)

- **Crate isolation:** Keep heavy dependencies (`ash`, `winit`, `egui`, `gltf`, `image`, `exr`) isolated inside their owning workspace crates so edits to rendering/app code do not recompile them.
- **Compile-time overhead:** Avoid unnecessary `#[inline(always)]`, heavy proc macros, and large generated Rust source files (see also controlled generics in [code-style.md](code-style.md#6-conventions)).
- **External shader compilation:** Compile development shaders externally so shader edits never trigger Rust recompilation; embedding precompiled SPIR-V via `include_bytes!` in production builds is fine when startup performance or self-contained distribution justifies it.
