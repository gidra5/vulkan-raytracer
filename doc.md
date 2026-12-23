1. i think we would benefit from some simple rigid body sim to stress test interactivity of the raytracer a bit further, beyond just animation.
2. keep ash as an lower abstraction level binding to vulkan
3. slang for shaders
4. project structure
   1. a crate for framework. things like:
      1. asset and scene loading
      2. pipeline setup
      3. resource management
      4. shader compilation
      5. window setup 
      6. ui setup and components?
      7. basically anything that clutters the app code without helping to understand how it works.
   2. and the app crate itself that implements the renderer, manages app state, stuff like that
   3. docs
   4. 
24. project structure
    vulkan-raytracer/
    ├── .github/
    │   └── workflows/
    ├── assets/
    ├── shaders/
    ├── src/
    │   ├── main.rs
    │   ├── lib.rs
    │   ├── app/
    │   ├── gpu/
    │   │   ├── context.rs
    │   │   ├── buffer.rs
    │   │   ├── image.rs
    │   │   ├── pipeline.rs
    │   │   ├── acceleration.rs
    │   │   └── swapchain.rs
    │   ├── renderer/
    │   ├── input/
    │   ├── physics/
    │   ├── scene/
    │   ├── assets/
    │   ├── camera/
    │   ├── gui/
    │   ├── profiling/
    │   └── config/
    ├── tests/
    ├── benches/
    ├── docs/
    ├── Cargo.toml
    ├── Cargo.lock
    ├── rust-toolchain.toml
    └── AGENTS.md
5. the code should be readable, at least within the app crate, but ideally across the project as well
   1. keep noisy configuration and their actual interfaces in separate files
   2. no extensive commenting in actual code, but ok in definitions for structs and interfaces
   3. group lines by chunks of meaningful work
   4. keep nesting limited. both syntactic, functional and modular. So we dont make excessively deep blocks of code, we dont make excessively deep logical call stacks (so recursion is fine, as logically its a single function), and we dont make excessively atomic modules.
   5. keep lines reasonably utilized. if some code leaves many lines very sparse with relatively few informative tokens, try to restructure code.
   6. specific changes should stay in specific files. ideally no change spans more than a few files.
6. ui is no the focus. simple settings tabs with inputs and be done.
7. debug outputs
8. conscious about costs like:
   1. memory usage
   2. memory bandwidth
   3. memory traffic
   4. utilization
   5. throughput
   6. latency
   7. parallelization
   8. synchronization
   9. occupancy
   10. driver overhead
9.  glam for math is ok
10. sdf tracing as another part of hybrid approach
11. sampling adapted to denoising and reconstruction (FAST, blue noise, etc)
12. analytic direct light
13. ema convention - express rate in effective count N as a=1/(N+1)
14. gltf, image, exr, meshopt, lod gen for asset preprocess and load
15. scene support
    1.  PBR materials
    2.  Multiple meshes and instances
    3.  Hierarchical transforms
    4.  Emissive surfaces
    5.  Punctual lights
    6.  HDR environment maps
    7.  Cameras
    8.  Animations, skinning and advanced material extensions can come later.
16. Shader hot reloading
    1.  notify for filesystem watching
    2.  Vulkan SDK glslc or slangc for compilation
    3.  spirv-val for validation
    4.  SPIR-V reflection for checking resource bindings and memory layouts
17. testing
    1.  unit tests. These should run without a GPU.
        - Ray-triangle intersection
        - Bounding boxes
        - Camera projections
        - Transformation matrices
        - Random sampling distributions
        - Material calculations
        - Asset loading
        - CPU/GPU structure layout compatibility
    2.  Rendering regression tests. 
        1.  For every important rendering feature, maintain a small reference scene and an expected image using a fixed configuration
        2.  Compare the resulting image against a reference using numerical tolerances.
        3.  For stochastic rendering, I'd use a combination of:
            - Mean absolute error
            - RMSE
            - Structural similarity
            - Pixel difference heatmaps
            - NaN and infinity detection
    3. cargo test	Standard tests
    4. cargo-nextest	Faster test execution and reporting. optional
    5. proptest	Mathematical invariant testing
    6. insta	Snapshot testing for structured data
    7. criterion	CPU benchmarks
    8. Vulkan validation layers	for Vulkan API correctness
18. Headless rendering
19. GPU data structures	bytemuck with explicit layouts
20. Error handling	anyhow + thiserror
21. CPU parallelism	rayon when needed
22. decoupled input processing, rendering and presentation. That way we can present with most up to date input while next frame renders.
23. similarly, decoupled ui and scene rendering, so that ui responsiveness is independent of scene rendering delays
24. ci running all tests, builds, formatting and lints checks
25. hybrid rendering
    1.  raster
    2.  hwrt
    3.  ssrt
    4.  sdf raymarch
    5.  neural
26. render graph
27. 
28. profiling
    1.  NVIDIA Nsight Graphics	GPU and ray-tracing analysis
    2.  RenderDoc	Frame and resource inspection where supported
    3.  Tracy	CPU profiling and frame timelines
    4.  Vulkan timestamp queries	GPU pass timings
    5.  tracing	Structured application diagnostics
29. I'd include a small AGENTS.md describing:
    - Project architecture and conventions
    - Build and test commands
    - Vulkan resource ownership rules
    - Shader compilation and validation
    - Coordinate systems and matrix conventions
    - CPU/GPU memory layout conventions
    - Reference rendering procedures
    - Performance measurement methodology
30. I'd also maintain a few focused documents:
        docs/
        ├── architecture.md
        ├── rendering.md
        ├── testing.md
        └── experiments.md 
31. ui structure:
    1.  general principles
        1.  under each input explain what it does
        2.  for variants selector, for others inputs
        3.  tabs and collapsible lists organize settings
        4.  keep inputs that affect eachother close (such as one disables or hides the other). the relations should be explicitly specified in ui
        5.  keep inputs and tabs responsive independent of actual renderer performance
        6.  keep loaders that present actual progress of loading, preprocessing, or other work.
        7.  pausable renderer, so we can free computational and memory resources (useful so that i can inspect the app while you work/test things)
    2. one floating box with tabs for
       1. scene 
          1. selection
          2. scene variants
          3. parameters specific to them if they demo something like materials, lighting, etc
          4. camera poses
          5. camera tracks/clips and object animation
             1. play/stop
             2. speed
             3. loop
             4. camera animations can also animate camera settings, so change shutter time, aperture, lenses, projection parameters, etc
       2. controls
          1. movement speed
          2. run speed
          3. camera speed
          4. wasd moves camera
          5. ctrl moves down
          6. space moves up
          7. shift speeds up
          8. scroll wheel scales camera so that its easier to look for finer details near surface.
          9. left button picks objects, kind of like gmod/HalfLife/source engine
          10. frame by frame rendering for camera tracks with "<" and ">" buttons
       3. camera settings
          1. projection type (ortho, perspective, panini, fisheye)
             1. projection - ortho
             2. viewport size (w, h, d)
             3. projection - perspective
             4. fov
             5. near/far plane
             6. fov orientation
             7. projection - panini
             8. distance
             9. compression
          2. aperture
             1. texture based - white transmits, black blocks, gray blocks partially.
             2. shape - circle, square, polygon, some other shape. controls bloom and dof patterns.
             3. size parameter - defines physical size of the aperture. controls dof circle of confusion, exposure per s
          3. lens configuration - a model of camera with multiple lenses, simulated lens system. drives lens flare, diffraction and dispersion. Simple model is basically a single thin lens with aperture infront and shutter behind it.
          4. dof, focus distance
          5. shutter response. 
             1. shape - step, linear, sine, hann, beta, ease, gaussian, exp
             2. shutter time - how long is one frame (real for perf or simulated for quality).
             3. shutter angle - how long is shutter open within one frame. Ratio of effective exposure time and shutter time.
             4. defines effective exposure (total received energy), which then controls bloom strength and autoexposure
          6. bloom. strength controlled by exposure, diffraction size controlled by aperture size.
          7. lens flare
          8. (auto)exposure
          9. tonemapping
       4.  budgeting
           1.  priority - perf. dont wait until 
           2.  frame rate/time target
           3.  memory target
           4.  priority - quality. dont present until given quality is met
           5.  error/variance target
           6.  resolution target
       5.  rendering
       6.  sampling
       7.  denoising
       8.  reconstruction
       9.  presentation
       10. debug
       11. metrics
           1.  frametime by phase and total
           2.  frame error/variance
           3.  memory usage

| Phase | Goal                                               |
| ----- | -------------------------------------------------- |
| 0 ✅   | Modern Rust toolchain, Vulkan SDK, working window  |
| 1     | Project structure, developer commands, testing, CI |
| 2     | Vulkan resource management, validation, profiling  |
| 3     | GUI integration and shader hot reloading           |
| 4     | Scene representation and glTF loading              |
| 5     | BLAS, TLAS and first hardware-traced triangle      |
| 6     | Headless rendering and image regression testing    |
| 7     | Physically based path tracing                      |
| 8     | MIS, NEE, importance sampling                      |
| 9     | Denoising, temporal accumulation, ReSTIR           |
| 10    | Advanced rendering experiments                     |

| Technology             | Purpose                                        | Priority  |
| ---------------------- | ---------------------------------------------- | --------- |
| Vulkan compute shaders | Custom GPU algorithms                          | Essential |
| CUDA                   | Custom neural kernels and GPU processing       | High      |
| TensorRT               | Optimized neural network inference             | High      |
| PyTorch                | Training and prototyping                       | High      |
| ONNX                   | Model interchange                              | High      |
| Slang                  | Differentiable shaders and GPU experimentation | High      |
| Burn                   | Rust-native ML experimentation                 | Optional  |
| CubeCL                 | Rust-based GPU compute experimentation         | Optional  |
investigate Vulkan–CUDA interoperability
verify actual Tensor Core utilization through profiling

| Technique                    | Tool                      | Priority     |
| ---------------------------- | ------------------------- | ------------ |
| Unit and integration testing | `cargo test`, `nextest`   | Essential    |
| Property-based testing       | `proptest`                | Essential    |
| Fuzzing                      | `cargo-fuzz`, `libFuzzer` | High         |
| Mutation testing             | `cargo-mutants`           | High         |
| Snapshot testing             | `insta`                   | High         |
| Code coverage                | `cargo-llvm-cov`          | High         |
| Undefined behavior detection | Miri                      | High         |
| Concurrency testing          | `loom`                    | Later        |
| Formal verification          | Kani                      | Experimental |
| GPU correctness              | Vulkan validation layers  | Essential    |
| Visual regression            | Custom framework          | Essential    |

| Component         | Property to verify                                               |
| ----------------- | ---------------------------------------------------------------- |
| Transformations   | Inverse transformation approximately recovers the original point |
| Ray intersections | A valid hit lies on both the ray and the primitive               |
| Bounding boxes    | Every contained primitive lies within its bounds                 |
| BVH               | Traversal agrees with brute-force intersection                   |
| Sampling          | Generated directions respect the intended domain                 |
| BRDF              | Energy conservation within numerical tolerance                   |
| Camera            | Projection and unprojection agree                                |
| Render graph      | Resources are initialized before being read                      |
| GPU allocator     | Live allocations never overlap                                   |

Good fuzzing targets include:
- glTF and GLB loading
- Texture decoding
- Scene deserialization
- Shader reflection
- Mesh processing
- BVH construction
- Render graph compilation
- Resource allocation logic
I'd start with CPU-side components

Metamorphic testing
Another technique I'd introduce is testing how output should change when inputs are transformed.

For example:
- Doubling light intensity should double linear radiance in an applicable scene.
- Moving the entire scene, camera and lights together should preserve the rendered image.
- Reordering equivalent scene instances should preserve the result within tolerance.
- Rotating an environment map and camera consistently should preserve the corresponding view.
- Increasing Monte Carlo sample counts should reduce expected variance.
These tests can detect subtle rendering errors even when we don't have a ground-truth image.

Statistical testing
Path tracing is stochastic, so ordinary deterministic tests are insufficient.

I'd include statistical checks for:
- Sampling distribution correctness
- Estimator bias
- Variance reduction
- Monte Carlo convergence
- Energy conservation
- Random number generation
We should use multiple seeds, confidence intervals and appropriate numerical tolerances to prevent flaky tests.

Differential testing
This may be our most valuable graphics-specific testing technique.

We could maintain multiple implementations of the same algorithm and compare their results.
Examples include:
- CPU ray intersections versus hardware ray tracing
- CPU matrix calculations versus shader calculations
- Brute-force lighting versus optimized sampling
- FP32 inference versus FP16 inference
- PyTorch models versus TensorRT inference
- Reference path tracing versus hybrid rendering
This is particularly useful when implementing research papers.

Mutation testing
I'm particularly interested in cargo-mutants for this project.
This is especially valuable for:
- Intersection algorithms
- Floating-point boundary conditions
- Resource lifetime logic
- Render graph dependencies
- Synchronization calculations
- Sampling algorithms

| Tool                       | Purpose                                   |
| -------------------------- | ----------------------------------------- |
| Criterion                  | CPU algorithm benchmarks                  |
| Vulkan timestamp queries   | Per-pass GPU timings                      |
| Vulkan pipeline statistics | Graphics pipeline workload                |
| Tracy                      | CPU/GPU timeline visualization            |
| NVIDIA Nsight Graphics     | Graphics and ray-tracing profiling        |
| NVIDIA Nsight Systems      | CPU, Vulkan and CUDA interaction          |
| NVIDIA Nsight Compute      | CUDA kernel analysis                      |
| NVIDIA NVML                | GPU temperature, clocks, power and memory |
| PresentMon                 | Frame presentation and pacing             |
| TensorRT `trtexec`         | Neural inference benchmarking             |

What we should measure
General performance
- Average FPS
- Median frame time
- P95, P99 and P99.9 frame times
- Frame-time variance
- CPU submission time
- GPU execution time
- Startup time
- Shader compilation time
- Scene loading time
- Peak VRAM consumption
- Power consumption
- Energy per frame
- GPU pass performance
Ray-tracing metrics
- Rays per second
- Rays per pixel
- Average path length
- Shadow ray count
- Ray termination distribution
- BLAS and TLAS construction time
- Acceleration structure memory consumption
- Traversal efficiency
- Shader divergence
Neural rendering metrics
- Inference latency
- Training iteration time
- Tensor Core utilization
- FP32 versus FP16 versus INT8 performance
- Model memory footprint
- Vulkan–CUDA synchronization overhead
- Tensor conversion overhead
- Reconstruction quality

3. Image quality benchmarking
This is equally important to performance for our experiments.
Metric	Measures
MSE	Mean squared error
RMSE	Root mean squared error
PSNR	Signal reconstruction quality
SSIM	Structural similarity
FLIP	Perceptual differences in rendered images
LPIPS	Learned perceptual similarity
Temporal error	Flickering and instability
Relative radiance error	HDR lighting accuracy
Variance	Monte Carlo noise
I'd particularly investigate FLIP, Microsoft's and NVIDIA researchers' work on perceptual differences between rendered images, alongside conventional numerical metrics.


Ultimately, I'd want us to answer questions such as:
- Which algorithm produces the best image within 8 ms?
- Which algorithm reaches a target quality fastest?
- How much VRAM does each technique require?
- Does neural inference justify its synchronization overhead?
- Which algorithm remains stable when the camera moves?

Every benchmark should capture enough metadata to reproduce it:
- Git commit
- GPU model
- Driver version
- Compiler version and optimization settings
- Shader hashes
- Scene and model hashes
- Rendering configuration
- Random seeds
- GPU clocks and temperature
- Neural network weights and precision
I'd generate machine-readable JSON or CSV results and an interactive HTML report containing graphs, timings, rendered images and difference heatmaps.


                  Rendering framework
                          │
          ┌───────────────┼───────────────┐
          ▼               ▼               ▼
      Correctness     Performance       Quality
          │               │               │
     Properties       GPU timings      References
     Fuzzing          Profiling        Perceptual error
     Mutations        Memory           Convergence
     Differential     Power            Temporal stability
          │               │               │
          └───────────────┼───────────────┘
                          ▼
                  Experiment reports

proptest supports automatic failure persistence

I'd establish a project-wide rule that every confirmed defect must leave behind a reproducible regression test. This should apply equally to property testing, fuzzing, manual debugging and visual inspection.

i think its worth also making use of asserts, unreachable and stuff like that for testing. We need to proptest/fuzzy test the app/framework/units so that they are never triggered. I'd make invariant-driven development a core principle of this project.

| Mechanism          | Purpose                                             |
| ------------------ | --------------------------------------------------- |
| `assert!`          | Critical invariants enforced in every build         |
| `debug_assert!`    | Expensive internal consistency checks               |
| `assert_eq!`       | Expected state and structural relationships         |
| `unreachable!()`   | Logically impossible execution paths                |
| `const` assertions | Compile-time invariants, including GPU data layouts |
| `Result<T, E>`     | Expected failures and invalid external inputs       |
| Rust type system   | Prevent invalid states from being constructed       |

optimized builds drop all asserts

| Level       | What we generate                                           |
| ----------- | ---------------------------------------------------------- |
| Unit        | Numbers, vectors, matrices, rays, triangles                |
| Subsystem   | Meshes, scenes, allocation requests, render graphs         |
| Framework   | Sequences of resource and rendering operations             |
| Application | User interactions, configuration changes, lifecycle events |

stateful property-based testing, also known as model-based testing.

After every operation, we verify invariants:
- No unexpected panic.
- No invalid resource references.
- No use-after-free.
- No synchronization violations.
- No unexpected resource leaks.
- No Vulkan validation errors.
- No hangs or deadlocks.
- Consistent application state.

4. GPU-side assertions
I'd extend this philosophy into shaders as well.

We could implement a shader assertion mechanism backed by a GPU diagnostic buffer.

Conceptually:
GPU_ASSERT(isFinite(radiance));
GPU_ASSERT(pdf >= 0.0);
GPU_ASSERT(materialId < materialCount);
GPU_ASSERT(bounce <= maxBounces);
When an assertion fails, the shader records diagnostic information:
- Assertion identifier
- Shader identifier
- Pixel coordinates
- Ray index
- Bounce number
- Relevant variable values
- Random seed
The CPU reads the diagnostic buffer and reports a structured test failure.

This would be extremely useful for tracking rare NaNs, fireflies, invalid material references and numerical instability in path tracing.

I'd eventually document these in AGENTS.md and our engineering guidelines:
- Every nontrivial internal invariant should be expressed in types or executable assertions.
- Every public input boundary should handle invalid data gracefully.
- Every unsafe block must document its safety requirements.
- Every unexpected panic discovered during testing is a defect.
- Every confirmed defect receives a permanent regression case.
- Assertions must never contain required side effects.
- Safety-critical checks must remain active in release builds.
- Verification builds must exercise expensive internal consistency checks.
- GPU validation failures must fail automated GPU tests.
- Tests must verify meaningful output correctness alongside crash freedom.

keeping application state transitions, rendering decisions, resource lifetime management and scene processing separable from actual GPU execution would let us exercise millions of generated scenarios without requiring a physical GPU for every test.

Separate shader compilation completely
Cargo workspace architecture

I'd implement:
- Runtime shader hot reloading.
- Independent shader compilation.
- Dependency tracking for shader includes.
- Content-based shader caching.
- Parallel shader compilation.
- Vulkan pipeline caching.
- Preservation of working pipelines on compilation failure.
I'd avoid embedding development shaders using include_bytes!, because changing an embedded shader would also invalidate the Rust compilation unit.

For distribution builds, embedding precompiled shaders remains an option.

The same principle applies to neural network weights, scene files and experiment configurations.

Other conventions:
- Avoid unnecessary #[inline(always)].
- Keep public generic interfaces small.
- Move complex generic implementations into nongeneric helper functions where practical.
- Avoid excessive procedural macros.
- Avoid generating large amounts of Rust source code.

5. Keep expensive dependencies isolated
We should actively manage the dependency graph.
| Dependency         | Where it belongs                  |
| ------------------ | --------------------------------- |
| `ash`              | GPU crate                         |
| `winit`            | Window/application integration    |
| `egui`             | GUI crate                         |
| `gltf`             | Asset crate                       |
| `image`, `exr`     | Asset and image processing crates |
| CUDA bindings      | Neural crate                      |
| TensorRT bindings  | Neural crate                      |
| `proptest`         | Development dependencies          |
| `criterion`        | Benchmark dependencies            |
| Python integration | Separate tooling                  |

8. Build performance observability
I'd treat build time as another metric we benchmark alongside renderer performance.

| Tool                    | Purpose                                 |
| ----------------------- | --------------------------------------- |
| `cargo build --timings` | Compilation bottlenecks                 |
| `cargo tree`            | Dependency analysis                     |
| `cargo tree -d`         | Duplicate dependency versions           |
| `cargo llvm-lines`      | Generated LLVM IR and generic expansion |
| `cargo bloat`           | Binary size analysis                    |
| `cargo machete`         | Unused dependencies                     |
| `hyperfine`             | Repeatable command benchmarking         |
| `rustc` self-profiling  | Detailed compiler analysis              |


10. Keep automated verification fast
Given our earlier discussion about property testing, mutation testing and fuzzing, we should also separate fast development checks from comprehensive verification.

On save
  └── rust-analyzer / cargo check

During development
  ├── Affected unit tests
  ├── Small property-test runs
  └── Shader validation

Before commit
  ├── Formatting
  ├── Clippy
  ├── Regression corpus
  └── Standard tests

CI
  ├── Workspace verification
  ├── Extended property tests
  ├── Rendering regression
  └── Build performance tracking

Scheduled
  ├── Mutation testing
  ├── Extended fuzzing
  └── Full benchmarking


performance aware design
plan app design such that we optimally utilize hw and dont do unnecessary work

split setup, each phase should have a deliverable, each should be small and commited

skills