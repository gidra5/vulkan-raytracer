# Code Style & Structural Guidelines

General style, structural, and maintenance guidelines. Each guideline states a concrete, observable criterion rather than subjective rules. Treat these as engineering defaults to exercise judgment with, not rigid dogma—when a real constraint conflicts with a rule, make the trade-off explicit.

Extended Bad/Good walkthroughs live in [code-style-examples.md](code-style-examples.md); consult it when applying an unfamiliar rule or during a polish pass (1.5).

---

## 1. Core Principles

### 1.1 Dependency order (docs, modules, and code)
- **Within a doc:** Introduce foundational concepts, definitions, and criteria early, then reuse them by section reference further down rather than restating them.
- **Across docs:** When a document builds on concepts defined elsewhere, link the prerequisite doc/section explicitly at the top or point of use instead of duplicating the explanation.
- **Across modules and crates:** Keep dependencies acyclic and flowing inward toward core foundations (3.2).
- **Within a source file:** Place foundational declarations (imports, constants/LUTs, types) before the logic that uses them, while keeping logic itself **headline-first** (public entrypoints before private helpers, 3.4) to stay consistent with idiomatic Rust.

### 1.2 KISS and least accidental complexity
Start with the simplest, most straightforward solution that solves the problem, minimizing **accidental complexity**—structures, layers, wrappers, and patterns that exist only to organize code rather than model the problem domain. Introduce extra abstraction, indirection, generality, or optimization only when justified by a concrete, measurable objective (an actual requirement, invariant, or profiled bottleneck).

### 1.3 Single source of truth
Every authoritative fact—constants, config defaults, data layouts, binding schemas, derived state, and documentation conventions—lives in **one** canonical definition. Derive, compute, or reference it elsewhere rather than mirroring copies that can drift out of sync ([examples](code-style-examples.md#13-single-source-of-truth)).

**Optimization trade-off:** Be mindful of the runtime cost of recomputing derived values. When direct derivation becomes expensive in a hot path, maintaining an incremental or cached derived value is justified—encapsulate all mutations behind the owning struct's methods so the cache cannot drift from its source.

### 1.4 Native-first and minimal dependencies
Prefer the standard library, idiomatic language features, and built-in tooling before adding third-party dependencies ([examples](code-style-examples.md#14-native-first-and-minimal-dependencies)).
- **Copy small conveniences:** If only a small self-contained helper is needed from an external library, copy or adapt that code directly (with source attribution and license compliance) rather than adding a crate dependency.
- **Adoption threshold (complexity vs. boilerplate):** Introduce a third-party dependency when most of its capability is genuinely used, it encapsulates non-trivial domain complexity (e.g., `ash`, `winit`, `gltf`), or the footprint of local helpers and repeated boilerplate grows large enough that an explicit dependency meaningfully reduces duplication and maintenance cost.
- **Shallow dependency tree:** Keep the overall dependency graph small and shallow, avoiding crates that pull large transitive trees for narrow functionality.

### 1.5 Maintenance, trade-offs, and review discipline
- **Critical thinking and trade-off re-evaluation:** Every guideline here sits between competing extremes—weigh the actual trade-off for the situation and choose the best compromise rather than pushing any rule to an extreme. Periodically re-evaluate past compromises as the project evolves, because assumptions that once justified an optimization, abstraction, or split may no longer hold.
- **Coarse during implementation, thorough once working:** Follow these principles coarsely while building so style polish never stalls progress. Once an implementation is complete and verified working, run an in-depth style and structure pass (tracking dirty/modified files so unchanged areas are not re-audited unnecessarily).
- **Defer mechanical checks to tooling:** Rely on `rustfmt`, `clippy`, and compiler lints for mechanical formatting and hygiene rather than policing them by hand. Keep automated lints conservative with near-zero false positives so every warning is directly actionable; never suppress a lint without a brief justification.
- **Zero accumulated tech debt:** Actively remove dead code, unused config flags, obsolete branches, and abandoned functionality as designs evolve. Keep exploratory alternatives in separate branches rather than piling unmaintained toggles onto the main path.

---

## 2. Formatting, Naming, Scope & Comments

### 2.1 Compact formatting, meaningful intermediate values, and sparse lines
Prefer compact, well-utilized lines under `rustfmt` (use `#[rustfmt::skip]` only sparingly when aligned tables genuinely read better), and group statements into logical phases separated by single blank lines ([examples](code-style-examples.md#21-compact-formatting-and-meaningful-intermediate-values)).

When formatting breaks code into many sparse 1–2 token lines or hard-to-scan chains, restructure equivalently so it formats compactly:
- Decompose complex expressions into **meaningful intermediate values** so each line names one clear quantity and both expressions stay compact.
- Flatten nested branches with early returns, or flatten the conditions themselves (e.g., tuple `match`, `let ... else`, or combined predicates) when early return does not fit cleanly.
- **Multi-line closures:** Whenever a closure spans more than one line—even if the return expression fits on one line (params on line 1, body on line 2)—use an explicit `{ ... }` body:

```rust
let weights: Vec<f32> = lights.iter().map(|light| {
    light.power * light.area * inv_total_flux
}).collect();
```

### 2.2 Naming and type-encoded distinctions
- **Tight domain naming:** Prefer concise domain names (`mesh`, `sample`, `weight`, `stride`), single-word where clear, and full words over abbreviations unless the abbreviation is standard domain/ecosystem convention (`fov`, `dt`, `pdf`, `vk`, `cmd`, `ubo`, `n`, `wi`, `wo`). Fall back to generic locals (`info`, `tmp`, `next`) only when a domain name would merely repeat adjacent context or cannot be stated reasonably concisely without hurting line compactness (2.1) ([examples](code-style-examples.md#22-naming-and-type-encoded-distinctions)).
- **Types over typed names (and countering type-schema bloat):** Encode units, coordinate spaces, and distinct IDs in **enforced types** (`Duration`, `Radians`, `WorldPos`, `MeshId`) so variable names stay short and clean; use unit/space suffixes (`size_bytes`, `fov_rad`) only where the type system or boundary erases that distinction (raw `#[repr(C)]` GPU structs, FFI `u64` offsets, shaders, or non-distinct aliases). Introduce a newtype/value type over a primitive + assertion (5) only when it passes the **low unwrap-tax gate**—callers mostly store, pass, index, or call methods on the type rather than immediately unwrapping `.0` for raw arithmetic—**and** meets at least one justification:
  1. *Confusable domain noun:* names a domain unit, coordinate space, entity, or handle sharing the same underlying primitive with another concept across a struct or API boundary (e.g., `Radians` vs. `Degrees`, `WorldPos` vs. `ViewPos`, `MeshId` vs. `MaterialId`).
  2. *Cross-boundary repetition:* enforces an invariant (even a structural or mathematical one like `UnitVec3` or `NonEmptySlice`) that would otherwise be re-asserted at ≥ 3 cross-module boundaries.

```rust
// Internal Rust API: enforced domain types keep names clean and prevent unit/space mix-ups.
pub struct Radians(pub f32);
pub struct WorldPos(pub Vec3);
pub fn camera_ray(origin: WorldPos, fov: Radians, timeout: Duration) -> Ray { ... }

// Raw GPU/FFI boundary (type distinction erased): unit suffix preserves clarity.
pub fn allocate_buffer(size_bytes: u64, align_bytes: u64) -> Result<GpuBuffer, GpuError> { ... }
```

- **Booleans:** Name state/field booleans positively for what `true` means (`visible`, `active`, `dirty`—never `not_visible`). For a single-use branch condition, name the local for the positive check outcome so the branch avoids negation; when the same boolean is checked in both polarities across multiple sites, prefer the positive connotation (`visible`). Use `is_`/`has_` on predicate methods (`is_empty()`, `has_alpha()`) per Rust convention:

```rust
let occluded = depth > hit_depth;
if occluded { return Vec3::ZERO; } // single-use condition: reads without `!`
```

### 2.3 Variable scope, shadowing, and code blocks
Keep variable declarations close to their usage—ideally within the same screen—so short local names stay obvious from context ([examples](code-style-examples.md#23-variable-scope-shadowing-and-code-blocks)).
- **Short, immediate-use steps:** Keep them flat and freely shadow short local names across consecutive steps (e.g., `let info = ...;` immediately before `create_buffer(..., &info)`) instead of adding artificial scopes solely to prevent collisions. Value-returning block expressions (`let x = { ... };`) remain useful when bundling local setup improves readability.
- **Large multi-screen phases with distant usage:** Group the phase inside a `{ ... }` block so its temporaries cannot bleed into later phases across screens.

### 2.4 Comments on contracts and deviations
- Put doc comments (`///`) on structs, enums, traits, config fields, and public APIs, and `// SAFETY:` on every `unsafe` block stating the upheld invariant.
- Omit comments that narrate obvious implementation steps.
- Inside implementation bodies, brief comments (1–2 lines) **are** justified whenever the code deviates from the obvious or simpler approach (1.2)—for example, a precision cast to prevent cancellation or choosing linear search over binary search after profiling. Put longer derivations or design rationale in `docs/` ([examples](code-style-examples.md#24-comments-on-contracts-and-deviations)).

---

## 3. Factoring & Module Structure

### 3.1 Semantic compression
Apply KISS (1.2) and single source of truth (1.3) via **semantic compression**: write concrete logic inline first, and factor helpers, structs, tables, or modules once real usage proves shared semantics. Avoid pass-through wrapper chains that add call depth without compressing shared logic (recursion is fine where it naturally expresses one operation, e.g., tree traversal) ([examples](code-style-examples.md#31-semantic-compression)).
- **Functions (synchronous-change test):** Two pieces of code are semantically the same when they **change synchronously** together. If similar-looking code evolves independently across sites, either an update was missed (a bug) or the sites represent distinct concepts that only look alike by coincidence—keep distinct concepts separate rather than forcing a flag-heavy shared abstraction.
- **Data (struct grouping):** Values and fields that consistently move, update, and change together share semantics and belong in a single struct (e.g., `ImageUse`, `Viewport`, `SurfaceHit`).
- **Lookup tables (LUTs):** Isolate finite domain mappings, parameter/coefficient tables, and structural relations that types omit (such as priority orderings, scores, or membership sets) in declarative `const` data rather than scattered procedural branching. Keep closed behavioral dispatch in exhaustive `match` (or traits for open polymorphism):

```rust
struct SurfaceFormatSpec { format: vk::Format, bytes_per_pixel: u32, srgb: bool }

const PREFERRED_FORMATS: [SurfaceFormatSpec; 2] = [
    SurfaceFormatSpec { format: vk::Format::B8G8R8A8_SRGB, bytes_per_pixel: 4, srgb: true },
    SurfaceFormatSpec { format: vk::Format::R8G8B8A8_SRGB, bytes_per_pixel: 4, srgb: true },
];
```

- **Modules (folder proximity):** Files that change together should live close together in the folder tree. When a change repeatedly jumps between deep branches, move shared code up to their common parent (or place them side by side) rather than enforcing arbitrary directory-depth caps.

### 3.2 Cohesion, coupling, and dependency flow
- **Localized changes and disjoint-cluster splits:** A conceptual change should touch only a few files. Split a file along **disjoint import/state/usage clusters**: inspect its `use` list, fields, and internal calls—when items partition into subsets with mostly disjoint imports, state, or helper usage, split along that cut. Keep tightly connected items together regardless of raw line count ([examples](code-style-examples.md#32-cohesion-coupling-and-dependency-flow)).
- **Acyclic inward flow and sparse imports:** Keep module dependencies acyclic and flowing strictly inward from high-level orchestration/UI toward low-level domain/core layers. When module `A` imports a symbol from `B` for a single isolated call site among unrelated items, prefer moving that glue into `B`, passing a plain value, or extracting a narrow bridge whenever it reduces total module-graph edges.

### 3.3 Separate noisy definitions and data from interfaces and logic
Keep repetitive declarations and data instances—low-level API descriptor tables, binding schemas, UI layouts, and concrete configuration defaults/presets—in separate files from the types, interfaces, and algorithms that use them. Applying single source of truth (1.3) with a **centralized hierarchical root config** (e.g., `AppConfig`) and a companion defaults/presets file keeps the schema scannable while keeping all default values in one place ([examples](code-style-examples.md#33-separate-noisy-definitions-and-data)).

### 3.4 Canonical module declaration order
Order items within a source file predictably from top to bottom (mirroring dependency order, 1.1) so any module can be scanned in one pass ([examples](code-style-examples.md#34-canonical-module-declaration-order)):
1. Module declarations (`mod`) and `use` imports—grouped with blank lines as `std`, external crates, then `crate::`/`super::`/local modules.
2. Module-level `const` values and lookup tables (compile-time layout assertions `const _: () = ...` stay immediately below their struct).
3. Type, trait, and error definitions alongside their `impl` blocks.
4. Standalone public entrypoints (`pub fn`, `main`).
5. Standalone private helpers.
6. Inline unit tests (`#[cfg(test)] mod tests`).

---

## 4. Interfaces, Visibility & Dataflow

### 4.1 Functional Core, Imperative Shell
Keep core domain logic—math, planning, data transformations, scheduling, and metrics—free of external I/O, OS, and hardware-API side effects and hidden call-order coupling so unit and property tests run cleanly in isolation. Keep stateful I/O, UI, and hardware-API execution in a thin outer shell where ordering is expressed through explicit types or declared resource dependencies ([examples](code-style-examples.md#41-functional-core-imperative-shell)).

"Functional core" does not forbid internal state or `unsafe` (e.g., reusable scratch buffers, caches, or SIMD fast paths). Any state inside core code should remain private, encapsulated inside its owning struct's methods, and unobservable as external call-order requirements.

### 4.2 Two-tier discipline: system/hot-path vs. domain/app code
Separate style trade-offs by execution tier rather than forcing one extreme across the entire codebase ([examples](code-style-examples.md#42-two-tier-discipline)):
- **Domain, orchestration, and cold-path code** optimizes first for readability, clarity, and low cognitive load—idiomatic iterators, ergonomic collections, and direct expression of intent.
- **System, library, and measured hot-path code** (per-frame loops, allocators, BVH/sampling kernels, GPU upload/command recording) prioritizes predictable memory layout, caller-owned/reusable buffers, zero unintended allocations, and indexed/direct loops—without leaking those ergonomics into cold application code.

### 4.3 Least power: parameters, visibility, and mutability
Expose and request the minimum capability needed, balanced against syntactic clutter ([examples](code-style-examples.md#43-least-power-parameters-visibility-and-mutability)):
- **Parameters (using the sparsity criterion, 2.1):**
  1. *Zero-plumbing narrowing:* Pass an existing sub-struct (`&cfg.shutter` from 3.3) or 1–3 values whenever the signature stays compact on one line.
  2. *Keep cohesive structs:* When a function already depends on a cohesive struct `S` and uses several of its fields, pass `&S` directly rather than unpacking into a wrapped argument list or inventing a single-use wrapper.
  3. *New parameter struct `P`:* Introduce `P` only when it removes a cross-module edge (3.2), eliminates unrelated state construction in callers/tests, or groups fields that move and change together across 2+ functions (3.1).
- **Visibility:** Keep fields, functions, and modules private by default; widen to `pub(crate)` or `pub` only when it genuinely simplifies callers or defines a real boundary. Avoid trivial pass-through getters/setters that merely mirror a field—either keep the field private behind invariant-preserving methods (1.3), or if no invariant exists, make the field `pub` directly.
- **Mutability:** Default to immutable bindings and shared references (`&T`); introduce `mut` / `&mut T` only at the narrowest scope where mutation is actually required.

---

## 5. Invariants & Error Handling

Distinguish **operational errors** (expected external/runtime failures—returned as structured `Result`) from **programming errors** (broken internal invariants—enforced via types per 2.2 or assertions below) ([examples](code-style-examples.md#5-invariants-and-error-handling)).

| Mechanism | Use for | Active in `--release`? |
| --- | --- | --- |
| `Result<T, E>` | Operational failures: files, external formats, CLI/config, runtime/API errors (`thiserror` in libraries, `anyhow` at app/CLI edges) | Yes |
| `debug_assert!` | App-internal invariants (math domains, unit vectors, state assumptions), exercised in tests and verification builds | No |
| `assert!` | Cheap host/system-hazard guards where continuing could corrupt hardware/host state, hang drivers, or violate FFI safety | Yes |
| `const` assert | Compile-time invariants (struct sizes, alignments, offsets) | Compile time |
| `unreachable!()` | Logically impossible branches (avoid `unreachable_unchecked()`) | Yes |

**Traceable error discipline:**
- **No opaque errors:** Preserve underlying causes (`#[source]` / `#[from]` in `thiserror`, `.with_context(...)` in `anyhow`) and attach actionable context (operation, path, or identifier). Avoid bare `Result<T, ()>`, `Option` where callers need the failure reason, or mapping errors in a way that discards the original cause.
- **Never swallow errors silently:** Either handle a specific expected failure explicitly, propagate it with context, or log it. Intentional ignores (e.g., best-effort teardown in `Drop`) must be explicit (`let _ = ...;`) with a brief comment when non-obvious.

---

## 6. Conventions

- **EMA smoothing:** Store and configure exponential moving average parameters as **effective sample count** $N$ (the authoritative input in configs, structs, and APIs)—never raw magic $\alpha$ decimals—and derive the blend factor $\alpha = \frac{1}{N + 1}$ from $N$ at point of use ([examples](code-style-examples.md#6-conventions)):

```rust
pub struct TemporalConfig { pub effective_samples: f32 } // authoritative input N

pub fn ema_alpha(effective_samples: f32) -> f32 {
    debug_assert!(effective_samples >= 0.0);
    1.0 / (effective_samples + 1.0)
}
```

- **Controlled generics:** Keep public generic interfaces small and push substantial generic function bodies into non-generic inner helpers to keep code readable and limit monomorphization bloat ([examples](code-style-examples.md#6-conventions)).

---

## 7. Testing Style

Keep tests as clean, readable, and intentional as production code ([examples](code-style-examples.md#7-testing-style)); broader verification strategy (fuzzing, property/differential/visual testing) lives in testing methodology docs.
- **Observable contracts, not internals:** Assert on public outputs, state transitions, and invariants rather than private fields so refactoring internals does not break valid tests.
- **Flat and self-contained:** Use native `#[test]` and standard assertions (`assert_eq!`) directly; avoid deep fixture hierarchies or hidden shared mutable state that obscures test setup.
- **Behavior-stating names:** Name each test for the contract and condition under test (e.g., `minimized_surface_defers_swapchain_creation`), never generic labels (`test_swapchain_1`).
- **Deterministic, minimal inputs:** Use fixed inputs, explicit seeds, or injected clocks rather than wall-clock sleeps or incidental environment state. Compress repetitive boundary cases into small inline case tables (or property tests when behavior should hold across arbitrary constants).
- **Meaningful tests:** Test non-trivial logic, invariants, edge cases, and confirmed regressions—not tautologies (e.g., that a loop loops, trivial arithmetic adds, or pass-through getters return a field)—and assert on meaningful output correctness rather than mere crash freedom.
- **Production clarity bar:** Apply compact formatting, clear naming, and single-source helpers to tests as well; relaxing error propagation (`unwrap()`/`expect()`) is fine in test setup and assertions since panicking is the failure signal.
