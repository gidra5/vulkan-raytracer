---
name: style-review
description: Run a focused semantic code-style and structural polish pass on modified Rust files against docs/code-style.md, docs/code-style-examples.md, and docs/implementation.md. Use after an implementation is settled, before committing, or when asked to review, audit, or polish code style.
---

# Style & Structure Polish Pass

Executes the "thorough once working" review pass from [docs/code-style.md](../../../docs/code-style.md#15-maintenance-trade-offs-and-review-discipline) on modified files only. A refactor workflow, so it must not break or change behavior of the code.

## 1. Scope & Mechanical Baseline

1. Identify modified and newly added `.rs` files (`git status --short`, `git diff`). Do not audit untouched files unless a change directly interacts with them, for example through downstream or upstream users of code.
2. Run `cargo xtask fix` followed by `cargo xtask lint`. Fix any remaining Clippy or custom-rule failures first so the semantic audit focuses only on what tooling cannot check.
3. Read [docs/code-style.md](../../../docs/code-style.md) and consult [docs/code-style-examples.md](../../../docs/code-style-examples.md) for any rule in doubt. Read [docs/implementation.md](../../../docs/implementation.md) if the diff touches GPU structs, shaders, or crate dependencies.

## 2. Semantic Audit Checklist

Inspect each changed file against the non-mechanical criteria:

- **Simplicity & dependencies (1.2, 1.4):** Remove pass-through wrappers, speculative abstractions, and unnecessary dependencies (prefer `std` or a small attributed helper when only a sliver of a crate is used).
- **Single source of truth & data separation (1.3, 3.3):** Derive values instead of mirroring copies (or encapsulate caches behind mutators); separate noisy defaults/presets/descriptor tables from interfaces.
- **Tech debt & suppressions (1.5):** Delete dead code, unused flags, and obsolete toggles; verify every `#[allow(...)]` has a concrete justification.
- **Compactness & intermediate values (2.1):** Restructure sparse 1–2 token wrapped lines into meaningful intermediate values and flat early returns.
- **Naming & type-encoded distinctions (2.2):** Check tight domain names, full words (unless standard convention), and generic-local fallbacks (`info`, `tmp`) only where domain names repeat context or hurt compactness. Check newtype vs. primitive+assert using the **low unwrap-tax gate + (confusable domain noun OR ≥ 3 cross-boundary repetitions)** criterion. Verify positive boolean naming.
- **Scope & comments (2.3, 2.4):** Bound multi-screen phases in `{ ... }`. Remove comments narrating obvious code; keep `///` on public APIs, `// SAFETY:` on `unsafe`, and brief 1–2 line comments for non-obvious precision/perf deviations.
- **Semantic compression & coupling (3.1, 3.2):** Apply the synchronous-change test (split flag-driven coincidental reuse); move finite static mappings, parameter specs, or orderings into `const` LUTs; eliminate sparse one-off cross-module imports and keep dependencies flowing inward.
- **Architecture, tier & least power (4.1, 4.2, 4.3):** Keep pure core logic separable from GPU/I/O shell; match cold-readability vs. hot-predictability tiers; narrow parameters (`&cfg.sub` over `&AppConfig`) without creating sparse signatures; keep fields, functions, and bindings private/immutable by default.
- **Errors, invariants & conventions (5, 6):** Ensure errors preserve causes (`#[source]` / `.with_context()`) and are never swallowed silently; verify `assert!` (host/hardware hazards) vs. `debug_assert!` (math/internal invariants); store EMA parameters as `effective_samples` ($N$); push large generic bodies into non-generic helpers.
- **Testing style (7):** Tests verify non-trivial logic, invariants, edge cases, or confirmed regressions (no tautologies), assert on observable contracts rather than internals, use behavior-stating names, and stay flat and deterministic.
- **GPU & build hygiene (`implementation.md`, when applicable):** Shared CPU/GPU structs use `#[repr(C)]`, `bytemuck::Pod`, `bytemuck::Zeroable`, and `const` size/offset assertions.

## 3. Apply & Verify

1. Apply clear, behavior-preserving improvements directly; leave deliberate trade-offs intact and note why (1.5).
2. Run `cargo xtask fix`, `cargo xtask lint`, and `cargo test --workspace --locked`.
3. Report concisely: files audited, concrete style/structure improvements made, verification results, and any intentional trade-offs left as-is or introduced.
