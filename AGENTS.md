# Agent Instructions

Vulkan raytracer in Rust (edition 2024, `ash`, `winit`), with an isolated `xtask` workspace member for linting and auto-fixing.

## Commands

| Command                           | Purpose                                                                    |
| --------------------------------- | -------------------------------------------------------------------------- |
| `cargo run --locked`              | Run app (`-- --smoke-test` exits after first presented frame)              |
| `cargo test --locked`             | Run `vulkan-raytracer` unit tests                                          |
| `cargo test --workspace --locked` | Run all tests, including `xtask` custom-rule tests                         |
| `cargo xtask fix`                 | Apply safe style auto-fixes, `clippy --fix`, `cargo fmt --all`, then check |
| `cargo xtask lint`                | Verify `rustfmt --check`, `clippy -D warnings`, and custom style rules     |

## Required Reading Before Editing

- **All Rust code:** read [docs/code-style.md](docs/code-style.md) before writing or editing code.
- **Architecture, module boundaries, or rendering pipeline design:** read [docs/architecture.md](docs/architecture.md) and [docs/rendering-architecture.md](docs/rendering-architecture.md) (consult [docs/architecture-backlog.md](docs/architecture-backlog.md) only when a deferred item's trigger is met).
- **Hot paths, modeling, benchmarking, profiling, or optimization:** read [docs/performance.md](docs/performance.md) and [docs/rendering-performance.md](docs/rendering-performance.md), use [docs/performance-model.md](docs/performance-model.md) and [docs/rendering-performance-model.md](docs/rendering-performance-model.md) for analytical modeling and residual diagnosis, and consult [docs/data-structures.md](docs/data-structures.md) and [docs/performance-techniques.md](docs/performance-techniques.md) for data structures and optimization patterns.
- **GPU layouts, shaders, or crate/dependency changes:** also read [docs/implementation.md](docs/implementation.md).
- **Unfamiliar style rules or polish passes:** consult [docs/code-style-examples.md](docs/code-style-examples.md).

## Workflow & Guardrails

- **Respect user edits:** Do not silently revert or overwrite user changes; if something looks wrong, ask why first.
- **Coarse then thorough ([code-style.md 1.5](docs/code-style.md#15-maintenance-trade-offs-and-review-discipline)):** Follow guidelines coarsely on active changes while building so style polish never stalls progress. Once working, run `cargo xtask fix`, verify `cargo xtask lint` and `cargo test --workspace --locked` pass, and run the `style-review` skill ([.agents/skills/style-review/SKILL.md](.agents/skills/style-review/SKILL.md)) for a project-wide semantic polish pass before committing.
- **Dependencies & lints:** Prefer `std` and small attributed helpers over new crates ([code-style.md 1.4](docs/code-style.md#14-native-first-and-minimal-dependencies)). Never add `#[allow(...)]` without a brief justification comment.
- **Git hygiene:** Never push or rewrite history unless explicitly asked.
