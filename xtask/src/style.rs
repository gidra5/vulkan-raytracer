// Deferred rules that risk false positives or conflict with stock rustfmt:
// - `4.2/out-param`: flag non-private fns returning `()` / `Result<(), _>`
//   with `&mut Vec`/`HashMap`/`HashSet`/`BTreeSet` unless marked `// hot-path`.
// - Short single-arm `if cond { stmt; }` formatting.

mod bindings;
mod layout;
mod modules;

use std::fmt;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};

use proc_macro2::Span;
use syn::{Attribute, File, ItemImpl, Type};

const IGNORED_DIRS: [&str; 6] =
  ["target", "assets", "docs", "shaders", "crates", ".git"];
const BOM: &str = "\u{feff}";

/// One style diagnostic at a workspace-relative path or module.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Violation {
  file: String,
  line: usize,
  rule: &'static str,
  message: String,
}

impl Violation {
  fn new(
    file: &str,
    line: usize,
    rule: &'static str,
    message: impl Into<String>,
  ) -> Self {
    let file = file.to_owned();

    Self { file, line, rule, message: message.into() }
  }
}

impl fmt::Display for Violation {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "{}:{} [{}] {}", self.file, self.line, self.rule, self.message)
  }
}

/// Keeps the source path attached to each rule's findings.
struct Diagnostics<'a> {
  file: &'a str,
  violations: Vec<Violation>,
}

impl Diagnostics<'_> {
  fn report(
    &mut self,
    line: usize,
    rule: &'static str,
    message: impl Into<String>,
  ) {
    let violation = Violation::new(self.file, line, rule, message);
    self.violations.push(violation);
  }
}

/// The syntax and module identity needed for cross-file dependency checks.
struct ParsedFile {
  module: String,
  ast: File,
}

/// Runs file-local rules in path order, then checks each crate for cycles.
pub(super) fn check(root: &Path) -> Result<Vec<Violation>, String> {
  let mut violations = Vec::new();

  for directory in source_dirs(root) {
    let mut files = Vec::new();

    for path in rust_files(&directory) {
      let src = read_source(&path)?;
      let ast = syn::parse_file(&src).map_err(|error| {
        format!("failed to parse `{}`: {error}", path.display())
      })?;

      let relative = path.strip_prefix(root).unwrap_or(&path);
      let file = relative.to_string_lossy().replace('\\', "/");
      violations.extend(check_file(&file, &src, &ast));

      let relative = path.strip_prefix(&directory).unwrap_or(&path);
      let module = module_path(relative);
      files.push(ParsedFile { module, ast });
    }

    violations.extend(modules::check_acyclic(&files));
  }

  Ok(violations)
}

/// Rewrites only sources that need a safe fix and returns the file count.
pub(super) fn fix(root: &Path) -> Result<usize, String> {
  let directories = source_dirs(root);
  let mut changed = 0;

  for path in directories.iter().flat_map(|dir| rust_files(dir)) {
    let original = read_source(&path)?;
    let updated = fix_source(&original).map_err(|error| {
      format!("failed to fix `{}`: {error}", path.display())
    })?;
    if updated == original {
      continue;
    }

    fs::write(&path, updated).map_err(|error| {
      format!("failed to write `{}`: {error}", path.display())
    })?;
    changed += 1;
  }

  Ok(changed)
}

fn check_file(file: &str, src: &str, ast: &File) -> Vec<Violation> {
  let mut diagnostics = Diagnostics { file, violations: Vec::new() };

  layout::check(src, ast, &mut diagnostics);
  bindings::check_boolean_naming(ast, &mut diagnostics);
  modules::check_order(ast, &mut diagnostics);
  modules::check_disjoint_clusters(ast, &mut diagnostics);
  bindings::check_redundant_getter_setter(ast, &mut diagnostics);

  diagnostics.violations
}

fn fix_source(src: &str) -> Result<String, String> {
  let formatted = layout::fix(src)?;

  modules::fix_use_order(formatted)
}

fn source_dirs(root: &Path) -> Vec<PathBuf> {
  let mut dirs = Vec::new();
  let src = root.join("src");
  if src.is_dir() {
    dirs.push(src);
  }

  let crates = root.join("crates");
  for parent in [root, &crates] {
    if !parent.is_dir() {
      continue;
    }

    for dir in entries(parent) {
      let name = dir.file_name().and_then(|name| name.to_str());
      let ignored = name.is_some_and(|name| IGNORED_DIRS.contains(&name));
      if ignored || !dir.is_dir() {
        continue;
      }

      let src = dir.join("src");
      if dir.join("Cargo.toml").is_file() && src.is_dir() {
        dirs.push(src);
      }
    }
  }

  dirs.sort();
  dirs.dedup();

  dirs
}

fn rust_files(directory: &Path) -> Vec<PathBuf> {
  let mut paths = Vec::new();
  collect_rust_files(directory, &mut paths);
  paths.sort();

  paths
}

fn collect_rust_files(directory: &Path, paths: &mut Vec<PathBuf>) {
  for path in entries(directory) {
    if path.is_dir() {
      collect_rust_files(&path, paths);
    } else if path.extension().is_some_and(|ext| ext == "rs") {
      paths.push(path);
    }
  }
}

fn entries(directory: &Path) -> Vec<PathBuf> {
  let path = directory.display();
  let entries = match fs::read_dir(directory) {
    Ok(entries) => entries,
    Err(error) => {
      eprintln!("xtask: skipping `{path}`: {error}");

      return Vec::new();
    }
  };

  let mut paths = Vec::new();

  for entry in entries {
    match entry {
      Ok(entry) => paths.push(entry.path()),
      Err(error) => eprintln!("xtask: skipping entry in `{path}`: {error}"),
    }
  }

  paths
}

fn read_source(path: &Path) -> Result<String, String> {
  fs::read_to_string(path)
    .map_err(|error| format!("failed to read `{}`: {error}", path.display()))
}

fn module_path(relative: &Path) -> String {
  let path = relative.with_extension("");
  let stem = path.file_name().and_then(|name| name.to_str());
  let parts = match stem {
    Some("main" | "lib" | "mod") => path.parent().unwrap_or(&path),
    _ => &path,
  };

  let mut module = String::from("crate");
  for part in parts {
    module.push_str("::");
    module.push_str(&part.to_string_lossy());
  }

  module
}

fn byte_range(src: &str, ast: &File, span: Span) -> Range<usize> {
  // syn strips the BOM and shebang before proc_macro2 assigns byte offsets.
  let bom = if src.starts_with(BOM) { BOM.len() } else { 0 };
  let offset = bom + ast.shebang.as_ref().map_or(0, String::len);
  let range = span.byte_range();

  offset + range.start..offset + range.end
}

fn contains_comment(text: &str) -> bool {
  text.contains("//") || text.contains("/*")
}

fn impl_self_type_name(implementation: &ItemImpl) -> Option<String> {
  let Type::Path(path) = implementation.self_ty.as_ref() else { return None };

  path.path.segments.last().map(|segment| segment.ident.to_string())
}

fn has_cfg_test(attrs: &[Attribute]) -> bool {
  attrs.iter().any(|attr| {
    if !attr.path().is_ident("cfg") {
      return false;
    }

    // Only inspect top-level names. Other cfg predicates may have nested input.
    let mut found = false;
    let _ = attr.parse_nested_meta(|meta| {
      if meta.path.is_ident("test") {
        found = true;
      }

      Ok(())
    });

    found
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  fn lint_snippet(file: &str, src: &str) -> Vec<Violation> {
    let ast = syn::parse_file(src).expect("valid snippet");

    check_file(file, src, &ast)
  }

  #[test]
  fn struct_shorthand_flags_collapsible_multiline_and_skips_wide_or_const() {
    let bad = lint_snippet(
      "src/a.rs",
      r#"
fn f(name: &str, line: usize) -> Violation {
  Violation {
    file: name.to_string(),
    line,
    rule: "2.1/example",
    message: format!("bad `{name}`"),
  }
}
"#,
    );
    assert_eq!(bad.len(), 1);
    assert_eq!(bad[0].rule, "2.1/struct-shorthand");

    let ok = lint_snippet(
      "src/a.rs",
      r#"
const SPEC: Spec = Spec {
  first_value: 1,
  second_value: 2,
};

fn f(name: &str, line: usize) -> (Violation, Wide) {
  let file = name.to_string();
  let rule = "2.1/example";
  let message = format!("bad `{name}`");
  let v = Violation { file, line, rule, message };

  let w = Wide {
    alpha_field_name: 1,
    beta_field_name: 2,
    gamma_field_name: 3,
    delta_field_name: 4,
    epsilon_field_name: 5,
  };

  (v, w)
}
"#,
    );
    assert!(ok.is_empty(), "{ok:?}");
  }

  #[test]
  fn split_field_receiver_flags_broken_access_and_allows_method_chains() {
    let bad = lint_snippet(
      "src/a.rs",
      r#"
fn f(ctx: &Ctx) {
  ctx
    .device
    .reset_command_pool(ctx.pool);
}
"#,
    );
    assert_eq!(bad.len(), 1);
    assert_eq!(bad[0].rule, "2.1/split-field-receiver");

    let ok = lint_snippet(
      "src/a.rs",
      r#"
fn f(ctx: &Ctx, xs: &[u32]) {
  ctx.device.reset_command_pool(ctx.pool);
  let _sum: u32 = xs
    .iter()
    .copied()
    .sum();
}
"#,
    );
    assert!(ok.is_empty(), "{ok:?}");
  }

  #[test]
  fn wrapped_condition_flags_dangling_brace_and_allows_compact_guard() {
    let bad = lint_snippet(
      "src/a.rs",
      r#"
fn f(xs: &[Option<u32>]) {
  for opt in xs {
    if let Some(x) = opt
      && *x > 10
    {
      if *x > 10
        && *x < 20
      {
        continue;
      }
    }
  }
}
"#,
    );
    assert_eq!(bad.len(), 2);
    assert!(bad.iter().all(|v| v.rule == "2.1/wrapped-condition"));

    let ok = lint_snippet(
      "src/a.rs",
      r#"
fn f(xs: &[Option<u32>]) {
  for opt in xs {
    let matched = opt.filter(|&x| x > 10);
    if let Some(x) = matched {
      let in_range = x < 20;
      if in_range {
        continue;
      }
    }
  }
}
"#,
    );
    assert!(ok.is_empty(), "{ok:?}");
  }

  #[test]
  fn let_else_semicolon_fixes_short_guards_and_skips_overlong_lines() {
    let src = r#"
fn f(opt: Option<u32>, long: Option<u32>) -> Result<u32, ()> {
  let Some(x) = opt else {
    return Ok(0);
  };
  let Some(y) = function_name_that_would_exceed_eighty_columns(long) else {
    return Ok(0);
  };
  let Some(z) = opt else { /* keep */ return Ok(0); };
  Ok(x + y + z)
}
"#;
    let bad = lint_snippet("src/a.rs", src);
    assert_eq!(bad.len(), 1);
    assert_eq!(bad[0].rule, "2.1/let-else-semicolon");

    let fixed = fix_source(src).expect("fix source");
    let after = lint_snippet("src/a.rs", &fixed);
    assert!(after.is_empty(), "{after:?}\n{fixed}");
    assert!(fixed.contains("return Ok(0)\n  };"));
    assert!(fixed.contains("return Ok(0);\n  };"));
    assert!(fixed.contains("/* keep */ return Ok(0);"));
  }

  #[test]
  fn multiline_closure_flags_and_auto_fixes_including_nested() {
    let src = r#"
fn f(xs: &[f32]) -> Vec<f32> {
  xs.iter().map(|x|
    [x].iter().map(|y|
      y * 2.0
    ).sum()
  ).collect()
}
"#;
    let bad = lint_snippet("src/a.rs", src);
    assert_eq!(bad.len(), 2);
    assert!(bad.iter().all(|v| v.rule == "2.1/multiline-closure"));

    let fixed = fix_source(src).expect("fix source");
    let after = lint_snippet("src/a.rs", &fixed);
    assert!(after.is_empty(), "{after:?}\n{fixed}");
  }

  #[test]
  fn boolean_rules_catch_negated_names_and_single_use_negated_guard() {
    let bad = lint_snippet(
      "src/a.rs",
      r#"
struct S { not_visible: bool }
fn f(depth: f32, hit: f32) -> f32 {
  let visible = depth <= hit;
  if !visible { return 0.0; }
  1.0
}
"#,
    );
    let rules: Vec<&str> = bad.iter().map(|v| v.rule).collect();
    assert_eq!(rules, ["2.2/negated-bool", "2.2/single-use-negated-guard"]);

    let multi_use_ok = lint_snippet(
      "src/a.rs",
      r#"
fn f(depth: f32, hit: f32) -> bool {
  let visible = depth <= hit;
  if !visible { return false; }
  visible
}
"#,
    );
    assert!(multi_use_ok.is_empty(), "{multi_use_ok:?}");
  }

  #[test]
  fn negated_guard_counts_macro_uses_and_shadowing_initializers() {
    let src = r#"
fn f() {
  let ready = check();
  if !ready { return; }
  let ready = refresh(ready);
  if !ready { return; }
  log!(status(ready));
  let ready = check_again();
  if !ready { return; }
  let (ready, _) = pair();
  consume(ready);
}
"#;
    let violations = lint_snippet("src/a.rs", src);

    assert_eq!(violations.len(), 1);
    assert_eq!(violations[0].rule, "2.2/single-use-negated-guard");
    assert_eq!(violations[0].line, 8);
  }

  #[test]
  fn module_order_reports_late_constants_and_skips_layout_assertions() {
    let src = r#"
struct Camera;
const _: () = assert!(size_of::<Camera>() == 0);
const LIMIT: u32 = 8;
"#;
    let violations = lint_snippet("src/a.rs", src);

    assert_eq!(violations.len(), 1);
    assert_eq!(violations[0].rule, "3.4/module-order");
    assert_eq!(violations[0].line, 4);
  }

  #[test]
  fn import_order_groups_standard_external_and_local_imports() {
    let src = r#"mod sub;

use sub::Helper;
use glam::Vec3;
use std::path::Path;

pub fn api(_p: &Path, _v: Vec3, _h: Helper) {}
"#;
    let bad = lint_snippet("src/a.rs", src);
    assert_eq!(bad.len(), 2);
    assert!(bad.iter().all(|v| v.rule == "3.4/use-order"));

    let fixed = fix_source(src).expect("fix use order");
    let after = lint_snippet("src/a.rs", &fixed);
    assert!(after.is_empty(), "{after:?}\n{fixed}");
    let imports = "use std::path::Path;\n\nuse glam::Vec3;\n\nuse sub::Helper;";
    assert!(fixed.contains(imports));
  }

  #[test]
  fn sorting_imports_preserves_leading_code_and_comments() {
    let src = "mod a; /* keep */ use a::A;\r\nuse std::fmt;\r\n";
    let expected = "mod a; /* keep */ use std::fmt;\r\n\r\nuse a::A;\r\n";

    assert_eq!(fix_source(src).expect("sort imports"), expected);

    let commented = "use lib::A;\n// attached to fmt\nuse std::fmt;\n";
    assert_eq!(fix_source(commented).expect("keep comments"), commented);
  }

  #[test]
  fn fixes_preserve_unicode_and_source_prefixes() {
    let src = "\u{feff}#!/usr/bin/env rust-script
fn f() {
  let café = |x|
    x + 1;
  let Some(π) = n else { return; };
}
";
    let expected = src.replace("x + 1", "{x + 1}").replace("return;", "return");

    let fixed = fix_source(src).expect("fix UTF-8 source");

    assert_eq!(fixed, expected);
    assert_eq!(fix_source(&fixed).expect("repeat fix"), fixed);
  }

  #[test]
  fn disjoint_clusters_flags_unrelated_imports_and_ignores_pure_helpers() {
    let bad = lint_snippet(
      "src/mixed.rs",
      r#"
use glam::Vec3;
use gltf::Gltf;

pub fn load(doc: Gltf) -> usize { doc.meshes().count() }
pub fn origin() -> Vec3 { Vec3::ZERO }
"#,
    );
    assert_eq!(bad.len(), 1);
    assert_eq!(bad[0].rule, "3.2/disjoint-clusters");

    let pure_ok = lint_snippet(
      "src/math.rs",
      r#"
pub fn a(x: f32) -> f32 { x + 1.0 }
pub fn b(y: f32) -> f32 { y * 2.0 }
"#,
    );
    assert!(pure_ok.is_empty(), "{pure_ok:?}");
  }

  #[test]
  fn module_paths_use_parent_names_for_crate_and_directory_roots() {
    let cases = [
      ("main.rs", "crate"),
      ("lib.rs", "crate"),
      ("style/mod.rs", "crate::style"),
      ("style/layout.rs", "crate::style::layout"),
    ];

    for (source, expected) in cases {
      assert_eq!(module_path(Path::new(source)), expected, "{source}");
    }
  }

  #[test]
  fn module_cycle_reports_the_dependency_path() {
    let sources =
      [("crate::a", "use crate::b::B;"), ("crate::b", "use crate::a::A;")];
    let files = sources.map(|(module, src)| {
      let ast = syn::parse_file(src).expect("valid import");

      ParsedFile { module: module.into(), ast }
    });

    let violations = modules::check_acyclic(&files);

    assert_eq!(violations.len(), 1);
    assert_eq!(violations[0].rule, "3.2/module-cycle");
    let expected = "cyclic module dependency: crate::a -> crate::b -> crate::a";
    assert_eq!(violations[0].message, expected);
  }

  #[test]
  fn module_cycle_follows_bare_submodule_imports() {
    let sources = [
      ("crate::parent", "mod child; use child::Child;"),
      ("crate::parent::child", "use super::Parent;"),
    ];
    let files = sources.map(|(module, src)| {
      let ast = syn::parse_file(src).expect("valid import");

      ParsedFile { module: module.into(), ast }
    });

    let violations = modules::check_acyclic(&files);

    assert_eq!(violations.len(), 1);
    assert_eq!(violations[0].rule, "3.2/module-cycle");
    let expected = "cyclic module dependency: crate::parent -> \
                    crate::parent::child -> crate::parent";
    assert_eq!(violations[0].message, expected);
  }

  #[test]
  fn getter_setter_flags_trivial_pair_and_allows_readonly_getter() {
    let bad = lint_snippet(
      "src/view.rs",
      r#"
pub struct Viewport { width: u32 }
impl Viewport {
  pub fn width(&self) -> u32 { self.width }
  pub fn set_width(&mut self, width: u32) { self.width = width; }
}
"#,
    );
    assert_eq!(bad.len(), 1);
    assert_eq!(bad[0].rule, "4.3/trivial-getter-setter");

    let readonly_ok = lint_snippet(
      "src/view.rs",
      r#"
pub struct Viewport { width: u32 }
impl Viewport {
  pub fn width(&self) -> u32 { self.width }
}
"#,
    );
    assert!(readonly_ok.is_empty(), "{readonly_ok:?}");
  }
}
