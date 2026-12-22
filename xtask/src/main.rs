mod style;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const USAGE: &str = "usage: cargo xtask <lint | fix>";

fn main() -> ExitCode {
  let args: Vec<String> = env::args().skip(1).collect();
  let cmd = args.first().map(String::as_str);
  let result = match cmd {
    Some("lint") => run_lint(&workspace_root()),
    Some("fix") => run_fix(&workspace_root()),
    _ => Err(USAGE.into()),
  };
  match result {
    Ok(true) => ExitCode::SUCCESS,
    Ok(false) => ExitCode::FAILURE,
    Err(error) => {
      eprintln!("xtask: {error}");
      ExitCode::FAILURE
    }
  }
}

fn run_lint(root: &Path) -> Result<bool, String> {
  let fmt_ok = run_cargo(root, &["fmt", "--all", "--", "--check"])?;
  let clippy_ok = run_cargo(
    root,
    &["clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
  )?;
  let style_ok = run_style_check(root)?;
  Ok(fmt_ok && clippy_ok && style_ok)
}

fn run_fix(root: &Path) -> Result<bool, String> {
  let fixed = apply_style_fixes(root)?;
  if fixed > 0 {
    eprintln!("xtask: auto-fixed custom style rules in {fixed} file(s)");
  }
  let clippy_ok = run_cargo(
    root,
    &[
      "clippy",
      "--workspace",
      "--all-targets",
      "--fix",
      "--allow-dirty",
      "--allow-staged",
    ],
  )?;
  let fmt_ok = run_cargo(root, &["fmt", "--all"])?;
  let style_ok = run_style_check(root)?;
  Ok(clippy_ok && fmt_ok && style_ok)
}

fn run_style_check(root: &Path) -> Result<bool, String> {
  let mut violations = Vec::new();
  for src_dir in workspace_src_dirs(root) {
    style::check_crate_src(root, &src_dir, &mut violations)?;
  }
  for violation in &violations {
    eprintln!("{violation}");
  }
  Ok(violations.is_empty())
}

fn apply_style_fixes(root: &Path) -> Result<usize, String> {
  let mut changed = 0;
  for src_dir in workspace_src_dirs(root) {
    changed += style::fix_crate_src(&src_dir)?;
  }
  Ok(changed)
}

fn run_cargo(root: &Path, args: &[&str]) -> Result<bool, String> {
  let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".into());
  let status =
    Command::new(&cargo).args(args).current_dir(root).status().map_err(
      |error| format!("failed to run `{cargo} {}`: {error}", args.join(" ")),
    )?;
  Ok(status.success())
}

fn workspace_root() -> PathBuf {
  let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
  manifest_dir.parent().unwrap_or(manifest_dir).to_path_buf()
}

fn workspace_src_dirs(root: &Path) -> Vec<PathBuf> {
  let mut dirs = Vec::new();
  push_if_src(root, &mut dirs);
  collect_member_srcs(root, &mut dirs);
  let crates_dir = root.join("crates");
  if crates_dir.is_dir() {
    collect_member_srcs(&crates_dir, &mut dirs);
  }
  dirs.sort();
  dirs.dedup();
  dirs
}

fn collect_member_srcs(parent: &Path, out: &mut Vec<PathBuf>) {
  let Ok(entries) = fs::read_dir(parent) else { return };
  for entry in entries.flatten() {
    let dir = entry.path();
    let skip = !dir.is_dir()
      || matches!(
        dir.file_name().and_then(|n| n.to_str()),
        Some("target" | "assets" | "docs" | "shaders" | "crates" | ".git")
      );
    if skip {
      continue;
    }
    if dir.join("Cargo.toml").is_file() {
      push_if_src(&dir, out);
    }
  }
}

fn push_if_src(crate_dir: &Path, out: &mut Vec<PathBuf>) {
  let src = crate_dir.join("src");
  if src.is_dir() {
    out.push(src);
  }
}
