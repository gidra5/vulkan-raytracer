mod style;

use std::env;
use std::path::Path;
use std::process::{Command, ExitCode};

const USAGE: &str = "usage: cargo xtask <lint | fix>";
const FORMAT: &[&str] = &["fmt", "--all"];
const CLIPPY_CHECK: &[&str] =
  &["clippy", "--workspace", "--all-targets", "--", "-D", "warnings"];
const CLIPPY_FIX: &[&str] = &[
  "clippy",
  "--workspace",
  "--all-targets",
  "--fix",
  "--allow-dirty",
  "--allow-staged",
];

fn main() -> ExitCode {
  let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
  let root = manifest.parent().unwrap_or(manifest);
  let result = match env::args().nth(1).as_deref() {
    Some("lint") => run_lint(root),
    Some("fix") => run_fix(root),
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
  let clippy_ok = run_cargo(root, CLIPPY_CHECK)?;
  let style_ok = run_style_check(root)?;

  Ok(fmt_ok && clippy_ok && style_ok)
}

fn run_fix(root: &Path) -> Result<bool, String> {
  let clippy_ok = run_cargo(root, CLIPPY_FIX)?;

  // Width-sensitive fixes need rustfmt's layout as input.
  let fmt_ok = run_cargo(root, FORMAT)?;
  let fixed = style::fix(root)?;
  let reformat_ok = if fixed == 0 {
    true
  } else {
    eprintln!("xtask: auto-fixed custom style rules in {fixed} file(s)");
    run_cargo(root, FORMAT)?
  };

  let style_ok = run_style_check(root)?;

  Ok(clippy_ok && fmt_ok && reformat_ok && style_ok)
}

fn run_style_check(root: &Path) -> Result<bool, String> {
  let violations = style::check(root)?;

  for violation in &violations {
    eprintln!("{violation}");
  }

  Ok(violations.is_empty())
}

fn run_cargo(root: &Path, args: &[&str]) -> Result<bool, String> {
  let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".into());
  let result = Command::new(&cargo).args(args).current_dir(root).status();
  let status = result.map_err(|error| {
    format!("failed to run `{cargo} {}`: {error}", args.join(" "))
  })?;

  Ok(status.success())
}
