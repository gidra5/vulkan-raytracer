use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use proc_macro2::{LineColumn, TokenStream, TokenTree};
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::{
  Attribute, BinOp, Block, Expr, ExprClosure, ExprIf, ExprPath, File, FnArg,
  ImplItem, Item, ItemImpl, ItemStruct, Local, Member, Pat, Stmt, Type, UnOp,
  UseTree, Visibility,
};

const STD_CRATES: [&str; 3] = ["std", "core", "alloc"];
const LOCAL_ROOTS: [&str; 3] = ["crate", "super", "self"];

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Violation {
  file: String,
  line: usize,
  rule: &'static str,
  message: String,
}

impl fmt::Display for Violation {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "{}:{} [{}] {}", self.file, self.line, self.rule, self.message)
  }
}

struct ParsedFile {
  rel_path: String,
  module: String,
  ast: File,
}

struct IdentUses {
  total: usize,
  negated_if: usize,
}

struct ItemNode {
  name: String,
  refs: HashSet<String>,
  imports: HashSet<String>,
}

pub(crate) fn check_crate_src(
  workspace_root: &Path,
  src_dir: &Path,
  out: &mut Vec<Violation>,
) -> Result<(), String> {
  let mut paths = Vec::new();
  collect_rs_files(src_dir, &mut paths);
  paths.sort();

  let mut files = Vec::with_capacity(paths.len());
  for path in &paths {
    let src = fs::read_to_string(path).map_err(|error| {
      format!("failed to read `{}`: {error}", path.display())
    })?;
    let ast = syn::parse_file(&src).map_err(|error| {
      format!("failed to parse `{}`: {error}", path.display())
    })?;
    let rel_ws = path.strip_prefix(workspace_root).unwrap_or(path);
    let rel_path = rel_ws.to_string_lossy().replace('\\', "/");
    let rel_src = path.strip_prefix(src_dir).unwrap_or(path);
    let module = module_path_from_rel(rel_src);
    files.push(ParsedFile { rel_path, module, ast });
  }

  for file in &files {
    check_file(&file.rel_path, &file.ast, out);
  }
  check_acyclic_modules(&files, out);
  Ok(())
}

pub(crate) fn fix_crate_src(src_dir: &Path) -> Result<usize, String> {
  let mut paths = Vec::new();
  collect_rs_files(src_dir, &mut paths);
  paths.sort();

  let mut changed = 0;
  for path in &paths {
    let original = fs::read_to_string(path).map_err(|error| {
      format!("failed to read `{}`: {error}", path.display())
    })?;
    let updated = fix_source(&original).map_err(|error| {
      format!("failed to fix `{}`: {error}", path.display())
    })?;
    if updated != original {
      fs::write(path, updated).map_err(|error| {
        format!("failed to write `{}`: {error}", path.display())
      })?;
      changed += 1;
    }
  }
  Ok(changed)
}

fn check_file(file: &str, ast: &File, out: &mut Vec<Violation>) {
  check_multiline_closures(file, ast, out);
  check_boolean_naming(file, ast, out);
  check_module_order(file, ast, out);
  check_disjoint_clusters(file, ast, out);
  check_redundant_getter_setter(file, ast, out);
}

fn fix_source(src: &str) -> Result<String, String> {
  let with_braces = fix_multiline_closures(src)?;
  fix_use_order(&with_braces)
}

// --- Safe auto-fix 2.1: Wrap unbraced multi-line closures in `{ ... }` ---

fn fix_multiline_closures(src: &str) -> Result<String, String> {
  let ast = syn::parse_file(src).map_err(|error| error.to_string())?;
  let mut spans = Vec::new();
  collect_unbraced_closure_spans(&ast, &mut spans);
  if spans.is_empty() {
    return Ok(src.to_string());
  }

  let starts = line_start_offsets(src);
  let mut edits: Vec<(usize, &'static str)> =
    Vec::with_capacity(spans.len() * 2);
  for (start, end) in spans {
    let Some(start_byte) = line_col_to_byte(src, &starts, start) else {
      continue;
    };
    let Some(end_byte) = line_col_to_byte(src, &starts, end) else {
      continue;
    };
    edits.push((start_byte, "{ "));
    edits.push((end_byte, " }"));
  }
  edits.sort_by_key(|a| Reverse(a.0));

  let mut out = src.to_string();
  for (offset, text) in edits {
    out.insert_str(offset, text);
  }
  Ok(out)
}

fn collect_unbraced_closure_spans(
  ast: &File,
  out: &mut Vec<(LineColumn, LineColumn)>,
) {
  struct SpanCollector<'a> {
    out: &'a mut Vec<(LineColumn, LineColumn)>,
  }

  impl<'ast> Visit<'ast> for SpanCollector<'_> {
    fn visit_expr_closure(&mut self, closure: &'ast ExprClosure) {
      let start_line = closure.span().start().line;
      let end_line = closure.body.span().end().line;
      if end_line > start_line && !is_braced_expr(&closure.body) {
        self.out.push((closure.body.span().start(), closure.body.span().end()));
      }
      visit::visit_expr_closure(self, closure);
    }
  }

  let mut collector = SpanCollector { out };
  collector.visit_file(ast);
}

// --- Safe auto-fix 3.4: Sort top-level private `use` block into groups ---

fn fix_use_order(src: &str) -> Result<String, String> {
  let ast = syn::parse_file(src).map_err(|error| error.to_string())?;
  let local_mods = declared_submodule_names(&ast.items);
  let starts = line_start_offsets(src);

  let mut entries: Vec<(u8, usize, usize, usize)> = Vec::new();
  for (idx, item) in ast.items.iter().enumerate() {
    match item {
      Item::ExternCrate(_) | Item::Mod(_) => {
        if !entries.is_empty() {
          break;
        }
      }
      Item::Use(item_use)
        if matches!(item_use.vis, Visibility::Inherited)
          && !has_cfg_test(&item_use.attrs) =>
      {
        let Some(group) = use_group_rank(&item_use.tree, &local_mods) else {
          return Ok(src.to_string());
        };
        let Some(start) = line_col_to_byte(src, &starts, item.span().start())
        else {
          return Ok(src.to_string());
        };
        let Some(end) = line_col_to_byte(src, &starts, item.span().end())
        else {
          return Ok(src.to_string());
        };
        entries.push((group, idx, start, end));
      }
      _ => break,
    }
  }

  let already_ordered = entries.windows(2).all(|pair| pair[0].0 <= pair[1].0);
  if entries.len() < 2 || already_ordered {
    return Ok(src.to_string());
  }

  let block_start = line_start_for_offset(&starts, entries[0].2);
  let block_end = entries[entries.len() - 1].3;
  // Bail out if comments sit between `use` statements so no comments are lost.
  for pair in entries.windows(2) {
    let gap = &src[pair[0].3..pair[1].2];
    if gap.contains("//") || gap.contains("/*") {
      return Ok(src.to_string());
    }
  }

  let mut grouped: Vec<(u8, usize, &str)> = entries
    .iter()
    .map(|&(group, idx, start, end)| (group, idx, src[start..end].trim()))
    .collect();
  grouped.sort_by_key(|&(group, idx, _)| (group, idx));

  let newline = if src.contains("\r\n") { "\r\n" } else { "\n" };
  let mut replacement = String::new();
  for (i, &(group, _, text)) in grouped.iter().enumerate() {
    if i > 0 {
      replacement.push_str(newline);
      if grouped[i - 1].0 != group {
        replacement.push_str(newline);
      }
    }
    replacement.push_str(text);
  }

  let mut out = String::with_capacity(src.len() + 8);
  out.push_str(&src[..block_start]);
  out.push_str(&replacement);
  out.push_str(&src[block_end..]);
  Ok(out)
}

fn line_start_offsets(src: &str) -> Vec<usize> {
  let mut starts = vec![0];
  for (i, b) in src.bytes().enumerate() {
    if b == b'\n' {
      starts.push(i + 1);
    }
  }
  starts
}

fn line_col_to_byte(
  src: &str,
  starts: &[usize],
  pos: LineColumn,
) -> Option<usize> {
  let line_start = *starts.get(pos.line.checked_sub(1)?)?;
  let rest = src.get(line_start..)?;
  if pos.column == 0 {
    return Some(line_start);
  }
  let mut chars = rest.char_indices();
  for _ in 0..pos.column {
    chars.next()?;
  }
  let rel = chars.next().map_or(rest.len(), |(offset, _)| offset);
  Some(line_start + rel)
}

fn line_start_for_offset(starts: &[usize], offset: usize) -> usize {
  let idx = starts.partition_point(|&start| start <= offset);
  starts[idx.saturating_sub(1)]
}

// --- Rule 2.1: Multi-line closures require explicit `{ ... }` ---

fn check_multiline_closures(file: &str, ast: &File, out: &mut Vec<Violation>) {
  struct ClosureVisitor<'a> {
    file: &'a str,
    out: &'a mut Vec<Violation>,
  }

  impl<'ast> Visit<'ast> for ClosureVisitor<'_> {
    fn visit_expr_closure(&mut self, closure: &'ast ExprClosure) {
      let start = closure.span().start().line;
      let end = closure.body.span().end().line;
      if end > start && !is_braced_expr(&closure.body) {
        self.out.push(Violation {
          file: self.file.to_string(),
          line: start,
          rule: "2.1/multiline-closure",
          message: "multi-line closure must use an explicit `{ ... }` body"
            .into(),
        });
      }
      visit::visit_expr_closure(self, closure);
    }
  }

  let mut visitor = ClosureVisitor { file, out };
  visitor.visit_file(ast);
}

fn is_braced_expr(expr: &Expr) -> bool {
  matches!(
    expr,
    Expr::Block(_)
      | Expr::Match(_)
      | Expr::If(_)
      | Expr::Loop(_)
      | Expr::While(_)
      | Expr::ForLoop(_)
      | Expr::Async(_)
      | Expr::Unsafe(_)
      | Expr::TryBlock(_)
  )
}

// --- Rule 2.2: Positive boolean naming & no single-use `if !local` ---

fn check_boolean_naming(file: &str, ast: &File, out: &mut Vec<Violation>) {
  struct BoolVisitor<'a> {
    file: &'a str,
    out: &'a mut Vec<Violation>,
  }

  impl<'ast> Visit<'ast> for BoolVisitor<'_> {
    fn visit_item_struct(&mut self, item: &'ast ItemStruct) {
      for field in &item.fields {
        let Some(ident) = &field.ident else { continue };
        let name = ident.to_string();
        if is_bool_type(&field.ty) && is_negated_bool_name(&name) {
          self.out.push(Violation {
            file: self.file.to_string(),
            line: ident.span().start().line,
            rule: "2.2/negated-bool",
            message: format!("boolean field `{name}` uses negated name"),
          });
        }
      }
      visit::visit_item_struct(self, item);
    }

    fn visit_fn_arg(&mut self, arg: &'ast FnArg) {
      if let FnArg::Typed(pat_ty) = arg
        && is_bool_type(&pat_ty.ty)
        && let Some((name, line)) = simple_pat_ident(&pat_ty.pat)
        && is_negated_bool_name(&name)
      {
        self.out.push(Violation {
          file: self.file.to_string(),
          line,
          rule: "2.2/negated-bool",
          message: format!("boolean parameter `{name}` uses negated name"),
        });
      }
      visit::visit_fn_arg(self, arg);
    }

    fn visit_block(&mut self, block: &'ast Block) {
      check_block_booleans(self.file, block, self.out);
      visit::visit_block(self, block);
    }
  }

  let mut visitor = BoolVisitor { file, out };
  visitor.visit_file(ast);
}

fn check_block_booleans(file: &str, block: &Block, out: &mut Vec<Violation>) {
  for (idx, stmt) in block.stmts.iter().enumerate() {
    let Stmt::Local(local) = stmt else { continue };
    let Some((name, line, is_mut, typed_bool)) = inspect_local_binding(local)
    else {
      continue;
    };
    let init_bool =
      local.init.as_ref().is_some_and(|init| is_bool_expr(&init.expr));
    if (typed_bool || init_bool) && is_negated_bool_name(&name) {
      out.push(Violation {
        file: file.to_string(),
        line,
        rule: "2.2/negated-bool",
        message: format!("boolean local `{name}` uses negated name"),
      });
    }
    if is_mut || local.init.is_none() {
      continue;
    }
    let tail = &block.stmts[idx + 1..];
    let uses = count_ident_uses_until_shadow(tail, &name);
    if uses.total == 1 && uses.negated_if == 1 {
      out.push(Violation {
        file: file.to_string(),
        line,
        rule: "2.2/single-use-negated-guard",
        message: format!(
          "single-use local `{name}` is only checked as `if !{name}`; name the positive condition"
        ),
      });
    }
  }
}

fn count_ident_uses_until_shadow(stmts: &[Stmt], target: &str) -> IdentUses {
  struct Counter<'a> {
    target: &'a str,
    uses: IdentUses,
  }

  impl<'ast> Visit<'ast> for Counter<'_> {
    fn visit_expr_if(&mut self, expr_if: &'ast ExprIf) {
      if is_negated_ident(&expr_if.cond, self.target) {
        self.uses.negated_if += 1;
      }
      visit::visit_expr_if(self, expr_if);
    }

    fn visit_expr_path(&mut self, path: &'ast ExprPath) {
      if path.qself.is_none() && path.path.is_ident(self.target) {
        self.uses.total += 1;
      }
      visit::visit_expr_path(self, path);
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
      self.uses.total += count_ident_in_tokens(mac.tokens.clone(), self.target);
    }
  }

  let mut counter =
    Counter { target, uses: IdentUses { total: 0, negated_if: 0 } };
  for stmt in stmts {
    if let Stmt::Local(local) = stmt {
      if let Some(init) = &local.init {
        counter.visit_expr(&init.expr);
        if let Some((_, diverge)) = &init.diverge {
          counter.visit_expr(diverge);
        }
      }
      if pat_binds_ident(&local.pat, target) {
        break;
      }
      continue;
    }
    counter.visit_stmt(stmt);
  }
  counter.uses
}

fn count_ident_in_tokens(stream: TokenStream, target: &str) -> usize {
  let mut count = 0;
  for tree in stream {
    match tree {
      TokenTree::Ident(ident) if ident == target => count += 1,
      TokenTree::Group(group) => {
        count += count_ident_in_tokens(group.stream(), target);
      }
      _ => {}
    }
  }
  count
}

fn inspect_local_binding(local: &Local) -> Option<(String, usize, bool, bool)> {
  match &local.pat {
    Pat::Ident(pat_ident) => {
      let name = pat_ident.ident.to_string();
      let line = pat_ident.ident.span().start().line;
      let is_mut = pat_ident.mutability.is_some();
      Some((name, line, is_mut, false))
    }
    Pat::Type(pat_ty) => {
      let Pat::Ident(pat_ident) = pat_ty.pat.as_ref() else { return None };
      let name = pat_ident.ident.to_string();
      let line = pat_ident.ident.span().start().line;
      let is_mut = pat_ident.mutability.is_some();
      Some((name, line, is_mut, is_bool_type(&pat_ty.ty)))
    }
    _ => None,
  }
}

fn simple_pat_ident(pat: &Pat) -> Option<(String, usize)> {
  let Pat::Ident(pat_ident) = pat else { return None };
  Some((pat_ident.ident.to_string(), pat_ident.ident.span().start().line))
}

fn pat_binds_ident(pat: &Pat, target: &str) -> bool {
  match pat {
    Pat::Ident(pat_ident) => pat_ident.ident == target,
    Pat::Type(pat_ty) => pat_binds_ident(&pat_ty.pat, target),
    Pat::Tuple(tuple) => tuple.elems.iter().any(|p| pat_binds_ident(p, target)),
    _ => false,
  }
}

fn is_negated_ident(expr: &Expr, target: &str) -> bool {
  let Expr::Unary(unary) = expr else { return false };
  if !matches!(unary.op, UnOp::Not(_)) {
    return false;
  }
  let Expr::Path(path) = unary.expr.as_ref() else { return false };
  path.qself.is_none() && path.path.is_ident(target)
}

fn is_bool_type(ty: &Type) -> bool {
  let Type::Path(path) = ty else { return false };
  path.qself.is_none() && path.path.is_ident("bool")
}

fn is_bool_expr(expr: &Expr) -> bool {
  match expr {
    Expr::Lit(lit) => matches!(lit.lit, syn::Lit::Bool(_)),
    Expr::Unary(unary) => matches!(unary.op, UnOp::Not(_)),
    Expr::Binary(bin) => matches!(
      bin.op,
      BinOp::And(_)
        | BinOp::Or(_)
        | BinOp::Eq(_)
        | BinOp::Ne(_)
        | BinOp::Lt(_)
        | BinOp::Le(_)
        | BinOp::Gt(_)
        | BinOp::Ge(_)
    ),
    _ => false,
  }
}

fn is_negated_bool_name(name: &str) -> bool {
  name.starts_with("not_") || name.starts_with("is_not_")
}

// --- Rule 3.4: Canonical module declaration order & `use` groups ---

fn check_module_order(file: &str, ast: &File, out: &mut Vec<Violation>) {
  let local_mods = declared_submodule_names(&ast.items);
  let mut max_rank = 0u8;
  let mut max_label = "";
  let mut max_use_group = 0u8;

  for item in &ast.items {
    if is_anon_const(item) {
      continue;
    }
    let Some((rank, label, line)) = item_section_rank(item) else { continue };
    if rank < max_rank {
      out.push(Violation {
        file: file.to_string(),
        line,
        rule: "3.4/module-order",
        message: format!("{label} appears after {max_label}"),
      });
    } else {
      max_rank = rank;
      max_label = label;
    }

    if let Item::Use(item_use) = item
      && matches!(item_use.vis, Visibility::Inherited)
      && !has_cfg_test(&item_use.attrs)
      && let Some(group) = use_group_rank(&item_use.tree, &local_mods)
    {
      if group < max_use_group {
        out.push(Violation {
          file: file.to_string(),
          line: item_use.span().start().line,
          rule: "3.4/use-order",
          message:
            "imports must be ordered: std, external crates, then crate/super/local"
              .into(),
        });
      } else {
        max_use_group = group;
      }
    }
  }
}

fn item_section_rank(item: &Item) -> Option<(u8, &'static str, usize)> {
  let line = item.span().start().line;
  if item_attrs(item).is_some_and(has_cfg_test) {
    return Some((5, "#[cfg(test)] item", line));
  }
  match item {
    Item::ExternCrate(_) | Item::Mod(_) | Item::Use(_) => {
      Some((0, "mod/use", line))
    }
    Item::Const(_) | Item::Static(_) => Some((1, "const/static", line)),
    Item::Struct(_)
    | Item::Enum(_)
    | Item::Union(_)
    | Item::Trait(_)
    | Item::TraitAlias(_)
    | Item::Type(_)
    | Item::Impl(_)
    | Item::Macro(_) => Some((2, "type/trait/impl", line)),
    Item::Fn(item_fn) => {
      let is_public = !matches!(item_fn.vis, Visibility::Inherited)
        || item_fn.sig.ident == "main";
      if is_public {
        Some((3, "public fn", line))
      } else {
        Some((4, "private fn", line))
      }
    }
    _ => None,
  }
}

fn use_group_rank(tree: &UseTree, local_mods: &HashSet<String>) -> Option<u8> {
  let root = first_use_segment(tree)?;
  if STD_CRATES.contains(&root.as_str()) {
    return Some(0);
  }
  if LOCAL_ROOTS.contains(&root.as_str()) || local_mods.contains(&root) {
    return Some(2);
  }
  Some(1)
}

fn declared_submodule_names(items: &[Item]) -> HashSet<String> {
  let mut mods = HashSet::new();
  for item in items {
    if let Item::Mod(item_mod) = item
      && !has_cfg_test(&item_mod.attrs)
    {
      mods.insert(item_mod.ident.to_string());
    }
  }
  mods
}

// --- Rule 3.2: Disjoint import/usage clusters within a file ---

fn check_disjoint_clusters(file: &str, ast: &File, out: &mut Vec<Violation>) {
  let file_name = Path::new(file).file_name().and_then(|n| n.to_str());
  if matches!(file_name, Some("main.rs" | "lib.rs" | "mod.rs")) {
    return;
  }

  let local_mods = declared_submodule_names(&ast.items);
  let imported = collect_non_std_imports(&ast.items, &local_mods);
  if imported.len() < 2 {
    return;
  }

  let nodes = build_item_nodes(&ast.items, &imported);
  if nodes.len() < 2 {
    return;
  }

  let components = connected_components(&nodes);
  let imported_components: Vec<Vec<usize>> = components
    .into_iter()
    .filter(|comp| comp.iter().any(|&i| !nodes[i].imports.is_empty()))
    .collect();

  if imported_components.len() >= 2 {
    let summaries: Vec<String> = imported_components
      .iter()
      .map(|comp| {
        let names = comp
          .iter()
          .map(|&i| nodes[i].name.as_str())
          .collect::<Vec<_>>()
          .join(", ");
        let imps = comp
          .iter()
          .flat_map(|&i| nodes[i].imports.iter().cloned())
          .collect::<BTreeSet<_>>()
          .into_iter()
          .collect::<Vec<_>>()
          .join(", ");
        format!("[{names}] ({imps})")
      })
      .collect();
    out.push(Violation {
      file: file.to_string(),
      line: 1,
      rule: "3.2/disjoint-clusters",
      message: format!(
        "disjoint import/usage clusters in one file: {}",
        summaries.join(" vs ")
      ),
    });
  }
}

fn collect_non_std_imports(
  items: &[Item],
  local_mods: &HashSet<String>,
) -> HashMap<String, String> {
  let mut symbol_to_origin = HashMap::new();
  for item in items {
    let Item::Use(item_use) = item else { continue };
    if has_cfg_test(&item_use.attrs) {
      continue;
    }
    let Some(root) = first_use_segment(&item_use.tree) else { continue };
    if STD_CRATES.contains(&root.as_str()) {
      continue;
    }
    let mut leaves = Vec::new();
    collect_use_leaves(&item_use.tree, Vec::new(), &mut leaves);
    for (path, alias) in leaves {
      let origin = import_origin_key(&path, local_mods);
      symbol_to_origin.insert(alias, origin.clone());
      if let Some(first) = path.first() {
        symbol_to_origin.entry(first.clone()).or_insert(origin);
      }
    }
  }
  symbol_to_origin
}

fn import_origin_key(path: &[String], local_mods: &HashSet<String>) -> String {
  let Some(first) = path.first() else { return String::new() };
  let is_local =
    LOCAL_ROOTS.contains(&first.as_str()) || local_mods.contains(first);
  if is_local && path.len() >= 2 {
    return format!("{first}::{}", path[1]);
  }
  first.clone()
}

fn build_item_nodes(
  items: &[Item],
  imported: &HashMap<String, String>,
) -> Vec<ItemNode> {
  let mut by_name: BTreeMap<String, usize> = BTreeMap::new();
  let mut nodes: Vec<ItemNode> = Vec::new();

  for item in items {
    if item_attrs(item).is_some_and(has_cfg_test) || is_anon_const(item) {
      continue;
    }
    let Some(name) = logical_item_name(item) else { continue };
    let idx = *by_name.entry(name.clone()).or_insert_with(|| {
      let id = nodes.len();
      nodes.push(ItemNode {
        name,
        refs: HashSet::new(),
        imports: HashSet::new(),
      });
      id
    });

    let mut idents = HashSet::new();
    collect_referenced_idents(item, &mut idents);
    for ident in idents {
      if let Some(origin) = imported.get(&ident) {
        nodes[idx].imports.insert(origin.clone());
      }
      nodes[idx].refs.insert(ident);
    }
  }
  nodes
}

fn connected_components(nodes: &[ItemNode]) -> Vec<Vec<usize>> {
  let n = nodes.len();
  let name_to_idx: HashMap<&str, usize> =
    nodes.iter().enumerate().map(|(i, node)| (node.name.as_str(), i)).collect();
  let mut adj = vec![Vec::new(); n];

  for (i, node) in nodes.iter().enumerate() {
    for r in &node.refs {
      if let Some(&j) = name_to_idx.get(r.as_str())
        && j != i
      {
        adj[i].push(j);
        adj[j].push(i);
      }
    }
    for j in (i + 1)..n {
      let shared =
        node.imports.iter().any(|imp| nodes[j].imports.contains(imp));
      if shared {
        adj[i].push(j);
        adj[j].push(i);
      }
    }
  }

  let mut visited = vec![false; n];
  let mut groups = Vec::new();
  for start in 0..n {
    if visited[start] {
      continue;
    }
    let mut stack = vec![start];
    let mut comp = Vec::new();
    visited[start] = true;
    while let Some(u) = stack.pop() {
      comp.push(u);
      for &v in &adj[u] {
        if !visited[v] {
          visited[v] = true;
          stack.push(v);
        }
      }
    }
    groups.push(comp);
  }
  groups
}

fn logical_item_name(item: &Item) -> Option<String> {
  match item {
    Item::Struct(s) => Some(s.ident.to_string()),
    Item::Enum(e) => Some(e.ident.to_string()),
    Item::Union(u) => Some(u.ident.to_string()),
    Item::Trait(t) => Some(t.ident.to_string()),
    Item::Type(t) => Some(t.ident.to_string()),
    Item::Fn(f) => Some(f.sig.ident.to_string()),
    Item::Const(c) => Some(c.ident.to_string()),
    Item::Static(s) => Some(s.ident.to_string()),
    Item::Impl(imp) => impl_self_type_name(imp),
    _ => None,
  }
}

fn impl_self_type_name(imp: &ItemImpl) -> Option<String> {
  let Type::Path(path) = imp.self_ty.as_ref() else { return None };
  path.path.segments.last().map(|seg| seg.ident.to_string())
}

fn collect_referenced_idents(item: &Item, out: &mut HashSet<String>) {
  struct IdentCollector<'a> {
    out: &'a mut HashSet<String>,
  }

  impl<'ast> Visit<'ast> for IdentCollector<'_> {
    fn visit_path(&mut self, path: &'ast syn::Path) {
      for seg in &path.segments {
        self.out.insert(seg.ident.to_string());
      }
      visit::visit_path(self, path);
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
      collect_token_idents(mac.tokens.clone(), self.out);
    }
  }

  let mut collector = IdentCollector { out };
  collector.visit_item(item);
}

fn collect_token_idents(stream: TokenStream, out: &mut HashSet<String>) {
  for tree in stream {
    match tree {
      TokenTree::Ident(ident) => {
        out.insert(ident.to_string());
      }
      TokenTree::Group(group) => collect_token_idents(group.stream(), out),
      _ => {}
    }
  }
}

// --- Rule 3.2: Acyclic module dependency graph (non-root modules) ---

fn check_acyclic_modules(files: &[ParsedFile], out: &mut Vec<Violation>) {
  let known: BTreeSet<String> =
    files.iter().map(|f| f.module.clone()).filter(|m| m != "crate").collect();

  let mut edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
  for file in files {
    if file.module == "crate" {
      continue;
    }
    let deps = collect_module_deps(&file.module, &file.ast, &known);
    edges.insert(file.module.clone(), deps);
  }

  let mut state: HashMap<&str, u8> = HashMap::new();
  let mut stack: Vec<&str> = Vec::new();
  let mut reported: HashSet<String> = HashSet::new();

  for module in &known {
    if state.get(module.as_str()).copied().unwrap_or(0) == 0 {
      dfs_cycles(module, &edges, &mut state, &mut stack, &mut reported, out);
    }
  }
}

fn dfs_cycles<'a>(
  node: &'a str,
  edges: &'a BTreeMap<String, BTreeSet<String>>,
  state: &mut HashMap<&'a str, u8>,
  stack: &mut Vec<&'a str>,
  reported: &mut HashSet<String>,
  out: &mut Vec<Violation>,
) {
  state.insert(node, 1);
  stack.push(node);

  if let Some(neighbors) = edges.get(node) {
    for next in neighbors {
      let next_state = state.get(next.as_str()).copied().unwrap_or(0);
      if next_state == 0 {
        dfs_cycles(next, edges, state, stack, reported, out);
      } else if next_state == 1
        && let Some(pos) = stack.iter().position(|&m| m == next.as_str())
      {
        let mut cycle: Vec<&str> = stack[pos..].to_vec();
        cycle.push(next.as_str());
        let text = cycle.join(" -> ");
        if reported.insert(text.clone()) {
          out.push(Violation {
            file: node.to_string(),
            line: 1,
            rule: "3.2/module-cycle",
            message: format!("cyclic module dependency: {text}"),
          });
        }
      }
    }
  }

  stack.pop();
  state.insert(node, 2);
}

fn collect_module_deps(
  module: &str,
  ast: &File,
  known: &BTreeSet<String>,
) -> BTreeSet<String> {
  let mut deps = BTreeSet::new();
  for item in &ast.items {
    let Item::Use(item_use) = item else { continue };
    if has_cfg_test(&item_use.attrs) {
      continue;
    }
    let mut leaves = Vec::new();
    collect_use_leaves(&item_use.tree, Vec::new(), &mut leaves);
    for (segments, _) in leaves {
      if let Some(target) = resolve_module_target(module, &segments, known)
        && target != module
      {
        deps.insert(target);
      }
    }
  }
  deps
}

fn resolve_module_target(
  current: &str,
  segments: &[String],
  known: &BTreeSet<String>,
) -> Option<String> {
  let first = segments.first()?.as_str();
  let mut resolved: Vec<String> = match first {
    "crate" => vec!["crate".into()],
    "self" => current.split("::").map(String::from).collect(),
    "super" => {
      let mut parts: Vec<String> =
        current.split("::").map(String::from).collect();
      parts.pop();
      if parts.is_empty() {
        return None;
      }
      parts
    }
    _ => return None,
  };

  for seg in &segments[1..] {
    if seg == "super" {
      resolved.pop();
    } else if seg != "self" {
      resolved.push(seg.clone());
    }
  }

  while resolved.len() > 1 {
    let candidate = resolved.join("::");
    if known.contains(&candidate) {
      return Some(candidate);
    }
    resolved.pop();
  }
  None
}

// --- Rule 4.3: No trivial getter + setter pairs on the same direct field ---

fn check_redundant_getter_setter(
  file: &str,
  ast: &File,
  out: &mut Vec<Violation>,
) {
  let mut getters: HashMap<(String, String), usize> = HashMap::new();
  let mut setters: HashMap<(String, String), usize> = HashMap::new();

  for item in &ast.items {
    let Item::Impl(imp) = item else { continue };
    if imp.trait_.is_some() || has_cfg_test(&imp.attrs) {
      continue;
    }
    let Some(ty_name) = impl_self_type_name(imp) else { continue };

    for member in &imp.items {
      let ImplItem::Fn(method) = member else { continue };
      if matches!(method.vis, Visibility::Inherited) {
        continue;
      }
      let line = method.sig.span().start().line;
      if let Some(field) = trivial_getter_field(&method.sig, &method.block) {
        getters.insert((ty_name.clone(), field), line);
      } else if let Some(field) =
        trivial_setter_field(&method.sig, &method.block)
      {
        setters.insert((ty_name.clone(), field), line);
      }
    }
  }

  for ((ty, field), getter_line) in getters {
    if setters.contains_key(&(ty.clone(), field.clone())) {
      out.push(Violation {
        file: file.to_string(),
        line: getter_line,
        rule: "4.3/trivial-getter-setter",
        message: format!(
          "`{ty}.{field}` has both a trivial getter and setter; expose the field directly or enforce an invariant"
        ),
      });
    }
  }
}

fn trivial_getter_field(sig: &syn::Signature, block: &Block) -> Option<String> {
  if sig.inputs.len() != 1 || block.stmts.len() != 1 {
    return None;
  }
  let FnArg::Receiver(recv) = sig.inputs.first()? else { return None };
  if recv.mutability.is_some() {
    return None;
  }
  let expr = match &block.stmts[0] {
    Stmt::Expr(expr, None) => expr,
    Stmt::Expr(Expr::Return(ret), _) => ret.expr.as_deref()?,
    _ => return None,
  };
  direct_self_field(expr)
}

fn trivial_setter_field(sig: &syn::Signature, block: &Block) -> Option<String> {
  if sig.inputs.len() != 2 || block.stmts.len() != 1 {
    return None;
  }
  let FnArg::Receiver(recv) = sig.inputs.first()? else { return None };
  recv.mutability?;
  let FnArg::Typed(param) = &sig.inputs[1] else { return None };
  let (param_name, _) = simple_pat_ident(&param.pat)?;
  let Stmt::Expr(Expr::Assign(assign), _) = &block.stmts[0] else {
    return None;
  };
  let field = direct_self_field(&assign.left)?;
  let Expr::Path(rhs) = assign.right.as_ref() else { return None };
  if rhs.qself.is_none() && rhs.path.is_ident(&param_name) {
    Some(field)
  } else {
    None
  }
}

fn direct_self_field(expr: &Expr) -> Option<String> {
  let inner = match expr {
    Expr::Reference(r) if r.mutability.is_none() => r.expr.as_ref(),
    other => other,
  };
  let Expr::Field(field) = inner else { return None };
  let Expr::Path(base) = field.base.as_ref() else { return None };
  if base.qself.is_some() || !base.path.is_ident("self") {
    return None;
  }
  let Member::Named(ident) = &field.member else { return None };
  Some(ident.to_string())
}

// --- Shared helpers ---

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
  let Ok(entries) = fs::read_dir(dir) else { return };
  for entry in entries.flatten() {
    let path = entry.path();
    if path.is_dir() {
      collect_rs_files(&path, out);
    } else if path.extension().is_some_and(|ext| ext == "rs") {
      out.push(path);
    }
  }
}

fn module_path_from_rel(rel: &Path) -> String {
  let mut parts: Vec<String> = rel
    .components()
    .map(|c| c.as_os_str().to_string_lossy().to_string())
    .collect();
  let Some(last) = parts.pop() else { return "crate".into() };
  let stem = last.strip_suffix(".rs").unwrap_or(&last);
  if !matches!(stem, "main" | "lib" | "mod") {
    parts.push(stem.to_string());
  }
  if parts.is_empty() {
    "crate".into()
  } else {
    format!("crate::{}", parts.join("::"))
  }
}

fn is_anon_const(item: &Item) -> bool {
  matches!(item, Item::Const(c) if c.ident == "_")
}

fn item_attrs(item: &Item) -> Option<&[Attribute]> {
  match item {
    Item::Const(i) => Some(&i.attrs),
    Item::Enum(i) => Some(&i.attrs),
    Item::ExternCrate(i) => Some(&i.attrs),
    Item::Fn(i) => Some(&i.attrs),
    Item::Impl(i) => Some(&i.attrs),
    Item::Macro(i) => Some(&i.attrs),
    Item::Mod(i) => Some(&i.attrs),
    Item::Static(i) => Some(&i.attrs),
    Item::Struct(i) => Some(&i.attrs),
    Item::Trait(i) => Some(&i.attrs),
    Item::TraitAlias(i) => Some(&i.attrs),
    Item::Type(i) => Some(&i.attrs),
    Item::Union(i) => Some(&i.attrs),
    Item::Use(i) => Some(&i.attrs),
    _ => None,
  }
}

fn has_cfg_test(attrs: &[Attribute]) -> bool {
  attrs.iter().any(|attr| {
    if !attr.path().is_ident("cfg") {
      return false;
    }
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

fn first_use_segment(tree: &UseTree) -> Option<String> {
  match tree {
    UseTree::Path(p) => Some(p.ident.to_string()),
    UseTree::Name(n) => Some(n.ident.to_string()),
    UseTree::Rename(r) => Some(r.ident.to_string()),
    UseTree::Group(g) => g.items.first().and_then(first_use_segment),
    UseTree::Glob(_) => None,
  }
}

fn collect_use_leaves(
  tree: &UseTree,
  mut prefix: Vec<String>,
  out: &mut Vec<(Vec<String>, String)>,
) {
  match tree {
    UseTree::Path(p) => {
      prefix.push(p.ident.to_string());
      collect_use_leaves(&p.tree, prefix, out);
    }
    UseTree::Name(n) => {
      let name = n.ident.to_string();
      prefix.push(name.clone());
      out.push((prefix, name));
    }
    UseTree::Rename(r) => {
      prefix.push(r.ident.to_string());
      out.push((prefix, r.rename.to_string()));
    }
    UseTree::Glob(_) => {
      if let Some(last) = prefix.last().cloned() {
        out.push((prefix, last));
      }
    }
    UseTree::Group(g) => {
      for item in &g.items {
        collect_use_leaves(item, prefix.clone(), out);
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn lint_snippet(file: &str, src: &str) -> Vec<Violation> {
    let ast = syn::parse_file(src).expect("valid snippet");
    let mut out = Vec::new();
    check_file(file, &ast, &mut out);
    out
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
  fn module_order_checks_sections_and_auto_fixes_use_groups() {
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
    assert!(
      fixed.contains(
        "use std::path::Path;\n\nuse glam::Vec3;\n\nuse sub::Helper;"
      )
    );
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
  fn acyclic_modules_detects_peer_cycles() {
    let a = ParsedFile {
      rel_path: "src/a.rs".into(),
      module: "crate::a".into(),
      ast: syn::parse_file("use crate::b::B;").expect("parse"),
    };
    let b = ParsedFile {
      rel_path: "src/b.rs".into(),
      module: "crate::b".into(),
      ast: syn::parse_file("use crate::a::A;").expect("parse"),
    };
    let mut violations = Vec::new();
    check_acyclic_modules(&[a, b], &mut violations);
    assert_eq!(violations.len(), 1);
    assert_eq!(violations[0].rule, "3.2/module-cycle");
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
