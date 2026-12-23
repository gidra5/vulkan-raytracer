//! Top-level declaration order, import groups and module dependencies.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use proc_macro2::{TokenStream, TokenTree};
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::{File, Item, ItemUse, UseTree, Visibility};

use super::{
  Diagnostics, ParsedFile, Violation, byte_range, contains_comment,
  has_cfg_test, impl_self_type_name,
};

const STD_CRATES: [&str; 3] = ["std", "core", "alloc"];
const LOCAL_ROOTS: [&str; 3] = ["crate", "super", "self"];

/// The declaration order is also the stable sort key for private imports.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ImportGroup {
  Standard,
  External,
  Local,
}

/// A declaration and all its implementation blocks share one graph node.
#[derive(Default)]
struct ItemNode {
  name: String,
  references: HashSet<String>,
  imports: HashSet<String>,
}

impl<'ast> Visit<'ast> for ItemNode {
  fn visit_path(&mut self, path: &'ast syn::Path) {
    for segment in &path.segments {
      self.references.insert(segment.ident.to_string());
    }

    visit::visit_path(self, path);
  }

  fn visit_macro(&mut self, mac: &'ast syn::Macro) {
    collect_token_idents(mac.tokens.clone(), &mut self.references);
  }
}

/// Ordered edges keep cycle diagnostics independent of filesystem order.
type ModuleGraph<'a> = BTreeMap<&'a str, BTreeSet<&'a str>>;

/// An active module's index identifies the start of a cycle on the path.
enum VisitState {
  Active(usize),
  Complete,
}

/// Depth-first traversal of the crate's non-root modules.
#[derive(Default)]
struct CycleSearch<'a> {
  states: HashMap<&'a str, VisitState>,
  path: Vec<&'a str>,
  violations: Vec<Violation>,
}

impl<'a> CycleSearch<'a> {
  fn visit(&mut self, module: &'a str, graph: &ModuleGraph<'a>) {
    self.states.insert(module, VisitState::Active(self.path.len()));
    self.path.push(module);

    for &target in &graph[module] {
      match self.states.get(target) {
        None => self.visit(target, graph),
        Some(VisitState::Complete) => {}
        Some(VisitState::Active(start)) => {
          let path = self.path[*start..].join(" -> ");
          let message = format!("cyclic module dependency: {path} -> {target}");
          let rule = "3.2/module-cycle";
          self.violations.push(Violation::new(module, 1, rule, message));
        }
      }
    }

    self.path.pop();
    self.states.insert(module, VisitState::Complete);
  }
}

/// Check the ordering of top-level sections and private import groups.
pub(super) fn check_order(ast: &File, diagnostics: &mut Diagnostics<'_>) {
  let modules = declared_submodules(&ast.items);
  let mut highest_section = (0, "");
  let mut highest_group = ImportGroup::Standard;

  for item in &ast.items {
    let Some((rank, label)) = item_section(item) else { continue };
    let line = item.span().start().line;
    if rank < highest_section.0 {
      let message = format!("{label} appears after {}", highest_section.1);
      diagnostics.report(line, "3.4/module-order", message);
    } else {
      highest_section = (rank, label);
    }

    let Item::Use(import) = item else { continue };
    if !is_private_import(import) {
      continue;
    }

    let Some(group) = import_group(&import.tree, &modules) else { continue };
    if group < highest_group {
      let message = "imports must be ordered: std, external crates, then \
                     crate/super/local";
      diagnostics.report(line, "3.4/use-order", message);
    } else {
      highest_group = group;
    }
  }
}

/// Group the leading block of private imports, retaining order within groups.
pub(super) fn fix_use_order(src: String) -> Result<String, String> {
  let ast = syn::parse_file(&src).map_err(|error| error.to_string())?;
  let modules = declared_submodules(&ast.items);

  let (start, end, imports) = {
    let mut imports = Vec::new();
    for item in &ast.items {
      let preamble = matches!(item, Item::ExternCrate(_) | Item::Mod(_));
      if imports.is_empty() && preamble {
        continue;
      }

      let Item::Use(import) = item else { break };
      if !is_private_import(import) {
        break;
      }

      let Some(group) = import_group(&import.tree, &modules) else {
        return Ok(src);
      };
      let range = byte_range(&src, &ast, item.span());
      imports.push((group, range));
    }

    if imports.is_sorted_by_key(|(group, _)| *group) {
      return Ok(src);
    }

    // Comments between imports may belong to either side of a group boundary.
    for [(_, left), (_, right)] in imports.array_windows() {
      let gap = &src[left.end..right.start];
      if contains_comment(gap) {
        return Ok(src);
      }
    }

    let start = imports[0].1.start;
    let end = imports[imports.len() - 1].1.end;
    imports.sort_by_key(|(group, _)| *group);

    (start, end, imports)
  };

  let newline = if src.contains("\r\n") { "\r\n" } else { "\n" };
  let blank_line = newline.repeat(2);
  let mut output = String::from(&src[..start]);
  let mut previous = None;

  for (group, range) in imports {
    if let Some(last) = previous {
      output.push_str(if group == last { newline } else { &blank_line });
    }

    output.push_str(src[range].trim());
    previous = Some(group);
  }

  output.push_str(&src[end..]);

  Ok(output)
}

/// Flag independent sets of declarations backed by different imports.
pub(super) fn check_disjoint_clusters(
  ast: &File,
  diagnostics: &mut Diagnostics<'_>,
) {
  let name = Path::new(diagnostics.file).file_name().and_then(|n| n.to_str());
  if matches!(name, Some("main.rs" | "lib.rs" | "mod.rs")) {
    return;
  }

  let imports = non_std_imports(&ast.items);
  if imports.len() < 2 {
    return;
  }

  let nodes = item_nodes(&ast.items, &imports);
  let components: Vec<_> = connected_components(&nodes)
    .into_iter()
    .filter(|group| group.iter().any(|&i| !nodes[i].imports.is_empty()))
    .collect();
  if components.len() < 2 {
    return;
  }

  let summaries: Vec<_> =
    components.iter().map(|group| component_summary(&nodes, group)).collect();
  let summary = summaries.join(" vs ");
  let message =
    format!("disjoint import/usage clusters in one file: {summary}");
  diagnostics.report(1, "3.2/disjoint-clusters", message);
}

/// Report cycles found through explicit crate and submodule imports.
pub(super) fn check_acyclic(files: &[ParsedFile]) -> Vec<Violation> {
  let known: BTreeSet<_> = files
    .iter()
    .map(|file| file.module.as_str())
    .filter(|&module| module != "crate")
    .collect();
  let graph: ModuleGraph = files
    .iter()
    .filter(|file| file.module != "crate")
    .map(|file| {
      let module = file.module.as_str();

      (module, module_dependencies(module, &file.ast, &known))
    })
    .collect();

  let mut search = CycleSearch::default();

  for module in known {
    if !search.states.contains_key(module) {
      search.visit(module, &graph);
    }
  }

  search.violations
}

fn item_section(item: &Item) -> Option<(u8, &'static str)> {
  if is_anon_const(item) {
    return None;
  }
  if is_test_item(item) {
    return Some((5, "#[cfg(test)] item"));
  }

  match item {
    Item::ExternCrate(_) | Item::Mod(_) | Item::Use(_) => Some((0, "mod/use")),
    Item::Const(_) | Item::Static(_) => Some((1, "const/static")),
    Item::Struct(_)
    | Item::Enum(_)
    | Item::Union(_)
    | Item::Trait(_)
    | Item::TraitAlias(_)
    | Item::Type(_)
    | Item::Impl(_)
    | Item::Macro(_) => Some((2, "type/trait/impl")),
    Item::Fn(function) => {
      let public = !matches!(function.vis, Visibility::Inherited)
        || function.sig.ident == "main";

      if public { Some((3, "public fn")) } else { Some((4, "private fn")) }
    }
    _ => None,
  }
}

fn is_anon_const(item: &Item) -> bool {
  matches!(item, Item::Const(item) if item.ident == "_")
}

fn is_test_item(item: &Item) -> bool {
  let attrs = match item {
    Item::Const(item) => &item.attrs,
    Item::Enum(item) => &item.attrs,
    Item::ExternCrate(item) => &item.attrs,
    Item::Fn(item) => &item.attrs,
    Item::Impl(item) => &item.attrs,
    Item::Macro(item) => &item.attrs,
    Item::Mod(item) => &item.attrs,
    Item::Static(item) => &item.attrs,
    Item::Struct(item) => &item.attrs,
    Item::Trait(item) => &item.attrs,
    Item::TraitAlias(item) => &item.attrs,
    Item::Type(item) => &item.attrs,
    Item::Union(item) => &item.attrs,
    Item::Use(item) => &item.attrs,
    _ => return false,
  };

  has_cfg_test(attrs)
}

fn declared_submodules(items: &[Item]) -> HashSet<String> {
  items
    .iter()
    .filter_map(|item| {
      let Item::Mod(module) = item else { return None };

      (!has_cfg_test(&module.attrs)).then(|| module.ident.to_string())
    })
    .collect()
}

fn is_private_import(import: &ItemUse) -> bool {
  matches!(import.vis, Visibility::Inherited) && !has_cfg_test(&import.attrs)
}

fn import_group(
  tree: &UseTree,
  local_modules: &HashSet<String>,
) -> Option<ImportGroup> {
  let root = first_use_segment(tree)?;
  if STD_CRATES.contains(&root.as_str()) {
    return Some(ImportGroup::Standard);
  }
  if is_local_root(&root, local_modules) {
    return Some(ImportGroup::Local);
  }

  Some(ImportGroup::External)
}

fn is_local_root(root: &str, local_modules: &HashSet<String>) -> bool {
  LOCAL_ROOTS.contains(&root) || local_modules.contains(root)
}

fn first_use_segment(tree: &UseTree) -> Option<String> {
  match tree {
    UseTree::Path(path) => Some(path.ident.to_string()),
    UseTree::Name(name) => Some(name.ident.to_string()),
    UseTree::Rename(rename) => Some(rename.ident.to_string()),
    UseTree::Group(group) => group.items.first().and_then(first_use_segment),
    UseTree::Glob(_) => None,
  }
}

fn non_std_imports(items: &[Item]) -> HashMap<String, String> {
  let local_modules = declared_submodules(items);
  let mut origins = HashMap::new();

  for item in items {
    let Item::Use(import) = item else { continue };
    if has_cfg_test(&import.attrs) {
      continue;
    }

    let Some(root) = first_use_segment(&import.tree) else { continue };
    if STD_CRATES.contains(&root.as_str()) {
      continue;
    }

    for (path, alias) in use_leaves(&import.tree) {
      let Some(first) = path.first() else { continue };
      let origin = if is_local_root(first, &local_modules) && path.len() >= 2 {
        format!("{first}::{}", path[1])
      } else {
        first.clone()
      };

      origins.insert(alias, origin.clone());
      origins.entry(first.clone()).or_insert(origin);
    }
  }

  origins
}

fn item_nodes(
  items: &[Item],
  imports: &HashMap<String, String>,
) -> Vec<ItemNode> {
  let mut by_name = HashMap::new();
  let mut nodes = Vec::new();

  for item in items {
    if is_test_item(item) || is_anon_const(item) {
      continue;
    }

    let Some(name) = logical_item_name(item) else { continue };
    let index = *by_name.entry(name.clone()).or_insert_with(|| {
      let index = nodes.len();
      nodes.push(ItemNode { name, ..ItemNode::default() });

      index
    });
    nodes[index].visit_item(item);
  }

  for node in &mut nodes {
    let origins = node.references.iter().filter_map(|name| imports.get(name));
    node.imports = origins.cloned().collect();
  }

  nodes
}

fn logical_item_name(item: &Item) -> Option<String> {
  let ident = match item {
    Item::Struct(item) => &item.ident,
    Item::Enum(item) => &item.ident,
    Item::Union(item) => &item.ident,
    Item::Trait(item) => &item.ident,
    Item::Type(item) => &item.ident,
    Item::Fn(item) => &item.sig.ident,
    Item::Const(item) => &item.ident,
    Item::Static(item) => &item.ident,
    Item::Impl(item) => return impl_self_type_name(item),
    _ => return None,
  };

  Some(ident.to_string())
}

fn collect_token_idents(stream: TokenStream, names: &mut HashSet<String>) {
  for tree in stream {
    match tree {
      TokenTree::Ident(ident) => {
        names.insert(ident.to_string());
      }
      TokenTree::Group(group) => collect_token_idents(group.stream(), names),
      _ => {}
    }
  }
}

fn connected_components(nodes: &[ItemNode]) -> Vec<Vec<usize>> {
  let neighbors = {
    let by_name: HashMap<_, _> =
      nodes.iter().enumerate().map(|(i, node)| (&node.name, i)).collect();
    let mut adj = vec![Vec::new(); nodes.len()];

    for (i, node) in nodes.iter().enumerate() {
      for name in &node.references {
        let Some(&j) = by_name.get(name) else { continue };
        if i != j {
          adj[i].push(j);
          adj[j].push(i);
        }
      }

      for (j, other) in nodes.iter().enumerate().skip(i + 1) {
        if !node.imports.is_disjoint(&other.imports) {
          adj[i].push(j);
          adj[j].push(i);
        }
      }
    }

    adj
  };

  let mut visited = vec![false; nodes.len()];
  let mut components = Vec::new();

  for start in 0..nodes.len() {
    if visited[start] {
      continue;
    }

    let mut stack = vec![start];
    let mut component = Vec::new();
    visited[start] = true;

    while let Some(current) = stack.pop() {
      component.push(current);
      for &next in &neighbors[current] {
        if !visited[next] {
          visited[next] = true;
          stack.push(next);
        }
      }
    }

    components.push(component);
  }

  components
}

fn component_summary(nodes: &[ItemNode], group: &[usize]) -> String {
  let mut names = Vec::new();
  let mut imports = BTreeSet::new();

  for &index in group {
    let node = &nodes[index];
    names.push(node.name.as_str());
    imports.extend(node.imports.iter().map(String::as_str));
  }

  let names = names.join(", ");
  let imports = imports.into_iter().collect::<Vec<_>>().join(", ");

  format!("[{names}] ({imports})")
}

fn module_dependencies<'a>(
  module: &str,
  ast: &File,
  known: &BTreeSet<&'a str>,
) -> BTreeSet<&'a str> {
  let submodules = declared_submodules(&ast.items);
  let mut dependencies = BTreeSet::new();

  for item in &ast.items {
    let Item::Use(import) = item else { continue };
    if has_cfg_test(&import.attrs) {
      continue;
    }

    for (segments, _) in use_leaves(&import.tree) {
      let target = resolve_module_target(module, &segments, &submodules, known)
        .filter(|&target| target != module);
      if let Some(target) = target {
        dependencies.insert(target);
      }
    }
  }

  dependencies
}

fn resolve_module_target<'a>(
  current: &str,
  segments: &[String],
  submodules: &HashSet<String>,
  known: &BTreeSet<&'a str>,
) -> Option<&'a str> {
  let (root, tail) = segments.split_first()?;
  let (base, rest) = match root.as_str() {
    "crate" => ("crate", tail),
    "self" => (current, tail),
    "super" => (current.rsplit_once("::")?.0, tail),
    name if submodules.contains(name) => (current, segments),
    _ => return None,
  };
  let mut resolved: Vec<_> = base.split("::").collect();

  for segment in rest {
    match segment.as_str() {
      "super" => {
        resolved.pop();
      }
      "self" => {}
      name => resolved.push(name),
    }
  }

  // A use path can end in an item or an associated item inside the module.
  while resolved.len() > 1 {
    let candidate = resolved.join("::");
    if let Some(&module) = known.get(candidate.as_str()) {
      return Some(module);
    }
    resolved.pop();
  }

  None
}

fn use_leaves(tree: &UseTree) -> Vec<(Vec<String>, String)> {
  let mut leaves = Vec::new();
  collect_use_leaves(tree, Vec::new(), &mut leaves);

  leaves
}

fn collect_use_leaves(
  tree: &UseTree,
  mut prefix: Vec<String>,
  leaves: &mut Vec<(Vec<String>, String)>,
) {
  match tree {
    UseTree::Path(path) => {
      prefix.push(path.ident.to_string());
      collect_use_leaves(&path.tree, prefix, leaves);
    }
    UseTree::Name(name) => {
      let name = name.ident.to_string();
      prefix.push(name.clone());
      leaves.push((prefix, name));
    }
    UseTree::Rename(rename) => {
      prefix.push(rename.ident.to_string());
      leaves.push((prefix, rename.rename.to_string()));
    }
    UseTree::Glob(_) => {
      if let Some(last) = prefix.last().cloned() {
        leaves.push((prefix, last));
      }
    }
    UseTree::Group(group) => {
      for item in &group.items {
        collect_use_leaves(item, prefix.clone(), leaves);
      }
    }
  }
}
