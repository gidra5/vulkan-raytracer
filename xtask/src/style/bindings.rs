use std::collections::{HashMap, HashSet};

use proc_macro2::{Ident, TokenStream, TokenTree};
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::{
  BinOp, Block, Expr, ExprIf, ExprPath, File, FnArg, ImplItem, ImplItemFn,
  Item, ItemStruct, Member, Pat, Stmt, Type, UnOp, Visibility,
};

use super::{Diagnostics, has_cfg_test, impl_self_type_name};

/// Checks boolean declarations and the guards that use local bindings.
struct BooleanNames<'a, 'file> {
  diagnostics: &'a mut Diagnostics<'file>,
}

impl BooleanNames<'_, '_> {
  fn check_name(&mut self, ident: &Ident, kind: &str) {
    let name = ident.to_string();
    if name.starts_with("not_") || name.starts_with("is_not_") {
      let line = ident.span().start().line;
      let message = format!("boolean {kind} `{name}` uses negated name");
      self.diagnostics.report(line, "2.2/negated-bool", message);
    }
  }

  fn check_locals(&mut self, statements: &[Stmt]) {
    for (index, statement) in statements.iter().enumerate() {
      let Stmt::Local(local) = statement else { continue };
      let (pattern, typed_bool) = match &local.pat {
        Pat::Type(typed) => (typed.pat.as_ref(), is_bool_type(&typed.ty)),
        pattern => (pattern, false),
      };
      let Pat::Ident(binding) = pattern else { continue };

      let name = &binding.ident;
      let inferred_bool =
        local.init.as_ref().is_some_and(|init| is_bool_expr(&init.expr));
      if typed_bool || inferred_bool {
        self.check_name(name, "local");
      }

      // A guard can establish boolean use even when the initializer is a call.
      if binding.mutability.is_some() || local.init.is_none() {
        continue;
      }

      if only_used_as_negated_guard(&statements[index + 1..], name) {
        let line = name.span().start().line;
        let rule = "2.2/single-use-negated-guard";
        let message = format!(
          "single-use local `{name}` is only checked as `if !{name}`; \
           name the positive condition"
        );
        self.diagnostics.report(line, rule, message);
      }
    }
  }
}

impl<'ast> Visit<'ast> for BooleanNames<'_, '_> {
  fn visit_item_struct(&mut self, item: &'ast ItemStruct) {
    for field in &item.fields {
      let Some(ident) = &field.ident else { continue };
      if is_bool_type(&field.ty) {
        self.check_name(ident, "field");
      }
    }

    visit::visit_item_struct(self, item);
  }

  fn visit_fn_arg(&mut self, arg: &'ast FnArg) {
    if let Some(ident) = boolean_parameter(arg) {
      self.check_name(ident, "parameter");
    }

    visit::visit_fn_arg(self, arg);
  }

  fn visit_block(&mut self, block: &'ast Block) {
    self.check_locals(&block.stmts);
    visit::visit_block(self, block);
  }
}

/// Counts simple paths and macro references up to the next shadowing binding.
struct IdentUses<'a> {
  target: &'a Ident,
  total: usize,
  negated_if: usize,
}

impl IdentUses<'_> {
  fn count_tokens(&mut self, tokens: TokenStream) {
    for token in tokens {
      match token {
        TokenTree::Ident(ident) if &ident == self.target => self.total += 1,
        TokenTree::Group(group) => self.count_tokens(group.stream()),
        _ => {}
      }
    }
  }
}

impl<'ast> Visit<'ast> for IdentUses<'_> {
  fn visit_expr_if(&mut self, expr: &'ast ExprIf) {
    if is_negated_ident(&expr.cond, self.target) {
      self.negated_if += 1;
    }

    visit::visit_expr_if(self, expr);
  }

  fn visit_expr_path(&mut self, path: &'ast ExprPath) {
    if path.qself.is_none() && path.path.is_ident(self.target) {
      self.total += 1;
    }

    visit::visit_expr_path(self, path);
  }

  fn visit_macro(&mut self, mac: &'ast syn::Macro) {
    self.count_tokens(mac.tokens.clone());
  }
}

/// Flags negated boolean names and locals used only in a negated guard.
pub(super) fn check_boolean_naming(
  ast: &File,
  diagnostics: &mut Diagnostics<'_>,
) {
  BooleanNames { diagnostics }.visit_file(ast);
}

/// Pairs visible direct getters and setters, including across inherent impls.
pub(super) fn check_redundant_getter_setter(
  ast: &File,
  diagnostics: &mut Diagnostics<'_>,
) {
  let (getters, setters) = {
    let mut getters = HashMap::new();
    let mut setters = HashSet::new();

    for item in &ast.items {
      let Item::Impl(implementation) = item else { continue };
      let skip =
        implementation.trait_.is_some() || has_cfg_test(&implementation.attrs);
      if skip {
        continue;
      }
      let Some(ty) = impl_self_type_name(implementation) else { continue };

      for member in &implementation.items {
        let ImplItem::Fn(method) = member else { continue };
        if matches!(method.vis, Visibility::Inherited) {
          continue;
        }

        if let Some(field) = trivial_getter_field(method) {
          getters.insert((ty.clone(), field), method.sig.span().start().line);
        } else if let Some(field) = trivial_setter_field(method) {
          setters.insert((ty.clone(), field));
        }
      }
    }

    (getters, setters)
  };

  for (key, line) in getters {
    if !setters.contains(&key) {
      continue;
    }

    let (ty, field) = key;
    let message = format!(
      "`{ty}.{field}` has both a trivial getter and setter; \
       expose the field directly or enforce an invariant"
    );
    diagnostics.report(line, "4.3/trivial-getter-setter", message);
  }
}

fn boolean_parameter(arg: &FnArg) -> Option<&Ident> {
  let FnArg::Typed(parameter) = arg else { return None };
  let Pat::Ident(binding) = parameter.pat.as_ref() else { return None };

  is_bool_type(&parameter.ty).then_some(&binding.ident)
}

fn is_bool_type(ty: &Type) -> bool {
  let Type::Path(path) = ty else { return false };

  path.qself.is_none() && path.path.is_ident("bool")
}

fn is_bool_expr(expr: &Expr) -> bool {
  match expr {
    Expr::Lit(literal) => matches!(literal.lit, syn::Lit::Bool(_)),
    Expr::Unary(unary) => matches!(unary.op, UnOp::Not(_)),
    Expr::Binary(binary) => matches!(
      binary.op,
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

fn only_used_as_negated_guard(statements: &[Stmt], target: &Ident) -> bool {
  let mut uses = IdentUses { target, total: 0, negated_if: 0 };

  for statement in statements {
    let Stmt::Local(local) = statement else {
      uses.visit_stmt(statement);
      continue;
    };

    // The previous binding remains in scope in the new binding's initializer.
    if let Some(init) = &local.init {
      uses.visit_local_init(init);
    }
    if binds_ident(&local.pat, target) {
      break;
    }
  }

  uses.total == 1 && uses.negated_if == 1
}

fn binds_ident(pattern: &Pat, target: &Ident) -> bool {
  match pattern {
    Pat::Ident(binding) => &binding.ident == target,
    Pat::Type(typed) => binds_ident(&typed.pat, target),
    Pat::Tuple(tuple) => tuple.elems.iter().any(|pat| binds_ident(pat, target)),
    _ => false,
  }
}

fn is_negated_ident(expr: &Expr, target: &Ident) -> bool {
  let Expr::Unary(unary) = expr else { return false };
  let Expr::Path(path) = unary.expr.as_ref() else { return false };

  matches!(unary.op, UnOp::Not(_))
    && path.qself.is_none()
    && path.path.is_ident(target)
}

fn trivial_getter_field(method: &ImplItemFn) -> Option<String> {
  let inputs = &method.sig.inputs;
  let FnArg::Receiver(receiver) = inputs.first()? else { return None };
  if inputs.len() != 1 || receiver.mutability.is_some() {
    return None;
  }

  let expr = match method.block.stmts.as_slice() {
    [Stmt::Expr(expr, None)] => expr,
    [Stmt::Expr(Expr::Return(ret), _)] => ret.expr.as_deref()?,
    _ => return None,
  };

  direct_self_field(expr)
}

fn trivial_setter_field(method: &ImplItemFn) -> Option<String> {
  let inputs = &method.sig.inputs;
  let FnArg::Receiver(receiver) = inputs.first()? else { return None };
  if inputs.len() != 2 || receiver.mutability.is_none() {
    return None;
  }

  let FnArg::Typed(parameter) = &inputs[1] else { return None };
  let Pat::Ident(binding) = parameter.pat.as_ref() else { return None };
  let body = method.block.stmts.as_slice();
  let [Stmt::Expr(Expr::Assign(assign), _)] = body else { return None };
  let Expr::Path(value) = assign.right.as_ref() else { return None };
  if value.qself.is_some() || !value.path.is_ident(&binding.ident) {
    return None;
  }

  direct_self_field(&assign.left)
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
