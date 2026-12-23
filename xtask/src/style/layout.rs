use std::cmp::Reverse;

use proc_macro2::Span;
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::{
  Block, Expr, ExprClosure, ExprField, ExprIf, ExprStruct, ExprWhile, File,
  ItemConst, ItemStatic, Local, Member, Stmt,
};

use super::{Diagnostics, byte_range, contains_comment};

const MAX_WIDTH: usize = 80;

/// Unbraced bodies and their closure start lines.
#[derive(Default)]
struct UnbracedClosures {
  bodies: Vec<(usize, Span)>,
}

impl<'ast> Visit<'ast> for UnbracedClosures {
  fn visit_expr_closure(&mut self, closure: &'ast ExprClosure) {
    let line = closure.span().start().line;
    let body = closure.body.span();
    if body.end().line > line && !is_braced_expr(&closure.body) {
      self.bodies.push((line, body));
    }

    visit::visit_expr_closure(self, closure);
  }
}

/// Short diverging guards whose inner semicolon prevents rustfmt folding.
#[derive(Default)]
struct ShortGuards {
  semicolons: Vec<(usize, Span)>,
}

impl<'ast> Visit<'ast> for ShortGuards {
  fn visit_local(&mut self, local: &'ast Local) {
    if let Some(semicolon) = short_guard_semicolon(local) {
      self.semicolons.push((local.let_token.span.start().line, semicolon));
    }

    visit::visit_local(self, local);
  }
}

/// Wrapped expressions that need a human choice of intermediate value.
#[derive(Default)]
struct Wrapping {
  split_fields: Vec<usize>,
  conditions: Vec<(usize, &'static str)>,
}

impl Wrapping {
  fn check_condition(
    &mut self,
    keyword: &'static str,
    token: Span,
    condition: &Expr,
    body: &Block,
  ) {
    let brace = body.brace_token.span.open().start().line;
    if brace > condition.span().end().line {
      self.conditions.push((token.start().line, keyword));
    }
  }
}

impl<'ast> Visit<'ast> for Wrapping {
  fn visit_expr_field(&mut self, field: &'ast ExprField) {
    let simple = matches!(field.base.as_ref(), Expr::Path(_) | Expr::Field(_));
    let base = field.base.span();
    if simple && base.end().line < field.member.span().start().line {
      self.split_fields.push(base.start().line);
    }

    visit::visit_expr_field(self, field);
  }

  fn visit_expr_if(&mut self, expr: &'ast ExprIf) {
    let token = expr.if_token.span;
    self.check_condition("if", token, &expr.cond, &expr.then_branch);
    visit::visit_expr_if(self, expr);
  }

  fn visit_expr_while(&mut self, expr: &'ast ExprWhile) {
    let token = expr.while_token.span;
    self.check_condition("while", token, &expr.cond, &expr.body);
    visit::visit_expr_while(self, expr);
  }
}

/// Struct shorthand requires local bindings, so skip static initializers.
struct Shorthand<'a> {
  src: &'a str,
  ast: &'a File,
  lines: Vec<usize>,
}

impl<'ast> Visit<'ast> for Shorthand<'_> {
  fn visit_item_const(&mut self, _: &'ast ItemConst) {}
  fn visit_item_static(&mut self, _: &'ast ItemStatic) {}

  fn visit_expr_struct(&mut self, expr: &'ast ExprStruct) {
    if collapsible_struct_literal(self.src, self.ast, expr) {
      self.lines.push(expr.span().start().line);
    }

    visit::visit_expr_struct(self, expr);
  }
}

/// Emit diagnostics grouped by rule, including the two auto-fixable rules.
pub(super) fn check(src: &str, ast: &File, diagnostics: &mut Diagnostics<'_>) {
  let mut closures = UnbracedClosures::default();
  closures.visit_file(ast);
  for (line, _) in closures.bodies {
    let message = "multi-line closure must use an explicit `{ ... }` body";
    diagnostics.report(line, "2.1/multiline-closure", message);
  }

  let mut wrapping = Wrapping::default();
  wrapping.visit_file(ast);
  for line in wrapping.split_fields {
    let message = "field access split across lines; bind the receiver or \
                   extract arguments into intermediate values";
    diagnostics.report(line, "2.1/split-field-receiver", message);
  }

  let mut shorthand = Shorthand { src, ast, lines: Vec::new() };
  shorthand.visit_file(ast);
  for line in shorthand.lines {
    let message = "multi-line struct literal fits on one line via field \
                   shorthand; extract field expressions into matching locals";
    diagnostics.report(line, "2.1/struct-shorthand", message);
  }

  for (line, keyword) in wrapping.conditions {
    let message = format!(
      "wrapped `{keyword}` condition drops `{{` onto its own line; \
       extract a meaningful intermediate value"
    );
    diagnostics.report(line, "2.1/wrapped-condition", message);
  }

  let mut guards = ShortGuards::default();
  guards.visit_file(ast);
  for (line, _) in guards.semicolons {
    let message = "omit trailing `;` inside short `let ... else` so `rustfmt` \
                   keeps it on one line";
    diagnostics.report(line, "2.1/let-else-semicolon", message);
  }
}

/// Apply edits from right to left so nested closures keep valid offsets.
pub(super) fn fix(src: &str) -> Result<String, String> {
  let ast = syn::parse_file(src).map_err(|error| error.to_string())?;
  let edits = {
    let mut closures = UnbracedClosures::default();
    closures.visit_file(&ast);

    let mut edits = Vec::with_capacity(closures.bodies.len() * 2);
    for (_, body) in closures.bodies {
      let range = byte_range(src, &ast, body);
      edits.push((range.start, '{'));
      edits.push((range.end, '}'));
    }
    edits.sort_by_key(|&(offset, _)| Reverse(offset));

    edits
  };

  let mut updated = src.to_owned();
  for (offset, brace) in edits {
    updated.insert(offset, brace);
  }

  // Adding braces can change both the offsets and the width of a guard.
  let ast = syn::parse_file(&updated).map_err(|error| error.to_string())?;
  let semicolons = {
    let mut guards = ShortGuards::default();
    guards.visit_file(&ast);

    let mut semicolons = guards.semicolons;
    semicolons.sort_by_key(|(_, span)| Reverse(span.byte_range().start));

    semicolons
  };

  for (_, semicolon) in semicolons {
    let offset = byte_range(&updated, &ast, semicolon).start;
    if updated.as_bytes().get(offset) == Some(&b';') {
      updated.remove(offset);
    }
  }

  Ok(updated)
}

fn is_braced_expr(expr: &Expr) -> bool {
  matches!(
    expr,
    Expr::Block(_)
      | Expr::Struct(_)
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

fn short_guard_semicolon(local: &Local) -> Option<Span> {
  let init = local.init.as_ref()?;
  let (_, diverge) = init.diverge.as_ref()?;
  let Expr::Block(block) = diverge.as_ref() else { return None };
  if !block.attrs.is_empty() || block.label.is_some() {
    return None;
  }

  let statements = block.block.stmts.as_slice();
  let [Stmt::Expr(inner, Some(semi))] = statements else { return None };
  if !matches!(inner, Expr::Return(_) | Expr::Continue(_) | Expr::Break(_)) {
    return None;
  }

  let head = local.let_token.span.start();
  let end = init.expr.span().end();
  let statement = single_line_width(inner.span())?;
  // The head's end column includes indentation. Only the delimiters remain.
  let width = end.column + " else {  };".len() + statement;
  if head.line != end.line || width > MAX_WIDTH {
    return None;
  }

  let text = block.block.brace_token.span.join().source_text()?;

  (!contains_comment(&text)).then_some(semi.span)
}

fn collapsible_struct_literal(
  src: &str,
  ast: &File,
  expr: &ExprStruct,
) -> bool {
  let start = expr.span().start();
  let close = expr.brace_token.span.close();
  if close.end().line <= start.line || expr.fields.is_empty() {
    return false;
  }
  if expr.fields.iter().all(|field| field.colon_token.is_none()) {
    return false;
  }

  let Some(path) = single_line_width(expr.path.span()) else { return false };
  let mut width = start.column + path + " {  }".len();
  for (index, field) in expr.fields.iter().enumerate() {
    let Member::Named(ident) = &field.member else { return false };
    if index > 0 {
      width += ", ".len();
    }
    width += ident.to_string().chars().count();
  }

  if let Some(rest) = &expr.rest {
    let Some(rest) = single_line_width(rest.span()) else { return false };
    width += ", ..".len() + rest;
  }

  let end = byte_range(src, ast, close).end;
  let trailing = src[end..].lines().next().unwrap_or_default();

  !contains_comment(trailing) && width + trailing.chars().count() <= MAX_WIDTH
}

fn single_line_width(span: Span) -> Option<usize> {
  let start = span.start();
  let end = span.end();

  (start.line == end.line).then(|| end.column - start.column)
}
