"""Conservative AST-only resolution of exception names for CFG dispatch."""

import ast
import builtins
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class ExceptionComposition:
    """Static description of one raised exception or an ExceptionGroup tree.

    ``ancestors`` is the resolved class ancestry tuple. ``children`` is None for a
    single exception and a tuple for an exception group. ``unknown_children`` marks
    a group whose members could not be resolved statically. No user class is
    instantiated or executed.
    """

    ancestors: tuple
    children: Optional[Tuple["ExceptionComposition", ...]] = None
    unknown_children: bool = False

    @property
    def is_group(self) -> bool:
        return self.children is not None


# These are trusted interpreter classes. No object from the analyzed program is loaded.
_BUILTINS = {
    name: value
    for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, BaseException)
}
# Some built-in constructors can reject otherwise literal arguments or return
# another exception type (for example OSError). Keep those calls unresolved.
_SIMPLE_CONSTRUCTORS = {
    "BaseException", "Exception", "ArithmeticError", "AssertionError", "AttributeError",
    "EOFError", "IndexError", "KeyError", "LookupError", "NameError", "NotImplementedError",
    "OverflowError", "RuntimeError", "StopIteration", "StopAsyncIteration", "SystemExit",
    "TypeError", "UnboundLocalError", "ValueError", "ZeroDivisionError", "KeyboardInterrupt",
}


class _Scope(ast.NodeVisitor):
    def __init__(self, node, parent, index):
        self.parent = parent
        self.index = index
        self.is_class = isinstance(node, ast.ClassDef)
        self.bindings = defaultdict(list)
        self.star_import = False
        self.direct = set(node.body)
        index.scopes[node] = self

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for arg in ast.iter_child_nodes(node.args):
                if isinstance(arg, ast.arg):
                    self.bindings[arg.arg].append(None)
        for statement in node.body:
            self.visit(statement)

    def _nested(self, node):
        parent = self.parent if self.is_class else self
        _Scope(node, parent, self.index)

    def _visit_header(self, node):
        for field, value in ast.iter_fields(node):
            if field == "body":
                continue
            if isinstance(value, ast.AST):
                self.visit(value)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        self.visit(item)

    def visit_ClassDef(self, node):
        self._visit_header(node)
        self.bindings[node.name].append(node if node in self.direct else None)
        self._nested(node)

    def visit_FunctionDef(self, node):
        self._visit_header(node)
        self.bindings[node.name].append(None)
        self._nested(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.bindings[node.id].append(None)

    def visit_Attribute(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)) and isinstance(node.value, ast.Name):
            self.bindings[node.value.id].append(None)
        self.generic_visit(node)

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name == "*":
                self.star_import = True
            else:
                self.bindings[alias.asname or alias.name.split(".")[0]].append(None)

    visit_ImportFrom = visit_Import

    def visit_ExceptHandler(self, node):
        if node.name:
            self.bindings[node.name].append(None)
        self.generic_visit(node)

    def visit_MatchAs(self, node):
        if node.name:
            self.bindings[node.name].append(None)
        self.generic_visit(node)

    visit_MatchStar = visit_MatchAs

    def visit_MatchMapping(self, node):
        if node.rest:
            self.bindings[node.rest].append(None)
        self.generic_visit(node)


class ExceptionTypes:
    def __init__(self, tree):
        self.scopes = {}
        # An explicit global/nonlocal write can affect another lexical scope.
        self.externally_bound = {
            name
            for node in ast.walk(tree)
            if isinstance(node, (ast.Global, ast.Nonlocal))
            for name in node.names
        }
        _Scope(tree, None, self)

    def resolve(self, expression, scope, lineno):
        """Return (ancestor identities, simple constructor) or None."""
        if not isinstance(expression, ast.Name) or expression.id in self.externally_bound:
            return None
        name = expression.id
        while scope is not None:
            if scope.star_import:
                return None
            if name in scope.bindings:
                bindings = scope.bindings[name]
                if len(bindings) != 1 or bindings[0] is None:
                    return None
                node = bindings[0]
                if node.lineno >= lineno or node.decorator_list or node.keywords or len(node.bases) != 1:
                    return None
                base = self.resolve(node.bases[0], scope, node.lineno)
                if base is None or not all(
                    isinstance(stmt, ast.Pass)
                    or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
                        and isinstance(stmt.value.value, str))
                    for stmt in node.body
                ):
                    return None
                return (node, *base[0]), base[1]
            scope = scope.parent

        cls = _BUILTINS.get(name)
        if cls is None:
            return None
        return tuple(base for base in cls.__mro__ if issubclass(base, BaseException)), cls.__name__ in _SIMPLE_CONSTRUCTORS

    @staticmethod
    def _is_group_ancestry(ancestors: tuple) -> bool:
        group_base = getattr(builtins, "BaseExceptionGroup", None)
        return group_base is not None and any(
            isinstance(item, type) and issubclass(item, group_base)
            for item in ancestors
        )

    def resolve_handler_types(self, handler, scope) -> Tuple[bool, Optional[list]]:
        """Resolve an except/except* handler type list.

        Returns ``(resolved, identities)``. ``resolved`` is False when any type
        expression is unresolved. ``identities`` is None for a catch-all handler.
        """
        if handler.type is None:
            return True, None
        expressions = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
        candidates = [self.resolve(expression, scope, handler.lineno) for expression in expressions]
        if any(candidate is None for candidate in candidates):
            return False, None
        return True, [candidate[0][0] for candidate in candidates]

    def resolve_except_star_handler_types(self, handler, scope) -> Tuple[bool, Optional[list], bool]:
        """Resolve an ``except*`` handler type list and detect invalid group wrappers.

        Returns ``(resolved, identities, invalid_group_wrapper)``. Python raises
        ``TypeError`` when an ``except*`` clause catches an exception-group class,
        so such a clause can never be a successful subgroup match.
        """
        if handler.type is None:
            return True, None, False
        expressions = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
        candidates = [self.resolve(expression, scope, handler.lineno) for expression in expressions]
        if any(candidate is None for candidate in candidates):
            return False, None, False
        invalid = any(self._is_group_ancestry(candidate[0]) for candidate in candidates)
        return True, [candidate[0][0] for candidate in candidates], invalid

    def resolve_composition(self, expression, scope, lineno) -> Optional[ExceptionComposition]:
        """Resolve a raised expression into a static composition tree.

        Supports simple built-in/user exception constructors and literal
        ``ExceptionGroup``/``BaseExceptionGroup`` calls whose second argument is a
        list or tuple. Anything else returns None and stays conservative.
        """
        if isinstance(expression, ast.Call):
            group_resolved = self.resolve(expression.func, scope, lineno)
            if group_resolved is not None and self._is_group_ancestry(group_resolved[0]):
                ancestors = group_resolved[0]
                if (
                    expression.keywords
                    or len(expression.args) < 2
                    or not isinstance(expression.args[1], (ast.List, ast.Tuple))
                ):
                    return ExceptionComposition(ancestors, children=(), unknown_children=True)
                children = []
                unknown = False
                for element in expression.args[1].elts:
                    child = self.resolve_composition(element, scope, lineno)
                    if child is None:
                        unknown = True
                    else:
                        children.append(child)
                return ExceptionComposition(ancestors, tuple(children), unknown_children=unknown)
            if expression.keywords or not all(isinstance(arg, ast.Constant) for arg in expression.args):
                return None
            resolved = self.resolve(expression.func, scope, lineno)
            if resolved is not None and resolved[1]:
                return ExceptionComposition(resolved[0])
            return None
        resolved = self.resolve(expression, scope, lineno)
        if resolved is not None and resolved[1]:
            return ExceptionComposition(resolved[0])
        return None
