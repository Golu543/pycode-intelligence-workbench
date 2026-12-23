import ast
import sys
from collections import deque
from typing import Dict, Any, Iterator, List, Optional, Set, Tuple

# ``except*`` (ast.TryStar) only exists on Python 3.11+.
_TRY_NODES: Tuple[type, ...] = (ast.Try,) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())
# ``type X = ...`` (ast.TypeAlias, PEP 695) only exists on Python 3.12+.
_TYPE_ALIAS_NODES: Tuple[type, ...] = (ast.TypeAlias,) if hasattr(ast, "TypeAlias") else ()


def iter_compound_suites(stmt: ast.stmt) -> Iterator[List[ast.stmt]]:
    """Yields the statement suites of a compound statement that stay in the same scope.

    Definitions inside ``if``/``elif``/``else``, ``for``/``async for``/``while``
    (including their ``else``), ``with``/``async with``, ``try``/``except``/
    ``except*``/``else``/``finally`` and ``match``/``case`` bind names in the
    enclosing function, class or module, so their callables belong to that
    scope. Function and class bodies are not yielded: they open a new scope.

    FunctionIndex and ScopeDiscovery both use this, so the two inventories
    cannot drift apart.
    """
    if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
        yield stmt.body
        yield stmt.orelse
    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
        yield stmt.body
    elif isinstance(stmt, _TRY_NODES):
        yield stmt.body
        for handler in stmt.handlers:
            yield handler.body
        yield stmt.orelse
        yield stmt.finalbody
    elif isinstance(stmt, ast.Match):
        for case in stmt.cases:
            yield case.body


def iter_scope_nodes(statements: List[ast.stmt]) -> Iterator[ast.AST]:
    """Walks ``statements`` like ``ast.walk`` but does not enter nested scopes.

    Nested ``def``/``async def``/``class``/``lambda`` nodes are yielded
    themselves, but their bodies are skipped because they belong to a
    different scope.
    """
    stack: List[ast.AST] = list(reversed(statements))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(reversed(list(ast.iter_child_nodes(node))))


# Decorators whose application is understood, by their fully qualified origin
# (see FunctionIndex.resolve_origin). A decorator is trusted only when its
# name provably refers to one of these, never because of the name alone.
TRUSTED_FUNCTION_DECORATORS = frozenset({
    "builtins.staticmethod", "builtins.classmethod", "builtins.property",
    "functools.cache", "functools.lru_cache",
})
# Standard-library class decorators whose class-definition work is bounded by
# the class's own (constant-size) body; applying them is treated as O(1).
TRUSTED_CLASS_DECORATORS = frozenset({
    "dataclasses.dataclass", "functools.total_ordering", "enum.unique",
    "typing.final", "typing.runtime_checkable",
    "typing_extensions.final", "typing_extensions.runtime_checkable",
})
# Metaclasses whose class creation does not run user code.
KNOWN_METACLASSES = frozenset({"builtins.type", "abc.ABCMeta"})
# Standard-library context managers with statically modeled cleanup/suppression
# semantics, keyed by fully qualified origin (see FunctionIndex.resolve_origin).
TRUSTED_CONTEXT_MANAGERS = frozenset({
    "contextlib.suppress",
})
# Built-in names that may be used without an import.
_BUILTIN_ORIGINS = frozenset({"staticmethod", "classmethod", "property", "type", "list", "dict", "set", "tuple", "len", "sum", "min", "max", "sorted"})
_SOURCE_BINDING = "<source>"


def _decorator_name(dec: ast.AST) -> str:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return target.attr
    return ""


def _base_name(expr: ast.AST) -> str:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return ""


# Built-ins / list methods that call a ``key=`` callback while they run.
IMMEDIATE_KEY_CALLBACK_FUNCTIONS = frozenset({"sorted", "min", "max"})
IMMEDIATE_KEY_CALLBACK_METHODS = frozenset({"sort"})


def has_future_annotations(tree: ast.AST) -> bool:
    """True if ``tree`` is a module with ``from __future__ import annotations``."""
    if not isinstance(tree, ast.Module):
        return False
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            if any(alias.name == "annotations" for alias in stmt.names):
                return True
    return False


def annotations_evaluated_eagerly(tree: ast.AST, python_version: Tuple[int, int] = None) -> bool:
    """Whether annotations in ``tree`` run when their definition executes.

    Python 3.11-3.13 evaluate function parameter/return annotations and
    module/class variable annotations eagerly, unless the module uses
    ``from __future__ import annotations`` (PEP 563). From Python 3.14
    annotations are evaluated lazily (PEP 649). The analyzer models the
    interpreter it runs on unless ``python_version`` is given.
    """
    if has_future_annotations(tree):
        return False
    version = tuple(python_version or sys.version_info[:2])
    return version < (3, 14)


def _function_annotations(node) -> List[ast.AST]:
    args = node.args
    params = list(getattr(args, "posonlyargs", [])) + list(args.args) + list(args.kwonlyargs)
    params += [a for a in (args.vararg, args.kwarg) if a is not None]
    annotations = [a.annotation for a in params if a.annotation is not None]
    if node.returns is not None:
        annotations.append(node.returns)
    return annotations


def _immediately_invoked_lambdas(call: ast.Call) -> List[ast.Lambda]:
    """Lambdas whose body runs while ``call`` executes.

    Recognised: ``(lambda: ...)()`` and a ``key=`` lambda passed to
    ``sorted``/``min``/``max`` or ``.sort()``. Any other lambda is deferred.
    """
    found = []
    if isinstance(call.func, ast.Lambda):
        found.append(call.func)
    func = call.func
    takes_key = (
        (isinstance(func, ast.Name) and func.id in IMMEDIATE_KEY_CALLBACK_FUNCTIONS)
        or (isinstance(func, ast.Attribute) and func.attr in IMMEDIATE_KEY_CALLBACK_METHODS)
    )
    if takes_key:
        found.extend(kw.value for kw in call.keywords if kw.arg == "key" and isinstance(kw.value, ast.Lambda))
    return found


def iter_execution_nodes(
    nodes,
    *,
    scope: str = "function",
    eager_annotations: bool = True,
    deferred_lambdas: Optional[List[ast.Lambda]] = None,
) -> Iterator[ast.AST]:
    """Breadth-first walk (like ``ast.walk``) over code that runs in this scope.

    ``scope`` is the kind of scope ``nodes`` belong to (``"module"``,
    ``"function"`` or ``"class"``); it decides whether variable annotations run.

    - Nested ``def``/``async def`` bodies are deferred until the function is
      called (and analysed as their own scope), so they are skipped. Their
      definition-time expressions run here: decorators, default values and,
      when ``eager_annotations`` is true, parameter and return annotations.
    - Class bodies run when the ``class`` statement executes, so their
      statements are walked (in class scope), together with decorators, bases
      and keywords. Methods inside them are deferred like any ``def``.
    - Lambda bodies are deferred: only default values run at creation. The
      body is walked only when the lambda is recognisably invoked right away
      (see ``_immediately_invoked_lambdas``). Other lambdas are appended to
      ``deferred_lambdas`` if a list is given.
    - Variable annotations (``x: T = v``) run only at module and class scope,
      and only when ``eager_annotations`` is true; local ones never run.
    """
    queue = deque((node, scope) for node in nodes)
    immediate: Set[int] = set()
    while queue:
        node, kind = queue.popleft()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            children = list(node.decorator_list) + list(node.args.defaults)
            children += [d for d in node.args.kw_defaults if d is not None]
            if eager_annotations:
                children += _function_annotations(node)
            queue.extend((child, kind) for child in children)
        elif isinstance(node, ast.ClassDef):
            header = list(node.decorator_list) + list(node.bases) + [kw.value for kw in node.keywords]
            queue.extend((child, kind) for child in header)
            queue.extend((stmt, "class") for stmt in node.body)
        elif isinstance(node, ast.Lambda):
            children = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
            if id(node) in immediate:
                children.append(node.body)
            elif deferred_lambdas is not None:
                deferred_lambdas.append(node)
            queue.extend((child, kind) for child in children)
        elif isinstance(node, ast.AnnAssign):
            keep_annotation = eager_annotations and kind in ("module", "class")
            queue.extend(
                (child, kind) for child in ast.iter_child_nodes(node)
                if keep_annotation or child is not node.annotation
            )
        else:
            if isinstance(node, ast.Call):
                immediate.update(id(lam) for lam in _immediately_invoked_lambdas(node))
            queue.extend((child, kind) for child in ast.iter_child_nodes(node))


def iter_binding_nodes(
    statements: List[ast.stmt], *, eager_annotations: bool = True
) -> Iterator[ast.AST]:
    """Walks ``statements`` yielding every node that can bind a name in this scope.

    Like ``iter_scope_nodes`` the walk stays inside a single lexical scope, but
    the parts of a nested ``def``/``class``/``lambda`` that are evaluated where
    the definition is written are still walked - decorators, default values
    and, when annotations are eager (PEP 563/649), parameter and return
    annotations - because an assignment expression there binds in *this* scope.
    The nested body is skipped: it owns its own scope.

    Comprehensions need no special case. Their iteration targets belong to the
    comprehension's own scope and are not binding statements, so ``bound_names``
    never extracts them, while an assignment expression inside a comprehension
    binds in the containing scope (PEP 572) and is reached by the plain descent.
    """
    stack: List[ast.AST] = list(reversed(statements))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            children: List[ast.AST] = list(node.decorator_list) + list(node.args.defaults)
            children += [d for d in node.args.kw_defaults if d is not None]
            if eager_annotations:
                children += _function_annotations(node)
        elif isinstance(node, ast.ClassDef):
            children = list(node.decorator_list) + list(node.bases)
            children += [kw.value for kw in node.keywords]
        elif isinstance(node, ast.Lambda):
            # Only the defaults run where the lambda is written; the body, and
            # any binding it contains, belongs to the lambda's own scope.
            children = list(node.args.defaults)
            children += [d for d in node.args.kw_defaults if d is not None]
        else:
            children = list(ast.iter_child_nodes(node))
        stack.extend(reversed(children))


def _iter_target_names(target: ast.AST) -> Iterator[str]:
    """Names bound by an assignment-style target expression.

    ``Tuple``/``List`` targets destructure recursively, nested as deeply as
    written, and a ``*rest`` target binds the starred name. ``obj.attr`` and
    ``obj[key]`` targets mutate an object that already exists instead of
    binding a name in this scope, so they bind nothing.
    """
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, ast.Starred):
        yield from _iter_target_names(target.value)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _iter_target_names(element)


def _iter_alias_names(node: ast.AST, alias: ast.alias) -> Iterator[str]:
    """The name an ``import`` alias binds in the importing scope.

    ``import a.b.c`` binds only the top-level package name ``a``, because the
    dotted path is reached through attributes of that one name. ``import
    a.b as x`` and every ``from`` form bind the alias, or the imported name
    when no alias is given.

    ``from m import *`` binds names that are known only at run time, so no
    lexical name is extracted for it - inventing one would be a guess. The
    uncertainty it creates is modelled separately, against the global
    functions it may replace; see
    ``FunctionIndex._collect_wildcard_import_effects``.
    """
    if alias.asname:
        yield alias.asname
    elif alias.name == "*":
        return
    elif isinstance(node, ast.ImportFrom):
        yield alias.name
    else:
        yield alias.name.split(".", 1)[0]


def bound_names(node: ast.AST) -> List[str]:
    """Names that ``node`` binds in the scope containing it.

    Covers the binding constructs of the language reference: assignment
    (plain, annotated, augmented and destructuring), ``for``/``async for``
    targets, ``with``/``async with`` targets, ``except``/``except*`` handler
    names, assignment expressions, ``match`` captures (``case name``,
    ``*rest`` and ``**rest``), ``import`` aliases, and ``del``, which also
    classifies a name as local to its scope.

    ``def``/``class`` names are deliberately excluded. FunctionIndex already
    tracks those as callables, and recording them as shadowing bindings would
    hide legitimate nested-function and recursive call resolution.

    The result describes function-scope semantics. One construct is scope
    dependent: an annotation with no value (``x: int``) makes x local inside a
    function (PEP 526) but binds nothing at module or class scope, where it
    only records an entry in ``__annotations__``; callers at those scopes
    filter it out.
    """
    if isinstance(node, (ast.Assign, ast.Delete)):
        return [name for target in node.targets for name in _iter_target_names(target)]
    if isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
        return list(_iter_target_names(node.target))
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return list(_iter_target_names(node.target))
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return [
            name
            for item in node.items
            if item.optional_vars is not None
            for name in _iter_target_names(item.optional_vars)
        ]
    if isinstance(node, ast.ExceptHandler):
        # ``except E as name`` unbinds the name when the handler ends, but the
        # name stays a local of the enclosing scope for the whole scope.
        return [node.name] if node.name else []
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return [name for alias in node.names for name in _iter_alias_names(node, alias)]
    if isinstance(node, (ast.MatchAs, ast.MatchStar)):
        # The ``_`` wildcard is a MatchAs with no name and captures nothing.
        return [node.name] if node.name else []
    if isinstance(node, ast.MatchMapping):
        return [node.rest] if node.rest else []
    if _TYPE_ALIAS_NODES and isinstance(node, _TYPE_ALIAS_NODES):
        # ``type X = ...`` binds X where it is written; its value and type
        # parameters live in their own lazily evaluated scopes, and an
        # assignment expression is a syntax error inside them.
        return list(_iter_target_names(node.name))
    return []


def _extract_parameters(args: ast.arguments) -> Dict[str, Any]:
    """Extract all five parameter categories from an ast.arguments node.

    Categories are preserved instead of being flattened into one plain
    name list, so callers can tell how each parameter may be supplied:
    ``parameters`` holds every name in declaration order (posonlyargs +
    args + vararg + kwonlyargs + kwarg); ``parameter_kinds`` maps each
    name to one of "positional_only", "positional_or_keyword",
    "var_positional", "keyword_only" or "var_keyword" (mirroring
    inspect.Parameter.kind names); ``positional_parameters`` holds
    posonlyargs + args, in order, for positional index mapping;
    ``param_annotations`` holds annotation strings for annotated
    parameters in any category; ``parameter_defaults`` maps each name
    to its default expression (ast.unparse) or None. ``defaults`` align
    to the tail of posonlyargs + args, while ``kw_defaults`` align
    one-to-one with kwonlyargs, with None where a keyword-only
    parameter has no default. *args/**kwargs never have defaults.
    """
    posonlyargs = list(args.posonlyargs)
    plain_args = list(args.args)
    kwonlyargs = list(args.kwonlyargs)
    vararg = args.vararg
    kwarg = args.kwarg
    parameters = [arg.arg for arg in posonlyargs + plain_args]
    if vararg is not None:
        parameters.append(vararg.arg)
    parameters += [arg.arg for arg in kwonlyargs]
    if kwarg is not None:
        parameters.append(kwarg.arg)
    parameter_kinds = {}
    for arg in posonlyargs:
        parameter_kinds[arg.arg] = "positional_only"
    for arg in plain_args:
        parameter_kinds[arg.arg] = "positional_or_keyword"
    if vararg is not None:
        parameter_kinds[vararg.arg] = "var_positional"
    for arg in kwonlyargs:
        parameter_kinds[arg.arg] = "keyword_only"
    if kwarg is not None:
        parameter_kinds[kwarg.arg] = "var_keyword"
    positional_parameters = [arg.arg for arg in posonlyargs + plain_args]
    annotated_args = posonlyargs + plain_args + kwonlyargs
    if vararg is not None:
        annotated_args.append(vararg)
    if kwarg is not None:
        annotated_args.append(kwarg)
    param_annotations = {}
    for arg in annotated_args:
        if arg.annotation and hasattr(ast, "unparse"):
            param_annotations[arg.arg] = ast.unparse(arg.annotation)
    parameter_defaults = {name: None for name in parameters}
    if hasattr(ast, "unparse"):
        positional = posonlyargs + plain_args
        for arg, default in zip(
            positional[len(positional) - len(args.defaults):], args.defaults
        ):
            parameter_defaults[arg.arg] = ast.unparse(default)
        for arg, default in zip(kwonlyargs, args.kw_defaults):
            if default is not None:
                parameter_defaults[arg.arg] = ast.unparse(default)
    return {
        "parameters": parameters,
        "parameter_kinds": parameter_kinds,
        "positional_parameters": positional_parameters,
        "param_annotations": param_annotations,
        "parameter_defaults": parameter_defaults,
    }


class FunctionInfo:
    """Represents a statically indexed Python function, method, or module entrypoint."""

    def __init__(
        self,
        func_id: str,
        name: str,
        qualified_name: str,
        func_type: str,  # "module", "function", "generator", "async_function", "async_generator", "method", "static_method", "class_method"
        node: ast.AST,
        lineno: int = 1,
        end_lineno: int = 1,
        col_offset: int = 0,
        parent_scope_id: Optional[str] = None,
        scope_type: str = "module",  # "module", "class", "function"
        parameters: Optional[List[str]] = None,
        param_annotations: Optional[Dict[str, str]] = None,
        parameter_kinds: Optional[Dict[str, str]] = None,
        positional_parameters: Optional[List[str]] = None,
        parameter_defaults: Optional[Dict[str, Optional[str]]] = None,
        decorators: Optional[List[str]] = None,
        is_generator: bool = False,
        is_async: bool = False,
        is_async_generator: bool = False,
        has_unknown_decorator: bool = False,
        is_conditional: bool = False,
    ):
        self.func_id = func_id
        self.name = name
        self.qualified_name = qualified_name
        self.func_type = func_type
        self.node = node
        self.lineno = lineno
        self.end_lineno = end_lineno
        self.col_offset = col_offset
        self.parent_scope_id = parent_scope_id
        self.scope_type = scope_type
        self.parameters = parameters or []
        self.param_annotations = param_annotations or {}
        self.parameter_kinds = parameter_kinds or {}
        self.positional_parameters = positional_parameters or []
        self.parameter_defaults = parameter_defaults or {}
        self.decorators = decorators or []
        self.is_generator = is_generator
        self.is_async = is_async
        self.is_async_generator = is_async_generator
        self.has_unknown_decorator = has_unknown_decorator
        # True when the definition sits inside an if/loop/with/try/match suite,
        # so whether (and which) binding exists depends on control flow.
        self.is_conditional = is_conditional
        # Names lexically local to this scope (``global``/``nonlocal`` names
        # are not local: those declarations select a different namespace).
        self.local_variables: Set[str] = set()
        # Names that provably do not denote the module-level function of the
        # same name here, so a call through them cannot be resolved to it.
        # A superset of the local names: it also covers ``nonlocal`` names and
        # globals this scope rebinds (see _record_scope_bindings).
        self.shadowed_names: Set[str] = set()
        self.has_wildcard_import: bool = False
        self.is_recursive: bool = False
        self.call_sites: List[Any] = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "func_id": self.func_id,
            "name": self.name,
            "qualified_name": self.qualified_name,
            "func_type": self.func_type,
            "lineno": self.lineno,
            "end_lineno": self.end_lineno,
            "parent_scope_id": self.parent_scope_id,
            "parameters": self.parameters,
            "parameter_kinds": self.parameter_kinds,
            "positional_parameters": self.positional_parameters,
            "parameter_defaults": self.parameter_defaults,
            "decorators": self.decorators,
            "is_generator": self.is_generator,
            "is_async": self.is_async,
            "is_async_generator": self.is_async_generator,
            "has_unknown_decorator": self.has_unknown_decorator,
            "is_conditional": self.is_conditional,
            "is_recursive": self.is_recursive,
        }


class ClassInfo:
    """Represents a statically indexed Python class definition."""

    def __init__(
        self,
        class_id: str,
        name: str,
        qualified_name: str,
        node: ast.ClassDef,
        lineno: int,
        parent_scope_id: Optional[str] = None,
        is_conditional: bool = False,
        decorators: Optional[List[str]] = None,
        has_unknown_decorator: bool = False,
    ):
        self.class_id = class_id
        self.name = name
        self.qualified_name = qualified_name
        self.node = node
        self.lineno = lineno
        self.parent_scope_id = parent_scope_id
        self.is_conditional = is_conditional
        self.decorators = decorators or []
        self.has_unknown_decorator = has_unknown_decorator
        self.rebound_attributes: Set[str] = set()
        self.has_wildcard_import: bool = False


class FunctionIndex:
    """Indexes functions, classes, and scopes from a Python AST and resolves call targets."""

    def __init__(self):
        self.functions: Dict[str, FunctionInfo] = {}
        self.name_to_funcs: Dict[str, List[FunctionInfo]] = {}
        self.classes: Dict[str, ClassInfo] = {}
        self.name_to_classes: Dict[str, List[ClassInfo]] = {}
        self.class_methods: Dict[Tuple[str, str], List[FunctionInfo]] = {}
        self._module_rebound_names: Set[str] = set()
        self._has_module_wildcard_import: bool = False
        self._mi_affected_classes: Set[str] = set()
        self.module_statements: List[ast.stmt] = []
        self.has_executable_module_code: bool = False
        self.module_func: Optional[FunctionInfo] = None
        # Whether annotations run at definition time (see annotations_evaluated_eagerly).
        self.eager_annotations: bool = True
        # Every name bound in the source -> where it can come from: a
        # "module" / "module.attr" import origin, or "<source>" for a binding
        # made by the analysed code itself (def, class, assignment, ...).
        self.name_origins: Dict[str, Set[str]] = {}
        # Class short name -> __init_subclass__ hooks defined on that class.
        self.init_subclass_hooks: Dict[str, List[FunctionInfo]] = {}
        # ``(line, column)`` of each module-level ``from ... import *``, in
        # execution order. The column matters because ``;`` puts several
        # statements on one line.
        self.wildcard_import_positions: List[Tuple[int, int]] = []
        # Line spans of module-level loops containing one of those imports: a
        # call written above the import still reaches it again on a later
        # iteration, so its source position alone cannot clear it.
        self.wildcard_reentrant_ranges: List[Tuple[int, int]] = []
        # Indexed global function name -> the first line from which a
        # module-level ``from ... import *`` may have replaced that binding,
        # for the names still uncertain once the module has finished running.
        # An entry means a rebinding is *possible*, never that one happened.
        self.wildcard_uncertain_globals: Dict[str, int] = {}
        # Qualified origins the source rebinds through attribute assignment,
        # deletion or setattr() (e.g. ``dataclasses.dataclass = custom``).
        # The origin and everything under it is no longer trusted.
        self.reassigned_origins: Set[str] = set()
        self._has_dynamic_globals_mutation: bool = False
        self._has_dynamic_sys_modules_mutation: bool = False
        # Lexical scope-level origin tables for scope-aware resolve_origin().
        self._module_node: Optional[ast.Module] = None
        self._scope_origins: Dict[ast.AST, Dict[str, List[Tuple[str, int, int, bool]]]] = {}
        self._scope_parents: Dict[ast.AST, Optional[ast.AST]] = {}
        self._scope_globals: Dict[ast.AST, Set[str]] = {}
        self._scope_nonlocals: Dict[ast.AST, Set[str]] = {}
        self._scope_aliases: Dict[ast.AST, Dict[str, List[Tuple[ast.expr, ast.AST]]]] = {}

    @classmethod
    def from_ast(cls, tree: ast.AST) -> "FunctionIndex":
        indexer = cls()
        indexer._build(tree)
        return indexer

    def _build(self, tree: ast.AST):
        if not isinstance(tree, ast.Module):
            return

        self.eager_annotations = annotations_evaluated_eagerly(tree)
        self.name_origins = self._collect_name_origins(tree)
        self._collect_scope_origins(tree)
        self._has_dynamic_globals_mutation = False
        self._has_dynamic_sys_modules_mutation = False
        self.reassigned_origins = self._collect_reassigned_origins(tree)
        self._has_module_wildcard_import = self._has_wildcard_import_in_scope(tree.body)

        # 1. Create top-level module pseudo-function
        module_id = "<module>"
        self.module_func = FunctionInfo(
            func_id=module_id,
            name="<module>",
            qualified_name="<module>",
            func_type="module",
            node=tree,
            lineno=1,
            end_lineno=getattr(tree, "end_lineno", 1),
            parent_scope_id=None,
            scope_type="module",
        )
        self.module_func.has_wildcard_import = self._has_module_wildcard_import
        self.functions[module_id] = self.module_func

        # 2. Extract module-level executable statements (excluding defs)
        executable_stmts: List[ast.stmt] = []
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Default argument expressions and decorator call expressions execute at module definition time
                for d in stmt.args.defaults + [kd for kd in stmt.args.kw_defaults if kd]:
                    if any(isinstance(n, ast.Call) for n in ast.walk(d)):
                        self.has_executable_module_code = True
                        executable_stmts.append(ast.Expr(value=d))
                for dec in stmt.decorator_list:
                    # A trusted decorator's application is understood, but its
                    # arguments still run; anything else runs as written.
                    for part in self.decorator_executable_parts(dec, TRUSTED_FUNCTION_DECORATORS):
                        if any(isinstance(n, ast.Call) for n in ast.walk(part)):
                            self.has_executable_module_code = True
                            executable_stmts.append(ast.Expr(value=part))
                # Parameter and return annotations also run when the def
                # executes, unless annotations are postponed (PEP 563/649).
                if self.eager_annotations:
                    for ann in _function_annotations(stmt):
                        if any(isinstance(n, ast.Call) for n in ast.walk(ann)):
                            self.has_executable_module_code = True
                            executable_stmts.append(ast.Expr(value=ann))
                continue
            if isinstance(stmt, ast.ClassDef):
                # The class statement runs its decorators, bases, keywords and
                # body when the module executes it (method bodies stay
                # deferred); whether that is meaningful work is decided once
                # the callables are indexed (step 3b).
                executable_stmts.append(stmt)
                continue
            executable_stmts.append(stmt)
            # Check if this statement is meaningful execution (loops, calls, expressions)
            if self._is_meaningful_execution(stmt):
                self.has_executable_module_code = True

        self.module_statements = executable_stmts

        # 3. Recursively index all function and class definitions
        self._index_scope(
            body=tree.body,
            parent_id=module_id,
            parent_qualname="",
            parent_scope_type="module"
        )

        # 4. Map short names to function infos and class methods for scope lookups
        for func_info in self.functions.values():
            if func_info.func_id == "<module>":
                continue
            self.name_to_funcs.setdefault(func_info.name, []).append(func_info)
            if func_info.parent_scope_id and func_info.parent_scope_id.startswith("class:"):
                self.class_methods.setdefault(
                    (func_info.parent_scope_id, func_info.name), []
                ).append(func_info)

        # 4b. A module-level wildcard import can replace an indexed global
        #     function with an object that is unknown statically.
        self._collect_wildcard_import_effects(tree)

        # 5. Detect local variables, shadowed function names, and class-body rebindings
        self._detect_locals_and_shadowing()
        self._collect_class_rebound_attributes()
        self._module_rebound_names = self._collect_module_rebound_names()
        self._mi_affected_classes = self._classes_with_multiple_inheritance_ancestors()

        for func in self.functions.values():
            parent = func.parent_scope_id or ""
            if func.name == "__init_subclass__" and parent.startswith("class:"):
                owner = parent[len("class:"):].split("@")[0].rsplit(".", 1)[-1]
                self.init_subclass_hooks.setdefault(owner, []).append(func)

        # 6. A class statement is module execution when defining the class
        #    does work beyond binding names (calls, loops, comprehensions or
        #    class-creation hooks).
        for stmt in self.module_statements:
            if isinstance(stmt, ast.ClassDef) and self.class_definition_has_work(stmt):
                self.has_executable_module_code = True

    @staticmethod
    def _collect_name_origins(tree: ast.AST) -> Dict[str, Set[str]]:
        origins: Dict[str, Set[str]] = {}

        def bind(name: str, origin: str):
            origins.setdefault(name, set()).add(origin)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname:
                        bind(alias.asname, alias.name)
                    else:  # "import a.b" binds "a"
                        bind(alias.name.split(".")[0], alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                module = node.module if node.level == 0 and node.module else _SOURCE_BINDING
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    origin = f"{module}.{alias.name}" if module != _SOURCE_BINDING else _SOURCE_BINDING
                    bind(alias.asname or alias.name, origin)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bind(node.name, _SOURCE_BINDING)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                bind(node.id, _SOURCE_BINDING)
            elif isinstance(node, ast.arg):
                bind(node.arg, _SOURCE_BINDING)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                bind(node.name, _SOURCE_BINDING)
            elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
                bind(node.name, _SOURCE_BINDING)
            elif hasattr(ast, "MatchMapping") and isinstance(node, ast.MatchMapping) and node.rest:
                bind(node.rest, _SOURCE_BINDING)
        return origins

    def _module_definition_lines(self, name: str) -> List[int]:
        """Lines of the unconditional module-level definitions binding ``name``.

        A definition inside an ``if``/``try``/loop suite is excluded: whether
        it runs at all depends on control flow, so it cannot be relied on to
        establish the module binding.
        """
        return [
            func.lineno
            for func in self.name_to_funcs.get(name, [])
            if func.parent_scope_id == "<module>" and not func.is_conditional
        ]

    def _collect_wildcard_import_effects(self, tree: ast.Module) -> None:
        """Records what module-level ``from ... import *`` statements put at risk.

        A wildcard import binds whatever names the imported module exports,
        which static analysis cannot know without importing it. Rather than
        invent those names, three facts are recorded:

        ``wildcard_import_positions``
            the ``(line, column)`` where each import executes, in order.
        ``wildcard_reentrant_ranges``
            the line spans of module-level loops that contain one. A call
            written above the import inside such a loop reaches it again on a
            later iteration, so its position cannot clear it.
        ``wildcard_uncertain_globals``
            the indexed global functions still uncertain once the module has
            finished executing, each mapped to the first line from which its
            binding stopped being certain. An unconditional top-level ``def``
            re-establishes certainty, because the module rebinds the name
            itself when execution reaches it.

        Methods and nested functions are left out. They are bound in a class
        or function namespace, which a module-level wildcard import cannot
        reach.

        A wildcard import is just the binding node whose bound names cannot be
        read, so the imports are found with the same ``iter_binding_nodes``
        traversal the rest of the binding analysis uses: it stays inside the
        module scope, covering the compound suites that run there and skipping
        the ``def`` and ``class`` bodies - and Python allows ``import *`` at
        module level only.
        """
        positions: List[Tuple[int, int]] = []
        loops: List[ast.stmt] = []
        for node in iter_binding_nodes(
            tree.body, eager_annotations=self.eager_annotations
        ):
            if isinstance(node, ast.ImportFrom) and any(
                alias.name == "*" for alias in node.names
            ):
                positions.append((node.lineno, node.col_offset))
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                loops.append(node)

        self.wildcard_import_positions = sorted(positions)
        if not self.wildcard_import_positions:
            return

        # A statement's line span is contiguous and ``import *`` is illegal
        # inside a nested scope, so a module-level wildcard import whose line
        # falls in a loop's span is inside that loop. The span covers a
        # ``for ... else`` suite too, which only makes the answer safer.
        for loop in loops:
            end = getattr(loop, "end_lineno", None) or loop.lineno
            if any(
                loop.lineno <= line <= end
                for line, _ in self.wildcard_import_positions
            ):
                self.wildcard_reentrant_ranges.append((loop.lineno, end))

        for name, funcs in self.name_to_funcs.items():
            if not any(func.parent_scope_id == "<module>" for func in funcs):
                continue
            # Line 0 stands for "no unconditional definition at all", so every
            # wildcard import counts as later than it.
            certain_from = max(self._module_definition_lines(name), default=0)
            exposed = [
                line
                for line, _ in self.wildcard_import_positions
                if line > certain_from
            ]
            if exposed:
                self.wildcard_uncertain_globals[name] = exposed[0]

    def _collect_reassigned_origins(self, tree: ast.AST) -> Set[str]:
        """Origins rebound by the source through a module attribute or namespace dict.

        Covers ``mod.attr = ...`` (also augmented, annotated, tuple and
        ``for`` targets), ``del mod.attr``, ``setattr(mod, "attr", ...)``,
        ``globals()[key] = ...``, ``sys.modules[key] = ...``, and mutating
        dict methods on ``globals()`` / ``sys.modules``, including simple
        module and namespace-dict aliases (e.g. ``cl = contextlib``,
        ``g = globals()``, ``mods = sys.modules``).
        A ``setattr``/``delattr`` with a non-constant name marks the whole
        object as rebound.
        """
        reassigned: Set[str] = set()
        _GLOBALS_DICT = "<globals>"
        _MODULE_DICT_PREFIX = "<module_dict>:"
        _LOCALS_DICT_PREFIX = "<locals_dict>:"
        locals_scopes: Dict[str, ast.AST] = {}

        def taint_global_name(name: str) -> None:
            if self._module_node is not None:
                module_origins = self._scope_origins.get(self._module_node)
                if module_origins is not None:
                    module_origins.setdefault(name, []).append((_SOURCE_BINDING, 0, 0, False))
            self.name_origins.setdefault(name, set()).add(_SOURCE_BINDING)

        def apply_dict_mutation(bases: Set[str], const_key: Optional[str]) -> None:
            if _GLOBALS_DICT in bases:
                if const_key is not None:
                    taint_global_name(const_key)
                else:
                    self._has_dynamic_globals_mutation = True
            if "sys.modules" in bases:
                if const_key is not None:
                    reassigned.add(const_key)
                else:
                    self._has_dynamic_sys_modules_mutation = True
            for base in bases:
                if base.startswith(_MODULE_DICT_PREFIX):
                    mod = base[len(_MODULE_DICT_PREFIX):]
                    reassigned.add(f"{mod}.{const_key}" if const_key is not None else mod)
                elif base.startswith(_LOCALS_DICT_PREFIX):
                    target_scope = locals_scopes.get(base)
                    scope_origins = self._scope_origins.get(target_scope) if target_scope is not None else None
                    if scope_origins is not None:
                        if const_key is not None:
                            scope_origins.setdefault(const_key, []).append((_SOURCE_BINDING, 0, 0, False))
                        else:
                            for entries in scope_origins.values():
                                entries.append((_SOURCE_BINDING, 0, 0, False))

        def resolve_candidates(expr: ast.AST, current_scope: ast.AST) -> Set[str]:
            if current_scope not in self._scope_origins:
                origin = self._resolve_raw(expr)
                return {origin} if origin else set()

            results: Set[str] = set()
            visited: Set[Tuple[int, str]] = set()

            def walk_expr(node: ast.AST, scope: ast.AST) -> Set[str]:
                if isinstance(node, ast.Name):
                    name = node.id
                    cur: Optional[ast.AST] = scope
                    while cur is not None:
                        if cur is not self._module_node and name in self._scope_globals.get(cur, ()):
                            cur = self._module_node
                            continue
                        if name in self._scope_nonlocals.get(cur, ()):
                            cur = self._scope_parents.get(cur)
                            continue
                        entries = self._scope_origins.get(cur, {}).get(name)
                        alias_exprs = self._scope_aliases.get(cur, {}).get(name, [])
                        if entries or alias_exprs:
                            found: Set[str] = set()
                            if entries:
                                for origin, _, _, _ in entries:
                                    if origin != _SOURCE_BINDING:
                                        found.add(origin)
                            key = (id(cur), name)
                            if alias_exprs and key not in visited:
                                visited.add(key)
                                for rhs, rhs_scope in alias_exprs:
                                    found.update(walk_expr(rhs, rhs_scope))
                            return found
                        cur = self._scope_parents.get(cur)
                    if name in _BUILTIN_ORIGINS:
                        return {f"builtins.{name}"}
                    if name in ("globals", "vars"):
                        return {f"builtins.{name}"}
                    return set()
                if isinstance(node, ast.Attribute):
                    bases = walk_expr(node.value, scope)
                    prefix = _MODULE_DICT_PREFIX if node.attr == "__dict__" else ""
                    suffix = "" if node.attr == "__dict__" else f".{node.attr}"
                    return {
                        f"{prefix}{base}{suffix}"
                        for base in bases
                        if base
                        and not base.startswith("builtins.")
                        and base != _GLOBALS_DICT
                        and not base.startswith((_MODULE_DICT_PREFIX, _LOCALS_DICT_PREFIX))
                    }
                if isinstance(node, ast.Call):
                    func_origins = walk_expr(node.func, scope)
                    if not node.args and not node.keywords:
                        if "builtins.globals" in func_origins:
                            return {_GLOBALS_DICT}
                        if "builtins.vars" in func_origins:
                            if scope is self._module_node:
                                return {_GLOBALS_DICT}
                            key = f"{_LOCALS_DICT_PREFIX}{id(scope)}"
                            locals_scopes[key] = scope
                            return {key}
                    if len(node.args) == 1 and not node.keywords and "builtins.vars" in func_origins:
                        bases = walk_expr(node.args[0], scope)
                        return {
                            f"{_MODULE_DICT_PREFIX}{base}"
                            for base in bases
                            if base
                            and not base.startswith("builtins.")
                            and base != _GLOBALS_DICT
                            and not base.startswith((_MODULE_DICT_PREFIX, _LOCALS_DICT_PREFIX))
                        }
                    return set()
                if isinstance(node, ast.Subscript):
                    bases = walk_expr(node.value, scope)
                    found: Set[str] = set()
                    const_key = (
                        node.slice.value
                        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)
                        else None
                    )
                    if "sys.modules" in bases:
                        if const_key is not None:
                            found.add(const_key)
                        else:
                            self._has_dynamic_sys_modules_mutation = True
                    if _GLOBALS_DICT in bases:
                        if const_key is not None:
                            if self._module_node is not None:
                                found.update(walk_expr(ast.Name(id=const_key), self._module_node))
                        else:
                            # Attribute/object mutations through an unknown globals() key can
                            # mutate a shared module object in-place, affecting local imports
                            # as well as module-level bindings.
                            self._has_dynamic_sys_modules_mutation = True
                    for base in bases:
                        if base.startswith(_MODULE_DICT_PREFIX):
                            mod = base[len(_MODULE_DICT_PREFIX):]
                            if const_key is not None:
                                found.add(f"{mod}.{const_key}")
                            else:
                                reassigned.add(mod)
                        elif base.startswith(_LOCALS_DICT_PREFIX):
                            target_scope = locals_scopes.get(base)
                            if const_key is not None and target_scope is not None:
                                found.update(walk_expr(ast.Name(id=const_key), target_scope))
                            else:
                                self._has_dynamic_sys_modules_mutation = True
                    return found
                return set()

            results.update(walk_expr(expr, current_scope))
            return results

        def walk_scope(node: ast.AST, current_scope: ast.AST) -> None:
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
                reassigned.update(resolve_candidates(node, current_scope))
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
                bases = resolve_candidates(node.value, current_scope)
                const_key = (
                    node.slice.value
                    if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)
                    else None
                )
                apply_dict_mutation(bases, const_key)
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in ("setattr", "delattr") and node.args):
                owners = resolve_candidates(node.args[0], current_scope)
                name = node.args[1] if len(node.args) > 1 else None
                for owner in owners:
                    if isinstance(name, ast.Constant) and isinstance(name.value, str):
                        reassigned.add(f"{owner}.{name.value}")
                    else:
                        reassigned.add(owner)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("update", "setdefault", "pop", "popitem", "clear")
            ):
                bases = resolve_candidates(node.func.value, current_scope)
                first_arg = node.args[0] if node.args else None
                const_key = (
                    first_arg.value
                    if node.func.attr in ("setdefault", "pop")
                    and isinstance(first_arg, ast.Constant)
                    and isinstance(first_arg.value, str)
                    else None
                )
                apply_dict_mutation(bases, const_key)

            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node in self._scope_origins:
                for field, value in ast.iter_fields(node):
                    target_scope = node if field == "body" else current_scope
                    if isinstance(value, ast.AST):
                        walk_scope(value, target_scope)
                    elif isinstance(value, list):
                        for item in value:
                            if isinstance(item, ast.AST):
                                walk_scope(item, target_scope)
                return

            for child in ast.iter_child_nodes(node):
                walk_scope(child, current_scope)

        walk_scope(tree, tree)
        return reassigned

    def _collect_scope_origins(self, tree: ast.Module) -> None:
        """Records per-lexical-scope import and source bindings for origin lookup."""
        self._module_node = tree
        self._scope_origins = {}
        self._scope_parents = {}
        self._scope_globals = {}
        self._scope_nonlocals = {}
        self._scope_aliases = {}

        def visit_scope(
            scope_node: ast.AST,
            parent_scope: Optional[ast.AST],
            body: List[ast.stmt],
        ) -> None:
            self._scope_parents[scope_node] = parent_scope
            origins: Dict[str, List[Tuple[str, int, int, bool]]] = {}
            globals_set: Set[str] = set()
            nonlocals_set: Set[str] = set()
            aliases: Dict[str, List[Tuple[ast.expr, ast.AST]]] = {}
            direct_stmt_ids = {id(s) for s in body}

            def bind(name: str, origin: str, lineno: int, col_offset: int, is_uncond: bool) -> None:
                origins.setdefault(name, []).append((origin, lineno, col_offset, is_uncond))

            def record_alias_bindings(target: ast.AST, value: ast.AST) -> None:
                if isinstance(target, ast.Name):
                    if isinstance(value, (ast.Name, ast.Attribute, ast.Subscript, ast.Call)):
                        aliases.setdefault(target.id, []).append((value, scope_node))
                    return
                if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
                    if (
                        not any(isinstance(t, ast.Starred) for t in target.elts)
                        and not any(isinstance(v, ast.Starred) for v in value.elts)
                        and len(target.elts) == len(value.elts)
                    ):
                        for t_elt, v_elt in zip(target.elts, value.elts):
                            record_alias_bindings(t_elt, v_elt)
                        return
                rhs_refs = [
                    n for n in ast.walk(value)
                    if isinstance(n, (ast.Name, ast.Attribute, ast.Subscript, ast.Call))
                ]
                if rhs_refs:
                    for name in _iter_target_names(target):
                        aliases.setdefault(name, []).extend((ref, scope_node) for ref in rhs_refs)

            if isinstance(scope_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_lineno = getattr(scope_node, "lineno", 0)
                for param in _extract_parameters(scope_node.args)["parameters"]:
                    bind(param, _SOURCE_BINDING, fn_lineno, 0, True)

            child_parent = parent_scope if isinstance(scope_node, ast.ClassDef) else scope_node
            for node in iter_binding_nodes(body, eager_annotations=self.eager_annotations):
                is_direct = id(node) in direct_stmt_ids
                n_line = getattr(node, "lineno", 0)
                n_col = getattr(node, "col_offset", 0)
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.asname:
                            bind(alias.asname, alias.name, n_line, n_col, is_direct)
                        else:
                            top = alias.name.split(".")[0]
                            bind(top, top, n_line, n_col, is_direct)
                elif isinstance(node, ast.ImportFrom):
                    module = node.module if node.level == 0 and node.module else _SOURCE_BINDING
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        origin = (
                            f"{module}.{alias.name}"
                            if module != _SOURCE_BINDING
                            else _SOURCE_BINDING
                        )
                        bind(alias.asname or alias.name, origin, n_line, n_col, is_direct)
                elif isinstance(node, ast.Global):
                    globals_set.update(node.names)
                elif isinstance(node, ast.Nonlocal):
                    nonlocals_set.update(node.names)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    bind(node.name, _SOURCE_BINDING, n_line, n_col, is_direct)
                    visit_scope(node, child_parent, node.body)
                elif (
                    isinstance(scope_node, (ast.Module, ast.ClassDef))
                    and isinstance(node, ast.AnnAssign)
                    and node.value is None
                ):
                    continue
                else:
                    if isinstance(node, ast.Assign):
                        for target in node.targets:
                            record_alias_bindings(target, node.value)
                    elif (
                        isinstance(node, (ast.AnnAssign, ast.NamedExpr))
                        and node.value is not None
                    ):
                        record_alias_bindings(node.target, node.value)
                    for name in bound_names(node):
                        bind(name, _SOURCE_BINDING, n_line, n_col, is_direct)

            self._scope_origins[scope_node] = origins
            self._scope_globals[scope_node] = globals_set
            self._scope_nonlocals[scope_node] = nonlocals_set
            self._scope_aliases[scope_node] = aliases

        visit_scope(tree, None, tree.body)

        # Propagate global/nonlocal rebindings to their target scope. Because
        # function bodies may execute conditionally or repeatedly, any binding
        # via global/nonlocal conservatively taints the target with _SOURCE_BINDING.
        module_origins = self._scope_origins[tree]
        module_aliases = self._scope_aliases[tree]
        for scope_node, origins in self._scope_origins.items():
            if scope_node is tree:
                continue
            scope_aliases = self._scope_aliases.get(scope_node, {})
            for name in self._scope_globals.get(scope_node, ()):
                if name in origins:
                    target_entries = module_origins.setdefault(name, [])
                    target_entries.append((_SOURCE_BINDING, 0, 0, False))
                    for origin, _, _, _ in origins[name]:
                        if origin != _SOURCE_BINDING:
                            target_entries.append((origin, 0, 0, False))
                if name in scope_aliases:
                    module_aliases.setdefault(name, []).extend(scope_aliases[name])
            for name in self._scope_nonlocals.get(scope_node, ()):
                if name not in origins and name not in scope_aliases:
                    continue
                target = self._scope_parents.get(scope_node)
                while target is not None and target is not tree:
                    target_origins = self._scope_origins.get(target, {})
                    if (
                        name in target_origins
                        and name not in self._scope_nonlocals.get(target, ())
                        and name not in self._scope_globals.get(target, ())
                    ):
                        target_origins[name].append((_SOURCE_BINDING, 0, 0, False))
                        for origin, _, _, _ in origins.get(name, ()):
                            if origin != _SOURCE_BINDING:
                                target_origins[name].append((origin, 0, 0, False))
                        if name in scope_aliases:
                            self._scope_aliases[target].setdefault(name, []).extend(scope_aliases[name])
                        break
                    target = self._scope_parents.get(target)

    def _resolve_raw_in_scope(
        self,
        expr: ast.AST,
        scope_node: ast.AST,
        ref_pos: Optional[Tuple[int, int]] = None,
    ) -> Optional[str]:
        if isinstance(expr, ast.Name):
            name = expr.id
            use_pos = ref_pos
            if use_pos is None and hasattr(expr, "lineno"):
                use_pos = (expr.lineno, getattr(expr, "col_offset", 0))
            cur: Optional[ast.AST] = scope_node
            while cur is not None:
                if cur is not self._module_node and name in self._scope_globals.get(cur, ()):
                    cur = self._module_node
                    continue
                if name in self._scope_nonlocals.get(cur, ()):
                    cur = self._scope_parents.get(cur)
                    continue
                entries = self._scope_origins.get(cur, {}).get(name)
                if entries:
                    if cur is self._module_node and self._has_dynamic_globals_mutation:
                        return None
                    distinct = {origin for origin, _, _, _ in entries}
                    if len(distinct) != 1 or _SOURCE_BINDING in distinct:
                        return None
                    origin = next(iter(distinct))
                    if any(
                        is_uncond and (use_pos is None or (line, col) < use_pos)
                        for _, line, col, is_uncond in entries
                    ):
                        return origin
                    return None
                cur = self._scope_parents.get(cur)
            if self._has_dynamic_globals_mutation:
                return None
            return f"builtins.{name}" if name in _BUILTIN_ORIGINS else None
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, (ast.Name, ast.Attribute)):
            base = self._resolve_raw_in_scope(expr.value, scope_node, ref_pos=ref_pos)
            return f"{base}.{expr.attr}" if base and not base.startswith("builtins.") else None
        return None

    def _resolve_raw(self, expr: ast.AST) -> Optional[str]:
        if isinstance(expr, ast.Name):
            if self._has_dynamic_globals_mutation:
                return None
            origins = self.name_origins.get(expr.id, set())
            if not origins:
                return f"builtins.{expr.id}" if expr.id in _BUILTIN_ORIGINS else None
            if len(origins) == 1 and _SOURCE_BINDING not in origins:
                return next(iter(origins))
            return None
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, (ast.Name, ast.Attribute)):
            base = self._resolve_raw(expr.value)
            return f"{base}.{expr.attr}" if base and not base.startswith("builtins.") else None
        return None

    def _is_reassigned(self, origin: str) -> bool:
        return any(origin == r or origin.startswith(r + ".") for r in self.reassigned_origins)

    def resolve_origin(
        self, expr: ast.AST, scope_node: Optional[ast.AST] = None
    ) -> Optional[str]:
        """Fully qualified origin of a name or ``module.attr`` expression.

        Returns e.g. ``"dataclasses.dataclass"`` for ``dataclass`` imported
        with ``from dataclasses import dataclass`` (or ``dataclasses.dataclass``
        after ``import dataclasses``), ``"builtins.property"`` for an unbound
        built-in, and ``None`` when the name is defined or rebound by the
        analysed source, bound in more than one way, or not bound at all, or
        when the source reassigns that origin (or an enclosing module
        attribute), e.g. ``dataclasses.dataclass = custom``.

        When ``scope_node`` is supplied, name lookup follows lexical scope
        rules so local imports/shadowing in one function do not leak into
        unrelated scopes while module-level and ``global``/attribute
        rebindings still apply.
        """
        if self._has_module_wildcard_import or self._has_dynamic_sys_modules_mutation:
            return None
        if scope_node is not None and scope_node in self._scope_origins:
            origin = self._resolve_raw_in_scope(expr, scope_node)
        else:
            origin = self._resolve_raw(expr)
        if origin is None or self._is_reassigned(origin):
            return None
        return origin

    def _inspect_decorators(
        self, decorator_list: List[ast.expr], trusted: frozenset
    ) -> Tuple[List[str], bool]:
        """Returns decorator names and whether any decorator is outside ``trusted``."""
        names = [name for dec in decorator_list if (name := _decorator_name(dec))]
        has_unknown = any(not self.is_trusted_decorator(dec, trusted) for dec in decorator_list)
        return names, has_unknown

    def is_trusted_decorator(self, dec: ast.AST, trusted: frozenset) -> bool:
        target = dec.func if isinstance(dec, ast.Call) else dec
        return self.resolve_origin(target) in trusted

    def decorator_executable_parts(self, dec: ast.AST, trusted: frozenset) -> List[ast.AST]:
        """Expressions of ``dec`` whose evaluation must be analysed.

        For a trusted decorator only its call arguments (e.g. ``build()`` in
        ``@dataclass(schema=build())``); for any other decorator the whole
        expression.
        """
        if not self.is_trusted_decorator(dec, trusted):
            return [dec]
        if isinstance(dec, ast.Call):
            return list(dec.args) + [kw.value for kw in dec.keywords]
        return []

    def class_definition_effects(self, cls: ast.ClassDef) -> List[Tuple[int, str]]:
        """Class-creation behaviour that runs code whose cost is not modelled.

        Returns ``(line, description)`` pairs for: any decorator that is not
        provably a known standard-library one (the decorator is called with
        the class), a ``metaclass=`` other than ``type``/``abc.ABCMeta``, and
        an ``__init_subclass__`` defined in this source on a directly named
        base class.
        """
        effects: List[Tuple[int, str]] = []
        trusted_names = {name.rsplit(".", 1)[-1] for name in TRUSTED_CLASS_DECORATORS}
        for dec in cls.decorator_list:
            if self.is_trusted_decorator(dec, TRUSTED_CLASS_DECORATORS):
                continue
            name = _decorator_name(dec)
            label = name or ast.unparse(dec)
            if name in trusted_names:
                reason = (f"class decorator '{label}' on class '{cls.name}' could not be verified as the "
                          "standard-library decorator, so applying it is not modelled")
            else:
                reason = f"class decorator '{label}' is applied to class '{cls.name}' when it is defined"
            effects.append((dec.lineno, reason))
        for kw in cls.keywords:
            if kw.arg == "metaclass" and self.resolve_origin(kw.value) not in KNOWN_METACLASSES:
                effects.append((
                    kw.value.lineno,
                    f"metaclass '{ast.unparse(kw.value)}' of class '{cls.name}' runs custom class-creation code",
                ))
        for base in cls.bases:
            owner = _base_name(base)
            if owner in self.init_subclass_hooks:
                effects.append((cls.lineno, f"'{owner}.__init_subclass__' runs when subclass '{cls.name}' is defined"))
        return effects

    def class_definition_has_work(self, cls: ast.ClassDef) -> bool:
        """Whether executing ``class`` does more than bind names.

        Applying a trusted decorator (``@staticmethod``, ``@dataclass``, ...)
        does not count, but calls in its arguments do. Method bodies are
        deferred and never count.
        """
        ignored: Set[int] = set()
        for node in iter_execution_nodes([cls], scope="module", eager_annotations=self.eager_annotations):
            if id(node) in ignored:
                continue
            if isinstance(node, ast.ClassDef) and self.class_definition_effects(node):
                return True  # also nested classes, which run with this body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                trusted = TRUSTED_CLASS_DECORATORS if isinstance(node, ast.ClassDef) else TRUSTED_FUNCTION_DECORATORS
                for dec in node.decorator_list:
                    if self.is_trusted_decorator(dec, trusted):
                        # The application itself is O(1); the arguments are
                        # still walked.
                        ignored.add(id(dec))
                        if isinstance(dec, ast.Call):
                            ignored.update(id(n) for n in ast.walk(dec.func))
            elif isinstance(node, (ast.Call, ast.For, ast.AsyncFor, ast.While,
                                   ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                return True
        return False

    def _is_meaningful_execution(self, stmt: ast.stmt) -> bool:
        """Determines whether a module-level statement represents actual execution vs trivial docstrings/imports."""
        # Docstrings
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            return False
        # Imports only without execution are not execution targets
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            return False
        # Loops, calls, expressions, conditionals with calls/loops are meaningful
        if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With)):
            return True
        if isinstance(stmt, ast.Expr):
            # Function calls like helper(arr), print(...), etc.
            if isinstance(stmt.value, ast.Call):
                return True
        if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            # Assignments with function calls or comprehension
            val = getattr(stmt, "value", None)
            if isinstance(val, (ast.Call, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                return True
        if isinstance(stmt, ast.If):
            # Check for if __name__ == '__main__': or executable body
            return True
        return False

    @staticmethod
    def _has_yield_in_scope(node: ast.AST) -> bool:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(child, (ast.Yield, ast.YieldFrom)):
                return True
            if FunctionIndex._has_yield_in_scope(child):
                return True
        return False

    def _index_scope(
        self,
        body: List[ast.stmt],
        parent_id: str,
        parent_qualname: str,
        parent_scope_type: str,
        conditional: bool = False,
    ):
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func_name = stmt.name
                qualname = f"{parent_qualname}.{func_name}" if parent_qualname else func_name
                func_id = f"{qualname}@{stmt.lineno}"

                # Detect deferred generators, async functions, and async generators
                has_yield = self._has_yield_in_scope(stmt)
                is_generator = False
                is_async = False
                is_async_generator = False

                if isinstance(stmt, ast.AsyncFunctionDef):
                    if has_yield:
                        func_type = "async_generator"
                        is_async_generator = True
                    else:
                        func_type = "async_function"
                        is_async = True
                else:
                    if has_yield:
                        func_type = "generator"
                        is_generator = True
                    else:
                        func_type = "function"

                decorators, has_unknown_dec = self._inspect_decorators(
                    stmt.decorator_list, TRUSTED_FUNCTION_DECORATORS
                )

                if parent_scope_type == "class":
                    if "staticmethod" in decorators:
                        func_type = "static_method"
                    elif "classmethod" in decorators:
                        func_type = "class_method"
                    elif "property" in decorators:
                        func_type = "property"
                    elif not (is_generator or is_async or is_async_generator):
                        func_type = "method"

                # All five parameter categories (issue #42): posonlyargs, args,
                # vararg, kwonlyargs and kwarg. Reading stmt.args.args only dropped
                # every other kind, so those names were later misclassified as
                # non-parameter aliases by the call graph.
                extracted = _extract_parameters(stmt.args)
                params = extracted["parameters"]
                param_annotations = extracted["param_annotations"]

                func_info = FunctionInfo(
                    func_id=func_id,
                    name=func_name,
                    qualified_name=qualname,
                    func_type=func_type,
                    node=stmt,
                    lineno=stmt.lineno,
                    end_lineno=getattr(stmt, "end_lineno", stmt.lineno),
                    col_offset=stmt.col_offset,
                    parent_scope_id=parent_id,
                    scope_type="function",
                    parameters=params,
                    param_annotations=param_annotations,
                    parameter_kinds=extracted["parameter_kinds"],
                    positional_parameters=extracted["positional_parameters"],
                    parameter_defaults=extracted["parameter_defaults"],
                    decorators=decorators,
                    is_generator=is_generator,
                    is_async=is_async,
                    is_async_generator=is_async_generator,
                    has_unknown_decorator=has_unknown_dec,
                    is_conditional=conditional,
                )
                self.functions[func_id] = func_info

                # Recurse for nested functions inside this function
                self._index_scope(
                    body=stmt.body,
                    parent_id=func_id,
                    parent_qualname=qualname,
                    parent_scope_type="function"
                )

            elif isinstance(stmt, ast.ClassDef):
                class_name = stmt.name
                class_qualname = f"{parent_qualname}.{class_name}" if parent_qualname else class_name
                class_id = f"class:{class_qualname}@{stmt.lineno}"
                class_decorators, class_has_unknown_dec = self._inspect_decorators(
                    stmt.decorator_list, TRUSTED_CLASS_DECORATORS
                )
                class_info = ClassInfo(
                    class_id=class_id,
                    name=class_name,
                    qualified_name=class_qualname,
                    node=stmt,
                    lineno=stmt.lineno,
                    parent_scope_id=parent_id,
                    is_conditional=conditional,
                    decorators=class_decorators,
                    has_unknown_decorator=class_has_unknown_dec,
                )
                self.classes[class_id] = class_info
                self.name_to_classes.setdefault(class_name, []).append(class_info)
                # Recurse for methods inside class
                self._index_scope(
                    body=stmt.body,
                    parent_id=class_id,
                    parent_qualname=class_qualname,
                    parent_scope_type="class"
                )

            else:
                # Compound statements do not open a new scope: callables defined
                # in their suites belong to the current parent, but are bound
                # only on some control-flow paths.
                for suite in iter_compound_suites(stmt):
                    self._index_scope(
                        body=suite,
                        parent_id=parent_id,
                        parent_qualname=parent_qualname,
                        parent_scope_type=parent_scope_type,
                        conditional=True,
                    )

    def _detect_locals_and_shadowing(self):
        """Walks each scope to discover its local bindings and detect name shadowing."""
        known_function_names = set(self.name_to_funcs.keys())

        for func_info in self.functions.values():
            if func_info.func_id == "<module>":
                # Module-level bindings are the module's global names.
                self._record_scope_bindings(
                    func_info, self.module_statements, known_function_names
                )
                continue

            node = func_info.node
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue

            # Parameters are local variables
            for p in func_info.parameters:
                func_info.local_variables.add(p)
                if p in known_function_names:
                    func_info.shadowed_names.add(p)

            self._record_scope_bindings(func_info, node.body, known_function_names)

    def _record_scope_bindings(
        self,
        func_info: FunctionInfo,
        statements: List[ast.stmt],
        known_function_names: Set[str],
    ):
        """Fills ``func_info``'s ``local_variables`` and ``shadowed_names``.

        The two sets answer different questions. ``local_variables`` is the
        lexical one: which names this scope owns. ``shadowed_names`` is the
        resolution one: which names provably do not denote the module-level
        function of the same name, so ``resolve_call`` must not link an edge
        to it. A rebound global belongs to the second set only.

        A name is local to the *whole* scope as soon as one binding construct
        anywhere in it targets that name, even when the binding statement comes
        after the use, so the suites of compound statements are all included
        while nested scopes are excluded (see ``iter_binding_nodes``).
        """
        at_module_scope = func_info.func_id == "<module>"
        declared_global: Set[str] = set()
        declared_nonlocal: Set[str] = set()
        bound: Set[str] = set()
        for child in iter_binding_nodes(
            statements, eager_annotations=self.eager_annotations
        ):
            if isinstance(child, ast.Global):
                declared_global.update(child.names)
            elif isinstance(child, ast.Nonlocal):
                declared_nonlocal.update(child.names)
            elif (
                at_module_scope
                and isinstance(child, ast.AnnAssign)
                and child.value is None
            ):
                # ``x: int`` with no value makes x local inside a function
                # (PEP 526), but at module scope it only records an entry in
                # __annotations__ and leaves any existing binding in place.
                continue
            else:
                bound.update(self._extract_assignment_targets(child))

        if at_module_scope:
            # At module scope the global namespace is the local namespace, so a
            # ``global`` declaration does not change where a name is bound.
            declared_global = set()

        # Lexical classification: ``global x`` and ``nonlocal x`` bind x in
        # another namespace, so x is not a local of this scope.
        local_bindings = bound - declared_global - declared_nonlocal
        func_info.local_variables.update(local_bindings)

        # Resolution is blocked by more than lexical locals:
        # - ``nonlocal x`` points x at an enclosing function's variable;
        # - ``global x`` plus a binding of x here rebinds the module global.
        unresolvable = (
            local_bindings
            | (declared_nonlocal - declared_global)
            | (bound & declared_global)
        )
        func_info.shadowed_names.update(unresolvable & known_function_names)

    def _extract_assignment_targets(self, node: ast.AST) -> List[str]:
        """Names ``node`` binds in the scope containing it (see ``bound_names``)."""
        return bound_names(node)

    def _wildcard_may_rebind(
        self, name: str, caller: FunctionInfo, call_position: Tuple[int, int]
    ) -> bool:
        """Whether a module-level ``import *`` may have replaced the global ``name`` here."""
        if caller.func_id != "<module>":
            return name in self.wildcard_uncertain_globals

        boundary = call_position
        reentrant_ends = [
            end
            for start, end in self.wildcard_reentrant_ranges
            if start <= call_position[0] <= end
        ]
        if reentrant_ends:
            boundary = (max(reentrant_ends) + 1, 0)

        imports_before = [
            position
            for position in self.wildcard_import_positions
            if position < boundary
        ]
        if not imports_before:
            return False
        last_import = imports_before[-1]
        return not any(
            last_import < (definition, 0) < boundary
            for definition in self._module_definition_lines(name)
        )

    def _resolve_global_call(
        self,
        caller: FunctionInfo,
        candidate: FunctionInfo,
        name: str,
        call_position: Tuple[int, int],
    ) -> Tuple[Optional[FunctionInfo], Optional[str]]:
        """Returns a candidate unless a wildcard import may have replaced it."""
        if (
            candidate.parent_scope_id != "<module>"
            or not self.wildcard_import_positions
        ):
            return candidate, None
        if not self._wildcard_may_rebind(name, caller, call_position):
            return candidate, None
        return None, f"ambiguous_wildcard_import:{name}"

    @staticmethod
    def _has_wildcard_import_in_scope(statements: List[ast.stmt]) -> bool:
        """True if ``statements`` contains a wildcard import in the current scope."""
        for child in iter_scope_nodes(statements):
            if isinstance(child, ast.ImportFrom) and any(alias.name == "*" for alias in child.names):
                return True
        return False

    def _collect_module_rebound_names(self) -> Set[str]:
        """Collects names bound or deleted anywhere in module execution scope."""
        rebound: Set[str] = set()
        for child in iter_binding_nodes(
            self.module_statements,
            eager_annotations=self.eager_annotations,
        ):
            rebound.update(self._extract_assignment_targets(child))
        return rebound

    def _collect_class_rebound_attributes(self):
        """Records class-body bindings that can overwrite methods or attributes."""
        for class_info in self.classes.values():
            for child in iter_binding_nodes(
                class_info.node.body,
                eager_annotations=self.eager_annotations,
            ):
                for target in self._extract_assignment_targets(child):
                    class_info.rebound_attributes.add(target)

                if isinstance(child, ast.ImportFrom) and any(
                    alias.name == "*" for alias in child.names
                ):
                    class_info.has_wildcard_import = True

        # A class attribute can be monkey-patched outside its class body. Any
        # syntactic write makes dispatch through that attribute uncertain.
        module_node = self.module_func.node if self.module_func else None
        if module_node is not None:
            for node in ast.walk(module_node):
                targets: List[ast.AST] = []
                if isinstance(node, ast.Assign):
                    targets = list(node.targets)
                elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                    targets = [node.target]
                elif isinstance(node, ast.Delete):
                    targets = list(node.targets)
                for target in targets:
                    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
                        for owner in self.name_to_classes.get(target.value.id, []):
                            owner.rebound_attributes.add(target.attr)
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "setattr"
                    and len(node.args) >= 2
                    and isinstance(node.args[0], ast.Name)
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)
                ):
                    for owner in self.name_to_classes.get(node.args[0].id, []):
                        owner.rebound_attributes.add(node.args[1].value)

    @staticmethod
    def is_canonical_super_receiver(expr: ast.AST) -> bool:
        """True when ``expr`` is the canonical zero-argument ``super()`` expression."""
        return (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id == "super"
            and not expr.args
            and not expr.keywords
        )

    @classmethod
    def is_canonical_super_call(cls, call_node: ast.Call) -> Optional[str]:
        """Returns the attribute name if ``call_node`` has the canonical ``super().method(...)`` form."""
        func = call_node.func
        if not isinstance(func, ast.Attribute):
            return None
        if cls.is_canonical_super_receiver(func.value):
            return func.attr
        return None

    def is_canonical_builtin_super_receiver(self, caller_id: str, expr: ast.AST) -> bool:
        """True when ``expr`` is canonical ``super()`` and ``super`` is not shadowed in ``caller_id``."""
        if not self.is_canonical_super_receiver(expr):
            return False
        caller = self.functions.get(caller_id)
        if caller is None:
            return False
        return self._is_builtin_super_in_scope(caller)

    def is_canonical_builtin_super_call(self, caller_id: str, call_node: ast.Call) -> bool:
        """True when ``call_node`` is canonical ``super().method(...)`` and ``super`` is not shadowed."""
        if self.is_canonical_super_call(call_node) is None:
            return False
        caller = self.functions.get(caller_id)
        if caller is None:
            return False
        return self._is_builtin_super_in_scope(caller)

    def _is_builtin_super_in_scope(self, caller: FunctionInfo) -> bool:
        """Checks whether ``super`` refers to the Python built-in inside ``caller``'s lexical scope."""
        if self._has_module_wildcard_import or caller.has_wildcard_import:
            return False
        if "super" in caller.local_variables:
            return False
        if "super" in self.name_to_funcs or "super" in self.name_to_classes:
            return False
        if "super" in self._module_rebound_names or (
            self.module_func and "super" in self.module_func.local_variables
        ):
            return False
        if self._is_reassigned("builtins.super"):
            return False

        scope_id = caller.parent_scope_id
        while scope_id and scope_id != "<module>":
            if scope_id.startswith("class:"):
                cls_info = self.classes.get(scope_id)
                scope_id = cls_info.parent_scope_id if cls_info else None
            else:
                fn_info = self.functions.get(scope_id)
                if fn_info and (fn_info.has_wildcard_import or "super" in fn_info.local_variables):
                    return False
                scope_id = fn_info.parent_scope_id if fn_info else None
        return True

    def _has_custom_metaclass(self, class_info: ClassInfo) -> bool:
        for kw in class_info.node.keywords:
            if kw.arg is None:
                return True
            if kw.arg == "metaclass" and self.resolve_origin(kw.value) not in KNOWN_METACLASSES:
                return True
        return False

    def _has_dynamic_class_modifiers(self, class_info: ClassInfo) -> bool:
        """True if class creation involves an unknown class decorator or custom metaclass."""
        return class_info.has_unknown_decorator or self._has_custom_metaclass(class_info)

    def _resolve_lexically_visible_classes(
        self,
        owner_class: Optional[ClassInfo],
        base_name: str,
        *,
        check_shadowing: bool = False,
        start_scope_id: Optional[str] = None,
    ) -> Tuple[Optional[str], List[ClassInfo]]:
        """Finds classes named ``base_name`` in the nearest enclosing non-class scope.

        Returns ``(matched_scope_id, candidates)``. When ``check_shadowing`` is
        True, returns ``(None, [])`` if an enclosing function scope binds
        ``base_name`` as a local variable/parameter.

        The search starts at the scope that encloses ``owner_class`` (a base
        class list is evaluated there) or, when ``start_scope_id`` is given, at
        that scope itself - which is how a name written inside a function body
        is looked up.
        """
        scope_id = start_scope_id if start_scope_id is not None else owner_class.parent_scope_id
        while scope_id is not None:
            if scope_id.startswith("class:"):
                enclosing_cls = self.classes.get(scope_id)
                if check_shadowing and enclosing_cls and (
                    enclosing_cls.has_wildcard_import
                    or base_name in enclosing_cls.rebound_attributes
                    or any(c.parent_scope_id == scope_id for c in self.name_to_classes.get(base_name, []))
                ):
                    return None, []
                scope_id = enclosing_cls.parent_scope_id if enclosing_cls else None
                continue

            if check_shadowing:
                if scope_id == "<module>":
                    if (
                        self._has_module_wildcard_import
                        or base_name in self._module_rebound_names
                        or (self.module_func and base_name in self.module_func.local_variables)
                    ):
                        return None, []
                else:
                    enclosing_fn = self.functions.get(scope_id)
                    if enclosing_fn and (
                        enclosing_fn.has_wildcard_import or base_name in enclosing_fn.local_variables
                    ):
                        return None, []

            candidates = [
                c for c in self.name_to_classes.get(base_name, [])
                if c.parent_scope_id == scope_id
            ]
            if candidates:
                return scope_id, candidates

            if scope_id == "<module>":
                break
            enclosing_fn = self.functions.get(scope_id)
            scope_id = enclosing_fn.parent_scope_id if enclosing_fn else None

        return None, []

    def resolve_visible_class(self, scope_id: str, name: str) -> Optional[ClassInfo]:
        """The one unconditional source class that ``name`` denotes when written in ``scope_id``.

        ``None`` when the name is shadowed by a local, rebound at module level,
        defined more than once or conditionally, or is not a source class.
        """
        _, candidates = self._resolve_lexically_visible_classes(
            None, name, check_shadowing=True, start_scope_id=scope_id
        )
        if len(candidates) != 1 or candidates[0].is_conditional:
            return None
        return candidates[0]

    def has_dynamic_class_creation(self, class_info: ClassInfo) -> bool:
        """True when an unknown decorator or a custom metaclass can change what the class is."""
        return self._has_dynamic_class_modifiers(class_info)

    def _resolve_single_local_base(
        self, owner_class: ClassInfo, *, allow_dynamic_modifiers: bool = False
    ) -> Optional[ClassInfo]:
        """Resolves the unique statically known local base class for single-inheritance ``owner_class``."""
        if owner_class.is_conditional or (
            not allow_dynamic_modifiers and self._has_dynamic_class_modifiers(owner_class)
        ):
            return None
        if len(owner_class.node.bases) != 1:
            return None
        return self.resolve_base_class(
            owner_class, owner_class.node.bases[0], allow_dynamic_modifiers=allow_dynamic_modifiers
        )

    def resolve_base_class(
        self, owner_class: ClassInfo, base_expr: ast.AST, *, allow_dynamic_modifiers: bool = False
    ) -> Optional[ClassInfo]:
        """Resolves one base-class expression of ``owner_class`` to a unique, earlier source class.

        Only a plain name that lexically denotes exactly one unconditional class
        defined before ``owner_class`` is resolved; anything else (an imported,
        attribute, computed, shadowed or redefined base) yields ``None``.
        """
        if not isinstance(base_expr, ast.Name):
            return None

        base_name = base_expr.id
        if base_name in self.name_to_funcs:
            return None

        matched_scope_id, candidates = self._resolve_lexically_visible_classes(
            owner_class, base_name, check_shadowing=True
        )
        if len(candidates) != 1:
            return None
        candidate = candidates[0]
        if candidate.is_conditional or (
            not allow_dynamic_modifiers and self._has_dynamic_class_modifiers(candidate)
        ):
            return None
        if candidate.class_id == owner_class.class_id:
            return None
        if matched_scope_id == owner_class.parent_scope_id and candidate.lineno >= owner_class.lineno:
            return None
        return candidate

    def _classes_with_multiple_inheritance_ancestors(self) -> Set[str]:
        """Returns class IDs that use multiple inheritance or appear as bases of any MI class.

        In Python, a single-inheritance class ``Left(Base)`` participating in a
        multiple-inheritance hierarchy ``Child(Left, Right)`` can have ``super()``
        dispatched to a sibling (``Right``) rather than ``Base``. Keeping those
        ancestors marked ambiguous prevents unsound static resolution.
        """
        mi_affected: Set[str] = set()
        queue: deque = deque()

        for cls in self.classes.values():
            if len(cls.node.bases) > 1 or any(isinstance(b, ast.Starred) for b in cls.node.bases):
                mi_affected.add(cls.class_id)
                queue.append(cls)

        while queue:
            curr = queue.popleft()
            for base_expr in curr.node.bases:
                base_names: List[str] = []
                if isinstance(base_expr, ast.Name):
                    base_names.append(base_expr.id)
                elif isinstance(base_expr, ast.Starred) and isinstance(base_expr.value, ast.Name):
                    base_names.append(base_expr.value.id)
                for bname in base_names:
                    _, candidates = self._resolve_lexically_visible_classes(curr, bname)
                    for cand in candidates:
                        if cand.class_id not in mi_affected:
                            mi_affected.add(cand.class_id)
                            queue.append(cand)
        return mi_affected

    def _has_ancestor_dynamic_class_modifiers(self, start_class: ClassInfo) -> bool:
        """True if ``start_class`` or any statically resolvable ancestor has an unknown class decorator or custom metaclass."""
        if self._has_dynamic_class_modifiers(start_class):
            return True
        visited: Set[str] = {start_class.class_id}
        curr: Optional[ClassInfo] = start_class
        while curr is not None:
            next_base = self._resolve_single_local_base(curr, allow_dynamic_modifiers=True)
            if next_base is None or next_base.class_id in visited:
                break
            if self._has_dynamic_class_modifiers(next_base):
                return True
            visited.add(next_base.class_id)
            curr = next_base
        return False

    def _resolve_super_method(self, caller: FunctionInfo, attr_name: str) -> Optional[FunctionInfo]:
        """Safely resolves canonical ``super().method(...)`` in ``caller`` when statically unambiguous."""
        if not caller.parent_scope_id or not caller.parent_scope_id.startswith("class:"):
            return None
        if caller.func_type == "static_method":
            return None
        if not self._is_builtin_super_in_scope(caller):
            return None

        current_class = self.classes.get(caller.parent_scope_id)
        if current_class is None:
            return None

        if current_class.class_id in self._mi_affected_classes:
            return None
        if self._has_ancestor_dynamic_class_modifiers(current_class):
            return None

        visited: Set[str] = {current_class.class_id}
        curr: Optional[ClassInfo] = current_class

        while curr is not None:
            next_base = self._resolve_single_local_base(curr)
            if (
                next_base is None
                or next_base.class_id in visited
                or next_base.class_id in self._mi_affected_classes
                or self._has_dynamic_class_modifiers(next_base)
            ):
                return None
            visited.add(next_base.class_id)

            if next_base.has_wildcard_import or attr_name in next_base.rebound_attributes:
                return None

            matches = self.class_methods.get((next_base.class_id, attr_name), [])
            if len(matches) == 1:
                target = matches[0]
                if (
                    target.is_conditional
                    or target.func_type == "property"
                    or target.has_unknown_decorator
                ):
                    return None
                return target
            if len(matches) > 1:
                return None

            curr = next_base

        return None

    def _resolve_class_name_in_scope(
        self, caller: FunctionInfo, name: str
    ) -> Optional[ClassInfo]:
        """Resolve a simple class name without crossing a possible lexical rebinding."""
        if name in caller.shadowed_names or caller.has_wildcard_import:
            return None
        current = caller.parent_scope_id
        while current is not None:
            if current.startswith("class:"):
                owner = self.classes.get(current)
                if owner is None or owner.has_wildcard_import or name in owner.rebound_attributes:
                    return None
            elif current == "<module>":
                if self._has_module_wildcard_import or name in self._module_rebound_names:
                    return None
            else:
                scope = self.functions.get(current)
                if scope is None or scope.has_wildcard_import or name in scope.local_variables:
                    return None

            candidates = [
                cls for cls in self.name_to_classes.get(name, [])
                if cls.parent_scope_id == current and not cls.is_conditional
            ]
            if candidates:
                return candidates[0] if len(candidates) == 1 else None
            if current == "<module>":
                break
            if current.startswith("class:"):
                parent = self.classes.get(current)
                current = parent.parent_scope_id if parent else None
            else:
                parent = self.functions.get(current)
                current = parent.parent_scope_id if parent else None
        return None

    def _direct_static_bases(self, cls: ClassInfo) -> Optional[List[ClassInfo]]:
        """Return all locally proven direct bases; None means hierarchy is dynamic/ambiguous."""
        if cls.is_conditional or self._has_dynamic_class_modifiers(cls):
            return None
        if not cls.node.bases:
            return []
        bases: List[ClassInfo] = []
        for expr in cls.node.bases:
            if isinstance(expr, ast.Name) and expr.id == "object":
                continue
            if not isinstance(expr, ast.Name) or expr.id in self.name_to_funcs:
                return None
            _, candidates = self._resolve_lexically_visible_classes(
                cls, expr.id, check_shadowing=True
            )
            if len(candidates) != 1:
                return None
            base = candidates[0]
            if base.is_conditional or self._has_dynamic_class_modifiers(base):
                return None
            if base.class_id == cls.class_id or base in bases:
                return None
            bases.append(base)
        return bases

    def _static_class_mro(
        self, cls: ClassInfo, active: Optional[Set[str]] = None
    ) -> Optional[List[ClassInfo]]:
        """Compute C3 MRO only when every class and direct base is statically proven."""
        active = set(active or ())
        if cls.class_id in active:
            return None
        active.add(cls.class_id)
        bases = self._direct_static_bases(cls)
        if bases is None:
            return None
        if not bases:
            return [cls]
        sequences: List[List[ClassInfo]] = []
        for base in bases:
            base_mro = self._static_class_mro(base, active)
            if base_mro is None:
                return None
            sequences.append(list(base_mro))
        sequences.append(list(bases))
        merged: List[ClassInfo] = []
        while any(sequences):
            sequences = [seq for seq in sequences if seq]
            candidate = None
            for seq in sequences:
                head = seq[0]
                if all(head not in other[1:] for other in sequences):
                    candidate = head
                    break
            if candidate is None:
                return None
            merged.append(candidate)
            for seq in sequences:
                if seq and seq[0] is candidate:
                    seq.pop(0)
        return [cls] + merged

    def _resolve_method_in_mro(
        self, receiver_class: ClassInfo, attr_name: str
    ) -> Optional[FunctionInfo]:
        """Resolve the first effective method in a proven C3 MRO."""
        mro = self._static_class_mro(receiver_class)
        if mro is None:
            return None
        for owner in mro:
            if (
                owner.has_wildcard_import
                or attr_name in owner.rebound_attributes
                or "__getattribute__" in owner.rebound_attributes
                or self.class_methods.get((owner.class_id, "__getattribute__"))
            ):
                # Custom attribute lookup can redirect even an otherwise
                # statically visible method access.
                return None
            matches = self.class_methods.get((owner.class_id, attr_name), [])
            if len(matches) > 1:
                return None
            if matches:
                target = matches[0]
                if target.is_conditional or target.has_unknown_decorator or target.func_type == "property":
                    return None
                return target
        return None

    def _receiver_class_for_call(self, caller: FunctionInfo, receiver: ast.AST) -> Optional[ClassInfo]:
        """Infer a receiver class only from self/cls or an explicit annotation/constructor."""
        if isinstance(receiver, ast.Name) and receiver.id in {"self", "cls"}:
            expected_kind = "method" if receiver.id == "self" else "class_method"
            if caller.func_type == expected_kind and caller.parent_scope_id and caller.parent_scope_id.startswith("class:"):
                return self.classes.get(caller.parent_scope_id)

        type_name = None
        if isinstance(receiver, ast.Name):
            # A visible class name is a class-object receiver, not an instance.
            class_object = self._resolve_class_name_in_scope(caller, receiver.id)
            if class_object is not None:
                return class_object
            type_name = caller.param_annotations.get(receiver.id)
            if not type_name and isinstance(caller.node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assignments = []
                for stmt in ast.walk(caller.node):
                    if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                        if any(isinstance(t, ast.Name) and t.id == receiver.id for t in targets):
                            value = stmt.value
                            if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
                                assignments.append(value.func.id)
                            else:
                                assignments.append(None)
                if len(assignments) == 1:
                    type_name = assignments[0]
        if not type_name:
            return None
        # Deliberately support only a plain class name annotation; Optional,
        # unions, forward-reference expressions and imported aliases stay dynamic.
        type_name = type_name.strip().strip("'").strip('"')
        if not type_name.isidentifier():
            return None
        return self._resolve_class_name_in_scope(caller, type_name)

    def resolve_call(
        self, caller_id: str, call_node: ast.Call
    ) -> Tuple[Optional[FunctionInfo], Optional[str]]:
        """Resolves an ast.Call node from the caller's context to a target FunctionInfo or returns an unresolved reason."""
        caller = self.functions.get(caller_id)
        if caller is None:
            return None, "unknown_caller"

        # Case 1: Direct name call: func(...)
        if isinstance(call_node.func, ast.Name):
            callee_name = call_node.func.id

            # Check if name is shadowed by a local variable or parameter
            if callee_name in caller.shadowed_names:
                return None, f"shadowed_name:{callee_name}"

            # Check for direct self recursion. The recursive call reads the
            # name again at call time, so for a module-level function that is
            # the same global lookup a wildcard import can intercept.
            if caller.name == callee_name and caller.func_id != "<module>":
                return self._resolve_global_call(
                    caller, caller, callee_name, (call_node.lineno, call_node.col_offset)
                )

            # Check for nested functions defined directly inside caller
            # (including inside its if/loop/with/try/match suites)
            children = [
                f for f in self.functions.values()
                if f.parent_scope_id == caller_id and f.name == callee_name
            ]
            if len(children) > 1 and any(c.is_conditional for c in children):
                # e.g. different definitions in the if and else branches: which
                # one is bound depends on runtime control flow.
                return None, f"ambiguous_candidates:{callee_name}"
            if children:
                return self._resolve_global_call(
                    caller, children[0], callee_name, (call_node.lineno, call_node.col_offset)
                )

            # Look up in module level functions
            candidates = self.name_to_funcs.get(callee_name, [])
            if len(candidates) == 1:
                return self._resolve_global_call(
                    caller, candidates[0], callee_name, (call_node.lineno, call_node.col_offset)
                )
            elif len(candidates) > 1:
                # Disambiguate if one is a sibling in same scope
                same_scope = [c for c in candidates if c.parent_scope_id == caller.parent_scope_id]
                if len(same_scope) == 1:
                    return self._resolve_global_call(
                        caller,
                        same_scope[0],
                        callee_name,
                        (call_node.lineno, call_node.col_offset),
                    )
                return None, f"ambiguous_candidates:{callee_name}"

            # Known Python built-ins
            if callee_name in BUILTIN_OPERATIONS:
                return None, f"builtin:{callee_name}"

            return None, f"unresolved_external:{callee_name}"

        # Case 2: Method call: self.method(...), cls.method(...), or canonical super().method(...)
        elif isinstance(call_node.func, ast.Attribute):
            attr_name = call_node.func.attr
            # Instance attribute writes can replace a method even when the
            # receiver's annotated class and MRO are known.
            module_node = self.module_func.node if self.module_func else None
            if module_node is not None and any(
                isinstance(node, ast.Attribute)
                and node.attr == attr_name
                and isinstance(node.ctx, (ast.Store, ast.Del))
                for node in ast.walk(module_node)
            ):
                return None, f"dynamic_dispatch:{attr_name}"

            receiver_class = self._receiver_class_for_call(caller, call_node.func.value)
            if receiver_class is not None:
                target = self._resolve_method_in_mro(receiver_class, attr_name)
                is_class_receiver = (
                    isinstance(call_node.func.value, ast.Name)
                    and (
                        call_node.func.value.id == "cls"
                        or self._resolve_class_name_in_scope(caller, call_node.func.value.id) is not None
                    )
                )
                if is_class_receiver and target is not None and target.func_type == "method":
                    # Access through a class does not bind an instance method.
                    target = None
                if target is not None:
                    return target, None
                return None, f"dynamic_dispatch:{attr_name}"

            if self.is_canonical_super_call(call_node) is not None:
                target = self._resolve_super_method(caller, attr_name)
                if target is not None:
                    return target, None
                return None, f"dynamic_dispatch:{attr_name}"

            return None, f"dynamic_dispatch:{attr_name}"

        return None, "dynamic_call_expression"


BUILTIN_OPERATIONS: Set[str] = {
    "len", "range", "enumerate", "zip", "min", "max", "sum", "sorted",
    "reversed", "map", "filter", "any", "all", "abs", "round", "int",
    "float", "str", "bool", "list", "dict", "set", "tuple", "print",
    "next", "iter", "anext", "aiter", "hash", "ord", "chr", "id", "repr"
}
