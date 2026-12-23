"""Static, provenance-gated costs for selected sequence algorithms."""

import ast
from dataclasses import dataclass
from typing import Optional

from app.analyzers.complexity_classes import ComplexityClass
from app.analyzers.function_index import FunctionIndex, bound_names


@dataclass(frozen=True)
class SequenceOperation:
    positional: tuple[str, ...]
    time_bound: str
    effect: str
    mutable: bool
    grows: bool = False


_SEARCH = SequenceOperation(("a", "x", "lo", "hi"), "O(log n)", "reads the sequence", False)
_INSERT = SequenceOperation(("a", "x", "lo", "hi"), "O(n)", "inserts one item in place", True, grows=True)


SEQUENCE_OPERATIONS = {
    "heapq.heappush": SequenceOperation(("heap", "item"), "O(log n)", "adds one item in place", True, grows=True),
    "heapq.heappop": SequenceOperation(("heap",), "O(log n)", "removes one item in place", True),
    "heapq.heapify": SequenceOperation(("x",), "O(n)", "reorders the heap in place", True),
    "heapq.heappushpop": SequenceOperation(("heap", "item"), "O(log n)", "updates the heap without growing it", True),
    "heapq.heapreplace": SequenceOperation(("heap", "item"), "O(log n)", "replaces one item in place", True),
    "bisect.bisect": _SEARCH,
    "bisect.bisect_left": _SEARCH,
    "bisect.bisect_right": _SEARCH,
    "bisect.insort": _INSERT,
    "bisect.insort_left": _INSERT,
    "bisect.insort_right": _INSERT,
}


def sequence_argument(origin: str, call: ast.Call) -> Optional[ast.expr]:
    """Bind supported arguments without guessing at unpacking, callbacks or bounds."""
    operation = SEQUENCE_OPERATIONS[origin]
    if any(isinstance(arg, ast.Starred) for arg in call.args):
        return None
    if origin.startswith("heapq."):
        return call.args[0] if not call.keywords and len(call.args) == len(operation.positional) else None

    if len(call.args) > len(operation.positional):
        return None
    arguments = dict(zip(operation.positional, call.args))
    for kw in call.keywords:
        if kw.arg is None or kw.arg in arguments or kw.arg not in (*operation.positional, "key"):
            return None
        arguments[kw.arg] = kw.value
    if "a" not in arguments or "x" not in arguments:
        return None
    for name in ("lo", "hi", "key"):
        if name not in arguments:
            continue
        arg = arguments[name]
        if not isinstance(arg, ast.Constant):
            return None
        if name == "key" and arg.value is not None:
            return None
        if name in ("lo", "hi") and not (
            type(arg.value) is int and arg.value >= 0
            or name == "hi" and arg.value is None
        ):
            return None
    return arguments["a"]


def sequence_time_bound(origin: str, call: ast.Call, sequence: ast.expr) -> ComplexityClass:
    operation = SEQUENCE_OPERATIONS[origin]
    if isinstance(sequence, (ast.List, ast.Tuple)) and not any(
        isinstance(elt, ast.Starred) for elt in sequence.elts
    ):
        return ComplexityClass.constant()
    if operation is _SEARCH:
        hi = call.args[3] if len(call.args) > 3 else next(
            (kw.value for kw in call.keywords if kw.arg == "hi"), None
        )
        if isinstance(hi, ast.Constant) and type(hi.value) is int:
            return ComplexityClass.constant()
    return ComplexityClass.from_big_o(operation.time_bound)


class SequenceOperationOrigins:
    """Require a visible, prior unconditional import and no conflicting binding.

    Support imports directly in the module or the calling function. Other scopes
    and control-dependent imports intentionally remain unresolved. The shared
    origin resolver also rejects known mutations of a module member.
    """

    _OPAQUE_NAMES = frozenset({"exec", "eval", "globals", "locals", "vars", "setattr", "delattr", "__builtins__", "__import__"})

    def __init__(self, index: FunctionIndex):
        self.index = index
        module = index.module_func.node if index.module_func else None
        self.module = module if isinstance(module, ast.Module) else None
        self._bindings: Optional[dict[str, list[ast.AST]]] = None
        self._parents: dict[int, ast.AST] = {}
        self._opaque = False
        self._escaped_modules: set[str] = set()

    def _collect_bindings(self) -> dict[str, list[ast.AST]]:
        if self._bindings is not None:
            return self._bindings
        self._bindings = {}
        if self.module is None:
            return self._bindings
        self._parents = {id(child): node for node in ast.walk(self.module) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(self.module):
            names = bound_names(node)
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                names = [node.name]
            elif isinstance(node, ast.arg):
                names = [node.arg]
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                names = node.names
            elif isinstance(node, ast.comprehension):
                names = [n.id for n in ast.walk(node.target) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
            elif isinstance(node, ast.Name) and node.id in self._OPAQUE_NAMES:
                self._opaque = True
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
                if isinstance(node.value, ast.Attribute) and node.value.attr in ("__dict__", "modules"):
                    self._opaque = True
            for name in names:
                self._bindings.setdefault(name, []).append(node)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                parent = self._parents.get(id(node))
                if not isinstance(parent, ast.Attribute) or parent.value is not node:
                    # The module object escaped as a first-class value, e.g.
                    # `alias = h; alias.heappush = custom`. Do not assume that
                    # a subsequent import reads an unmodified member either.
                    for module in self.index.name_origins.get(node.id, ()):
                        if module in ("heapq", "bisect"):
                            self._escaped_modules.add(module)
        return self._bindings

    def grows_iterated_list(self, call: ast.Call, sequence: ast.expr) -> bool:
        if not isinstance(sequence, ast.Name):
            return False
        node = self._parents.get(id(call))
        while node is not None:
            if isinstance(node, (ast.For, ast.comprehension)) and isinstance(node.iter, ast.Name):
                if node.iter.id == sequence.id:
                    return True
            node = self._parents.get(id(node))
        return False

    def resolve(self, caller_id: str, call: ast.Call) -> Optional[str]:
        target = call.func.value if isinstance(call.func, ast.Attribute) else call.func
        if self.module is None or not isinstance(target, ast.Name):
            return None
        origin = self.index.resolve_origin(call.func)
        if origin not in SEQUENCE_OPERATIONS:
            return None
        candidates = self._collect_bindings().get(target.id, [])
        if self._opaque or origin.split(".", 1)[0] in self._escaped_modules or len(candidates) != 1:
            return None
        binding = candidates[0]
        if not isinstance(binding, (ast.Import, ast.ImportFrom)):
            return None
        # Importing a dotted submodule without an alias doesn't prove the
        # intended module origin: only exact absolute standard-library imports do.
        if isinstance(binding, ast.Import) and not any(
            alias.name in ("heapq", "bisect") and (alias.asname or alias.name) == target.id
            for alias in binding.names
        ):
            return None
        caller = self.index.functions.get(caller_id)
        scope = caller.node if caller else None
        if binding in self.module.body:
            boundary = call if scope is self.module or scope is None else scope
        elif isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)) and binding in scope.body:
            boundary = call
        else:
            return None
        return origin if (binding.end_lineno, binding.end_col_offset) <= (boundary.lineno, boundary.col_offset) else None
