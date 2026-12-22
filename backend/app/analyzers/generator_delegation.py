"""Static evidence for direct ``yield from`` delegation (issue #202).

Only syntax and the existing function index are inspected. No iterator is
created or advanced. A proven generator call describes full *potential*
consumption, not a guarantee that its caller runs it to exhaustion.
"""
import ast
from dataclasses import dataclass
from typing import Optional

from app.analyzers.function_index import FunctionIndex, bound_names, iter_binding_nodes


@dataclass(frozen=True)
class Delegation:
    kind: str  # generator, constant, linear, unknown
    description: str
    empty: bool = False
    callee_id: Optional[str] = None


UNKNOWN = Delegation("unknown", "delegate iterator and advancement cost are not proven")
_DYNAMIC_NAMESPACE = {"globals", "locals", "vars", "eval", "exec"}


def _integer(node: ast.AST) -> Optional[int]:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = node.operand
        if isinstance(value, ast.Constant) and type(value.value) is int:
            return -value.value if isinstance(node.op, ast.USub) else value.value
    return None


def _scalar_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) in (
        int, float, complex, bool, str, bytes, type(None),
    )


def _arguments_fit(call: ast.Call, fn: ast.FunctionDef) -> bool:
    """Check explicit argument binding without constructing a Python signature."""
    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(kw.arg is None for kw in call.keywords):
        return False
    args = fn.args
    positional = args.posonlyargs + args.args
    if len(call.args) > len(positional) and args.vararg is None:
        return False
    bound = {arg.arg for arg in positional[:len(call.args)]}
    keywordable = {arg.arg for arg in args.args + args.kwonlyargs}
    seen = set()
    for kw in call.keywords:
        if kw.arg in seen:
            return False
        seen.add(kw.arg)
        if kw.arg in keywordable:
            if kw.arg in bound:
                return False
            bound.add(kw.arg)
        elif args.kwarg is None:
            return False
    required = positional[:len(positional) - len(args.defaults)]
    required += [arg for arg, default in zip(args.kwonlyargs, args.kw_defaults) if default is None]
    return all(arg.arg in bound for arg in required)


class DelegationResolver:
    """Shared evidence for call-graph costs and CFG delegation summaries."""

    def __init__(self, index: FunctionIndex):
        self.index = index
        self._namespace_scanned = False
        self._dynamic_namespace = False
        self._declared_elsewhere: set[str] = set()

    def _scan_namespace(self) -> None:
        if self._namespace_scanned:
            return
        self._namespace_scanned = True
        root = self.index.module_func.node if self.index.module_func else None
        if root is None:
            self._dynamic_namespace = True
            return
        for n in ast.walk(root):
            if isinstance(n, (ast.Global, ast.Nonlocal)):
                self._declared_elsewhere.update(n.names)
            elif isinstance(n, ast.Name) and n.id == "__builtins__":
                self._dynamic_namespace = True
            elif isinstance(n, ast.Attribute) and n.attr in ("__code__", "__defaults__", "__kwdefaults__", "__dict__"):
                # Reflection can modify a function or builtins through an alias.
                self._dynamic_namespace = True
            elif isinstance(n, ast.Call):
                if isinstance(n.func, ast.Name) and n.func.id in _DYNAMIC_NAMESPACE | {"setattr", "delattr"}:
                    self._dynamic_namespace = True
                elif isinstance(n.func, (ast.Name, ast.Attribute)):
                    origin = self.index.resolve_origin(n.func)
                    if origin in {f"builtins.{name}" for name in _DYNAMIC_NAMESPACE}:
                        self._dynamic_namespace = True

    def _builtin(self, name: str) -> bool:
        self._scan_namespace()
        return (
            not self._dynamic_namespace
            and not self.index.wildcard_import_positions
            and name not in self.index.name_origins
            and name not in self._declared_elsewhere
            and not any(origin in ("builtins", f"builtins.{name}") for origin in self.index.reassigned_origins)
        )

    def _local_generator(self, caller_id: str, call: ast.Call) -> Optional[str]:
        self._scan_namespace()
        if self._dynamic_namespace or self.index.wildcard_import_positions or not isinstance(call.func, ast.Name):
            return None
        name = call.func.id
        target, _ = self.index.resolve_call(caller_id, call)
        if (
            target is None or not target.is_generator or target.is_conditional
            or not isinstance(target.node, ast.FunctionDef) or target.node.decorator_list
            or len(self.index.name_to_funcs.get(name, [])) != 1
            or name in self.index.name_to_classes or name in self._declared_elsewhere
            or not _arguments_fit(call, target.node)
        ):
            return None
        # A name-only call must be lexically visible, never an unrelated method
        # or a function nested in another scope. Reject any intervening binding.
        owner = target.parent_scope_id
        scope = self.index.functions.get(caller_id)
        while scope is not None:
            if name in scope.local_variables or name in scope.shadowed_names:
                return None
            if scope.func_id == owner:
                if owner == caller_id and (target.lineno, target.node.col_offset) >= (call.lineno, call.col_offset):
                    return None
                if owner == "<module>" and name in self.index._module_rebound_names:
                    return None
                return target.func_id
            parent = scope.parent_scope_id
            while parent and parent.startswith("class:"):
                klass = self.index.classes.get(parent)
                parent = klass.parent_scope_id if klass else None
            scope = self.index.functions.get(parent)
        return None

    def _range(self, caller_id: str, call: ast.Call) -> Delegation:
        if not self._builtin("range") or call.keywords or not 1 <= len(call.args) <= 3:
            return UNKNOWN
        values = [_integer(arg) for arg in call.args]
        step = values[2] if len(values) == 3 else 1
        if step is None or step == 0:
            return UNKNOWN
        if all(value is not None for value in values):
            start, stop = (0, values[0]) if len(values) == 1 else values[:2]
            return Delegation("constant", "fixed builtin range", empty=(start >= stop if step > 0 else start <= stop))
        # One input-sized bound, with other endpoints/stride fixed. As in the
        # existing range loop model, the input is assumed to be a valid integer
        # size. Unknown expressions, rebinding and multiple symbols stay partial.
        symbolic = [arg for arg, value in zip(call.args[:2], values[:2]) if value is None]
        caller = self.index.functions.get(caller_id)
        if len(symbolic) != 1 or not isinstance(symbolic[0], ast.Name) or caller is None:
            return UNKNOWN
        name = symbolic[0].id
        if name not in caller.parameters or name in self._declared_elsewhere:
            return UNKNOWN
        if not isinstance(caller.node, ast.FunctionDef):
            return UNKNOWN
        if any(name in bound_names(n) for n in iter_binding_nodes(caller.node.body, eager_annotations=self.index.eager_annotations)):
            return UNKNOWN
        return Delegation("linear", f"builtin range with input-sized bound '{name}'")

    def resolve(self, caller_id: str, value: ast.AST) -> Delegation:
        if isinstance(value, (ast.List, ast.Tuple)) and not any(isinstance(e, ast.Starred) for e in value.elts):
            return Delegation("constant", "fixed list/tuple literal", empty=not value.elts)
        if isinstance(value, ast.Set) and all(_scalar_literal(e) for e in value.elts):
            return Delegation("constant", "fixed set literal", empty=not value.elts)
        if isinstance(value, ast.Dict) and all(k is not None and _scalar_literal(k) for k in value.keys):
            return Delegation("constant", "fixed dictionary literal", empty=not value.keys)
        if isinstance(value, ast.Constant) and type(value.value) in (str, bytes):
            return Delegation("constant", "fixed string/bytes literal", empty=not value.value)
        if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Name):
            return UNKNOWN
        callee_id = self._local_generator(caller_id, value)
        if callee_id is not None:
            return Delegation("generator", f"local generator '{value.func.id}'", callee_id=callee_id)
        name = value.func.id
        if name == "range":
            return self._range(caller_id, value)
        if name in ("list", "tuple", "set", "dict") and not value.args and not value.keywords and self._builtin(name):
            return Delegation("constant", f"empty builtin {name}", empty=True)
        return UNKNOWN
