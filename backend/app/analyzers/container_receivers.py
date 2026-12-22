"""Conservative, static receiver evidence shared by call graph and cost model.

Names are resolved using all bindings in their execution scope. This intentionally
does not select one branch or execute a constructor; anything conflicting remains
unknown. Source-class resolution here is limited to direct methods; inherited
dispatch belongs to the call index's MRO resolver.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Optional

from app.analyzers.function_index import FunctionIndex, FunctionInfo, bound_names, iter_binding_nodes

CONTAINER_METHODS = {
    "list": frozenset({"append", "extend", "pop", "insert", "remove", "clear",
                       "index", "count", "sort", "reverse", "copy"}),
    "dict": frozenset({"pop", "clear", "copy", "get", "keys", "values", "items", "update", "popitem", "setdefault"}),
    "set": frozenset({"pop", "remove", "clear", "copy", "update", "add", "discard"}),
    "deque": frozenset({"append", "appendleft", "extend", "extendleft", "pop", "popleft",
                        "insert", "remove", "clear", "count", "index", "reverse", "copy"}),
    "tuple": frozenset({"count", "index"}),
}
BUILTIN_CONTAINER_METHODS = frozenset().union(*CONTAINER_METHODS.values())

_ORIGINS = {
    "builtins.list": "list", "builtins.dict": "dict", "builtins.set": "set",
    "builtins.tuple": "tuple", "collections.deque": "deque",
    "builtins.sorted": "list",
}
_ANNOTATIONS = {
    origin: kind for origin, kind in _ORIGINS.items() if origin != "builtins.sorted"
} | {"typing.List": "list", "typing.Dict": "dict", "typing.Set": "set",
     "typing.Tuple": "tuple", "typing.Deque": "deque"}


@dataclass(frozen=True)
class Receiver:
    kind: str
    basis: str
    assumed: bool = False


class ContainerReceivers:
    def __init__(self, index: FunctionIndex):
        self.index = index
        self._bindings = {}
        self._names = {}
        self._tree = index.module_func.node if index.module_func is not None else ast.Module(body=[], type_ignores=[])
        self._attribute_writes = {
            n.attr for n in ast.walk(self._tree)
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, (ast.Store, ast.Del))
        }
        self._escaping_names = {name for n in ast.walk(self._tree)
                                if isinstance(n, (ast.Global, ast.Nonlocal)) for name in n.names}
        self._dynamic_mutation = any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id in {"setattr", "delattr", "globals", "locals", "vars", "exec", "eval"}
            for n in ast.walk(self._tree)
        ) or any(
            isinstance(n, ast.Attribute) and n.attr in {"__dict__", "__class__"}
            for n in ast.walk(self._tree)
        )

    def _scope_bindings(self, scope: str):
        if scope not in self._bindings:
            info = self.index.functions[scope]
            nodes = {}
            for n in iter_binding_nodes(info.node.body, eager_annotations=self.index.eager_annotations):
                names = bound_names(n)
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names = [n.name]
                elif isinstance(n, (ast.Global, ast.Nonlocal)):
                    names = n.names
                for name in names:
                    nodes.setdefault(name, []).append(n)
            self._bindings[scope] = nodes
        return self._bindings[scope]

    def _origin(self, node):
        # resolve_origin checks all bindings, imports and wildcard imports.
        # Do not trust an origin made opaque by a dynamic namespace operation.
        return None if self._dynamic_mutation else self.index.resolve_origin(node)

    def _source_class(self, scope: str, node: ast.AST):
        if not isinstance(node, ast.Name) or self._dynamic_mutation or self.index.wildcard_import_positions:
            return None
        candidates = self.index.name_to_classes.get(node.id, [])
        if len(candidates) != 1 or node.id in self.index.name_to_funcs:
            return None
        cls = candidates[0]
        # Only an unconditional module class with no competing bindings. This
        # deliberately avoids inferring class identities from nested namespaces.
        if (cls.parent_scope_id != "<module>" or cls.is_conditional
                or self.index._has_dynamic_class_modifiers(cls)
                or cls.node.bases or cls.node.keywords or cls.node.decorator_list
                or cls.has_wildcard_import):
            return None
        for info in self.index.functions.values():
            if node.id in info.parameters:
                return None
            if any(n is not cls.node for n in self._scope_bindings(info.func_id).get(node.id, [])):
                return None
        if scope == "<module>" and cls.lineno >= getattr(node, "lineno", 0):
            return None
        return cls

    def is_deque_constructor(self, call: ast.Call) -> bool:
        return self._origin(call.func) == "collections.deque"

    def _annotation(self, scope, node):
        if node is None:
            return None
        target = node.value if isinstance(node, ast.Subscript) else node
        origin = self._origin(target)
        if origin in _ANNOTATIONS:
            return Receiver(_ANNOTATIONS[origin], "declared type annotation", True)
        cls = self._source_class(scope, node)
        if cls is not None:
            return Receiver(cls.class_id, "declared source-class annotation", True)
        return None

    def expression(self, scope: str, node: ast.AST, depth=0) -> Optional[Receiver]:
        if depth > 8 or node is None:
            return None
        for types, kind in (
            ((ast.List, ast.ListComp), "list"), ((ast.Dict, ast.DictComp), "dict"),
            ((ast.Set, ast.SetComp), "set"), ((ast.Tuple,), "tuple"),
        ):
            if isinstance(node, types):
                return Receiver(kind, f"{kind} literal or comprehension")
        if isinstance(node, ast.Call):
            origin = self._origin(node.func)
            if origin in _ORIGINS:
                return Receiver(_ORIGINS[origin], f"{origin} constructor/result")
            cls = self._source_class(scope, node.func)
            # A custom allocator could return a different object.
            if cls is not None and not self.index.class_methods.get((cls.class_id, "__new__")):
                return Receiver(cls.class_id, "source-class constructor")
        if isinstance(node, ast.BinOp):
            # Existing analyzer models list repetition as list when one operand
            # is a literal; its type assumption is explicitly disclosed.
            if isinstance(node.op, ast.Mult) and (
                isinstance(node.left, (ast.List, ast.ListComp))
                or isinstance(node.right, (ast.List, ast.ListComp))
            ):
                return Receiver("list", "modeled list repetition", True)
            if isinstance(node.op, ast.Add) and isinstance(node.left, (ast.List, ast.ListComp)):
                return Receiver("list", "modeled list concatenation", True)
        if isinstance(node, ast.Name):
            return self._name(scope, node, depth + 1)
        return None

    def _name(self, scope, read, depth):
        name = read.id
        if depth > 8 or name in self._escaping_names or self._dynamic_mutation:
            return None
        position = (read.lineno, read.col_offset)
        key = (scope, name, depth, position)
        if key in self._names:
            return self._names[key]
        info = self.index.functions[scope]
        evidence = []
        arguments = getattr(info.node, "args", None)
        if arguments is not None:
            if arguments.kwarg and arguments.kwarg.arg == name:
                evidence.append(Receiver("dict", "**kwargs parameter"))
            elif arguments.vararg and arguments.vararg.arg == name:
                evidence.append(Receiver("tuple", "*args parameter"))
            else:
                for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs:
                    if arg.arg == name:
                        evidence.append(self._annotation(scope, arg.annotation))
        established = bool(evidence)
        top_level = set(info.node.body)
        augments = []
        for node in self._scope_bindings(scope).get(name, []):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets
            ):
                evidence.append(self.expression(scope, node.value, depth + 1))
                established |= node in top_level and (node.lineno, node.col_offset) < position
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                # An annotation never replaces conflicting or unknown RHS.
                if node.value is not None:
                    evidence.append(self._annotation(scope, node.annotation))
                    evidence.append(self.expression(scope, node.value, depth + 1))
                    established |= node in top_level and (node.lineno, node.col_offset) < position
                else:
                    # A bare annotation does not create a value.
                    continue
            elif isinstance(node, ast.AugAssign):
                augments.append(node)
            else:
                evidence.append(None)
        result = None
        if established and evidence and all(e is not None for e in evidence) and all(
            e.kind == evidence[0].kind for e in evidence
        ):
            kind = evidence[0].kind
            # Only exact list += and *= preserve the container type; an
            # annotated receiver may implement an overriding operator.
            if not augments or (kind == "list" and all(
                isinstance(n.op, (ast.Add, ast.Mult)) for n in augments
            ) and not any(e.assumed for e in evidence)):
                result = Receiver(kind, "; ".join(dict.fromkeys(e.basis for e in evidence)),
                                  any(e.assumed for e in evidence))
        self._names[key] = result
        return result

    def _subclass_possible(self, type_name):
        # A visible subclass can override the annotated dispatch target.
        # Conservatively reject any source subclass of the declared name.
        return any(
            isinstance(base, ast.Name) and base.id == type_name
            or isinstance(base, ast.Attribute) and base.attr == type_name
            or _ANNOTATIONS.get(self._origin(base)) == type_name
            for cls in self.index.classes.values() for base in cls.node.bases
        )

    def method(self, scope: str, call: ast.Call) -> tuple[Optional[Receiver], Optional[FunctionInfo]]:
        if not isinstance(call.func, ast.Attribute) or call.func.attr not in BUILTIN_CONTAINER_METHODS:
            return None, None
        receiver = self.expression(scope, call.func.value)
        if receiver is None:
            return None, None
        method = call.func.attr
        if receiver.kind in CONTAINER_METHODS:
            if method not in CONTAINER_METHODS[receiver.kind]:
                return None, None
            if receiver.assumed and (self._subclass_possible(receiver.kind) or self._dynamic_mutation):
                return None, None
            return receiver, None
        cls = self.index.classes.get(receiver.kind)
        if cls is None or self._dynamic_mutation or method in self._attribute_writes:
            return None, None
        if receiver.assumed and self._subclass_possible(cls.name):
            return None, None
        if any(name in cls.rebound_attributes or self.index.class_methods.get((cls.class_id, name))
               for name in ("__getattribute__", "__getattr__", "__new__")):
            return None, None
        methods = self.index.class_methods.get((cls.class_id, method), [])
        if (method in cls.rebound_attributes or len(methods) != 1
                or methods[0].is_conditional or methods[0].node.decorator_list):
            return None, None
        return None, methods[0]
