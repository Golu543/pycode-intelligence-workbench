"""Receiver-aware resolution of property getter reads (issue #118).

A non-call attribute read ``obj.value`` runs a getter only when ``obj`` is an
instance of a class whose lookup order reaches a built-in ``@property`` named
``value``. Matching the attribute name alone connects unrelated classes'
getters to one read, so this module resolves the receiver first and then looks
the member up through that receiver's class hierarchy.

The contract is conservative and nothing here executes or imports the
analysed source:

* A getter is returned only when both the receiver class and the member are
  established statically.
* When a same-named property exists in the source but the receiver or member
  cannot be established, the read is reported as *unresolved* (one site, never
  one per candidate).
* Class-level access, writes, deletions and ordinary attributes do not run an
  instance getter, so they yield nothing.

Receiver evidence is flow-insensitive per scope: a name has an established
class only if *every* binding of it in the scope agrees on that class. Any
other binding form (destructuring, loop/with/except targets, imports,
augmented assignment, walrus, ``del``, match captures, nested ``def``/
``class``, ``global``/``nonlocal``) removes the evidence instead of guessing
which assignment was last.
"""
import ast
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from app.analyzers.function_index import (
    ClassInfo,
    FunctionIndex,
    FunctionInfo,
    bound_names,
    iter_binding_nodes,
)

_MAX_HIERARCHY_DEPTH = 32
_MAX_ANNOTATION_TEXT = 200
_DEF_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
# Methods whose first parameter is the class rather than an instance.
_IMPLICIT_CLASS_FIRST_PARAMETER = frozenset({"__new__", "__init_subclass__", "__class_getitem__"})

UNRESOLVED_PREFIX = "unresolved_property"

REASON_TEXT: Dict[str, str] = {
    "unproven_receiver": "the receiver's class is not established statically",
    "ambiguous_receiver": "the receiver is bound to more than one possible class",
    "possible_override": (
        "a source subclass may override the member, and the receiver may be an instance of it"
    ),
    "incomplete_hierarchy": (
        "the class hierarchy is not fully known (imported, computed or inconsistent base classes)"
    ),
    "dynamic_member": "the member is bound by something other than a plain def in a class body",
    "custom_descriptor": (
        "the member is wrapped by a decorator that is not the built-in property, so it may be "
        "an arbitrary descriptor"
    ),
    "redefined_member": "the member is defined more than once in the class body",
    "dynamic_attribute": "a class in the hierarchy overrides __getattribute__",
    "dynamic_class": "a class in the hierarchy has an unknown class decorator or custom metaclass",
    "class_patched": "the source replaces or deletes this member on a class after definition",
}


@dataclass(frozen=True)
class PropertyAccess:
    """Outcome of resolving one attribute read.

    ``getter`` set: the read runs that getter. ``reason`` set: a getter may run
    but cannot be established. Neither: the read runs no instance getter.
    """

    getter: Optional[FunctionInfo] = None
    reason: Optional[str] = None

    @property
    def is_resolved(self) -> bool:
        return self.getter is not None

    @property
    def is_unresolved(self) -> bool:
        return self.reason is not None


NO_GETTER = PropertyAccess()


def unresolved_reason_code(attr: str, code: str) -> str:
    """The ``CallSite.unresolved_reason`` recorded for an unprovable property read."""
    return f"{UNRESOLVED_PREFIX}:{attr}:{code}"


def describe_unresolved_reason(reason: str) -> str:
    """Human-readable explanation for a reason produced by ``unresolved_reason_code``."""
    code = reason.rsplit(":", 1)[-1]
    return REASON_TEXT.get(code, "the getter cannot be established statically")


@dataclass(frozen=True)
class _Receiver:
    """What is known about the object an attribute is read from."""

    kind: str  # "instance", "class" or "unknown"
    cls: Optional[ClassInfo] = None
    exact: bool = False  # constructor evidence: exactly ``cls``, never a subclass
    reason: str = "unproven_receiver"


_UNKNOWN = _Receiver("unknown")


class PropertyResolver:
    """Resolves property getter reads against a ``FunctionIndex``."""

    def __init__(self, index: FunctionIndex):
        self.index = index
        self._tree: Optional[ast.AST] = index.module_func.node if index.module_func else None
        self._property_names: Set[str] = {
            f.name for f in index.functions.values() if f.func_type == "property"
        }
        self._global_names: Set[str] = set()
        self._patched_names: Set[str] = set()
        self._patched_all = False
        self._scope_bindings: Dict[str, Dict[str, List[ast.AST]]] = {}
        self._class_bindings: Dict[str, Dict[str, List[Tuple[ast.AST, bool]]]] = {}
        self._hierarchies: Dict[str, Tuple[List[ClassInfo], bool]] = {}
        self._override_cache: Dict[Tuple[str, str], bool] = {}
        self._derive_cache: Dict[Tuple[str, str], bool] = {}
        self._intercept_cache: Dict[Tuple[str, str, str], bool] = {}
        if self._property_names:
            self._scan_module()

    # ------------------------------------------------------------ public API
    def resolve(
        self,
        caller_id: str,
        node: ast.Attribute,
        shadowed: FrozenSet[str] = frozenset(),
        *,
        as_read: bool = False,
    ) -> PropertyAccess:
        """What the attribute expression ``node`` runs when evaluated in ``caller_id``.

        ``as_read`` marks the read half of an augmented assignment, whose AST
        context is ``Store`` although the current value is read first.
        """
        attr = node.attr
        if attr not in self._property_names:
            return NO_GETTER
        if not as_read and not isinstance(node.ctx, ast.Load):
            return NO_GETTER  # a write or deletion runs a setter/deleter, never the getter

        if self.index.is_canonical_builtin_super_receiver(caller_id, node.value):
            return self._resolve_super(caller_id, attr)

        receiver = self._receiver(caller_id, node.value, shadowed, frozenset())
        if receiver.kind == "class":
            return NO_GETTER  # ``Class.prop`` is the property object, not a getter call
        if receiver.kind == "unknown" or receiver.cls is None:
            return PropertyAccess(reason=receiver.reason)
        return self._resolve_member(receiver.cls, attr, exact=receiver.exact)

    # ------------------------------------------------- module-wide pre-scans
    def _scan_module(self) -> None:
        """Collects ``global`` declarations and class-level member patching."""
        if self._tree is None:
            return
        class_names = set(self.index.name_to_classes)
        cls_params: Set[str] = set()
        for func in self.index.functions.values():
            node = func.node
            if (
                func.func_type == "class_method"
                and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and (node.args.posonlyargs or node.args.args)
            ):
                cls_params.add((node.args.posonlyargs + node.args.args)[0].arg)

        def class_like(expr: ast.AST) -> bool:
            if isinstance(expr, ast.Name):
                return expr.id in class_names or expr.id in cls_params
            if isinstance(expr, ast.Attribute):
                return expr.attr == "__class__"
            if isinstance(expr, ast.Call):
                return isinstance(expr.func, ast.Name) and expr.func.id == "type"
            return False

        for node in ast.walk(self._tree):
            if isinstance(node, ast.Global):
                self._global_names.update(node.names)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
                if class_like(node.value):
                    self._patched_names.add(node.attr)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ("setattr", "delattr")
                and len(node.args) >= 2
                and class_like(node.args[0])
            ):
                name_arg = node.args[1]
                if isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str):
                    self._patched_names.add(name_arg.value)
                else:
                    self._patched_all = True

    # ------------------------------------------------------- receiver evidence
    def _receiver(
        self,
        caller_id: str,
        expr: ast.AST,
        shadowed: FrozenSet[str],
        visiting: FrozenSet[str],
    ) -> _Receiver:
        if isinstance(expr, ast.Name):
            return self._name_receiver(caller_id, expr.id, shadowed, visiting)
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id not in shadowed:
            constructed = self._constructed_class(caller_id, expr.func.id)
            if constructed is not None:
                return _Receiver("instance", constructed, exact=True)
        return _UNKNOWN

    def _name_receiver(
        self,
        caller_id: str,
        name: str,
        shadowed: FrozenSet[str],
        visiting: FrozenSet[str],
    ) -> _Receiver:
        if name in shadowed or name in visiting:
            return _UNKNOWN
        caller = self.index.functions.get(caller_id)
        if caller is None:
            return _UNKNOWN
        at_module = caller_id == "<module>"

        if name not in caller.local_variables:
            # A free variable: only a source class name is established, and
            # then it denotes the class object, not an instance.
            if name in self._global_names:
                return _UNKNOWN
            cls = self.index.resolve_visible_class(caller_id, name)
            if cls is not None and not self.index.has_dynamic_class_creation(cls):
                return _Receiver("class", cls)
            return _UNKNOWN
        if at_module and name in self._global_names:
            return _UNKNOWN

        evidence: List[_Receiver] = []
        unproven = False

        if isinstance(caller.node, (ast.FunctionDef, ast.AsyncFunctionDef)) and name in caller.parameters:
            param = self._parameter_evidence(caller, name)
            if param is None:
                unproven = True
            else:
                evidence.append(param)

        for binding in self._bindings(caller_id).get(name, []):
            found = self._binding_evidence(caller_id, name, binding, shadowed, visiting | {name})
            if found is None:
                unproven = True
            elif found.kind != "none":
                evidence.append(found)

        if unproven or not evidence:
            return _UNKNOWN
        if any(e.cls is None for e in evidence) or len({e.kind for e in evidence}) != 1:
            return _UNKNOWN
        first = evidence[0].cls
        if any(e.cls is not first for e in evidence):
            return _Receiver("unknown", reason="ambiguous_receiver")
        return _Receiver(evidence[0].kind, first, exact=all(e.exact for e in evidence))

    def _parameter_evidence(self, caller: FunctionInfo, name: str) -> Optional[_Receiver]:
        node = caller.node
        assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        args = node.args
        positional = args.posonlyargs + args.args
        in_class = bool(caller.parent_scope_id and caller.parent_scope_id.startswith("class:"))

        is_first = in_class and bool(positional) and positional[0].arg == name
        if is_first and caller.has_unknown_decorator:
            return None  # an unknown decorator may change what the first argument is
        owner = self.index.classes.get(caller.parent_scope_id) if is_first else None
        if is_first and owner is not None and (
            caller.func_type != "static_method" or caller.name in _IMPLICIT_CLASS_FIRST_PARAMETER
        ):
            if caller.func_type == "class_method" or caller.name in _IMPLICIT_CLASS_FIRST_PARAMETER:
                if self.index.has_dynamic_class_creation(owner):
                    return None
                return _Receiver("class", owner)
            return _Receiver("instance", owner, exact=False)

        for arg in positional + args.kwonlyargs:
            if arg.arg == name and arg.annotation is not None:
                cls = self._annotation_class(caller.func_id, arg.annotation)
                if cls is not None:
                    return _Receiver("instance", cls, exact=False)
        return None

    def _annotation_class(self, scope_id: str, annotation: ast.AST) -> Optional[ClassInfo]:
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            text = annotation.value.strip()
            if not text or len(text) > _MAX_ANNOTATION_TEXT:
                return None
            try:
                parsed = ast.parse(text, mode="eval").body
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                return None
            annotation = parsed
        if not isinstance(annotation, ast.Name) or annotation.id in self._global_names:
            return None
        return self.index.resolve_visible_class(scope_id, annotation.id)

    def _binding_evidence(
        self,
        caller_id: str,
        name: str,
        binding: ast.AST,
        shadowed: FrozenSet[str],
        visiting: FrozenSet[str],
    ) -> Optional[_Receiver]:
        """Evidence one binding gives ``name``; ``None`` when it removes all evidence."""
        if isinstance(binding, ast.Assign):
            if not all(isinstance(t, ast.Name) for t in binding.targets):
                return None
            value = self._receiver(caller_id, binding.value, shadowed, visiting)
            if value.kind == "instance" and value.cls is not None:
                return value
            return None
        if isinstance(binding, ast.AnnAssign):
            if not isinstance(binding.target, ast.Name):
                return None
            declared = self._annotation_class(caller_id, binding.annotation)
            if declared is None:
                return None
            if binding.value is None:
                return _Receiver("instance", declared, exact=False)
            value = self._receiver(caller_id, binding.value, shadowed, visiting)
            if value.kind == "instance" and value.cls is not declared:
                return None
            return _Receiver("instance", declared, exact=False)
        return None

    def _bindings(self, caller_id: str) -> Dict[str, List[ast.AST]]:
        """Every node that binds a name directly in ``caller_id``'s own scope."""
        cached = self._scope_bindings.get(caller_id)
        if cached is not None:
            return cached
        caller = self.index.functions.get(caller_id)
        if caller_id == "<module>":
            statements = self.index.module_statements
        elif caller is not None and isinstance(caller.node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            statements = caller.node.body
        else:
            statements = []
        table: Dict[str, List[ast.AST]] = {}
        for node in iter_binding_nodes(statements, eager_annotations=self.index.eager_annotations):
            if isinstance(node, _DEF_NODES):
                table.setdefault(node.name, []).append(node)
                continue
            if isinstance(node, ast.AnnAssign) and node.value is None and caller_id == "<module>":
                continue  # a bare module-level annotation binds nothing
            for bound in bound_names(node):
                table.setdefault(bound, []).append(node)
        self._scope_bindings[caller_id] = table
        return table

    def _constructed_class(self, caller_id: str, name: str) -> Optional[ClassInfo]:
        """The class ``name(...)`` instantiates, only when no hook can substitute another object."""
        cls = self.index.resolve_visible_class(caller_id, name)
        if cls is None or name in self._global_names:
            return None
        hierarchy, complete = self._hierarchy(cls)
        if not complete:
            return None
        for klass in hierarchy:
            if self.index.has_dynamic_class_creation(klass) or klass.has_wildcard_import:
                return None
            if self._bindings_in_class(klass).get("__new__"):
                return None
        return cls

    # ------------------------------------------------------------- hierarchy
    def _hierarchy(self, cls: ClassInfo, depth: int = 0) -> Tuple[List[ClassInfo], bool]:
        """The statically known head of ``cls``'s method resolution order and whether it is complete.

        The head always starts with ``cls``. ``complete`` is False when a base
        is imported, computed, shadowed, redefined or the C3 merge fails, in
        which case members of the unknown part cannot be ruled out.
        """
        cached = self._hierarchies.get(cls.class_id)
        if cached is not None:
            return cached
        result = self._compute_hierarchy(cls, depth)
        self._hierarchies[cls.class_id] = result
        return result

    def _compute_hierarchy(self, cls: ClassInfo, depth: int) -> Tuple[List[ClassInfo], bool]:
        if depth >= _MAX_HIERARCHY_DEPTH or cls.is_conditional:
            return [cls], False
        bases: List[ClassInfo] = []
        for base_expr in cls.node.bases:
            if isinstance(base_expr, ast.Name) and base_expr.id == "object" and self._object_is_builtin():
                continue
            base = self.index.resolve_base_class(cls, base_expr, allow_dynamic_modifiers=True)
            if base is None or base.class_id == cls.class_id:
                return [cls], False
            bases.append(base)
        if not bases:
            return [cls], True
        sequences: List[List[ClassInfo]] = []
        for base in bases:
            head, complete = self._hierarchy(base, depth + 1)
            if not complete:
                return [cls], False
            sequences.append(list(head))
        sequences.append(list(bases))
        merged = self._c3_merge(sequences)
        if merged is None:
            return [cls], False
        return [cls] + merged, True

    @staticmethod
    def _c3_merge(sequences: List[List[ClassInfo]]) -> Optional[List[ClassInfo]]:
        result: List[ClassInfo] = []
        sequences = [list(s) for s in sequences if s]
        while sequences:
            for seq in sequences:
                candidate = seq[0]
                if not any(candidate in other[1:] for other in sequences):
                    break
            else:
                return None
            result.append(candidate)
            for seq in sequences:
                if seq[0] is candidate:
                    del seq[0]
            sequences = [s for s in sequences if s]
        return result

    def _is_external_base(self, expr: ast.AST) -> bool:
        """True when ``expr`` can never evaluate to a class this source defines.

        That holds for a built-in or never-bound name, an imported name or
        attribute, and a subscript or call of one (``Generic[T]``,
        ``namedtuple(...)``). A name the source binds itself (an alias) or a
        call of a source function may evaluate to one of its classes.
        """
        if isinstance(expr, ast.Subscript):
            return self._is_external_base(expr.value)
        if isinstance(expr, ast.Call):
            return self._is_external_base(expr.func)
        if isinstance(expr, ast.Name) and expr.id not in self.index.name_origins:
            return True
        return self.index.resolve_origin(expr) is not None

    def _object_is_builtin(self) -> bool:
        return "object" not in self.index.name_origins and "object" not in self.index.name_to_classes

    # --------------------------------------------------------- member lookup
    def _resolve_member(self, cls: ClassInfo, attr: str, *, exact: bool) -> PropertyAccess:
        if self._patched_all or attr in self._patched_names:
            return PropertyAccess(reason="class_patched")
        if not exact and self._may_be_overridden(cls, attr):
            return PropertyAccess(reason="possible_override")
        hierarchy, complete = self._hierarchy(cls)
        if not exact and self._is_structural(hierarchy):
            return PropertyAccess(reason="incomplete_hierarchy")
        return self._search(hierarchy, complete, attr, check_dynamic_attribute=True)

    def _is_structural(self, hierarchy: List[ClassInfo]) -> bool:
        """True for a ``typing.Protocol`` class: any conforming class may be passed for it."""
        for klass in hierarchy:
            for base in klass.node.bases:
                origin = self.index.resolve_origin(base)
                if origin in ("typing.Protocol", "typing_extensions.Protocol"):
                    return True
                if isinstance(base, ast.Subscript):  # Protocol[T]
                    origin = self.index.resolve_origin(base.value)
                    if origin in ("typing.Protocol", "typing_extensions.Protocol"):
                        return True
        return False

    def _search(
        self,
        hierarchy: List[ClassInfo],
        complete: bool,
        attr: str,
        *,
        check_dynamic_attribute: bool,
    ) -> PropertyAccess:
        for klass in hierarchy:
            if self.index.has_dynamic_class_creation(klass):
                return PropertyAccess(reason="dynamic_class")
            if klass.has_wildcard_import:
                return PropertyAccess(reason="dynamic_member")
            if check_dynamic_attribute and self._bindings_in_class(klass).get("__getattribute__"):
                return PropertyAccess(reason="dynamic_attribute")
        for klass in hierarchy:
            found = self._member_in_class(klass, attr)
            if found is not None:
                return found
        if not complete:
            return PropertyAccess(reason="incomplete_hierarchy")
        return NO_GETTER  # an ordinary instance attribute, or absent: no getter runs

    def _member_in_class(self, klass: ClassInfo, attr: str) -> Optional[PropertyAccess]:
        """How ``klass``'s own body binds ``attr``; ``None`` when it does not bind it."""
        bindings = self._bindings_in_class(klass).get(attr)
        if not bindings:
            return None
        if any(not direct for _, direct in bindings):
            return PropertyAccess(reason="dynamic_member")
        nodes = [node for node, _ in bindings]

        defs = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if len(defs) != len(nodes):
            if len(nodes) == 1 and self._is_plain_class_attribute(nodes[0]):
                return NO_GETTER
            return PropertyAccess(reason="dynamic_member")

        infos = {id(i.node): i for i in self.index.class_methods.get((klass.class_id, attr), [])}
        getters: List[FunctionInfo] = []
        accessors = 0
        plains = 0
        for node in defs:
            info = infos.get(id(node))
            if info is None:
                return PropertyAccess(reason="dynamic_member")
            kind = self._classify_def(node, info, attr)
            if kind == "getter":
                if accessors:
                    return PropertyAccess(reason="redefined_member")
                getters.append(info)
            elif kind == "accessor":
                if not getters:
                    return PropertyAccess(reason="redefined_member")
                accessors += 1
            elif kind == "plain":
                plains += 1
            elif kind == "replace":
                return PropertyAccess(reason="redefined_member")
            else:
                return PropertyAccess(reason="custom_descriptor")

        if plains:
            return NO_GETTER if len(defs) == 1 else PropertyAccess(reason="redefined_member")
        if len(getters) == 1:
            return PropertyAccess(getter=getters[0])
        return PropertyAccess(reason="redefined_member")

    @staticmethod
    def _is_plain_class_attribute(node: ast.AST) -> bool:
        """A literal value or nested class can never be a descriptor."""
        if isinstance(node, ast.ClassDef):
            return True
        if isinstance(node, ast.Assign):
            return len(node.targets) == 1 and isinstance(node.value, ast.Constant)
        if isinstance(node, ast.AnnAssign):
            return isinstance(node.value, ast.Constant)
        return False

    def _classify_def(self, node: ast.AST, info: FunctionInfo, attr: str) -> str:
        decorators = node.decorator_list
        if (
            len(decorators) == 1
            and isinstance(decorators[0], ast.Attribute)
            and isinstance(decorators[0].value, ast.Name)
            and decorators[0].value.id == attr
        ):
            if decorators[0].attr in ("setter", "deleter"):
                return "accessor"
            if decorators[0].attr == "getter":
                return "replace"
        if info.has_unknown_decorator:
            return "descriptor"
        if info.func_type == "property":
            return "getter"
        return "plain"

    def _bindings_in_class(self, klass: ClassInfo) -> Dict[str, List[Tuple[ast.AST, bool]]]:
        """Names bound by ``klass``'s body, each with whether the binding is a direct statement of it."""
        cached = self._class_bindings.get(klass.class_id)
        if cached is not None:
            return cached
        direct = {id(stmt) for stmt in klass.node.body}
        table: Dict[str, List[Tuple[ast.AST, bool]]] = {}
        for node in iter_binding_nodes(klass.node.body, eager_annotations=self.index.eager_annotations):
            if isinstance(node, _DEF_NODES):
                table.setdefault(node.name, []).append((node, id(node) in direct))
                continue
            if isinstance(node, ast.AnnAssign) and node.value is None:
                continue  # a bare class annotation binds nothing
            for bound in bound_names(node):
                table.setdefault(bound, []).append((node, id(node) in direct))
        self._class_bindings[klass.class_id] = table
        return table

    # ------------------------------------------------- subclass overriding
    def _may_be_overridden(self, cls: ClassInfo, attr: str) -> bool:
        """Whether a source subclass of ``cls`` binds ``attr``.

        A declared type (annotation, ``self``) names the class, but the object
        may be an instance of any subclass, whose own binding would then win.
        """
        key = (cls.class_id, attr)
        cached = self._override_cache.get(key)
        if cached is not None:
            return cached
        result = any(
            other.class_id != cls.class_id
            and self._may_derive_from(other, cls, 0)
            and self._intercepts(other, cls, attr, 0)
            for other in self.index.classes.values()
        )
        self._override_cache[key] = bool(result)
        return bool(result)

    def _intercepts(self, klass: ClassInfo, cls: ClassInfo, attr: str, depth: int) -> bool:
        """Whether an instance of ``klass`` (a possible subclass of ``cls``) may find ``attr`` before ``cls``.

        ``klass`` itself, a base that derives from ``cls``, or any base listed
        ahead of the first such base can precede ``cls`` in the method
        resolution order (``class Child(Mixin, Base)`` reaches ``Mixin`` first).
        A base this source does not fully define cannot be ruled out there.
        """
        key = (klass.class_id, cls.class_id, attr)
        cached = self._intercept_cache.get(key)
        if cached is not None:
            return cached
        self._intercept_cache[key] = False  # a cycle cannot add a new interceptor
        result = self._compute_intercepts(klass, cls, attr, depth)
        self._intercept_cache[key] = result
        return result

    def _compute_intercepts(self, klass: ClassInfo, cls: ClassInfo, attr: str, depth: int) -> bool:
        if self._bindings_in_class(klass).get(attr):
            return True
        if depth >= _MAX_HIERARCHY_DEPTH:
            return True
        leading_seen = False
        for base_expr in klass.node.bases:
            if isinstance(base_expr, ast.Name) and base_expr.id == "object" and self._object_is_builtin():
                continue
            base = self.index.resolve_base_class(klass, base_expr, allow_dynamic_modifiers=True)
            if base is not None:
                leads = base.class_id == cls.class_id or self._may_derive_from(base, cls, 0)
                if leads:
                    leading_seen = True
                    if base.class_id != cls.class_id and self._intercepts(base, cls, attr, depth + 1):
                        return True
                    continue
                if not leading_seen:
                    head, complete = self._hierarchy(base)
                    if not complete or any(self._bindings_in_class(k).get(attr) for k in head):
                        return True
                continue
            if self._is_external_base(base_expr) and leading_seen:
                continue  # an external base listed after the leading base follows ``cls``
            return True
        return False

    def _may_derive_from(self, klass: ClassInfo, ancestor: ClassInfo, depth: int) -> bool:
        """Conservatively: could ``ancestor`` be in ``klass``'s method resolution order?"""
        key = (klass.class_id, ancestor.class_id)
        cached = self._derive_cache.get(key)
        if cached is not None:
            return cached
        self._derive_cache[key] = False  # a cycle cannot add a new ancestor
        result = self._compute_may_derive_from(klass, ancestor, depth)
        self._derive_cache[key] = result
        return result

    def _compute_may_derive_from(self, klass: ClassInfo, ancestor: ClassInfo, depth: int) -> bool:
        if depth >= _MAX_HIERARCHY_DEPTH:
            return True
        for base_expr in klass.node.bases:
            if isinstance(base_expr, ast.Name) and base_expr.id == "object" and self._object_is_builtin():
                continue
            base = self.index.resolve_base_class(klass, base_expr, allow_dynamic_modifiers=True)
            if base is not None:
                if base.class_id == ancestor.class_id or self._may_derive_from(base, ancestor, depth + 1):
                    return True
                continue
            # An imported or built-in base can never be this module's class;
            # a name this source binds itself (an alias) or any computed
            # expression might be.
            if not self._is_external_base(base_expr):
                return True
        return False

    # ---------------------------------------------------------------- super()
    def _resolve_super(self, caller_id: str, attr: str) -> PropertyAccess:
        caller = self.index.functions.get(caller_id)
        if caller is None or not caller.parent_scope_id or not caller.parent_scope_id.startswith("class:"):
            return PropertyAccess(reason="unproven_receiver")
        if caller.func_type == "class_method":
            return NO_GETTER  # ``super().prop`` on a class does not run the instance getter
        if caller.func_type == "static_method" or caller.has_unknown_decorator:
            return PropertyAccess(reason="unproven_receiver")
        current = self.index.classes.get(caller.parent_scope_id)
        if current is None:
            return PropertyAccess(reason="unproven_receiver")
        if self._patched_all or attr in self._patched_names:
            return PropertyAccess(reason="class_patched")
        if self.index.has_dynamic_class_creation(current):
            return PropertyAccess(reason="dynamic_class")
        if current.class_id in self.index._mi_affected_classes:
            return PropertyAccess(reason="incomplete_hierarchy")
        hierarchy, complete = self._hierarchy(current)
        return self._search(hierarchy[1:], complete, attr, check_dynamic_attribute=False)
