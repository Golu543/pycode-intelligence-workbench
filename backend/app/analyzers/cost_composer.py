import ast
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from app.analyzers.complexity_classes import ComplexityClass
from app.analyzers.function_index import (
    BUILTIN_OPERATIONS,
    FunctionIndex,
    FunctionInfo,
    bound_names,
    iter_binding_nodes,
    iter_execution_nodes,
    iter_scope_nodes,
)
from app.analyzers.call_graph import CallGraph, CallSite, RecursionComponent, BUILTIN_CONTAINER_METHODS
from app.analyzers.container_receivers import CONTAINER_METHODS
from app.analyzers.loop_analyzer import LoopAnalyzer, LoopInfo
from app.analyzers.property_resolution import UNRESOLVED_PREFIX, describe_unresolved_reason
from app.analyzers.recursion_analyzer import RecursionAnalyzer
from app.analyzers.recurrence_solver import RecurrenceRelation, RecurrenceSolver
from app.analyzers.operation_analyzer import (
    MATERIALIZING_COLLECTION_CONSTRUCTORS,
    LocalTypeInference,
    OperationAnalyzer,
    OperationReport,
    _scope_body,
    is_constant_sized_materializing_call,
)
from app.analyzers.stdlib_cost_model import (
    SEQUENCE_OPERATIONS,
    SequenceOperationOrigins,
    sequence_argument,
    sequence_time_bound,
)
from app.analyzers.string_method_costs import (
    STRING_METHODS,
    StringMethodCost,
    model_string_method,
    scale_string_call,
)
from app.schemas.analysis import SpaceBreakdown, RecurrenceInfo


COST_MODEL_REVISION: str = "1.0.0"

BUILTIN_COST_MODEL: Dict[str, ComplexityClass] = {
    "len": ComplexityClass.constant(),
    "range": ComplexityClass.constant(),
    "print": ComplexityClass.constant(),
    "abs": ComplexityClass.constant(),
    "round": ComplexityClass.constant(),
    "int": ComplexityClass.constant(),
    "float": ComplexityClass.constant(),
    "bool": ComplexityClass.constant(),
    "enumerate": ComplexityClass.constant(),
    "zip": ComplexityClass.constant(),
    "reversed": ComplexityClass.constant(),
    "next": ComplexityClass.constant(),
    "iter": ComplexityClass.constant(),
    "anext": ComplexityClass.constant(),
    "aiter": ComplexityClass.constant(),
    "hash": ComplexityClass.constant(),
    "ord": ComplexityClass.constant(),
    "chr": ComplexityClass.constant(),
    "id": ComplexityClass.constant(),
    "repr": ComplexityClass.constant(),
    "min": ComplexityClass.linear(),
    "max": ComplexityClass.linear(),
    "sum": ComplexityClass.linear(),
    "all": ComplexityClass.linear(),
    "any": ComplexityClass.linear(),
    "sorted": ComplexityClass.linearithmic(),
    "list": ComplexityClass.linear(),
    "dict": ComplexityClass.linear(),
    "set": ComplexityClass.linear(),
    "tuple": ComplexityClass.linear(),
}

BUILTIN_METHOD_COST_MODEL: Dict[str, ComplexityClass] = {
    "append": ComplexityClass.constant(),
    "pop": ComplexityClass.constant(),
    "extend": ComplexityClass.linear(),
    "insert": ComplexityClass.linear(),
    "remove": ComplexityClass.linear(),
    "count": ComplexityClass.linear(),
    "index": ComplexityClass.linear(),
    "clear": ComplexityClass.linear(),
    "copy": ComplexityClass.linear(),
    "add": ComplexityClass.constant(),
    "discard": ComplexityClass.constant(),
    "update": ComplexityClass.linear(),
    "get": ComplexityClass.constant(),
    "keys": ComplexityClass.constant(),
    "values": ComplexityClass.constant(),
    "items": ComplexityClass.constant(),
}


# Built-in types that store their length, so ``len()`` on an instance of
# exactly one of them is a constant-time attribute read. A subclass may
# override ``__len__``, so a name from this set establishes constant time only
# together with evidence about the receiver's exact runtime type.
SIZED_BUILTIN_TYPES: Set[str] = {
    "list", "tuple", "dict", "set", "frozenset", "str", "bytes", "bytearray",
}

# Built-in base classes whose ``__new__`` provably returns an instance of
# the subclass being constructed, so inheriting from one does not by
# itself leave the allocator unestablished. Any other base that cannot be
# resolved to a class in the analysed source (an imported/external base,
# ``module.Base``, a subscripted generic) may carry a ``__new__`` this
# analysis cannot see, so construction through it is unknown.
_IDENTITY_ALLOCATOR_BUILTIN_BASES: Set[str] = SIZED_BUILTIN_TYPES | {
    "object", "int", "float", "complex",
}

# How many ``a = b`` aliases and base-class links the receiver resolution
# follows before reporting the receiver as unproven. Bounds the work spent per
# ``len()`` call site and guarantees termination on cyclic source.
_MAX_RECEIVER_DEPTH = 4

# How many lexical scopes the class-visibility walk climbs before giving up.
# Bounds the work per resolution and terminates on any shape of nesting.
_MAX_SCOPE_DEPTH = 64

# How many names one ``__len__`` rebinding may be attributed to while the
# alias chain is followed back to the class it started from. Reaching the cap
# means the chain was not resolved conclusively, which is reported as an
# unattributable rebinding rather than silently truncated.
_MAX_ALIAS_NAMES = 64

# Names whose presence means a binding could be introduced without a visible
# binding statement, so the recorded name origins are no longer exhaustive.
_NAMESPACE_OPAQUE_NAMES: Set[str] = {
    "globals", "locals", "setattr", "delattr", "builtins", "__builtins__",
}


class LengthReceiver:
    """What the analysed source establishes about the object passed to ``len()``.

    ``kind`` is ``"builtin"`` for a supported built-in sized type (``detail``
    holds its name), ``"class"`` for a class defined in the analysed source
    (``detail`` holds its ``ast.ClassDef``), or ``"unknown"`` when the evidence
    is insufficient. ``basis`` records how the evidence was obtained, or why it
    is missing.

    ``assumed`` separates the two strengths of evidence. It is ``False`` when
    the expression form itself determines the type (a display, a literal, a
    comprehension, a ``*args`` tuple, a constructor call on an unrebound
    built-in name). It is ``True`` when the type rests on a documented
    modelling assumption that the analysed code could violate: an annotation
    declares a type rather than an exact runtime class, and a sequence
    operation can dispatch to user-defined ``__mul__``/``__add__``. The
    composed reasoning states which of the two a bound rests on.
    """

    __slots__ = ("kind", "detail", "basis", "assumed")

    def __init__(
        self, kind: str, detail: Any = None, basis: str = "", assumed: bool = False
    ):
        self.kind = kind
        self.detail = detail
        self.basis = basis
        self.assumed = assumed

    @classmethod
    def unknown(cls, basis: str) -> "LengthReceiver":
        return cls("unknown", None, basis)

    def agrees_with(self, other: "LengthReceiver") -> bool:
        """Whether both bindings establish the same receiver type."""
        if self.kind != other.kind:
            return False
        if self.kind == "class":
            return self.detail is other.detail
        return self.detail == other.detail


# Methods that never add entries: a collection built from a fixed-size
# literal stays fixed-size however often these are called on it.
_NON_GROWING_METHODS = frozenset({
    "clear", "pop", "popitem", "remove", "discard", "get", "copy",
    "index", "count", "keys", "values", "items", "sort", "reverse",
})


def _is_fixed_size_literal(node: Optional[ast.AST]) -> bool:
    """Return True for a list, tuple, set or dict literal with a fixed number of entries."""
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return not any(isinstance(elt, ast.Starred) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return all(key is not None for key in node.keys)
    return False


def _binds_name_without_name_node(node: ast.AST, name: str) -> bool:
    """Return True when ``node`` binds ``name`` through something other than an ``ast.Name``.

    Covers ``match`` captures (``case name``, ``case [*name]``,
    ``case {**name}``, ``case P() as name``), ``except ... as name``,
    imports, nested ``def``/``class`` names and parameters of nested
    functions or lambdas. Bindings through ``ast.Name`` (assignments,
    ``for`` and ``with`` targets, walrus, comprehension targets, ``del``)
    are visible as Name nodes and are checked separately.
    """
    if isinstance(node, (getattr(ast, "MatchAs", ()), getattr(ast, "MatchStar", ()))):
        return node.name == name
    if isinstance(node, getattr(ast, "MatchMapping", ())):
        return node.rest == name
    if isinstance(node, ast.ExceptHandler):
        return node.name == name
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return any((alias.asname or alias.name.split(".")[0]) == name for alias in node.names)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name == name
    if isinstance(node, ast.arg):
        return node.arg == name
    return False


# Calls that always build a new built-in container (unless the name is rebound in the source)
_BUILTIN_CONTAINER_CALLS = frozenset({"list", "dict", "set", "sorted"})


def _name_is_rebound(scope: Optional[ast.AST], name: str) -> bool:
    """Return True when ``name`` is bound anywhere in ``scope`` (so a built-in of that name may be shadowed)."""
    if scope is None:
        return False
    for node in ast.walk(scope):
        if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del)):
            return True
        if _binds_name_without_name_node(node, name):
            return True
    return False


def _name_is_rebound_in_enclosing_functions(scope, name, index) -> bool:
    """Check current and enclosing function scopes for a binding of name."""
    if _name_is_rebound(scope, name):
        return True
    if scope is None or index is None:
        return False

    current = next(
        (info for info in index.functions.values() if info.node is scope),
        None,
    )
    parent_id = current.parent_scope_id if current else None
    visited = set()

    while parent_id and parent_id not in visited:
        visited.add(parent_id)
        parent = index.functions.get(parent_id)
        if parent is None:
            break
        if name in parent.local_variables or name in parent.shadowed_names:
            return True
        parent_id = parent.parent_scope_id

    return False


def _name_is_rebound_in_enclosing_function_scopes(scope, name, index) -> bool:
    """Check function scopes without treating verified module imports as rebindings."""
    if _name_is_rebound(scope, name):
        return True
    if scope is None or index is None:
        return False

    current = next(
        (info for info in index.functions.values() if info.node is scope),
        None,
    )
    parent_id = current.parent_scope_id if current else None
    visited = set()

    while parent_id and parent_id not in visited:
        visited.add(parent_id)
        parent = index.functions.get(parent_id)
        if parent is None or parent.scope_type == "module":
            break
        if name in parent.local_variables or name in parent.shadowed_names:
            return True
        parent_id = parent.parent_scope_id

    return False


def _is_builtin_container_expr(
    node: Optional[ast.AST],
    scope: Optional[ast.AST],
    index=None,
) -> bool:
    """Return True when evaluating ``node`` provably yields a built-in list, dict or set."""
    if isinstance(node, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)):
        return True
    if isinstance(node, ast.BinOp):
        # [0] * n and n * [0] are lists; a list display on the left of + makes a list (or raises)
        if isinstance(node.op, ast.Mult):
            return isinstance(node.left, (ast.List, ast.ListComp)) or isinstance(node.right, (ast.List, ast.ListComp))
        if isinstance(node.op, ast.Add):
            return isinstance(node.left, (ast.List, ast.ListComp))
        return False
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func = node.func.id
        return func in _BUILTIN_CONTAINER_CALLS and not _name_is_rebound_in_enclosing_functions(scope, func, index)
    return False


def _is_builtin_container_local(scope: Optional[ast.AST], name: str, index=None) -> bool:
    """Return True when ``name`` is provably a built-in list, dict or set in ``scope``.

    The evidence is either a ``list``/``dict``/``set`` annotation (``List[int]``
    and similar included), or bindings that are all plain assignments of a
    built-in container expression (a display, a comprehension, ``[0] * n``, or
    a call to ``list``/``dict``/``set``/``sorted``), optionally followed by
    augmented assignments, which keep the type. A parameter without such an
    annotation, any other binding form, or a ``global``/``nonlocal``
    declaration leaves the type unproven.
    """
    if scope is None or not name:
        return False
    annotation = _receiver_annotation(scope, name)
    if annotation is not None:
        return LocalTypeInference.infer_annotation_type(annotation) in ("list", "dict", "set")
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        params = scope.args
        if any(
            arg is not None and arg.arg == name
            for arg in params.posonlyargs + params.args + params.kwonlyargs + [params.vararg, params.kwarg]
        ):
            return False

    accepted: Set[int] = set()
    bound = False
    for node in ast.walk(scope):
        if isinstance(node, (ast.Global, ast.Nonlocal)) and name in node.names:
            return False
        if _binds_name_without_name_node(node, name):
            return False
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            if len(node.targets) != 1 or not _is_builtin_container_expr(node.value, scope, index):
                return False
            accepted.add(id(node.targets[0]))
            bound = True
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            accepted.add(id(node.target))

    if not bound:
        return False
    return all(
        id(node) in accepted
        for node in ast.walk(scope)
        if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del))
    )


def _is_fixed_size_local(scope: Optional[ast.AST], name: str) -> bool:
    """Return True when ``name`` is provably a fixed-size collection in ``scope``.

    Every binding of ``name`` must be a plain assignment of a fixed-size
    literal, and every other use must be ``len(name)`` or a non-growing
    method call on it. Any other use (a parameter, an argument, a return
    value, an alias, a subscript store, an augmented assignment, a growing
    method, a global or nonlocal declaration, or a binding that is not a plain
    assignment, such as a ``match`` capture) leaves the size unproven.
    """
    if scope is None or not name:
        return False
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        params = scope.args
        param_names = {a.arg for a in params.posonlyargs + params.args + params.kwonlyargs}
        param_names.update(a.arg for a in (params.vararg, params.kwarg) if a is not None)
        if name in param_names:
            return False

    accepted: Set[int] = set()
    bound = False
    for node in ast.walk(scope):
        if isinstance(node, (ast.Global, ast.Nonlocal)) and name in node.names:
            return False
        if _binds_name_without_name_node(node, name):
            return False
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            if len(node.targets) != 1 or not _is_fixed_size_literal(node.value):
                return False
            accepted.add(id(node.targets[0]))
            bound = True
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            if node.value is not None:
                if not _is_fixed_size_literal(node.value):
                    return False
                bound = True
            accepted.add(id(node.target))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == name
            and node.func.attr in _NON_GROWING_METHODS
        ):
            accepted.add(id(node.func.value))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "len"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == name
        ):
            accepted.add(id(node.args[0]))

    if not bound:
        return False
    return all(
        id(node) in accepted
        for node in ast.walk(scope)
        if isinstance(node, ast.Name) and node.id == name
    )


def _receiver_annotation(scope: Optional[ast.AST], name: str) -> Optional[ast.AST]:
    """The annotation declared for ``name`` in ``scope`` (parameter or annotated assignment), if any."""
    if scope is None or not name:
        return None
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        params = scope.args
        for arg in params.posonlyargs + params.args + params.kwonlyargs + [params.vararg, params.kwarg]:
            if arg is not None and arg.arg == name and arg.annotation is not None:
                return arg.annotation
        body = list(scope.body)
    elif isinstance(scope, ast.Module):
        body = list(scope.body)
    else:
        return None
    for node in iter_scope_nodes(body):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return node.annotation
    return None


class FunctionCost:
    """Detailed asymptotic cost breakdown for a single function or module scope."""

    def __init__(self, func_id: str, name: str):
        self.func_id = func_id
        self.name = name
        self.func_type: str = "function"
        self.time_complexity: ComplexityClass = ComplexityClass.constant()
        self.tight_bound: str = "Θ(1)"
        self.space_complexity: ComplexityClass = ComplexityClass.constant()
        self.space_breakdown: SpaceBreakdown = SpaceBreakdown()
        self.confidence: str = "HIGH"
        self.confidence_reasons: List[str] = []
        self.complexity_reasoning: str = ""
        self.detected_patterns: List[str] = []
        self.derivation_steps: List[str] = []
        self.loops: List[LoopInfo] = []
        self.recurrence_info: Optional[RecurrenceInfo] = None
        self.is_recursive: bool = False
        self.unresolved_calls: List[CallSite] = []
        self.limitations: List[str] = []
        self.reachable_callees: Set[str] = set()
        self.call_graph_complete: bool = True
        self.cost_model_complete: bool = True
        self.analysis_complete: bool = True
        self.analysis_status: str = "COMPLETE"
        self.known_time_complexity: Optional[str] = None
        self.known_space_complexity: Optional[str] = None
        self.unresolved_costs: List[Dict[str, Any]] = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "func_id": self.func_id,
            "name": self.name,
            "func_type": self.func_type,
            "time_complexity": self.time_complexity.big_o,
            "tight_bound": self.tight_bound,
            "known_time_complexity": self.known_time_complexity or self.time_complexity.big_o,
            "known_space_complexity": self.known_space_complexity or self.space_complexity.big_o,
            "space_complexity": self.space_complexity.big_o,
            "confidence": self.confidence,
            "is_recursive": self.is_recursive,
            "reasoning": self.complexity_reasoning,
            "patterns": self.detected_patterns,
            "unresolved_costs": self.unresolved_costs,
            "unresolved_calls": [c.to_dict() for c in self.unresolved_calls],
            "limitations": self.limitations,
            "loops_count": len(self.loops),
            "call_graph_complete": self.call_graph_complete,
            "cost_model_complete": self.cost_model_complete,
            "analysis_complete": self.analysis_complete,
            "analysis_status": self.analysis_status,
        }


class CostComposer:
    """Composes interprocedural computational costs across loops, helper calls, and recurrences."""

    def __init__(
        self,
        index: FunctionIndex,
        call_graph: CallGraph,
        loop_analyzer: LoopAnalyzer,
        recursion_analyzer: RecursionAnalyzer,
        operation_analyzer: OperationAnalyzer,
        loop_tree_evaluator: Optional[Any] = None,
    ):
        self.index = index
        self.call_graph = call_graph
        self.loop_analyzer = loop_analyzer
        self.recursion_analyzer = recursion_analyzer
        self.operation_analyzer = operation_analyzer
        self.loop_tree_evaluator = loop_tree_evaluator
        self.computed_costs: Dict[str, FunctionCost] = {}
        # Operation diagnostics retained per execution scope for cost evidence.
        self.operation_reports: Dict[str, OperationReport] = {}
        self._sequence_operation_origins = SequenceOperationOrigins(index)
        self._sequence_operation_cache: Dict[int, Tuple[Optional[str], Optional[ast.expr], Optional[ComplexityClass], str]] = {}
        # Lazily built indexes supporting len() receiver resolution. They are
        # derived from the immutable AST and the function index, so building
        # them never mutates analysis state.
        self._class_defs_cache: Optional[Dict[int, ast.ClassDef]] = None
        self._classes_by_name_cache: Optional[Dict[str, List[ast.ClassDef]]] = None
        self._length_methods_cache: Optional[Dict[int, List[FunctionInfo]]] = None
        self._shadowed_builtins_cache: Dict[str, Tuple[Set[str], bool]] = {}
        self._rebound_name_cache: Dict[Tuple[str, int], bool] = {}
        self._namespace_opaque: Optional[bool] = None
        self._module_binds_len: Optional[bool] = None
        self._module_uncertain: Optional[bool] = None
        self._scope_parent_cache: Optional[Dict[int, ast.AST]] = None
        self._expression_parent_cache: Optional[Dict[int, ast.AST]] = None
        self._string_call_cache: Dict[Tuple[str, int], Optional[StringMethodCost]] = {}
        self._string_contract_ambiguous: Optional[bool] = None
        self._length_mutation_cache: Optional[Tuple[Set[str], bool]] = None
        self._alias_bindings_cache: Optional[
            Tuple[Dict[Tuple[int, str], Set[str]], Dict[Tuple[int, str], List[ast.AST]]]
        ] = None
        self._scope_declarations_cache: Dict[int, Dict[str, Set[str]]] = {}
        self._scope_by_id: Dict[int, ast.AST] = {}
        self._func_id_by_node: Optional[Dict[int, str]] = None
        # Costs of __len__ methods composed outside the call-graph order, plus
        # the guard that keeps that composition from re-entering itself.
        self._length_method_costs: Dict[str, Optional[FunctionCost]] = {}
        self._getitem_mutation_cache: Optional[bool] = None
        self._length_cost_pending: Set[str] = set()

    def compose_all(self):
        """Computes costs for all functions bottom-up through the call graph SCC DAG."""
        for scc in self.call_graph.sccs:
            if len(scc) == 1:
                func_id = scc[0]
                self._compute_single_function(func_id)
            else:
                self._compute_mutual_recursion_scc(scc)

        # Finally compute <module> level
        self._compute_single_function("<module>")

    def _callback_costly_work(self, callback: Dict[str, Any]) -> List[str]:
        """Operations and calls in a lambda body that may cost more than O(1)."""
        costly_calls = []
        for name in callback.get("calls", []):
            if name in BUILTIN_COST_MODEL and BUILTIN_COST_MODEL[name] == ComplexityClass.constant():
                continue
            candidates = self.index.name_to_funcs.get(name, [])
            if len(candidates) == 1:
                callee_cost = self.computed_costs.get(candidates[0].func_id)
                if (callee_cost is not None and callee_cost.cost_model_complete
                        and callee_cost.time_complexity == ComplexityClass.constant()):
                    continue
            costly_calls.append(name)
        return list(dict.fromkeys(list(callback["operations"]) + costly_calls))

    def _callback_length_work(
        self, scope_id: str, lam: Optional[ast.Lambda]
    ) -> Tuple[List[str], List[str]]:
        """``len()`` calls in a deferred lambda body that are not provably O(1).

        ``BUILTIN_COST_MODEL`` answers O(1) for ``len`` whatever the receiver
        is, which is the assumption issue #125 removes, so a callback body is
        judged by the same evidence a real call site is: the length operation
        is free only for a receiver established as a built-in sized object, or
        as a class whose ``__len__`` composes to constant time. Returns the
        calls to name in the callback's work list, and the reasons that say
        which evidence is missing.

        Only a deferred lambda needs this. A ``key=`` callback invoked in a
        recognised way has its body walked as part of the enclosing scope, so
        its ``len()`` is a real call site and is resolved there already.
        """
        if lam is None:
            return [], []
        parents: Optional[Dict[int, ast.AST]] = None
        cached: Dict[int, Dict[str, LengthReceiver]] = {}
        work: List[str] = []
        notes: List[str] = []
        for node in iter_execution_nodes([lam.body]):
            if not isinstance(node, ast.Call):
                continue
            callee = node.func
            if not (
                (isinstance(callee, ast.Name) and callee.id == "len")
                or (isinstance(callee, ast.Attribute) and callee.attr == "len")
            ):
                continue
            # Built once, and only for a body that performs a length operation.
            if parents is None:
                parents = {
                    id(child): parent
                    for parent in ast.walk(lam)
                    for child in ast.iter_child_nodes(parent)
                }
            # An immediately invoked lambda inside this body runs here too, and
            # its own parameters are what a call written inside it sees. Merge
            # the enclosing lambdas outermost first, so the innermost wins.
            local_receivers: Dict[str, LengthReceiver] = {}
            for enclosing in reversed(self._enclosing_lambdas(node, parents)):
                if id(enclosing) not in cached:
                    cached[id(enclosing)] = self._lambda_local_receivers(enclosing)
                local_receivers.update(cached[id(enclosing)])
            length_cost, resolved, reasoning = self._resolve_length_call_cost(
                scope_id, node, getattr(node, "lineno", 0), local_receivers
            )
            if resolved and length_cost.category == "constant":
                continue
            work.append(self._unparse(node))
            if resolved:
                notes.append(
                    f"the length operation '{self._unparse(node)}' in the lambda body is "
                    f"{length_cost.big_o}, not constant time"
                )
            else:
                notes.append(reasoning)
        return list(dict.fromkeys(work)), list(dict.fromkeys(notes))

    @staticmethod
    def _enclosing_lambdas(node: ast.AST, parents: Dict[int, ast.AST]) -> List[ast.Lambda]:
        """The lambdas ``node`` is written inside, innermost first."""
        chain: List[ast.Lambda] = []
        current = parents.get(id(node))
        while current is not None:
            if isinstance(current, ast.Lambda):
                chain.append(current)
            current = parents.get(id(current))
        return chain

    def _lambda_local_receivers(self, lam: ast.Lambda) -> Dict[str, LengthReceiver]:
        """What a lambda's own scope establishes about the names it binds.

        A lambda body is a separate scope, so a name it binds carries none of
        the evidence the enclosing scope's bindings would give it: resolving it
        there would answer about a different object. A ``*args`` or
        ``**kwargs`` parameter still starts out as a fresh tuple or dict, which
        a lambda body can only rebind through an assignment expression, so it
        keeps that built-in evidence. Every other parameter is as unannotated
        as a function parameter without an annotation - a lambda takes no
        annotations - and a name stored in the body (an assignment expression
        or a comprehension target) is bound to a value of no established type.
        """
        arguments = lam.args
        line = getattr(lam, "lineno", 0)
        receivers: Dict[str, LengthReceiver] = {}
        for argument in (
            list(arguments.posonlyargs) + list(arguments.args) + list(arguments.kwonlyargs)
        ):
            receivers[argument.arg] = LengthReceiver.unknown(
                f"'{argument.arg}' is a parameter of the lambda on line {line}, and a lambda "
                "parameter carries no type annotation"
            )
        if arguments.vararg is not None:
            receivers[arguments.vararg.arg] = self._builtin_receiver(
                "tuple", f"'*{arguments.vararg.arg}' parameter of the lambda on line {line}"
            )
        if arguments.kwarg is not None:
            receivers[arguments.kwarg.arg] = self._builtin_receiver(
                "dict", f"'**{arguments.kwarg.arg}' parameter of the lambda on line {line}"
            )
        for node in ast.walk(lam.body):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                receivers[node.id] = LengthReceiver.unknown(
                    f"'{node.id}' is bound inside the lambda on line {line}, to a value whose "
                    "type is not established"
                )
        return receivers

    @staticmethod
    def _add_callback_unresolved_cost(cost: "FunctionCost", line: int, context: str, reason: str):
        cost.unresolved_costs.append({
            "operation": "lambda",
            "line": line,
            "context": context,
            "loop_depth": 0,
            "reason": reason,
        })
        cost.limitations.append(reason)
        cost.confidence = "LOW"
        cost.cost_model_complete = False
        cost.analysis_complete = False
        cost.analysis_status = "PARTIAL"

    def _compute_single_function(self, func_id: str):
        func_info = self.index.functions.get(func_id)
        if func_info is None:
            return

        cost = FunctionCost(func_id=func_id, name=func_info.name)
        cost.reachable_callees = self.call_graph.get_reachable_from(func_id) - {func_id}
        cost.func_type = (
            "async_generator"
            if func_info.is_async_generator
            else (
                "generator"
                if func_info.is_generator
                else ("async_function" if func_info.is_async else "function")
            )
        )

        # 1. Extract loops specific to this function/scope
        node_to_analyze = func_info.node
        module_tree = self.index.module_func.node if self.index.module_func is not None else None
        loops = self.loop_analyzer.analyze(
            node_to_analyze,
            skip_nested_functions=True,
            module_tree=module_tree,
        )
        cost.loops = loops

        # Analyze built-in operations, allocations, and loop-level patterns
        op_report = self.operation_analyzer.analyze(
            func_info.node,
            eager_annotations=self.index.eager_annotations,
            module_tree=module_tree,
            container_calls={id(site.call_node): site.container_receiver.kind
                             for site in self.call_graph.call_sites
                             if site.caller_id == func_id and site.container_receiver is not None},
        )
        self.operation_reports[func_id] = op_report

        # Slices without an established built-in receiver (issue #181) are
        # not charged the built-in O(k) copy model and do not raise the
        # loop composition. When the receiver class and its ``__getitem__``
        # are statically resolved, that method's composed cost is charged
        # instead (scaled by enclosing loops). Otherwise each slice is
        # reported through the unresolved-cost convention, so the proven
        # contribution stays in ``known_time_complexity`` and the scope is
        # PARTIAL.
        slice_class = ComplexityClass.constant()
        slice_reasons: List[str] = []
        for unresolved_slice in op_report.unresolved_slices:
            scaled_cost, reason = self._custom_slice_cost(
                func_info, unresolved_slice, loops
            )
            if scaled_cost is not None:
                slice_class = ComplexityClass.dominant_of(slice_class, scaled_cost)
                slice_reasons.append(reason)
                cost.detected_patterns.append(
                    f"Custom slice __getitem__ ({scaled_cost.big_o})"
                )
                continue
            cost.unresolved_costs.append({
                "operation": "slice",
                "line": unresolved_slice["line"],
                "context": "loop" if unresolved_slice["in_loop"] else "sequential",
                "loop_depth": 1 if unresolved_slice["in_loop"] else 0,
                "reason": reason,
            })
            cost.limitations.append(reason)
            cost.confidence = "LOW"
            cost.cost_model_complete = False
            cost.analysis_complete = False
            cost.analysis_status = "PARTIAL"

        # Lambdas whose body does real work but is not invoked in a recognised
        # way: their cost is unknown, so report it instead of assuming it.
        for callback in op_report.deferred_callbacks:
            work = self._callback_costly_work(callback)
            length_work, length_notes = self._callback_length_work(func_id, callback["node"])
            work = list(dict.fromkeys(work + length_work))
            if not work:
                continue  # body only does O(1) work, e.g. lambda r: r[0]
            reason = (
                f"deferred_callback: lambda on line {callback['line']} ({', '.join(work)}) is not "
                "invoked in a recognised way; its body cost is not included"
            )
            if length_notes:
                reason += ". " + "; ".join(length_notes)
            self._add_callback_unresolved_cost(
                cost, callback["line"], "deferred_callback", reason,
            )

        # key= callbacks run once per element of the sorted/searched input.
        # With an O(1) body that is O(n), already dominated by the call itself;
        # with any other work the per-element cost has no established size
        # relationship, so keep the known cost and mark the result PARTIAL.
        for callback in op_report.repeated_callbacks:
            work = self._callback_costly_work(callback)
            if not work:
                continue
            self._add_callback_unresolved_cost(
                cost, callback["line"], "callback_repetition",
                f"callback_repetition: key callback on line {callback['line']} ({', '.join(work)}) runs once "
                f"per element in '{callback['invoked_by']}'; its repeated cost is not modelled, so the "
                "known complexity is a lower bound",
            )

        # Class statements executed in this scope may run class-creation code
        # (custom metaclass, class decorator, __init_subclass__) that is not
        # modelled: disclose it instead of treating class definition as free.
        for effect in self.call_graph.dynamic_class_definitions:
            if effect["caller_id"] != func_id:
                continue
            reason = f"dynamic_class_definition: {effect['reason']}; its cost is not included"
            cost.unresolved_costs.append({
                "operation": "class_definition",
                "line": effect["line"],
                "context": "dynamic_class_definition",
                "loop_depth": effect["loop_depth"],
                "reason": reason,
            })
            cost.limitations.append(reason)
            if cost.confidence == "HIGH":
                cost.confidence = "MEDIUM"
            cost.cost_model_complete = False
            cost.analysis_complete = False
            cost.analysis_status = "PARTIAL"

        # 2. Check if this function is recursive (self-recursion)
        recurrence_rel: Optional[RecurrenceRelation] = None
        module_node = self.index.module_func.node if self.index.module_func else None
        if func_id != "<module>" and isinstance(func_info.node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            rel = self.recursion_analyzer._analyze_function(func_info.node, func_info.name, module_node=module_node)
            if rel is not None:
                cost.is_recursive = True
                recurrence_rel = RecurrenceSolver.solve(rel)

        # 3. Evaluate loop costs with enclosing helper calls and built-in operations
        loop_class = ComplexityClass.constant()
        loop_reasons: List[str] = []
        if loops:
            loop_class, loop_reason_str = self._evaluate_loops_with_calls(func_id, loops, cost, op_report)
            if loop_reason_str:
                loop_reasons.append(loop_reason_str)
        else:
            # Check calls enclosed in comprehension loops even without ast.For/While
            for site in self.call_graph.call_sites:
                if site.caller_id == func_id and site.is_in_loop:
                    c_cost, is_complete, reason = self._resolve_call_site_cost(site)
                    if not is_complete:
                        cost.unresolved_calls.append(site)
                        cost.unresolved_costs.append({
                            "operation": site.callee_name,
                            "line": site.lineno,
                            "context": "loop",
                            "loop_depth": site.loop_depth,
                            "reason": reason,
                        })
                        cost.confidence = "LOW"
                        cost.cost_model_complete = False
                        cost.analysis_complete = False
                        cost.analysis_status = "PARTIAL"
                        cost.limitations.append(f"Enclosed loop call: {reason}")
                        if site.callee_name == "sum":
                            loop_class = ComplexityClass.dominant_of(loop_class, ComplexityClass.linear())
                    else:
                        if site.is_in_async_loop:
                            scaled_cost = ComplexityClass.unknown("Unknown async iteration cardinality")
                            loop_class = ComplexityClass.dominant_of(loop_class, scaled_cost)
                            if cost.confidence == "HIGH":
                                cost.confidence = "MEDIUM"
                            cost.cost_model_complete = False
                            cost.analysis_complete = False
                            cost.analysis_status = "PARTIAL"
                            cost.limitations.append("Asynchronous iteration over dynamic streams cannot be bounded statically.")
                            cost.detected_patterns.append(
                                f"Async comprehension on line {site.lineno} invokes helper '{site.callee_name}' ({c_cost.big_o})"
                            )
                            loop_reasons.append(
                                f"Enclosed helper call '{site.callee_name}' ({c_cost.big_o}) inside async comprehension "
                                f"executes with unknown asynchronous iteration cardinality."
                            )
                            cost.unresolved_costs.append({
                                "operation": site.callee_name,
                                "line": site.lineno,
                                "context": "async_comprehension",
                                "loop_depth": site.loop_depth,
                                "reason": f"Call to '{site.callee_name}' ({c_cost.big_o}) inside async comprehension with unknown stream cardinality",
                            })
                        elif c_cost > ComplexityClass.constant():
                            loop_depth = max(1, site.loop_depth)
                            multiplier = ComplexityClass.polynomial(float(loop_depth))
                            if self._string_call_profile(site) is not None:
                                scaled_cost = scale_string_call(multiplier, c_cost)
                            else:
                                scaled_cost = self._scale_loop_call(site, c_cost)
                            loop_class = ComplexityClass.dominant_of(loop_class, scaled_cost)
                            cost.detected_patterns.append(
                                f"Comprehension loop on line {site.lineno} invokes helper '{site.callee_name}' ({c_cost.big_o})"
                            )
                            loop_reasons.append(
                                f"Enclosed helper call '{site.callee_name}' ({c_cost.big_o}) inside comprehension of depth {site.loop_depth} "
                                f"scales total time to {scaled_cost.big_o}."
                            )

        # 4. Evaluate sequential (non-loop) call costs
        sequential_call_class = ComplexityClass.constant()
        for site in self.call_graph.call_sites:
            if site.caller_id == func_id and not site.is_in_loop:
                call_cost, is_complete, reason = self._resolve_call_site_cost(site)
                if not is_complete:
                    cost.unresolved_calls.append(site)
                    cost.unresolved_costs.append({
                        "operation": site.callee_name,
                        "line": site.lineno,
                        "context": "sequential",
                        "loop_depth": 0,
                        "reason": reason,
                    })
                    cost.confidence = "LOW"
                    cost.cost_model_complete = False
                    cost.analysis_complete = False
                    cost.analysis_status = "PARTIAL"
                    cost.limitations.append(reason)
                    if site.callee_name == "sum":
                        sequential_call_class = ComplexityClass.dominant_of(sequential_call_class, ComplexityClass.linear())
                else:
                    sequential_call_class = ComplexityClass.dominant_of(sequential_call_class, call_cost)
                    if call_cost > ComplexityClass.constant():
                        cost.detected_patterns.append(f"Sequential call to '{site.callee_name}' ({call_cost.big_o})")

        # 5. Evaluate built-in operations (comprehensions, sorting, allocations) in this function
        builtin_class = ComplexityClass.constant()
        if op_report.has_sorting:
            builtin_class = ComplexityClass.dominant_of(builtin_class, ComplexityClass.linearithmic())
            cost.detected_patterns.append("Sorting operation (O(n log n))")

        if op_report.has_linear_search_in_loop or op_report.has_slice_in_loop or op_report.has_copy_in_loop or op_report.has_quadratic_insert:
            builtin_class = ComplexityClass.dominant_of(builtin_class, ComplexityClass.linear())

        if op_report.space_complexity_from_allocations in ("O(n)", "O(n²)"):
            alloc_time = ComplexityClass.from_big_o(op_report.space_complexity_from_allocations)
            builtin_class = ComplexityClass.dominant_of(builtin_class, alloc_time)
            cost.detected_patterns.append(f"Array allocation ({alloc_time.big_o})")

        # Check comprehensions directly in this function body
        sync_comp_count = 0
        async_comp_count = 0
        for n in iter_execution_nodes(
            getattr(func_info.node, "body", []),
            scope="module" if func_id == "<module>" else "function",
            eager_annotations=self.index.eager_annotations,
        ):
            if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                if any(getattr(g, "is_async", 0) == 1 for g in n.generators):
                    async_comp_count += 1
                elif not isinstance(n, ast.GeneratorExp):
                    sync_comp_count += 1

        if sync_comp_count > 0:
            builtin_class = ComplexityClass.dominant_of(builtin_class, ComplexityClass.linear())
            cost.detected_patterns.append(f"{sync_comp_count} collection comprehension(s) (O(n))")
        if async_comp_count > 0:
            cost.detected_patterns.append(f"{async_comp_count} asynchronous comprehension(s) (Unknown cardinality)")

        has_async_loop = any(l.loop_type == "async_for" or l.bound_symbol == "unknown" for l in loops)
        has_async_iter = has_async_loop or (async_comp_count > 0) or any(s.caller_id == func_id and s.is_in_async_loop for s in self.call_graph.call_sites)

        if has_async_iter:
            if cost.confidence == "HIGH":
                cost.confidence = "MEDIUM"
            cost.cost_model_complete = False
            cost.analysis_complete = False
            cost.analysis_status = "PARTIAL"
            cost.limitations.append("Asynchronous iteration over dynamic streams cannot be bounded statically.")
            if not any(u.get("context") in ("async_loop", "async_comprehension") for u in cost.unresolved_costs):
                cost.unresolved_costs.append({
                    "operation": "async_for" if has_async_loop else "async_comprehension",
                    "line": loops[0].lineno if loops else getattr(func_info.node, "lineno", 1),
                    "context": "async_loop" if has_async_loop else "async_comprehension",
                    "loop_depth": loops[0].depth if loops else 1,
                    "reason": "Unknown asynchronous iteration cardinality: stream size cannot be bounded statically",
                })

        for site in self.call_graph.call_sites:
            if site.caller_id != func_id:
                continue
            profile = self._string_call_profile(site)
            if profile is not None:
                cost.detected_patterns.append(
                    f"Built-in str.{site.call_node.func.attr}() on line {site.lineno}: "
                    f"{profile.explanation} ({profile.time.big_o} time, "
                    f"{profile.result.big_o} result); annotations are conditional on "
                    "the documented built-in contract."
                )

        # 6. Synthesize combined Time Complexity
        known_time_class = ComplexityClass.dominant_of(loop_class, sequential_call_class, builtin_class, slice_class)
        reasoning_parts: List[str] = list(loop_reasons) + slice_reasons

        # If recurrence exists, compose with iterative costs
        if recurrence_rel is not None:
            cost.recurrence_info = RecurrenceInfo(
                present=True,
                expression=recurrence_rel.recurrence_str,
                has_memoization=recurrence_rel.has_memoization,
                memoization_status=recurrence_rel.memoization_status,
                memoization_evidence=recurrence_rel.memoization_evidence,
                is_solved=recurrence_rel.is_solved,
                branching_factor=recurrence_rel.branching_factor,
                total_call_sites=recurrence_rel.total_call_sites,
                derivation_steps=recurrence_rel.derivation_steps,
            )
            rec_class = recurrence_rel.solved_complexity
            known_time_class = ComplexityClass.dominant_of(known_time_class, rec_class)
            if recurrence_rel.reduction_type == "in_loop" and not recurrence_rel.is_solved:
                cost.unresolved_costs.append({
                    "operation": "recursive loop branching",
                    "line": getattr(func_info.node, "lineno", 1),
                    "context": "recurrence",
                    "loop_depth": 1,
                    "reason": recurrence_rel.confidence_reasons[0],
                })
            cost.detected_patterns.append(f"Recursive function '{func_info.name}'")
            reasoning_parts.append(
                f"Extracted recurrence relation: {recurrence_rel.recurrence_str}. "
                + " ".join(recurrence_rel.derivation_steps)
            )

        # Collect all non-unknown, non-unsupported classes to establish the known computational contribution
        known_classes = [c for c in (loop_class, sequential_call_class, builtin_class, slice_class) if c.category not in ("unknown", "unsupported")]
        for site in self.call_graph.call_sites:
            if site.caller_id == func_id:
                c_cost, is_complete, explanation = self._resolve_call_site_cost(site)
                if is_complete and c_cost.category not in ("unknown", "unsupported"):
                    known_classes.append(c_cost)
                    if self._sequence_operation(site)[0] is not None:
                        cost.detected_patterns.append(f"Line {site.lineno}: {explanation}")
        if recurrence_rel is not None and recurrence_rel.is_solved:
            rec_class = recurrence_rel.solved_complexity
            if rec_class.category not in ("unknown", "unsupported"):
                known_classes.append(rec_class)

        known_lower_bound = ComplexityClass.dominant_of(*known_classes) if known_classes else ComplexityClass.constant()
        cost.known_time_complexity = known_lower_bound.big_o

        if has_async_iter or cost.unresolved_calls or cost.unresolved_costs:
            cost.time_complexity = ComplexityClass.unknown("Unknown async iteration cardinality" if has_async_iter else "contains unresolved operations")
            cost.tight_bound = "Unknown"
            cost.analysis_complete = False
            cost.cost_model_complete = False
            cost.analysis_status = "PARTIAL"
            if not has_async_iter and cost.confidence != "UNSUPPORTED":
                cost.confidence = "LOW"
            op_names = [c.callee_name for c in cost.unresolved_calls] + [u.get("operation", "") for u in cost.unresolved_costs]
            clean_op_names = list(dict.fromkeys(filter(None, op_names)))
            reasoning_prefix = (
                f"Known computational contribution established as {cost.known_time_complexity}. "
                f"Total time complexity is unproven due to unresolved operation(s): {', '.join(clean_op_names)}. "
            )
            cost.complexity_reasoning = reasoning_prefix + " ".join(reasoning_parts)
        else:
            cost.time_complexity = known_time_class
            cost.tight_bound = known_time_class.tight_bound
            if not reasoning_parts:
                if known_time_class.category == "constant":
                    reasoning_parts.append(f"Scalar constant execution with no dominant loops or recursions ({known_time_class.big_o}).")
                else:
                    reasoning_parts.append(f"Dominant computational cost derived as {known_time_class.big_o}.")
            cost.complexity_reasoning = " ".join(reasoning_parts)

        if recurrence_rel is not None and recurrence_rel.memoization_status == "ambiguous":
            memo_messages = list(recurrence_rel.memoization_evidence) or [
                "Ambiguous memoization pattern: cache-like mapping accesses do not form a coherent same-mapping lookup/store proof."
            ]
            for message in memo_messages:
                if message not in recurrence_rel.derivation_steps:
                    recurrence_rel.derivation_steps.append(message)
                if message not in cost.limitations:
                    cost.limitations.append(message)
            cost.cost_model_complete = False
            cost.analysis_complete = False
            cost.analysis_status = "PARTIAL"
            if recurrence_rel.confidence == "HIGH":
                recurrence_rel.confidence = "MEDIUM"
            if cost.confidence == "HIGH":
                cost.confidence = "MEDIUM"
            cost.unresolved_costs.append({
                "operation": "memoization",
                "line": getattr(func_info.node, "lineno", 1),
                "context": "recursion",
                "loop_depth": 0,
                "reason": " ".join(memo_messages),
            })

        # Check unknown decorators
        if func_info.has_unknown_decorator:
            cost.confidence = "MEDIUM" if cost.confidence == "HIGH" else cost.confidence
            cost.cost_model_complete = False
            cost.analysis_complete = False
            if cost.analysis_status == "COMPLETE":
                cost.analysis_status = "PARTIAL"
            cost.limitations.append(
                f"Function '{func_info.name}' is wrapped with unknown decorator(s): {', '.join(func_info.decorators)}. "
                "Runtime execution wrapping cannot be statically determined without decorator source."
            )

        # 7. Space Complexity: Separation of auxiliary, retained output, and stack
        if recurrence_rel is not None:
            output_space = recurrence_rel.output_space_class.big_o
            aux_space = recurrence_rel.auxiliary_space_class.big_o
            stack_space = recurrence_rel.stack_depth_class.big_o
            total_retained = recurrence_rel.total_retained_space_class.big_o
            cost.space_complexity = ComplexityClass.from_big_o(aux_space) if aux_space != "O(1)" else ComplexityClass.from_big_o(total_retained)
            cost.known_space_complexity = cost.space_complexity.big_o
            cost.space_breakdown = SpaceBreakdown(
                auxiliary=aux_space,
                recursion_stack=stack_space,
                output=output_space,
                total_retained=total_retained,
                peak_live_heap=recurrence_rel.peak_live_heap_class.big_o,
                active_frames=recurrence_rel.active_frames_class.big_o,
                cache_retained=recurrence_rel.cache_retained_class.big_o,
            )
            cost.confidence = recurrence_rel.confidence
            cost.confidence_reasons.extend(recurrence_rel.confidence_reasons)
        else:
            # 1. Local allocation in caller frame
            local_alloc_class = ComplexityClass.constant()
            if op_report.space_complexity_from_allocations != "O(1)":
                local_alloc_class = ComplexityClass.from_big_o(op_report.space_complexity_from_allocations)
                cost.detected_patterns.append(f"Auxiliary memory allocation: {local_alloc_class.big_o}")
            if not has_async_iter:
                for site in self.call_graph.call_sites:
                    if site.caller_id != func_id or not site.is_in_loop:
                        continue
                    origin, sequence, bound, _ = self._sequence_operation(site)
                    if origin and bound and isinstance(sequence, ast.Name) and SEQUENCE_OPERATIONS[origin].grows:
                        # One extra retained list slot per bounded call in the worst case.
                        growth = ComplexityClass.from_big_o(ComplexityClass.polynomial(float(site.loop_depth)).big_o)
                        local_alloc_class = ComplexityClass.dominant_of(local_alloc_class, growth)
                        cost.detected_patterns.append(
                            f"Repeated {origin} calls may retain {growth.big_o} extra list slots"
                        )

            # 2. Peak live heap: caller allocations and temporary call arguments
            # remain live while the callee executes.
            peak_live_heap_class = local_alloc_class
            string_output_class = ComplexityClass.constant()
            for site in self.call_graph.call_sites:
                if site.caller_id != func_id:
                    continue

                _, arg_space, _, _ = self._evaluate_call_argument_profile(
                    site.call_node, func_id
                )
                simul_heap = ComplexityClass.dominant_of(
                    local_alloc_class, arg_space
                )

                string_cost = self._string_call_profile(site)
                if string_cost is not None:
                    simul_heap = ComplexityClass.dominant_of(simul_heap, string_cost.auxiliary)
                    parent = self._expression_parents().get(id(site.call_node))
                    if isinstance(parent, ast.Return) and parent.value is site.call_node:
                        string_output_class = ComplexityClass.dominant_of(
                            string_output_class, string_cost.result
                        )
                    else:
                        simul_heap = ComplexityClass.dominant_of(simul_heap, string_cost.result)

                callee_cost = (
                    self.computed_costs.get(site.callee_id)
                    if site.callee_id
                    else None
                )
                if callee_cost:
                    callee_heap = ComplexityClass.from_big_o(
                        callee_cost.space_breakdown.peak_live_heap
                    )
                    simul_heap = ComplexityClass.dominant_of(
                        simul_heap, callee_heap
                    )

                peak_live_heap_class = ComplexityClass.dominant_of(
                    peak_live_heap_class, simul_heap
                )

            # 3. Retained output space (with alias tracking)
            retained_output_class = string_output_class
            if self._detect_retained_loop_appends(func_info.node) and loops:
                has_unknown_loop = any(l.loop_type == "async_for" or l.bound_symbol == "unknown" for l in loops)
                if has_unknown_loop:
                    loop_multiplier = ComplexityClass.unknown("Unknown async iteration cardinality")
                else:
                    loop_multiplier = ComplexityClass.polynomial(float(len(loops)))
                for site in self.call_graph.call_sites:
                    if site.caller_id == func_id and site.is_in_loop and site.callee_id:
                        c_cost = self.computed_costs.get(site.callee_id)
                        if c_cost and c_cost.space_complexity > ComplexityClass.constant():
                            scaled_out = ComplexityClass.multiply(loop_multiplier, c_cost.space_complexity)
                            retained_output_class = ComplexityClass.dominant_of(retained_output_class, scaled_out)
                            cost.detected_patterns.append(f"Retained loop outputs: {retained_output_class.big_o}")

            # 4. Recursion stack from reachable callees
            rec_stack_class = ComplexityClass.constant()
            for callee_id in cost.reachable_callees:
                callee_cost = self.computed_costs.get(callee_id)
                if callee_cost and callee_cost.is_recursive:
                    rec_stack_class = ComplexityClass.dominant_of(rec_stack_class, ComplexityClass.linear())

            # Peak auxiliary space combines simultaneously live heap and active frame stack
            aux_class = ComplexityClass.dominant_of(peak_live_heap_class, rec_stack_class)
            total_space = ComplexityClass.dominant_of(aux_class, retained_output_class)
            cost.space_complexity = total_space
            cost.known_space_complexity = total_space.big_o
            cost.space_breakdown = SpaceBreakdown(
                auxiliary=aux_class.big_o,
                recursion_stack=rec_stack_class.big_o,
                output=retained_output_class.big_o,
                total_retained=total_space.big_o,
                peak_live_heap=peak_live_heap_class.big_o,
                active_frames=rec_stack_class.big_o,
                cache_retained="O(1)",
            )

        self.computed_costs[func_id] = cost

    def _detect_retained_loop_appends(self, node: ast.AST) -> bool:
        """Detects if results from helper calls inside loops are collected into a persistent data structure."""
        for child in ast.walk(node):
            if isinstance(child, (ast.For, ast.AsyncFor, ast.While)):
                # Track variables assigned from calls inside loop to detect aliased outputs
                call_assigned_vars: Set[str] = set()
                for sub in ast.walk(child):
                    if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                        for t in sub.targets:
                            if isinstance(t, ast.Name):
                                call_assigned_vars.add(t.id)

                for sub in ast.walk(child):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        if sub.func.attr in ("append", "extend", "add"):
                            for a in sub.args:
                                if isinstance(a, ast.Call):
                                    return True
                                if isinstance(a, ast.Name) and a.id in call_assigned_vars:
                                    return True
        return False

    def _compute_mutual_recursion_scc(self, scc: List[str]):
        """Evaluates an SCC containing multiple mutually recursive functions with argument and local work checking."""
        func_names = [self.index.functions[fid].name for fid in scc if fid in self.index.functions]

        # 1. Inspect cycle call sites and argument reductions
        total_cycle_calls = 0
        has_unknown_transformation = False
        step_total = 0.0

        for fid in scc:
            for site in self.call_graph.call_sites:
                if site.caller_id == fid and site.callee_id in scc:
                    total_cycle_calls += 1
                    if site.delegation is not None:
                        has_unknown_transformation = True
                    if site.arg_classifications:
                        for ac in site.arg_classifications:
                            cat = ac.get("category")
                            if cat in ("DERIVED_SYMBOLIC_SIZE", "LOOP_VARIABLE_SIZE"):
                                step_total += 1.0
                            elif cat in ("SAME_INPUT_SIZE", "CONSTANT"):
                                pass
                            else:
                                has_unknown_transformation = True
                    else:
                        for desc in site.arg_descriptions:
                            if "reduced" in desc:
                                step_total += 1.0
                            elif "unknown" in desc:
                                has_unknown_transformation = True

        # 2. Check local work performed across functions in the cycle
        max_local_work = ComplexityClass.constant()
        module_tree = self.index.module_func.node if self.index.module_func is not None else None
        for fid in scc:
            finfo = self.index.functions.get(fid)
            if finfo and isinstance(finfo.node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                loops = self.loop_analyzer.analyze(finfo.node, skip_nested_functions=True, module_tree=module_tree)
                for loop in loops:
                    tree_c = loop.compute_tree_complexity()
                    max_local_work = ComplexityClass.dominant_of(max_local_work, tree_c)

        if has_unknown_transformation or (step_total == 0 and total_cycle_calls > 0):
            # Cannot verify convergence or recurrence closed-form safely
            cycle_time = ComplexityClass.unsupported("Non-standard mutual recurrence")
            cycle_tight = "Unknown"
            cycle_reason = f"Mutual recursion cycle across ({', '.join(func_names)}) has unverified argument reduction; closed-form recurrence cannot be proven statically."
            cycle_conf = "UNSUPPORTED"
            is_solvable = False
        else:
            is_linear_cycle = total_cycle_calls <= len(scc)
            is_solvable = True
            if is_linear_cycle:
                if max_local_work.category == "constant":
                    cycle_time = ComplexityClass.linear()
                    cycle_tight = "Θ(n)"
                    cycle_reason = f"Mutual recursion cycle across ({', '.join(func_names)}) with linear state decrements: O(n)."
                    cycle_conf = "MEDIUM"
                elif max_local_work.category in ("linear", "polynomial"):
                    new_deg = max_local_work.poly_degree + 1.0
                    cycle_time = ComplexityClass.polynomial(new_deg)
                    cycle_tight = cycle_time.tight_bound
                    cycle_reason = f"Mutual recursion cycle across ({', '.join(func_names)}) with {max_local_work.big_o} local frame work: {cycle_time.big_o}."
                    cycle_conf = "MEDIUM"
                else:
                    cycle_time = ComplexityClass.multiply(ComplexityClass.linear(), max_local_work)
                    cycle_tight = cycle_time.tight_bound
                    cycle_reason = f"Mutual recursion cycle across ({', '.join(func_names)}) with {max_local_work.big_o} frame work: {cycle_time.big_o}."
                    cycle_conf = "MEDIUM"
            else:
                cycle_time = ComplexityClass.exponential(2.0)
                cycle_tight = "O(2^n)"
                cycle_reason = f"Mutual recursion cycle across ({', '.join(func_names)}) with multiple branching paths: worst-case O(2^n)."
                cycle_conf = "LOW"

        for fid in scc:
            finfo = self.index.functions.get(fid)
            if not finfo:
                continue
            cost = FunctionCost(func_id=fid, name=finfo.name)
            cost.is_recursive = True
            cost.time_complexity = cycle_time
            cost.tight_bound = cycle_tight
            cost.space_complexity = ComplexityClass.linear()
            cost.space_breakdown = SpaceBreakdown(
                auxiliary="O(1)",
                recursion_stack="O(n)",
                output="O(1)",
                total_retained="O(n)",
            )
            cost.confidence = cycle_conf
            cost.complexity_reasoning = cycle_reason
            cost.detected_patterns.append(f"Mutual recursion in component ({', '.join(func_names)})")
            if not is_solvable:
                cost.cost_model_complete = False
                cost.analysis_complete = False
                cost.analysis_status = "UNSUPPORTED"
                cost.limitations.append("Mutual recursion recurrence could not be mapped to supported closed form.")
            self.computed_costs[fid] = cost

    def _evaluate_loops_with_calls(
        self,
        func_id: str,
        loops: List[LoopInfo],
        cost: FunctionCost,
        op_report: Optional[OperationReport] = None,
    ) -> Tuple[ComplexityClass, str]:
        """Evaluates loops within a function, multiplying loop bounds by enclosed helper call costs."""
        if self.loop_tree_evaluator is not None:
            base_class, base_reason, base_patterns, base_conf, base_evidence = self.loop_tree_evaluator(loops)
            cost.detected_patterns.extend(base_patterns)
            cost.confidence_reasons.extend(base_evidence)
            if base_conf != "HIGH" and cost.confidence == "HIGH":
                cost.confidence = base_conf

            max_combined = base_class

            has_sync_loop = any(l.loop_type in ("for", "while") for l in loops)

            # Operations inside loop (linear search, quadratic insert, slicing, copying)
            if op_report is not None:
                if op_report.has_linear_search_in_loop:
                    if has_sync_loop:
                        max_combined = ComplexityClass.dominant_of(max_combined, ComplexityClass.polynomial(2.0))
                    cost.detected_patterns.append("Linear search / membership check inside loop (O(n²))" if has_sync_loop else "Linear search / membership check inside loop")
                if op_report.has_slice_in_loop:
                    if has_sync_loop:
                        max_combined = ComplexityClass.dominant_of(max_combined, ComplexityClass.polynomial(2.0))
                    cost.detected_patterns.append("Container slicing inside loop (O(n²))" if has_sync_loop else "Container slicing inside loop")
                if op_report.has_copy_in_loop:
                    if has_sync_loop:
                        max_combined = ComplexityClass.dominant_of(max_combined, ComplexityClass.polynomial(2.0))
                    cost.detected_patterns.append("Container copy inside loop (O(n²))" if has_sync_loop else "Container copy inside loop")
                if op_report.has_quadratic_insert:
                    if has_sync_loop:
                        max_combined = ComplexityClass.dominant_of(max_combined, ComplexityClass.polynomial(2.0))
                    cost.detected_patterns.append("List insert(0, ...) inside loop (O(n²))" if has_sync_loop else "List insert(0, ...) inside loop")
            reasoning_additions: List[str] = []
            string_loop_bounds: Optional[Dict[Tuple[str, int], ComplexityClass]] = None
            for site in self.call_graph.call_sites:
                if site.caller_id == func_id and site.is_in_loop:
                    c_cost, is_complete, reason = self._resolve_call_site_cost(site)
                    if not is_complete:
                        cost.unresolved_calls.append(site)
                        cost.unresolved_costs.append({
                            "operation": site.callee_name,
                            "line": site.lineno,
                            "context": "loop",
                            "loop_depth": site.loop_depth,
                            "reason": reason,
                        })
                        cost.confidence = "LOW"
                        cost.cost_model_complete = False
                        cost.analysis_complete = False
                        cost.analysis_status = "PARTIAL"
                        cost.limitations.append(f"Enclosed loop call: {reason}")
                        if site.is_builtin and c_cost.category not in ("unknown", "unsupported"):
                            max_combined = ComplexityClass.dominant_of(max_combined, c_cost)
                    else:
                        if site.is_in_async_loop:
                            scaled_cost = ComplexityClass.unknown("Unknown async iteration cardinality")
                            max_combined = ComplexityClass.dominant_of(max_combined, scaled_cost)
                            if cost.confidence == "HIGH":
                                cost.confidence = "MEDIUM"
                            cost.cost_model_complete = False
                            cost.analysis_complete = False
                            cost.analysis_status = "PARTIAL"
                            cost.limitations.append("Asynchronous iteration over dynamic streams cannot be bounded statically.")
                            cost.detected_patterns.append(
                                f"Async loop on line {site.lineno} invokes helper '{site.callee_name}' ({c_cost.big_o})"
                            )
                            reasoning_additions.append(
                                f"Enclosed helper call '{site.callee_name}' ({c_cost.big_o}) inside async loop of depth {site.loop_depth} "
                                f"executes with unknown asynchronous iteration cardinality."
                            )
                            cost.unresolved_costs.append({
                                "operation": site.callee_name,
                                "line": site.lineno,
                                "context": "async_loop",
                                "loop_depth": site.loop_depth,
                                "reason": f"Call to '{site.callee_name}' ({c_cost.big_o}) inside async loop with unknown stream cardinality",
                            })
                        elif c_cost > ComplexityClass.constant():
                            loop_depth = max(1, site.loop_depth)
                            multiplier = ComplexityClass.polynomial(float(loop_depth))
                            is_independent = any(ac.get("category") == "INDEPENDENT_INPUT_SIZE" for ac in site.arg_classifications)
                            if self._string_call_profile(site) is not None:
                                if string_loop_bounds is None:
                                    string_loop_bounds = self._string_loop_bounds(loops)
                                bound = string_loop_bounds.get((site.enclosing_loop_id, loop_depth), multiplier)
                                shared = (ComplexityClass._get_class_vars(bound)
                                          & ComplexityClass._get_class_vars(c_cost)
                                          & {"s", "p", "r", "k", "t"})
                                if shared:
                                    # Do not identify a source-level loop
                                    # symbol with an independent string size.
                                    reason = "Loop bound symbol overlaps an independent string-size dimension"
                                    cost.unresolved_costs.append({
                                        "operation": site.callee_name,
                                        "line": site.lineno,
                                        "context": "loop",
                                        "loop_depth": loop_depth,
                                        "reason": reason,
                                    })
                                    cost.limitations.append(reason)
                                    continue
                                scaled_cost = scale_string_call(bound, c_cost)
                            elif site.delegation is not None:
                                if string_loop_bounds is None:
                                    string_loop_bounds = self._string_loop_bounds(loops)
                                bound = string_loop_bounds.get((site.enclosing_loop_id, loop_depth), multiplier)
                                if is_independent and bound.category == "linear" and c_cost.category == "linear":
                                    scaled_cost = ComplexityClass.multi_variable("n*m")
                                else:
                                    scaled_cost = ComplexityClass.multiply(bound, c_cost)
                            else:
                                scaled_cost = self._scale_loop_call(site, c_cost)
                            max_combined = ComplexityClass.dominant_of(max_combined, scaled_cost)
                            cost.detected_patterns.append(
                                f"Loop on line {site.lineno} invokes helper '{site.callee_name}' ({c_cost.big_o})"
                            )
                            reasoning_additions.append(
                                f"Enclosed helper call '{site.callee_name}' ({c_cost.big_o}) inside loop of depth {site.loop_depth} "
                                f"multiplies iteration cost, scaling total time to {scaled_cost.big_o}."
                            )

            if reasoning_additions:
                overall_reason = f"{base_reason} " + " ".join(reasoning_additions)
            else:
                overall_reason = base_reason

            return max_combined, overall_reason

        # Fallback if loop_tree_evaluator is None
        loop_calls: Dict[int, List[CallSite]] = {}
        for site in self.call_graph.call_sites:
            if site.caller_id == func_id and site.is_in_loop:
                loop_calls.setdefault(site.lineno, []).append(site)

        max_loop_class = ComplexityClass.constant()
        reasoning_items: List[str] = []

        for loop in loops:
            l_class, l_reason = self._evaluate_single_loop_tree(loop, loop_calls, cost)
            max_loop_class = ComplexityClass.dominant_of(max_loop_class, l_class)
            if l_reason:
                reasoning_items.append(l_reason)

        if len(loops) > 1:
            cost.detected_patterns.append(f"{len(loops)} independent sequential loop blocks")
            overall_reason = (
                f"Detected {len(loops)} sequential loop blocks. In asymptotic analysis, "
                f"sequential blocks add: O(f(n)) + O(g(n)) = O(max(f(n), g(n))). "
                f"The dominant block determines the overall time complexity of {max_loop_class.big_o}. "
                + " ".join(reasoning_items)
            )
        else:
            overall_reason = " ".join(reasoning_items)

        return max_loop_class, overall_reason

    def _evaluate_single_loop_tree(
        self,
        loop: LoopInfo,
        loop_calls: Dict[int, List[CallSite]],
        cost: FunctionCost
    ) -> Tuple[ComplexityClass, str]:
        base_bound = ComplexityClass.from_big_o(loop.complexity_class)
        reasoning = loop.reasoning or f"Loop with bound {base_bound.big_o}."
        cost.detected_patterns.append(f"Loop bounded by {loop.bound_symbol}")

        # Check calls enclosed inside this loop level
        enclosed_call_class = ComplexityClass.constant()
        for lineno, sites in loop_calls.items():
            for site in sites:
                # Check if call is within this loop line range
                c_cost, is_complete, reason = self._resolve_call_site_cost(site)
                if not is_complete:
                    cost.unresolved_calls.append(site)
                    cost.confidence = "LOW"
                    cost.limitations.append(f"Loop on line {loop.lineno} contains {reason}")
                else:
                    if c_cost > ComplexityClass.constant():
                        enclosed_call_class = ComplexityClass.dominant_of(enclosed_call_class, c_cost)
                        cost.detected_patterns.append(
                            f"Loop on line {loop.lineno} invokes helper '{site.callee_name}' ({c_cost.big_o})"
                        )
                        reasoning += (
                            f" Enclosed helper call '{site.callee_name}' adds {c_cost.big_o} per iteration, "
                            f"scaling total loop cost to {ComplexityClass.multiply(base_bound, c_cost).big_o}."
                        )

        # Child loops (nested loops)
        nested_class = ComplexityClass.constant()
        for child in loop.children:
            ch_class, ch_reason = self._evaluate_single_loop_tree(child, loop_calls, cost)
            nested_class = ComplexityClass.dominant_of(nested_class, ch_class)

        # Multiply loop bound by inner body work (either nested loop or enclosed call)
        inner_work = ComplexityClass.dominant_of(nested_class, enclosed_call_class)
        if inner_work > ComplexityClass.constant():
            total_loop_cost = ComplexityClass.multiply(base_bound, inner_work)
        else:
            total_loop_cost = base_bound

        return total_loop_cost, reasoning

    def _is_unannotated_parameter(
        self, node: Optional[ast.AST], scope: Optional[ast.AST]
    ) -> bool:
        """Identify an unannotated parameter in the current function."""
        if not isinstance(node, ast.Name) or not isinstance(
            scope, (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            return False

        parameters = (
            list(scope.args.posonlyargs)
            + list(scope.args.args)
            + list(scope.args.kwonlyargs)
        )
        if scope.args.vararg is not None:
            parameters.append(scope.args.vararg)
        if scope.args.kwarg is not None:
            parameters.append(scope.args.kwarg)

        return any(
            parameter.arg == node.id and parameter.annotation is None
            for parameter in parameters
        )

    def _known_scalar_type(self, node: Optional[ast.AST], scope: Optional[ast.AST]) -> str:
        """Conservatively identify primitive scalar types without executing user code."""
        if node is None:
            return "unknown"

        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                return "str"
            if isinstance(node.value, bool):
                return "bool"
            if isinstance(node.value, int):
                return "int"
            if isinstance(node.value, float):
                return "float"
            return "unknown"

        if isinstance(node, ast.JoinedStr):
            return "str"

        if isinstance(node, ast.Name):
            # Variables introduced by range(...) loops are integers,
            # provided the built-in range name has not been rebound.
            if scope is not None and not _name_is_rebound(scope, "range"):
                for statement in iter_scope_nodes(scope.body):
                    if (
                        isinstance(statement, (ast.For, ast.AsyncFor))
                        and isinstance(statement.target, ast.Name)
                        and statement.target.id == node.id
                        and isinstance(statement.iter, ast.Call)
                        and isinstance(statement.iter.func, ast.Name)
                        and statement.iter.func.id == "range"
                    ):
                        return "int"

            annotation = _receiver_annotation(scope, node.id)
            if annotation is not None:
                inferred = LocalTypeInference.infer_annotation_type(annotation)
                if inferred in ("str", "int", "float", "bool"):
                    return inferred

            # Infer parameter types only from explicit primitive literal defaults.
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                parameters = list(scope.args.posonlyargs) + list(scope.args.args)
                defaults = scope.args.defaults
                default_offset = len(parameters) - len(defaults)

                for index, parameter in enumerate(parameters):
                    if parameter.arg == node.id and index >= default_offset:
                        default = defaults[index - default_offset]
                        inferred = self._known_scalar_type(default, None)
                        if inferred in ("str", "int", "float", "bool"):
                            return inferred

                keyword_defaults = dict(
                    zip(
                        (arg.arg for arg in scope.args.kwonlyargs),
                        scope.args.kw_defaults,
                    )
                )
                default = keyword_defaults.get(node.id)
                if default is not None:
                    inferred = self._known_scalar_type(default, None)
                    if inferred in ("str", "int", "float", "bool"):
                        return inferred

            # Accept only names whose assignments all use primitive literals.
            assigned_types = []
            if scope is not None:
                for statement in iter_scope_nodes(scope.body):
                    if isinstance(statement, ast.Assign) and any(
                        isinstance(target, ast.Name) and target.id == node.id
                        for target in statement.targets
                    ):
                        assigned_types.append(self._known_scalar_type(statement.value, None))
                    elif (
                        isinstance(statement, ast.AnnAssign)
                        and isinstance(statement.target, ast.Name)
                        and statement.target.id == node.id
                    ):
                        if statement.annotation is not None:
                            inferred = LocalTypeInference.infer_annotation_type(statement.annotation)
                            if inferred in ("str", "int", "float", "bool"):
                                assigned_types.append(inferred)
                        if statement.value is not None:
                            assigned_types.append(self._known_scalar_type(statement.value, None))
            if assigned_types and all(t == assigned_types[0] for t in assigned_types):
                return assigned_types[0]
            return "unknown"

        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            annotation = _receiver_annotation(scope, node.value.id)
            if (
                isinstance(annotation, ast.Subscript)
                and isinstance(annotation.value, ast.Name)
                and annotation.value.id in ("list", "tuple", "set", "Sequence")
                and isinstance(annotation.slice, ast.Name)
                and annotation.slice.id in ("str", "int", "float", "bool")
            ):
                return annotation.slice.id

        if isinstance(node, ast.BinOp):
            left = self._known_scalar_type(node.left, scope)
            right = self._known_scalar_type(node.right, scope)
            if isinstance(node.op, ast.Add) and left == right == "str":
                return "str"
            if isinstance(node.op, ast.Mult):
                if (left == "str" and right == "int") or (right == "str" and left == "int"):
                    return "str"
                if left == "str" and self._is_unannotated_parameter(node.right, scope):
                    return "str"
                if right == "str" and self._is_unannotated_parameter(node.left, scope):
                    return "str"
            return "unknown"

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("str", "repr", "format") and not _name_is_rebound(scope, node.func.id):
                return "str"
            if node.func.id == "int" and not _name_is_rebound(scope, "int"):
                return "int"
        return "unknown"

    def _argument_string_cost(
        self, node: ast.AST, scope: Optional[ast.AST]
    ) -> Tuple[ComplexityClass, ComplexityClass, bool, str]:
        """Estimate dynamic string construction time and temporary space from AST evidence."""
        linear = ComplexityClass.linear()

        if isinstance(node, ast.JoinedStr):
            dynamic = False
            for value in node.values:
                if not isinstance(value, ast.FormattedValue):
                    continue
                value_type = self._known_scalar_type(value.value, scope)
                if value_type not in ("str", "int", "float", "bool"):
                    return (
                        ComplexityClass.unknown("unknown f-string conversion"),
                        ComplexityClass.unknown("unknown f-string conversion"),
                        False,
                        "Dynamic f-string field may invoke custom __format__ or __str__",
                    )
                if value_type == "str" and not (
                    isinstance(value.value, ast.Constant)
                ):
                    dynamic = True
                if value.conversion not in (-1, ord("s"), ord("r"), ord("a")):
                    return (
                        ComplexityClass.unknown("unsupported f-string conversion"),
                        ComplexityClass.unknown("unsupported f-string conversion"),
                        False,
                        "F-string conversion cannot be bounded safely",
                    )
            if dynamic:
                return linear, linear, True, "Dynamic f-string constructs an input-sized temporary string"
            return ComplexityClass.constant(), ComplexityClass.constant(), True, ""

        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left_type = self._known_scalar_type(node.left, scope)
            right_type = self._known_scalar_type(node.right, scope)
            if left_type == "str" or right_type == "str":
                if left_type != "str" or right_type != "str":
                    return (
                        ComplexityClass.unknown("unproven string concatenation operands"),
                        ComplexityClass.unknown("unproven string concatenation operands"),
                        False,
                        "String concatenation has an operand whose type is not proven",
                    )
                dynamic = not (
                    isinstance(node.left, ast.Constant) and isinstance(node.left.value, str)
                    and isinstance(node.right, ast.Constant) and isinstance(node.right.value, str)
                )
                if dynamic:
                    return linear, linear, True, "String concatenation creates an input-sized temporary string"
                return ComplexityClass.constant(), ComplexityClass.constant(), True, ""

        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            left_type = self._known_scalar_type(node.left, scope)
            right_type = self._known_scalar_type(node.right, scope)
            if left_type == "str" or right_type == "str":
                unannotated_multiplier = (
                    left_type == "str"
                    and self._is_unannotated_parameter(node.right, scope)
                ) or (
                    right_type == "str"
                    and self._is_unannotated_parameter(node.left, scope)
                )
                if not (
                    (left_type == "str" and right_type == "int")
                    or (right_type == "str" and left_type == "int")
                    or unannotated_multiplier
                ):
                    return (
                        ComplexityClass.unknown("unproven string repetition operands"),
                        ComplexityClass.unknown("unproven string repetition operands"),
                        False,
                        "String repetition requires a proven string and integer operand",
                    )
                multiplier = node.right if left_type == "str" else node.left
                string_value = node.left if left_type == "str" else node.right
                if isinstance(multiplier, ast.Constant) and isinstance(multiplier.value, int):
                    if isinstance(string_value, ast.Constant):
                        return ComplexityClass.constant(), ComplexityClass.constant(), True, ""
                    return linear, linear, True, "String repetition copies a dynamically sized string"
                if isinstance(string_value, ast.Constant) and string_value.value == "":
                    return ComplexityClass.constant(), ComplexityClass.constant(), True, ""
                return linear, linear, True, "String repetition creates an input-sized temporary string"

        return ComplexityClass.constant(), ComplexityClass.constant(), True, ""

    def _iter_eager_argument_nodes(self, node: ast.AST):
        """Yield nodes evaluated immediately when an argument expression is evaluated."""
        if isinstance(node, ast.Lambda):
            # Lambda bodies are deferred; defaults are evaluated at creation time.
            for default in node.args.defaults:
                yield from self._iter_eager_argument_nodes(default)
            for default in node.args.kw_defaults:
                if default is not None:
                    yield from self._iter_eager_argument_nodes(default)
            return

        if isinstance(node, ast.GeneratorExp):
            # Only the outermost iterable is evaluated when the generator is created.
            if node.generators:
                yield from self._iter_eager_argument_nodes(node.generators[0].iter)
            return

        yield node
        for child in ast.iter_child_nodes(node):
            yield from self._iter_eager_argument_nodes(child)

    def _evaluate_call_argument_profile(
        self, call_node: Optional[ast.Call], caller_id: str
    ) -> Tuple[ComplexityClass, ComplexityClass, bool, str]:
        """Return time and temporary-space costs for eager positional and keyword arguments."""
        if call_node is None:
            return ComplexityClass.constant(), ComplexityClass.constant(), True, ""

        caller_info = self.index.functions.get(caller_id)
        scope = caller_info.node if caller_info else (
            self.index.module_func.node if self.index.module_func else None
        )

        expressions = list(call_node.args)
        expressions.extend(keyword.value for keyword in call_node.keywords)

        time_cost = ComplexityClass.constant()
        space_cost = ComplexityClass.constant()
        complete = True
        reasons = []

        for expression in expressions:
            for child in self._iter_eager_argument_nodes(expression):
                if isinstance(child, (ast.BinOp, ast.JoinedStr)):
                    child_time, child_space, child_complete, reason = (
                        self._argument_string_cost(child, scope)
                    )
                    time_cost = ComplexityClass.dominant_of(time_cost, child_time)
                    space_cost = ComplexityClass.dominant_of(space_cost, child_space)
                    if not child_complete:
                        complete = False
                    if reason:
                        reasons.append(reason)

        return time_cost, space_cost, complete, "; ".join(dict.fromkeys(reasons))

    def _evaluate_nested_call_args(
        self, call_node: Optional[ast.Call]
    ) -> Tuple[ComplexityClass, bool, str]:
        """Compatibility wrapper for deferred generator/coroutine argument analysis."""
        time_cost, _, complete, reason = self._evaluate_call_argument_profile(
            call_node, ""
        )
        description = f"Call arguments evaluated in {time_cost.big_o}"
        if reason:
            description += f": {reason}"
        return time_cost, complete, description

    def _extract_int_constant(self, node: ast.AST) -> Optional[int]:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int):
                return -node.operand.value
        return None

    def _resolve_container_method_cost(
        self, call_node: ast.Call, method_name: str, scope_node: Optional[ast.AST] = None, receiver_type: str = ""
    ) -> Tuple[ComplexityClass, bool, str]:
        if method_name not in CONTAINER_METHODS.get(receiver_type, ()):
            reason = f"No receiver evidence for {receiver_type or 'unknown'}.{method_name}()"
            return ComplexityClass.unknown(reason), False, reason
        receiver_name = ""
        if isinstance(call_node.func, ast.Attribute) and isinstance(call_node.func.value, ast.Name):
            receiver_name = call_node.func.value.id

        if method_name == "sort":
            key_kw = next((kw.value for kw in call_node.keywords if kw.arg == "key"), None)
            if key_kw is None or (
                isinstance(key_kw, ast.Constant) and key_kw.value is None
            ):
                return (
                    ComplexityClass.linearithmic(),
                    True,
                    "Built-in list.sort() Timsort worst-case O(n log n); comparison cost assumes O(1) primitive comparisons",
                )

            # Lambda callback work is separately tracked by OperationAnalyzer.
            # Its repeated expensive operations make the enclosing analysis partial.
            if isinstance(key_kw, ast.Lambda):
                return (
                    ComplexityClass.linearithmic(),
                    True,
                    "Built-in list.sort() with lambda key; callback repetition is analysed separately; Timsort O(n log n)",
                )

            if isinstance(key_kw, ast.Name):
                key_name = key_kw.id
                rebound = _name_is_rebound_in_enclosing_functions(
                    scope_node, key_name, self.index
                )
                candidates = self.index.name_to_funcs.get(key_name, [])
                if not rebound and len(candidates) == 1:
                    callback_cost = self.computed_costs.get(candidates[0].func_id)
                    if callback_cost is not None:
                        total = ComplexityClass.dominant_of(
                            ComplexityClass.linearithmic(),
                            ComplexityClass.multiply(
                                ComplexityClass.linear(),
                                callback_cost.time_complexity,
                            ),
                        )
                        return (
                            total,
                            callback_cost.cost_model_complete,
                            f"Built-in list.sort() with key function '{key_name}': key runs once per element; total {total.big_o}",
                        )

                if (
                    not rebound
                    and key_name in BUILTIN_COST_MODEL
                    and BUILTIN_COST_MODEL[key_name] == ComplexityClass.constant()
                    and not self.index.name_to_funcs.get(key_name)
                    and self.index.resolve_origin(key_kw) == f"builtins.{key_name}"
                ):
                    return (
                        ComplexityClass.linearithmic(),
                        True,
                        f"Built-in list.sort() with constant-cost built-in key '{key_name}': O(n log n)",
                    )
                if (
                    not rebound
                    and key_name in BUILTIN_COST_MODEL
                    and BUILTIN_COST_MODEL[key_name] > ComplexityClass.constant()
                    and self.index.resolve_origin(key_kw) == f"builtins.{key_name}"
                ):
                    return (
                        ComplexityClass.unknown(
                            f"non-constant built-in key callback '{key_name}' has unknown per-row input size"
                        ),
                        False,
                        f"Built-in list.sort() key '{key_name}' is not constant-cost; callback input size is unknown",
                    )
                return (
                    ComplexityClass.unknown(f"unresolved key function '{key_name}'"),
                    False,
                    f"Built-in list.sort() has unresolved or ambiguous key callback '{key_name}'",
                )

            return (
                ComplexityClass.unknown("unresolved dynamic sort key callback"),
                False,
                "Built-in list.sort() has a dynamic key callback whose cost cannot be established",
            )

        if method_name == "clear":
            receiver = call_node.func.value if isinstance(call_node.func, ast.Attribute) else None
            if _is_fixed_size_literal(receiver) or _is_fixed_size_local(scope_node, receiver_name):
                return ComplexityClass.constant(), True, f"Container method 'clear' releases a fixed number of entries in O(1) time on fixed-size literal '{receiver_name or 'literal'}'"
            return ComplexityClass.linear(), True, f"Container method 'clear' releases every retained entry in O(n) time on built-in container '{receiver_name}'"

        if receiver_type in ("dict", "set") and method_name in ("pop", "popitem", "remove", "setdefault"):
            return ComplexityClass.constant(), True, f"{receiver_type}.{method_name}() takes average O(1) time"
        if receiver_type == "deque" and method_name in ("pop", "popleft", "append", "appendleft"):
            return ComplexityClass.constant(), True, f"deque.{method_name}() operates at an end in O(1) time"
        if receiver_type == "deque" and method_name == "insert":
            return ComplexityClass.linear(), True, "deque.insert() requires O(n) time in the worst case"

        if method_name == "pop":
            if call_node.args:
                val = self._extract_int_constant(call_node.args[0])
                if val is not None and val < 0:
                    return ComplexityClass.constant(), True, f"list.pop({val}) removes from near the end in O(1) bounded time on '{receiver_name}'"
                elif val == 0:
                    return ComplexityClass.linear(), True, f"list.pop(0) shifts elements requiring O(n) linear time on '{receiver_name}'"
                elif val is not None and val > 0:
                    return ComplexityClass.linear(), True, f"list.pop({val}) shifts elements requiring O(n) time on '{receiver_name}'"
                return ComplexityClass.linear(), True, f"list.pop(k) shifts following elements requiring O(n-k) time on '{receiver_name}'"
            return ComplexityClass.constant(), True, f"list.pop() removes last element in O(1) amortized time on '{receiver_name}'"

        if method_name == "insert":
            if call_node.args:
                idx = self._extract_int_constant(call_node.args[0])
                if idx is not None and idx < 0:
                    return ComplexityClass.constant(), True, f"list.insert({idx}, ...) shifts bounded elements near end in O(1) time on '{receiver_name}'"
                elif idx == 0:
                    return ComplexityClass.linear(), True, f"list.insert(0, ...) shifts elements requiring O(n) time on '{receiver_name}'"
                elif idx is not None and idx > 0:
                    return ComplexityClass.linear(), True, f"list.insert({idx}, ...) shifts elements in O(n) time on '{receiver_name}'"
            return ComplexityClass.linear(), True, f"list.insert() shifts subsequent elements requiring O(n) time on '{receiver_name}'"

        if method_name in ("extend", "extendleft", "copy", "remove", "count", "index", "update", "reverse"):
            return ComplexityClass.linear(), True, f"Container method '{method_name}' traverses elements in O(n) time on '{receiver_name}' (assuming standard built-in type)"

        if method_name in ("append", "add", "discard", "get", "keys", "values", "items"):
            return ComplexityClass.constant(), True, f"Container method '{method_name}' executes in O(1) amortized/average time on '{receiver_name}' (assuming standard hash/array distribution)"

        return ComplexityClass.unknown(f"unknown method '{method_name}'"), False, f"Unknown method '{method_name}' on '{receiver_name}'"

    # ------------------------------------------------------------------
    # len() receiver resolution (issue #125)
    #
    # ``len(obj)`` is a constant-time attribute read only on the built-in
    # sized types. On any other object CPython calls ``type(obj).__len__``,
    # which can perform input-proportional work, so the constant model needs
    # evidence about the receiver before it may be applied. Nothing below
    # executes, imports or instantiates the analysed source: the resolution
    # reads indexed definitions and already-composed costs only.
    # ------------------------------------------------------------------

    def _class_definitions(self) -> Dict[int, ast.ClassDef]:
        """Every ``class`` statement of the analysed module, keyed by its line.

        ``FunctionIndex`` records a method's owner only as the scope id
        ``"class:<qualname>@<line>"`` and never stores the class node, so the
        definition line is what links an indexed method back to its
        ``ast.ClassDef``. A ``class`` statement owns its own line, so the line
        identifies it uniquely within a module.
        """
        if self._class_defs_cache is None:
            definitions: Dict[int, ast.ClassDef] = {}
            module_node = self.index.module_func.node if self.index.module_func else None
            if isinstance(module_node, ast.Module):
                for node in ast.walk(module_node):
                    if isinstance(node, ast.ClassDef):
                        definitions[node.lineno] = node
            self._class_defs_cache = definitions
        return self._class_defs_cache

    def _scope_parents(self) -> Dict[int, ast.AST]:
        """Each node mapped to the scope statement that lexically contains it.

        A scope here is the module, a ``def``/``async def``, a ``lambda`` or a
        ``class`` body -- the constructs Python resolves names against. A
        ``def``/``class`` statement itself belongs to the scope it is written
        in, not to the one it opens, so the map answers "where is this class
        defined" as well as "which scopes enclose this call". Built once from
        the immutable module AST, iteratively so that deeply nested sources
        cannot exhaust the interpreter stack.
        """
        if self._scope_parent_cache is None:
            parents: Dict[int, ast.AST] = {}
            module_node = self.index.module_func.node if self.index.module_func else None
            if isinstance(module_node, ast.Module):
                stack: List[Tuple[ast.AST, ast.AST]] = [(module_node, module_node)]
                while stack:
                    node, scope = stack.pop()
                    for child in ast.iter_child_nodes(node):
                        parents[id(child)] = scope
                        if isinstance(
                            child,
                            (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef),
                        ):
                            stack.append((child, child))
                        else:
                            stack.append((child, scope))
            self._scope_parent_cache = parents
        return self._scope_parent_cache

    def _class_is_visible_from(
        self, class_def: ast.ClassDef, from_node: Optional[ast.AST]
    ) -> bool:
        """Whether ``class_def``'s name resolves to it at ``from_node``.

        A bare name is looked up in the local scope, then the enclosing
        *function* scopes, then the module -- so a class defined at module
        level is visible everywhere, and one defined inside a function is
        visible only within that function and the scopes nested in it. A class
        statement in a *class* body binds an attribute of that class and is
        never reached by a bare name from a method, so it is not accepted as
        evidence. ``from_node`` of ``None`` means the caller is asking about a
        context that is not a lexical position (a base-class list resolved for
        its own class), and no narrowing is applied.
        """
        if from_node is None:
            return True
        parents = self._scope_parents()
        defining = parents.get(id(class_def))
        if defining is None or isinstance(defining, ast.Module):
            # Either module level, or a node the module walk never reached, in
            # which case the class statement is not part of the analysed tree.
            return defining is not None
        if isinstance(defining, ast.ClassDef):
            return False
        node: Optional[ast.AST] = from_node
        for _ in range(_MAX_SCOPE_DEPTH):
            if node is defining:
                return True
            if node is None:
                return False
            node = parents.get(id(node))
        return False

    def _classes_by_name(self) -> Dict[str, List[ast.ClassDef]]:
        """Class definitions grouped by short name, ordered by definition line."""
        if self._classes_by_name_cache is None:
            grouped: Dict[str, List[ast.ClassDef]] = {}
            for node in self._class_definitions().values():
                grouped.setdefault(node.name, []).append(node)
            for nodes in grouped.values():
                nodes.sort(key=lambda n: n.lineno)
            self._classes_by_name_cache = grouped
        return self._classes_by_name_cache

    def _declared_length_methods(self) -> Dict[int, List[FunctionInfo]]:
        """Indexed ``__len__`` definitions grouped by the line of their class."""
        if self._length_methods_cache is None:
            grouped: Dict[int, List[FunctionInfo]] = {}
            for method in self.index.name_to_funcs.get("__len__", []):
                owner = method.parent_scope_id or ""
                if not owner.startswith("class:") or "@" not in owner:
                    continue
                try:
                    owner_line = int(owner.rsplit("@", 1)[1])
                except ValueError:
                    continue
                grouped.setdefault(owner_line, []).append(method)
            for methods in grouped.values():
                methods.sort(key=lambda m: m.lineno)
            self._length_methods_cache = grouped
        return self._length_methods_cache

    def _module_scope_binds_len(self) -> bool:
        """Whether module-level code binds the name ``len``.

        Walks the module's own statements, including the suites of compound
        statements, without entering nested function or class bodies -- those
        are separate scopes. Computed once per analysis.
        """
        if self._module_binds_len is None:
            self._module_binds_len = any(
                self._node_binds_name(node, "len")
                for node in iter_binding_nodes(
                    self.index.module_statements,
                    eager_annotations=self.index.eager_annotations,
                )
                if not (isinstance(node, ast.AnnAssign) and node.value is None)
            )
        return self._module_binds_len

    def _module_namespace_uncertain(self) -> bool:
        """Whether module-level code leaves name bindings undetermined.

        ``RecursionAnalyzer._collect_shadowed_builtins_and_sys`` owns the
        definition of namespace uncertainty (a star import, ``globals()`` /
        ``locals()``, a mutated ``builtins``), so the answer is taken from it
        rather than restated here. The helper needs a function node, so one
        indexed function serves as the reference and only the uncertainty flag
        is read; the call is made once per analysis. A reference function whose
        own body is opaque makes the answer conservative for every scope,
        which only loses precision.
        """
        if self._module_uncertain is None:
            module_node = self.index.module_func.node if self.index.module_func else None
            reference = next(
                (
                    info
                    for info in self.index.functions.values()
                    if isinstance(info.node, (ast.FunctionDef, ast.AsyncFunctionDef))
                ),
                None,
            )
            if reference is None or not isinstance(module_node, ast.Module):
                self._module_uncertain = False
            else:
                self._module_uncertain = (
                    self.recursion_analyzer._collect_shadowed_builtins_and_sys(
                        reference.node, module_node
                    )[4]
                )
        return self._module_uncertain

    def _scope_shadowed_builtins(self, scope_id: str) -> Tuple[Set[str], bool]:
        """Built-in names the source rebinds for ``scope_id``, and namespace uncertainty.

        The per-function part reuses
        ``RecursionAnalyzer._collect_shadowed_builtins_and_sys``, the existing
        model for this question: it covers a function's parameters and its own
        body (local imports, assignments, ``with`` targets, ``match``
        captures, ...) under strict lexical scoping. It is called without a
        module node so that the module-level scan it would otherwise repeat for
        every scope runs once, in ``_module_scope_binds_len``.

        The helper inspects a single function, so the lexical ancestors of
        ``scope_id`` are inspected as well -- a name bound by an enclosing
        ``def`` is visible inside the nested one, while sibling and nested
        scopes stay isolated.
        """
        cached = self._shadowed_builtins_cache.get(scope_id)
        if cached is not None:
            return cached

        shadowed: Set[str] = {"len"} if self._module_scope_binds_len() else set()
        uncertain = self._module_namespace_uncertain()

        visited: Set[str] = set()
        current: Optional[str] = scope_id
        while current is not None and current not in visited:
            visited.add(current)
            info = self.index.functions.get(current)
            if info is None or not isinstance(info.node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                break
            names, _sys_aliases, _streams, _redirected, scope_uncertain = (
                self.recursion_analyzer._collect_shadowed_builtins_and_sys(info.node, None)
            )
            shadowed |= names
            uncertain = uncertain or scope_uncertain
            current = info.parent_scope_id

        if scope_id == "<module>" and "len" in self.index.name_origins:
            # Module-level code shares its namespace with every rebinding the
            # module performs, including ones made inside functions it calls,
            # so any source binding of the name counts here.
            shadowed.add("len")

        result = (shadowed, uncertain)
        self._shadowed_builtins_cache[scope_id] = result
        return result

    def _source_may_hide_bindings(self) -> bool:
        """Whether the source contains any construct that can hide a name binding.

        A conservative superset of what
        ``RecursionAnalyzer._collect_shadowed_builtins_and_sys`` treats as
        namespace uncertainty: a star import, or any mention of ``globals``,
        ``locals``, ``setattr``, ``delattr``, ``builtins`` or ``__builtins__``.
        Used only as a pre-filter -- when it finds nothing, that helper cannot
        report uncertainty either, so the per-scope walk can be skipped.
        """
        if self._namespace_opaque is None:
            opaque = False
            module_node = self.index.module_func.node if self.index.module_func else None
            if not isinstance(module_node, ast.Module):
                opaque = True
            else:
                for node in ast.walk(module_node):
                    if isinstance(node, ast.ImportFrom):
                        if any(alias.name == "*" for alias in node.names):
                            opaque = True
                            break
                    elif isinstance(node, ast.Name) and node.id in _NAMESPACE_OPAQUE_NAMES:
                        opaque = True
                        break
            self._namespace_opaque = opaque
        return self._namespace_opaque

    def _builtin_len_is_rebound(self, scope_id: str) -> Tuple[bool, str]:
        """Whether the name ``len`` may not be the Python built-in in ``scope_id``.

        ``FunctionIndex.name_origins`` records every name the source binds, in
        any scope and by any binding form, so a source that never binds ``len``
        and contains nothing that can hide a binding leaves the built-in in
        place. That check is a dictionary lookup, which keeps the per-call-site
        cost constant; the precise per-scope walk runs only for the sources
        where it can change the answer.
        """
        if "len" not in self.index.name_origins and not self._source_may_hide_bindings():
            return False, ""

        shadowed, uncertain = self._scope_shadowed_builtins(scope_id)
        # Namespace uncertainty is reported first: the helper marks every
        # tracked built-in as shadowed when it cannot see the namespace, so the
        # broader cause is the accurate explanation.
        if uncertain:
            return (
                True,
                "a wildcard import or a mutation of the built-ins namespace leaves the "
                "binding of 'len' undetermined",
            )
        if "len" in shadowed:
            return True, "the analysed source binds the name 'len' in this scope"
        return False, ""

    def _name_is_rebound_outside(self, name: str, definition: Optional[ast.AST]) -> bool:
        """Whether the source binds ``name`` anywhere other than ``definition``.

        A built-in type name (``list``) or a class name that the source also
        assigns, imports, redefines or takes as a parameter no longer provably
        refers to the definition it would otherwise identify. ``definition`` is
        the one binding that is expected (the class statement under
        consideration); pass ``None`` for a built-in name, which the source is
        not expected to bind at all.
        """
        cache_key = (name, id(definition) if definition is not None else 0)
        cached = self._rebound_name_cache.get(cache_key)
        if cached is not None:
            return cached

        module_node = self.index.module_func.node if self.index.module_func else None
        if not isinstance(module_node, ast.Module):
            return True

        rebound = any(
            node is not definition and self._node_binds_name(node, name)
            for node in ast.walk(module_node)
        )
        self._rebound_name_cache[cache_key] = rebound
        return rebound

    @staticmethod
    def _node_binds_name(node: ast.AST, name: str) -> bool:
        """Whether ``node`` is a construct that binds ``name``.

        Statement-level binding forms come from ``bound_names``, the shared
        inventory introduced for the shadowing analysis (issue #119). It
        deliberately omits ``def``/``class`` names and parameters, because
        FunctionIndex tracks callables separately; both matter when asking
        whether a name still refers to one particular definition, so they are
        added here.
        """
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return node.name == name
        if isinstance(node, ast.arg):
            return node.arg == name
        return name in bound_names(node)

    def _unique_source_class(
        self, name: str, from_node: Optional[ast.AST] = None
    ) -> Tuple[Optional[ast.ClassDef], str]:
        """The single class this source defines under ``name``, and why not when absent.

        A name identifies a class only when it names exactly one ``class``
        statement, that statement is lexically visible from ``from_node``, the
        source does not also bind the name elsewhere, and creating the class
        does not run code this analysis cannot model (custom metaclass,
        unverified class decorator, ``__init_subclass__`` hook), any of which
        can change what the name ends up referring to.

        ``from_node`` is the expression the name was read from. Without it a
        class defined inside an unrelated function would answer for a name
        that, at the reading position, resolves to something else entirely.
        """
        candidates = self._classes_by_name().get(name, [])
        if not candidates:
            return None, f"'{name}' does not name a class defined in this source"
        if len(candidates) > 1:
            return None, f"'{name}' names more than one class in this source"
        class_def = candidates[0]
        if not self._class_is_visible_from(class_def, from_node):
            return None, (
                f"the class '{name}' is defined in a scope that does not enclose this "
                "expression, so the name does not refer to it here"
            )
        if self._name_is_rebound_outside(name, class_def):
            return None, (
                f"the source binds the name '{name}' outside its class statement, so it does "
                "not provably refer to that class"
            )
        effects = self.index.class_definition_effects(class_def)
        if effects:
            return None, (
                f"creating class '{name}' runs code that is not modelled ({effects[0][1]}), so "
                "the object the name produces is not established"
            )
        return class_def, f"class '{name}'"

    def _class_body_binds(
        self, class_def: ast.ClassDef, name: str
    ) -> Optional[str]:
        """``"binds"``/``"removes"`` when the class body binds ``name`` other than by ``def``.

        Any class-body statement that binds the name replaces or removes what
        attribute lookup on the class would reach. The binding inventory is
        ``bound_names`` over ``iter_binding_nodes``, shared with the shadowing
        analysis (issue #119), so assignment (plain, augmented,
        destructuring), assignment expressions, ``for``/``with`` targets,
        ``except`` captures, ``match`` captures, imports and ``del`` are all
        covered. A bare annotation (``name: int``) is excluded: at class scope
        it only records an entry in ``__annotations__`` and binds nothing.
        ``def``/``class`` statements are not in the inventory, which is what
        makes this a test for *non-method* bindings. Returns ``None`` when the
        body contains no such binding.
        """
        for node in iter_binding_nodes(
            class_def.body, eager_annotations=self.index.eager_annotations
        ):
            if isinstance(node, ast.AnnAssign) and node.value is None:
                continue
            if name not in bound_names(node):
                continue
            return "removes" if isinstance(node, ast.Delete) else "binds"
        return None

    def _class_body_binds_length(self, class_def: ast.ClassDef) -> Optional[str]:
        """Why a class body's own ``__len__`` binding cannot be used, if it does bind one."""
        verb = self._class_body_binds(class_def, "__len__")
        if verb is None:
            return None
        return (
            f"class '{class_def.name}' {verb} __len__ outside a plain method "
            "definition, so the object the built-in would call is not established"
        )

    def _alias_bindings(
        self, module_node: ast.Module
    ) -> Tuple[Dict[Tuple[int, str], Set[str]], Dict[Tuple[int, str], List[ast.AST]]]:
        """Per-scope bindings of every name, split by whether the value is a bare name.

        Keys are ``(id(scope), name)``. The first map holds the names a name
        was assigned from -- the edges the alias walk follows. The second
        holds every other right-hand side, which carries no alias edge but is
        still evidence about what the name holds: a constructor call makes it
        an instance, a call to something unknown makes it anything at all.

        Keying by scope is what keeps a local ``Helper = Container`` in one
        function from answering for an unrelated ``Helper`` in another. A
        ``global``/``nonlocal`` declaration re-targets the binding to the
        scope that owns the name, so the declaration's scope is recorded
        instead of the writing one.
        """
        parents = self._scope_parents()
        names: Dict[Tuple[int, str], Set[str]] = {}
        others: Dict[Tuple[int, str], List[ast.AST]] = {}

        def owning_scope(node: ast.AST, name: str) -> ast.AST:
            scope = parents.get(id(node), module_node)
            for _ in range(_MAX_SCOPE_DEPTH):
                if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    return scope
                declared = self._scope_name_declarations(scope)
                if name in declared["global"]:
                    return module_node
                if name in declared["nonlocal"]:
                    outer = parents.get(id(scope))
                    while outer is not None and not isinstance(
                        outer, (ast.FunctionDef, ast.AsyncFunctionDef)
                    ):
                        outer = parents.get(id(outer))
                    return outer if outer is not None else module_node
                return scope
            return scope

        def link(target: ast.AST, value: ast.AST, site: ast.AST) -> None:
            if isinstance(target, ast.Name):
                key = (id(owning_scope(site, target.id)), target.id)
                if isinstance(value, ast.Name):
                    names.setdefault(key, set()).add(value.id)
                else:
                    others.setdefault(key, []).append(value)
                return
            # ``a, b = first, second`` binds element-wise when both sides are
            # displays of the same length; anything else carries no per-name
            # evidence.
            if isinstance(target, (ast.Tuple, ast.List)) and isinstance(
                value, (ast.Tuple, ast.List)
            ):
                if len(target.elts) == len(value.elts) and not any(
                    isinstance(elt, ast.Starred) for elt in target.elts + value.elts
                ):
                    for sub_target, sub_value in zip(target.elts, value.elts):
                        link(sub_target, sub_value, site)

        for node in ast.walk(module_node):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    link(target, node.value, node)
            elif isinstance(node, ast.AnnAssign):
                # ``AugAssign`` is deliberately absent: ``a += b`` is
                # ``a = a + b``, which does not make ``a`` refer to ``b``.
                if node.value is not None:
                    link(node.target, node.value, node)
            elif isinstance(node, ast.NamedExpr):
                link(node.target, node.value, node)
        return names, others

    def _scope_name_declarations(self, scope: ast.AST) -> Dict[str, Set[str]]:
        """``global`` and ``nonlocal`` names declared directly in ``scope``."""
        cached = self._scope_declarations_cache.get(id(scope))
        if cached is not None:
            return cached
        declared: Dict[str, Set[str]] = {"global": set(), "nonlocal": set()}
        body = getattr(scope, "body", None)
        if isinstance(body, list):
            for node in iter_scope_nodes(body):
                if isinstance(node, ast.Global):
                    declared["global"].update(node.names)
                elif isinstance(node, ast.Nonlocal):
                    declared["nonlocal"].update(node.names)
        self._scope_declarations_cache[id(scope)] = declared
        return declared

    def _instance_binding_evidence(
        self, scope: ast.AST, name: str, others: Dict[Tuple[int, str], List[ast.AST]]
    ) -> str:
        """Whether ``name`` in ``scope`` provably holds an instance.

        Returns ``"instance"``, ``"class"`` or ``"unknown"``. Setting an
        attribute on an instance writes the instance's own ``__dict__`` and
        never changes what ``type(obj).__len__`` reaches, so a rebinding on a
        proven instance is not a class mutation at all. The evidence is
        structural, never the spelling of the name: a parameter called
        ``self`` in a plain function proves nothing, while the first
        positional parameter of a method is the bound receiver whatever it is
        called.
        """
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            info = self.index.functions.get(self._scope_id_of(scope))
            if info is not None and info.positional_parameters:
                if info.positional_parameters[0] == name:
                    owner = info.parent_scope_id or ""
                    if owner.startswith("class:"):
                        if info.func_type == "class_method":
                            # ``cls`` is the class itself, so a rebinding on
                            # it does change dispatch.
                            return "class"
                        if info.func_type != "static_method":
                            # The bound receiver of anything else a class body
                            # defines -- method, async method, property,
                            # generator -- is an instance. Keyed on ownership
                            # rather than ``func_type == "method"`` so that an
                            # async method is not mistaken for a plain
                            # function, and never on the parameter's name.
                            return "instance"
            annotation = _receiver_annotation(scope, name)
            if annotation is not None:
                inferred = LocalTypeInference.infer_annotation_type(annotation)
                if inferred in SIZED_BUILTIN_TYPES:
                    return "instance"
                if isinstance(annotation, ast.Name) and self._classes_by_name().get(
                    annotation.id
                ):
                    return "instance"

        bindings = others.get((id(scope), name), [])
        if not bindings:
            return "unknown"
        for value in bindings:
            if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)):
                return "unknown"
            callee = value.func.id
            if callee in SIZED_BUILTIN_TYPES:
                continue
            if self._classes_by_name().get(callee):
                continue
            return "unknown"
        return "instance"

    def _scope_id_of(self, scope: ast.AST) -> str:
        """The ``FunctionIndex`` id of a function scope.

        Built once as a reverse map keyed by node identity; scanning the index
        per lookup would be linear in the file's function count on every step
        of the alias walk.
        """
        if self._func_id_by_node is None:
            self._func_id_by_node = {
                id(info.node): func_id
                for func_id, info in self.index.functions.items()
                if info.node is not None
            }
        return self._func_id_by_node.get(id(scope), "")

    def _mutation_disposition(
        self, target: ast.Name, mutation_site: ast.AST
    ) -> Tuple[str, Set[str]]:
        """What a ``__len__`` rebinding on ``target`` can be attributed to.

        ``("classes", names)`` when the alias chain reaches classes this
        source defines, ``("instance", set())`` when every name it reaches
        provably holds an instance, and ``("unknown", set())`` when it reaches
        something this analysis cannot place -- a call result, an attribute
        path, or a name never bound here -- any of which could be a class.
        """
        module_node = self.index.module_func.node if self.index.module_func else None
        if not isinstance(module_node, ast.Module):
            return "unknown", set()
        names, others = self._alias_bindings_cached(module_node)
        parents = self._scope_parents()

        def lookup(start: ast.AST, name: str) -> ast.AST:
            """The scope a name read at ``start`` is bound in, module last."""
            scope: Optional[ast.AST] = start
            for _ in range(_MAX_SCOPE_DEPTH):
                if scope is None:
                    return module_node
                if (id(scope), name) in names or (id(scope), name) in others:
                    return scope
                if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    info = self.index.functions.get(self._scope_id_of(scope))
                    if info is not None and name in info.positional_parameters:
                        return scope
                if isinstance(scope, ast.Module):
                    return scope
                scope = parents.get(id(scope))
            return module_node

        origin = parents.get(id(mutation_site), module_node)
        seen: Set[Tuple[int, str]] = set()
        reached: Set[str] = set()
        frontier = [(lookup(origin, target.id), target.id)]
        while frontier:
            scope, name = frontier.pop()
            key = (id(scope), name)
            if key in seen:
                continue
            if len(seen) >= _MAX_ALIAS_NAMES:
                return "unknown", set()
            seen.add(key)
            reached.add(name)
            for source in names.get(key, ()):
                frontier.append((lookup(scope, source), source))

        class_names = {n for n in reached if self._classes_by_name().get(n)}
        if class_names:
            return "classes", class_names

        dispositions = set()
        for scope_key in seen:
            scope = self._scope_by_id.get(scope_key[0], module_node)
            dispositions.add(
                self._instance_binding_evidence(scope, scope_key[1], others)
            )
        if "class" in dispositions:
            # A classmethod receiver is the class; without knowing which one,
            # no class keeps its claim.
            return "unknown", set()
        if dispositions == {"instance"}:
            return "instance", set()
        return "unknown", set()

    def _alias_bindings_cached(
        self, module_node: ast.Module
    ) -> Tuple[Dict[Tuple[int, str], Set[str]], Dict[Tuple[int, str], List[ast.AST]]]:
        if self._alias_bindings_cache is None:
            self._alias_bindings_cache = self._alias_bindings(module_node)
            self._scope_by_id = {
                id(scope): scope
                for scope in [module_node]
                + [
                    node
                    for node in ast.walk(module_node)
                    if isinstance(
                        node,
                        (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef),
                    )
                ]
            }
        return self._alias_bindings_cache

    def _length_attribute_mutations(self) -> Tuple[Set[str], bool]:
        """Classes whose ``__len__`` the source rebinds, and whether any rebinding is opaque.

        ``Container.__len__ = f``, ``del Container.__len__`` and the
        ``setattr``/``delattr`` equivalents change what ``type(obj).__len__``
        reaches, and a class body cannot contain them under that spelling, so
        they are invisible to ``_class_body_binds_length``. Collected once per
        module.

        Every rebinding whose target is a name is classified by
        ``_mutation_disposition``: the classes its alias chain reaches, a
        proven instance (whose ``__dict__`` the write lands in, leaving
        dispatch untouched), or something unplaceable. The first element of
        the result holds the class names; the second is set when any
        rebinding is unplaceable -- a target that is not a name at all, a
        computed ``setattr`` attribute, a name reached through a call result
        or attribute path, or an alias chain past its cap -- in which case no
        source class can be trusted to dispatch to the method its body
        defines.
        """
        if self._length_mutation_cache is None:
            direct: Set[str] = set()
            opaque = False
            module_node = self.index.module_func.node if self.index.module_func else None
            if not isinstance(module_node, ast.Module):
                opaque = True
            else:
                def record(target: ast.AST, site: ast.AST) -> None:
                    nonlocal opaque
                    if not isinstance(target, ast.Name):
                        opaque = True
                        return
                    kind, class_names = self._mutation_disposition(target, site)
                    if kind == "classes":
                        direct.update(class_names)
                    elif kind == "unknown":
                        opaque = True

                for node in ast.walk(module_node):
                    if (
                        isinstance(node, ast.Attribute)
                        and node.attr == "__len__"
                        and isinstance(node.ctx, (ast.Store, ast.Del))
                    ):
                        record(node.value, node)
                    elif (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id in ("setattr", "delattr")
                        and len(node.args) >= 2
                    ):
                        attribute = node.args[1]
                        if isinstance(attribute, ast.Constant) and isinstance(
                            attribute.value, str
                        ):
                            if attribute.value == "__len__":
                                record(node.args[0], node)
                        else:
                            opaque = True
            self._length_mutation_cache = (direct, opaque)
        return self._length_mutation_cache

    def _length_mutated_outside_body(self, class_def: ast.ClassDef) -> Optional[str]:
        """Why a class-level ``__len__`` rebinding outside the body leaves dispatch unresolved."""
        direct, opaque = self._length_attribute_mutations()
        if opaque:
            return (
                "the source rebinds a __len__ attribute through an expression this analysis "
                f"cannot attribute to a class, so the method len() reaches on '{class_def.name}' "
                "is not established"
            )
        if class_def.name in direct:
            return (
                f"the source rebinds '{class_def.name}.__len__' outside the class body, so the "
                "method len() reaches is not the one its body defines"
            )
        return None

    def _length_method_of_class(
        self, class_def: ast.ClassDef
    ) -> Tuple[Optional[FunctionInfo], str, bool]:
        """``class_def``'s own ``__len__``, why not when absent, and whether one is bound.

        Returns ``(method, reason, binds_name)``. The third element separates
        the two reasons a class can fail to yield a usable method: ``False``
        means the class body defines no ``__len__`` at all, so a base class
        may legitimately supply one; ``True`` means a binding *is* present but
        cannot be used, in which case no inherited method may be substituted
        for it -- that binding is what ``len()`` would reach.

        ``len(obj)`` dispatches through ``type(obj).__len__``, so only a
        ``def`` in the class body counts: an instance attribute assigned in
        ``__init__`` is never consulted by the built-in. A class-body
        assignment, deletion or import of the name can rebind it to an
        arbitrary object, a decorator wraps or replaces the function, a
        conditional definition depends on control flow, and a
        ``property``/``staticmethod``/generator ``__len__`` is not an ordinary
        method -- each of those shapes is left unresolved instead of guessed.
        """
        rebinding = self._class_body_binds_length(class_def)
        if rebinding is not None:
            return None, rebinding, True

        mutated = self._length_mutated_outside_body(class_def)
        if mutated is not None:
            # A rebinding after the class statement is what the built-in
            # reaches, so an inherited method must not stand in for it either.
            return None, mutated, True

        methods = self._declared_length_methods().get(class_def.lineno, [])
        if not methods:
            return None, f"class '{class_def.name}' defines no __len__ method", False
        if len(methods) > 1:
            return None, f"class '{class_def.name}' defines __len__ more than once", True
        method = methods[0]
        if method.is_conditional:
            return None, (
                f"'{class_def.name}.__len__' is defined conditionally, so whether it is bound "
                "depends on control flow"
            ), True
        if method.decorators or method.has_unknown_decorator:
            return None, (
                f"'{class_def.name}.__len__' is wrapped by decorator(s) "
                f"{', '.join(method.decorators) or 'of unknown origin'}, which change what the "
                "built-in calls"
            ), True
        if method.func_type != "method":
            return None, (
                f"'{class_def.name}.__len__' is a {method.func_type.replace('_', ' ')} rather "
                "than an ordinary method, so len() does not call it directly"
            ), True
        return method, f"'{class_def.name}.__len__'", True

    def _resolve_length_method(
        self,
        class_def: ast.ClassDef,
        depth: int = 0,
        visited: Optional[Set[int]] = None,
    ) -> Tuple[Optional[FunctionInfo], str, bool]:
        """``__len__`` used for instances of ``class_def``, how it was found, and whether
        anything in its chain binds the name.

        Python resolves a special method on the type's MRO, so a class that
        defines ``__len__`` itself always wins over anything it inherits.
        Otherwise the search continues into base classes, but only while every
        base is a class this source defines: an imported, aliased or computed
        base may contribute a ``__len__`` that is not visible here.

        The third element carries the absent/present distinction up through
        the recursion. A base whose *own* body defines nothing but which
        inherits an unusable binding from further up still contributes that
        binding to the lookup order, so it must not be mistaken for a base
        that has no ``__len__`` at all.
        """
        own, own_reason, own_binds = self._length_method_of_class(class_def)
        if own is not None:
            return own, own_reason, True
        if own_binds:
            # A binding is present but unusable. It is what len() would reach,
            # so an inherited method must not be substituted for it.
            return None, own_reason, True

        visited = visited if visited is not None else set()
        if id(class_def) in visited or depth >= _MAX_RECEIVER_DEPTH:
            return (
                None,
                f"the base class chain of '{class_def.name}' cannot be resolved statically",
                True,
            )
        visited.add(id(class_def))

        if not class_def.bases:
            return None, own_reason, False

        inherited: List[FunctionInfo] = []
        for base in class_def.bases:
            if not isinstance(base, ast.Name):
                return None, (
                    f"a base class of '{class_def.name}' is not a plain name, so its "
                    "__len__ cannot be resolved statically"
                ), True
            base_class, base_reason = self._unique_source_class(base.id, class_def)
            if base_class is None:
                return None, (
                    f"an inherited __len__ cannot be ruled out for '{class_def.name}': "
                    f"{base_reason}"
                ), True
            found, found_reason, base_binds = self._resolve_length_method(
                base_class, depth + 1, visited
            )
            if found is not None:
                inherited.append(found)
                continue
            if base_binds:
                # This base, or something it inherits from, contributes an
                # unusable __len__ to the lookup order, so which definition
                # wins is not established.
                return None, (
                    f"base class '{base_class.name}' of '{class_def.name}' contributes a "
                    f"__len__ that cannot be resolved ({found_reason}), so the inherited "
                    "dispatch target is not established"
                ), True

        if len(inherited) == 1:
            return (
                inherited[0],
                f"'{inherited[0].qualified_name}' inherited by '{class_def.name}'",
                True,
            )
        if not inherited:
            return (
                None,
                f"neither class '{class_def.name}' nor its base classes define __len__",
                False,
            )
        return None, (
            f"class '{class_def.name}' inherits more than one __len__ definition, so the "
            "dispatch target is ambiguous"
        ), True

    def _subclass_binds_length(self, class_def: ast.ClassDef) -> bool:
        """Whether a source subclass of ``class_def`` binds ``__len__`` in its own body.

        An annotation names a declared type and the value may be an instance
        of any subclass, so a subclass that binds ``__len__`` at all makes the
        dispatch target of an annotation-based receiver ambiguous. A binding
        that cannot be used counts: it still displaces the annotated class's
        method, so the parent's cost is not what ``len()`` would run. A
        subclass that defines no ``__len__`` genuinely inherits the annotated
        class's method and changes nothing.
        """
        for other in sorted(self._class_definitions().values(), key=lambda c: c.lineno):
            if other is class_def:
                continue
            method, _, binds = self._length_method_of_class(other)
            if method is None and not binds:
                continue
            if self._derives_from(other, class_def):
                return True
        return False

    def _derives_from(
        self,
        class_def: ast.ClassDef,
        ancestor: Union[ast.ClassDef, str],
        depth: int = 0,
        visited: Optional[Set[int]] = None,
    ) -> bool:
        """Whether ``class_def`` derives from ``ancestor`` through source base classes.

        ``ancestor`` is either a class definition from this source or the bare
        name of a type the source does not define, such as a built-in that a
        class in this source subclasses.
        """
        if depth >= _MAX_RECEIVER_DEPTH:
            return False
        visited = visited if visited is not None else set()
        if id(class_def) in visited:
            return False
        visited.add(id(class_def))
        for base in class_def.bases:
            if not isinstance(base, ast.Name):
                continue
            if isinstance(ancestor, str) and base.id == ancestor:
                return True
            base_class, _ = self._unique_source_class(base.id, class_def)
            if base_class is None:
                continue
            if base_class is ancestor or self._derives_from(
                base_class, ancestor, depth + 1, visited
            ):
                return True
        return False

    def _length_method_cost(self, method: FunctionInfo) -> Optional[FunctionCost]:
        """The composed cost of a ``__len__`` method, when it can be read safely.

        ``len(obj)`` is not a call-graph edge, so the SCC holding ``__len__``
        is not guaranteed to be composed before the scope that calls ``len()``:
        with the class defined after the caller it would still be pending. The
        method is therefore composed here on demand, but only once every
        function it reaches is already composed -- otherwise its own call sites
        would resolve against an incomplete cost table and the answer would
        depend on the order classes and functions appear in the source. The
        result is kept out of ``computed_costs`` so the public cost table keeps
        its call-graph ordering and is still produced by ``compose_all``. The
        pending guard stops a ``__len__`` that itself calls ``len()`` on its
        own class from recursing.
        """
        composed = self.computed_costs.get(method.func_id)
        if composed is not None:
            return composed
        if method.func_id in self._length_method_costs:
            return self._length_method_costs[method.func_id]
        if method.func_id in self._length_cost_pending:
            return None

        dependencies = self.call_graph.get_reachable_from(method.func_id) - {method.func_id}
        if any(dependency not in self.computed_costs for dependency in dependencies):
            return None

        self._length_cost_pending.add(method.func_id)
        try:
            self._compute_single_function(method.func_id)
            cost = self.computed_costs.pop(method.func_id, None)
        finally:
            self._length_cost_pending.discard(method.func_id)

        self._length_method_costs[method.func_id] = cost
        return cost

    @staticmethod
    def _builtin_receiver(
        type_name: str, basis: str, *, assumed: bool = False
    ) -> LengthReceiver:
        """Built-in receiver evidence from the expression form.

        A display, literal, comprehension, formatted string or ``*args`` /
        ``**kwargs`` parameter builds an object of exactly that built-in type,
        so rebinding the type's *name* elsewhere is irrelevant (``[1, 2]`` is a
        list even after ``list = None``). Pass ``assumed=True`` for a form the
        syntax does not guarantee, such as a sequence operation whose operand
        may dispatch to user code.
        """
        return LengthReceiver("builtin", type_name, basis, assumed=assumed)

    def _named_builtin_receiver(
        self, type_name: str, basis: str, *, assumed: bool = False
    ) -> LengthReceiver:
        """Built-in receiver evidence that depends on a name meaning the built-in.

        A constructor call or an annotation only establishes the type while the
        name provably refers to the built-in; the source rebinding it removes
        that evidence.
        """
        if self._name_is_rebound_outside(type_name, None):
            return LengthReceiver.unknown(
                f"the analysed source binds the name '{type_name}', so it does not provably "
                "refer to the built-in type"
            )
        return LengthReceiver("builtin", type_name, basis, assumed=assumed)

    def _builtin_annotation_is_ambiguous(self, type_name: str) -> bool:
        """Whether this source subclasses ``type_name`` and overrides ``__len__``.

        An annotation declares a type and an instance of any subclass
        satisfies it. When the analysed source itself defines such a subclass
        with its own ``__len__``, the dispatch target of an annotated receiver
        is ambiguous, so the constant model must not be applied.
        """
        for class_def in sorted(self._class_definitions().values(), key=lambda c: c.lineno):
            method, _, binds = self._length_method_of_class(class_def)
            if method is None and not binds:
                continue
            if self._derives_from(class_def, type_name):
                return True
        return False

    def _class_receiver(
        self,
        name: str,
        basis: str,
        *,
        assumed: bool = False,
        from_node: Optional[ast.AST] = None,
    ) -> LengthReceiver:
        """Receiver evidence for a class this source defines under ``name``.

        ``from_node`` is where the name was read, so that a class defined in a
        scope that does not enclose it is not accepted as evidence.
        """
        class_def, reason = self._unique_source_class(name, from_node)
        if class_def is None:
            return LengthReceiver.unknown(reason)
        return LengthReceiver("class", class_def, basis, assumed=assumed)

    def _resolve_length_receiver(
        self,
        scope_id: str,
        node: Optional[ast.AST],
        depth: int = 0,
        local_receivers: Optional[Dict[str, LengthReceiver]] = None,
        *,
        strict_string_conversion: bool = False,
    ) -> LengthReceiver:
        """Static evidence about the object the expression ``node`` produces.

        ``local_receivers`` carries the evidence of an inner scope the
        expression is written in (a lambda body), whose names ``scope_id``
        does not describe. It applies to this expression only: a binding found
        in ``scope_id`` is resolved in that scope, where those names mean
        something else.
        """
        if node is None:
            return LengthReceiver.unknown("the call has no argument expression to inspect")
        if depth > _MAX_RECEIVER_DEPTH:
            return LengthReceiver.unknown("the chain of local aliases is too long to follow")

        # A display or literal constructs an exact built-in object.
        if isinstance(node, (ast.List, ast.ListComp)):
            return self._builtin_receiver("list", "list literal or comprehension")
        if isinstance(node, ast.Tuple):
            return self._builtin_receiver("tuple", "tuple literal")
        if isinstance(node, (ast.Dict, ast.DictComp)):
            return self._builtin_receiver("dict", "dict literal or comprehension")
        if isinstance(node, (ast.Set, ast.SetComp)):
            return self._builtin_receiver("set", "set literal or comprehension")
        if isinstance(node, ast.JoinedStr):
            return self._builtin_receiver("str", "formatted string literal")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                return self._builtin_receiver("str", "string literal")
            if isinstance(node.value, bytes):
                return self._builtin_receiver("bytes", "bytes literal")
            return LengthReceiver.unknown("a constant of a type that has no length")
        if isinstance(node, ast.BinOp):
            return self._resolve_operated_receiver(
                scope_id, node, depth, local_receivers,
                strict_string_conversion=strict_string_conversion,
            )
        if isinstance(node, ast.Call):
            return self._resolve_constructed_receiver(
                scope_id, node, local_receivers, strict_string_conversion=strict_string_conversion
            )
        if isinstance(node, ast.Name):
            if local_receivers is not None and node.id in local_receivers:
                return local_receivers[node.id]
            return self._resolve_named_receiver(
                scope_id, node.id, depth, strict_string_conversion=strict_string_conversion
            )
        # Attribute reads, subscripts, arithmetic, conditional expressions and
        # awaited values carry no type evidence this analysis can establish.
        return LengthReceiver.unknown(
            f"the expression '{self._unparse(node)}' carries no static type evidence"
        )

    def _resolve_operated_receiver(
        self,
        scope_id: str,
        node: ast.BinOp,
        depth: int,
        local_receivers: Optional[Dict[str, LengthReceiver]] = None,
        *,
        strict_string_conversion: bool = False,
    ) -> LengthReceiver:
        """Receiver evidence for a binary expression over built-in sequences.

        ``[0] * n`` and ``"-" * width`` build an exact built-in sequence of the
        repeated operand's type, concatenating two values of the same proven
        built-in sequence type keeps that type, and ``%`` formatting on a
        proven ``str``/``bytes`` returns the same type. Those are the shapes
        the project already models as exact built-in allocations (see
        ``RecursionAnalyzer._evaluate_allocation_node``). Every other operand
        pair stays unproven, because ``__mul__`` and ``__add__`` can be
        overloaded to return an object of any type.
        """
        sequence_types = ("list", "tuple", "str", "bytes")

        if isinstance(node.op, ast.Mult):
            for repeated, count in ((node.left, node.right), (node.right, node.left)):
                sequence = self._resolve_length_receiver(
                    scope_id, repeated, depth + 1, local_receivers,
                    strict_string_conversion=strict_string_conversion,
                )
                if sequence.kind != "builtin" or sequence.detail not in sequence_types:
                    continue
                # Sequence repetition needs an integer count, so a second
                # sequence operand means this is not a repetition at all.
                if isinstance(count, (ast.List, ast.Tuple, ast.Dict, ast.Set, ast.JoinedStr)):
                    continue
                # The count operand is modelled as an integer, which is what
                # the project already assumes for ``[0] * n`` allocations. A
                # count that is positively identified as an object of a class
                # defined here is not: its ``__rmul__`` decides the result
                # type, so the repetition establishes nothing.
                counter = self._resolve_length_receiver(
                    scope_id, count, depth + 1, local_receivers,
                    strict_string_conversion=strict_string_conversion,
                )
                if counter.kind == "class":
                    return LengthReceiver.unknown(
                        f"the repetition count in '{self._unparse(node)}' is an instance of "
                        f"'{counter.detail.name}', whose __rmul__ decides the resulting type"
                    )
                return self._builtin_receiver(
                    sequence.detail,
                    f"built-in '{sequence.detail}' repetition by a count modelled as an integer",
                    assumed=True,
                )
            return LengthReceiver.unknown(
                f"neither operand of '{self._unparse(node)}' is a proven built-in sequence"
            )

        if isinstance(node.op, ast.Add):
            left = self._resolve_length_receiver(
                scope_id, node.left, depth + 1, local_receivers,
                strict_string_conversion=strict_string_conversion,
            )
            right = self._resolve_length_receiver(
                scope_id, node.right, depth + 1, local_receivers,
                strict_string_conversion=strict_string_conversion,
            )
            if (
                left.kind == "builtin"
                and left.detail in sequence_types
                and left.agrees_with(right)
            ):
                return self._builtin_receiver(
                    left.detail,
                    f"built-in '{left.detail}' concatenation",
                    assumed=True,
                )
            return LengthReceiver.unknown(
                f"the operands of '{self._unparse(node)}' are not both the same proven "
                "built-in sequence type"
            )

        if isinstance(node.op, ast.Mod):
            left = self._resolve_length_receiver(
                scope_id, node.left, depth + 1, local_receivers,
                strict_string_conversion=strict_string_conversion,
            )
            if left.kind == "builtin" and left.detail in ("str", "bytes"):
                return self._builtin_receiver(
                    left.detail,
                    f"'{left.detail}' percent formatting",
                    assumed=True,
                )

        return LengthReceiver.unknown(
            f"the expression '{self._unparse(node)}' carries no static type evidence"
        )

    def _resolve_constructed_receiver(
        self,
        scope_id: str,
        call: ast.Call,
        local_receivers: Optional[Dict[str, LengthReceiver]] = None,
        *,
        strict_string_conversion: bool = False,
    ) -> LengthReceiver:
        """Receiver evidence for the result of a call expression."""
        if not isinstance(call.func, ast.Name):
            return LengthReceiver.unknown(
                f"the result of '{self._unparse(call)}' has no statically known type"
            )
        name = call.func.id
        # A name the lambda itself binds is not the constructor or class the
        # enclosing scope knows under that name.
        if local_receivers is not None and name in local_receivers:
            return LengthReceiver.unknown(
                f"'{name}' is bound inside the lambda, so the type of "
                f"'{self._unparse(call)}' is not established"
            )
        if name in SIZED_BUILTIN_TYPES:
            if strict_string_conversion and name == "str" and (
                call.keywords or len(call.args) > 1
                or call.args and not isinstance(call.args[0], ast.Constant)
            ):
                # str(value) may return a subclass from a user __str__ hook.
                # A decoder or custom object is not proof of exact str.
                return LengthReceiver.unknown("str() may delegate to an unproven conversion")
            return self._named_builtin_receiver(name, f"'{name}()' constructor result")
        if self._classes_by_name().get(name):
            receiver = self._class_receiver(
                name, f"'{name}(...)' constructor result", from_node=call
            )
            if receiver.kind == "class":
                allocator = self._unestablished_allocator(receiver.detail)
                if allocator is not None:
                    return LengthReceiver.unknown(allocator)
            return receiver
        return LengthReceiver.unknown(
            f"the return value of '{name}(...)' has no statically known type"
        )

    def _unestablished_allocator(
        self,
        class_def: ast.ClassDef,
        depth: int = 0,
        visited: Optional[Set[int]] = None,
    ) -> Optional[str]:
        """Why instantiating ``class_def`` may not produce an instance of it.

        ``cls(...)`` returns whatever ``cls.__new__`` returns, which a source
        ``__new__`` can make an arbitrary object. Only the identity-preserving
        shape is accepted: every ``return`` hands back ``super().__new__(cls)``
        or ``object.__new__(cls)``. ``__new__`` inherited from a source base
        class counts as well, and a base that cannot be resolved to a
        source class (or an identity-allocating built-in) leaves the
        allocator unknown rather than established. Returns ``None`` when the constructor provably
        produces an instance of the class.
        """
        if depth >= _MAX_RECEIVER_DEPTH:
            return (
                f"the base class chain of '{class_def.name}' is too deep to establish what "
                "instantiating it returns"
            )
        visited = visited if visited is not None else set()
        if id(class_def) in visited:
            return None
        visited.add(id(class_def))

        # A class-body binding of __new__ that is not a plain method
        # definition -- an assignment of another function, an import, a
        # ``del`` -- is what ``cls(...)`` actually calls, and the indexed
        # method definitions below never describe it.
        verb = self._class_body_binds(class_def, "__new__")
        if verb is not None:
            return (
                f"class '{class_def.name}' {verb} __new__ outside a plain method definition, "
                "so what instantiating the class returns is not established"
            )

        for method in self.index.name_to_funcs.get("__new__", []):
            owner = method.parent_scope_id or ""
            if not owner.startswith("class:") or not owner.endswith(f"@{class_def.lineno}"):
                continue
            if self._returns_own_instance(method):
                continue
            return (
                f"'{class_def.name}.__new__' decides what instantiating the class returns and "
                "is not an identity-preserving allocator, so the object's type is not established"
            )

        for base in class_def.bases:
            if not isinstance(base, ast.Name):
                # ``module.Base`` / ``Generic[T]`` / any computed base: its
                # allocator is not in this source, so an inherited
                # ``__new__`` could return an object of another type.
                return (
                    f"class '{class_def.name}' inherits from a base that does not "
                    "resolve to a class in this source, so an inherited __new__ "
                    "may decide what instantiating the class returns and the "
                    "object's type is not established"
                )
            base_class, _ = self._unique_source_class(base.id, class_def)
            if base_class is None:
                if (
                    base.id in _IDENTITY_ALLOCATOR_BUILTIN_BASES
                    and base.id not in self.index.name_origins
                ):
                    continue
                # Unresolved non-builtin base (e.g. imported): it may define
                # or inherit a ``__new__`` that returns another type, so
                # skipping it would silently establish construction.
                return (
                    f"class '{class_def.name}' inherits from '{base.id}', which "
                    "does not resolve to a class in this source, so an inherited "
                    "__new__ may decide what instantiating the class returns "
                    "and the object's type is not established"
                )
            inherited = self._unestablished_allocator(base_class, depth + 1, visited)
            if inherited is not None:
                return inherited
        return None

    def _returns_own_instance(self, method: FunctionInfo) -> bool:
        """Whether a ``__new__`` provably returns an instance of its own class.

        Accepts only ``return super().__new__(cls, ...)`` and
        ``return object.__new__(cls, ...)``, on every return statement, with
        ``super``/``object`` not rebound by the source and the class passed
        through unchanged.
        """
        node = method.node
        if not isinstance(node, ast.FunctionDef):
            return False
        first_parameter = method.positional_parameters[0] if method.positional_parameters else None
        if first_parameter is None:
            return False

        returns = [n for n in iter_scope_nodes(node.body) if isinstance(n, ast.Return)]
        if not returns:
            return False
        for statement in returns:
            value = statement.value
            if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Attribute):
                return False
            if value.func.attr != "__new__":
                return False
            owner = value.func.value
            if isinstance(owner, ast.Call) and isinstance(owner.func, ast.Name):
                allocator = owner.func.id
                if allocator != "super" or owner.args:
                    return False
            elif isinstance(owner, ast.Name):
                allocator = owner.id
                if allocator != "object":
                    return False
            else:
                return False
            if self._name_is_rebound_outside(allocator, None):
                return False
            if not value.args or not (
                isinstance(value.args[0], ast.Name) and value.args[0].id == first_parameter
            ):
                return False
        return True

    def _annotation_receiver(self, scope_id: str, annotation: Optional[ast.AST]) -> LengthReceiver:
        """Receiver evidence from a parameter annotation.

        An annotation declares a type rather than proving an exact runtime
        class, so this is a modelling assumption and not proof: a subclass may
        override ``__len__``. The project already treats annotations as type
        evidence (``LocalTypeInference``), so the assumption is recorded in the
        basis and restated in the composed reasoning. A custom annotated class
        that a subclass in this source overrides ``__len__`` for stays
        unresolved, because the dispatch target is then ambiguous.
        """
        if annotation is None:
            return LengthReceiver.unknown("the parameter carries no type annotation")
        if isinstance(annotation, ast.Name):
            if annotation.id in SIZED_BUILTIN_TYPES:
                if self._builtin_annotation_is_ambiguous(annotation.id):
                    return LengthReceiver.unknown(
                        f"this source defines a subclass of '{annotation.id}' that binds its "
                        "own __len__, so the annotated receiver's dispatch target is ambiguous"
                    )
                return self._named_builtin_receiver(
                    annotation.id, "parameter annotation", assumed=True
                )
            if self._classes_by_name().get(annotation.id):
                receiver = self._class_receiver(
                    annotation.id,
                    "parameter annotation",
                    assumed=True,
                    from_node=annotation,
                )
                if receiver.kind == "class" and self._subclass_binds_length(receiver.detail):
                    return LengthReceiver.unknown(
                        f"a subclass of the annotated class '{annotation.id}' binds its own "
                        "__len__, so the dispatch target is ambiguous"
                    )
                return receiver
            return LengthReceiver.unknown(
                f"annotation '{annotation.id}' names no built-in sized type and no class "
                "defined in this source"
            )
        # Subscripted generics (``List[int]``, ``dict[str, int]``) are mapped by
        # the shared annotation inference; everything else (unions, optionals,
        # string annotations, attribute paths) stays unproven.
        inferred = LocalTypeInference.infer_annotation_type(annotation)
        if inferred in SIZED_BUILTIN_TYPES:
            if self._builtin_annotation_is_ambiguous(inferred):
                return LengthReceiver.unknown(
                    f"this source defines a subclass of '{inferred}' that binds its own "
                    "__len__, so the annotated receiver's dispatch target is ambiguous"
                )
            return self._named_builtin_receiver(
                inferred, "subscripted parameter annotation", assumed=True
            )
        return LengthReceiver.unknown(
            f"annotation '{self._unparse(annotation)}' does not establish a sized type"
        )

    def _resolve_named_receiver(
        self, scope_id: str, name: str, depth: int, *, strict_string_conversion: bool = False
    ) -> LengthReceiver:
        """Receiver evidence for a name, from every binding it has in its own scope.

        Every binding of the name inside the scope is collected and they must
        all establish the same type. That is deliberately flow-insensitive: a
        name reassigned in a branch, a loop or later in the body is reported as
        unproven rather than resolved to whichever binding happens to come
        first. Binding forms whose value type is not established (tuple
        unpacking, augmented assignment, loop targets, ``with`` targets,
        ``except`` and ``match`` captures, imports, ``global``/``nonlocal``)
        make the receiver unproven as well.
        """
        info = self.index.functions.get(scope_id)
        if info is None:
            return LengthReceiver.unknown(f"scope '{scope_id}' is not indexed")

        arguments = getattr(info.node, "args", None)
        bindings: List[LengthReceiver] = []

        if arguments is not None:
            # A variadic parameter starts out as a fresh tuple or dict whatever
            # its annotation says (the annotation describes the element type),
            # but the body may rebind the name, so this is one binding among
            # the others rather than an answer on its own.
            if arguments.vararg is not None and arguments.vararg.arg == name:
                bindings.append(
                    self._builtin_receiver("tuple", "'*args' parameter")
                )
            elif arguments.kwarg is not None and arguments.kwarg.arg == name:
                bindings.append(
                    self._builtin_receiver("dict", "'**kwargs' parameter")
                )
            else:
                for argument in (
                    list(arguments.posonlyargs)
                    + list(arguments.args)
                    + list(arguments.kwonlyargs)
                ):
                    if argument.arg == name:
                        bindings.append(
                            self._annotation_receiver(scope_id, argument.annotation)
                        )
                        break

        statements = (
            self.index.module_statements
            if scope_id == "<module>"
            else list(getattr(info.node, "body", []))
        )

        binding_nodes = (
            iter_binding_nodes(statements, eager_annotations=self.index.eager_annotations)
            if strict_string_conversion else iter_scope_nodes(statements)
        )
        for node in binding_nodes:
            if isinstance(node, ast.Assign):
                if not self._targets_bind_name(node.targets, name):
                    continue
                if any(
                    isinstance(target, ast.Name) and target.id == name for target in node.targets
                ):
                    bindings.append(self._resolve_length_receiver(
                        scope_id, node.value, depth + 1,
                        strict_string_conversion=strict_string_conversion,
                    ))
                else:
                    bindings.append(LengthReceiver.unknown(
                        f"'{name}' is bound by unpacking on line {getattr(node, 'lineno', 0)}"
                    ))
            elif isinstance(node, ast.AnnAssign):
                if not (isinstance(node.target, ast.Name) and node.target.id == name):
                    continue
                if node.value is None:
                    # A bare declaration binds nothing; only the declared type
                    # is available.
                    bindings.append(self._annotation_receiver(scope_id, node.annotation))
                    continue
                # An annotated assignment carries two pieces of evidence. The
                # initializer describes the object actually bound, so it is not
                # discarded in favour of the declaration: both are recorded and
                # have to agree, which keeps ``buffer: list = [0] * n`` constant
                # while leaving ``value: list = Custom()`` unresolved.
                bindings.append(self._annotation_receiver(scope_id, node.annotation))
                bindings.append(self._resolve_length_receiver(
                    scope_id, node.value, depth + 1,
                    strict_string_conversion=strict_string_conversion,
                ))
            elif isinstance(node, ast.AugAssign):
                if isinstance(node.target, ast.Name) and node.target.id == name:
                    bindings.append(LengthReceiver.unknown(
                        f"'{name}' is rebound by an augmented assignment on line "
                        f"{getattr(node, 'lineno', 0)}"
                    ))
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                if self._targets_bind_name([node.target], name):
                    bindings.append(LengthReceiver.unknown(
                        f"'{name}' is a loop target on line {getattr(node, 'lineno', 0)}, so its "
                        "type follows the iterated elements"
                    ))
            elif isinstance(node, ast.NamedExpr):
                if isinstance(node.target, ast.Name) and node.target.id == name:
                    bindings.append(LengthReceiver.unknown(
                        f"'{name}' is bound by an assignment expression on line "
                        f"{getattr(node, 'lineno', 0)}"
                    ))
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None and self._targets_bind_name(
                        [item.optional_vars], name
                    ):
                        bindings.append(LengthReceiver.unknown(
                            f"'{name}' is bound by a context manager on line "
                            f"{getattr(node, 'lineno', 0)}"
                        ))
            elif isinstance(node, ast.ExceptHandler):
                if node.name == name:
                    bindings.append(LengthReceiver.unknown(
                        f"'{name}' is bound to a caught exception on line "
                        f"{getattr(node, 'lineno', 0)}"
                    ))
            elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
                if node.name == name:
                    bindings.append(LengthReceiver.unknown(
                        f"'{name}' is bound by a match pattern"
                    ))
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                if any(
                    (alias.asname or alias.name.split(".")[0]) == name for alias in node.names
                ):
                    bindings.append(LengthReceiver.unknown(
                        f"'{name}' is bound by an import, so its type is external"
                    ))
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                if name in node.names:
                    bindings.append(LengthReceiver.unknown(
                        f"'{name}' is declared {'global' if isinstance(node, ast.Global) else 'nonlocal'}, "
                        "so it may be rebound outside this scope"
                    ))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name == name:
                    bindings.append(LengthReceiver.unknown(
                        f"'{name}' is bound to a definition, not to a sized object"
                    ))
            elif strict_string_conversion and name in bound_names(node):
                bindings.append(LengthReceiver.unknown(
                    f"'{name}' has an unsupported binding on line {getattr(node, 'lineno', 0)}"
                ))

        if not bindings:
            return LengthReceiver.unknown(
                f"'{name}' is neither a parameter of '{info.name}' nor bound in its body"
            )

        unproven = [binding for binding in bindings if binding.kind == "unknown"]
        if unproven:
            if len(bindings) == 1:
                return unproven[0]
            return LengthReceiver.unknown(
                f"'{name}' has a binding in '{info.name}' whose type is not established: "
                f"{unproven[0].basis}"
            )

        merged = bindings[0]
        for binding in bindings[1:]:
            if not merged.agrees_with(binding):
                return LengthReceiver.unknown(
                    f"'{name}' is bound to more than one kind of object in '{info.name}'"
                )
        if strict_string_conversion and not merged.assumed:
            assumption = next((binding for binding in bindings if binding.assumed), None)
            if assumption is not None:
                return assumption
        return merged

    @staticmethod
    def _targets_bind_name(targets: List[ast.AST], name: str) -> bool:
        """Whether any assignment target binds ``name``, including nested unpacking."""
        for target in targets:
            for node in ast.walk(target):
                if isinstance(node, ast.Name) and node.id == name:
                    return True
        return False

    @staticmethod
    def _unparse(node: Optional[ast.AST]) -> str:
        if node is None:
            return "<missing>"
        if hasattr(ast, "unparse"):
            try:
                return ast.unparse(node)
            except Exception:  # pragma: no cover - defensive for exotic nodes
                return type(node).__name__
        return type(node).__name__

    def _getitem_mutation_present(self) -> bool:
        """Whether the source rebinds any ``__getitem__`` attribute.

        ``View.__getitem__ = f``, ``del View.__getitem__`` and the
        ``setattr``/``delattr`` equivalents change what a slice dispatches
        to after the class statement. Attribution of such a rebinding to a
        particular class is the ``__len__`` machinery's job; here any
        ``__getitem__`` rebinding (or a dynamic ``setattr``/``delattr``
        whose attribute name is not a constant) conservatively leaves
        custom slice dispatch unresolved.
        """
        cached = getattr(self, "_getitem_mutation_cache", None)
        if cached is not None:
            return cached
        present = False
        module_node = self.index.module_func.node if self.index.module_func else None
        if isinstance(module_node, ast.Module):
            for node in ast.walk(module_node):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.ctx, (ast.Store, ast.Del))
                    and node.attr == "__getitem__"
                ):
                    present = True
                    break
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id in ("setattr", "delattr")
                    and len(node.args) >= 2
                ):
                    attr = node.args[1]
                    if not (
                        isinstance(attr, ast.Constant)
                        and isinstance(attr.value, str)
                        and attr.value != "__getitem__"
                    ):
                        present = True
                        break
        self._getitem_mutation_cache = present
        return present

    def _getitem_method_of_class(
        self, class_def: ast.ClassDef
    ) -> Tuple[Optional[FunctionInfo], str, bool]:
        """``class_def``'s own ``__getitem__``, why not when absent, and
        whether the name is bound at all (mirrors ``_length_method_of_class``).

        A slice dispatches through ``type(obj).__getitem__``, so only a
        plain ``def`` in the class body counts; a class-body rebinding, a
        decorator, a conditional definition, or a
        property/staticmethod/generator shape is left unresolved.
        """
        verb = self._class_body_binds(class_def, "__getitem__")
        if verb is not None:
            return None, (
                f"class '{class_def.name}' {verb} __getitem__ outside a plain "
                "method definition, so the dispatch target is not established"
            ), True
        if self._getitem_mutation_present():
            return None, (
                "the source rebinds a __getitem__ attribute outside a class "
                "body, so slice dispatch is not established"
            ), True
        methods = [
            method
            for method in self.index.name_to_funcs.get("__getitem__", [])
            if (method.parent_scope_id or "") == f"class:{class_def.name}@{class_def.lineno}"
            or (
                (method.parent_scope_id or "").startswith("class:")
                and (method.parent_scope_id or "").rsplit("@", 1)[-1] == str(class_def.lineno)
            )
        ]
        if not methods:
            return None, f"class '{class_def.name}' defines no __getitem__ method", False
        if len(methods) > 1:
            return None, f"class '{class_def.name}' defines __getitem__ more than once", True
        method = methods[0]
        if method.is_conditional:
            return None, (
                f"'{class_def.name}.__getitem__' is defined conditionally, so "
                "whether it is bound depends on control flow"
            ), True
        if method.decorators or method.has_unknown_decorator:
            return None, (
                f"'{class_def.name}.__getitem__' is wrapped by decorator(s), "
                "which change what a slice calls"
            ), True
        if method.func_type != "method":
            return None, (
                f"'{class_def.name}.__getitem__' is a "
                f"{method.func_type.replace('_', ' ')} rather than an ordinary "
                "method, so a slice does not call it directly"
            ), True
        return method, f"'{class_def.name}.__getitem__'", True

    def _resolve_getitem_method(
        self,
        class_def: ast.ClassDef,
        depth: int = 0,
        visited: Optional[Set[int]] = None,
    ) -> Tuple[Optional[FunctionInfo], str, bool]:
        """``__getitem__`` used for instances of ``class_def`` (mirrors
        ``_resolve_length_method``): the class's own method wins, otherwise
        the search continues only through base classes this source defines.
        """
        own, own_reason, own_binds = self._getitem_method_of_class(class_def)
        if own is not None:
            return own, own_reason, True
        if own_binds:
            return None, own_reason, True
        visited = visited if visited is not None else set()
        if id(class_def) in visited or depth >= _MAX_RECEIVER_DEPTH:
            return None, (
                f"the base class chain of '{class_def.name}' cannot be "
                "resolved statically"
            ), True
        visited.add(id(class_def))
        if not class_def.bases:
            return None, own_reason, False
        inherited: List[FunctionInfo] = []
        for base in class_def.bases:
            if not isinstance(base, ast.Name):
                return None, (
                    f"a base class of '{class_def.name}' is not a plain name, "
                    "so its __getitem__ cannot be resolved statically"
                ), True
            base_class, base_reason = self._unique_source_class(base.id, class_def)
            if base_class is None:
                return None, (
                    f"an inherited __getitem__ cannot be ruled out for "
                    f"'{class_def.name}': {base_reason}"
                ), True
            found, found_reason, base_binds = self._resolve_getitem_method(
                base_class, depth + 1, visited
            )
            if found is not None:
                inherited.append(found)
                continue
            if base_binds:
                return None, (
                    f"base class '{base_class.name}' of '{class_def.name}' "
                    f"contributes a __getitem__ that cannot be resolved "
                    f"({found_reason}), so the inherited dispatch target is "
                    "not established"
                ), True
        if len(inherited) == 1:
            return inherited[0], (
                f"'{inherited[0].qualified_name}' inherited by '{class_def.name}'"
            ), True
        if not inherited:
            return None, (
                f"neither class '{class_def.name}' nor its base classes "
                "define __getitem__"
            ), False
        return None, (
            f"class '{class_def.name}' inherits more than one __getitem__ "
            "definition, so the dispatch target is ambiguous"
        ), True

    def _subclass_binds_getitem(self, class_def: ast.ClassDef) -> bool:
        """Whether a source subclass of ``class_def`` binds ``__getitem__``
        (mirrors ``_subclass_binds_length``): an annotation-based receiver
        may hold such a subclass instance, making dispatch ambiguous."""
        for other in sorted(self._class_definitions().values(), key=lambda c: c.lineno):
            if other is class_def:
                continue
            method, _, binds = self._getitem_method_of_class(other)
            if method is None and not binds:
                continue
            if self._derives_from(other, class_def):
                return True
        return False

    def _custom_slice_cost(
        self,
        func_info: FunctionInfo,
        entry: Dict[str, Any],
        loops: List[LoopInfo],
    ) -> Tuple[Optional[ComplexityClass], str]:
        """Composed cost of a slice on a statically resolved custom receiver.

        Returns ``(scaled_cost, reason)`` when the receiver class and its
        ``__getitem__`` are provable and the method's own composed cost is
        complete, and ``(None, reason)`` otherwise, leaving the slice to
        the unresolved-cost convention. The method cost is scaled by the
        enclosing loop/comprehension factors, so a known O(1)
        ``__getitem__`` inside ``for _ in range(n)`` composes to O(n) --
        not the built-in slice O(n²) pattern -- and a known O(n)
        ``__getitem__`` there composes to O(n²).
        """
        receiver_class = entry.get("receiver_class")
        lineno = entry.get("line", 0)
        if not receiver_class:
            return None, entry.get("reason", "")
        # Locate the slice node for lexical visibility and loop scaling.
        slice_node: Optional[ast.AST] = None
        parents: Dict[int, ast.AST] = {}
        for node in ast.walk(func_info.node):
            for child in ast.iter_child_nodes(node):
                parents[id(child)] = node
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.slice, ast.Slice)
                and node.lineno == lineno
                and node.col_offset == entry.get("col_offset", node.col_offset)
            ):
                slice_node = node
        if slice_node is None:
            return None, entry.get("reason", "")
        ancestors: List[ast.AST] = []
        cursor: Optional[ast.AST] = parents.get(id(slice_node))
        while cursor is not None and cursor is not func_info.node:
            ancestors.append(cursor)
            cursor = parents.get(id(cursor))
        if any(isinstance(a, ast.Lambda) for a in ancestors):
            return None, (
                f"slice on line {lineno} sits inside a lambda, so how often "
                "its custom __getitem__ runs is not established here"
            )
        class_def, class_reason = self._unique_source_class(receiver_class, slice_node)
        if class_def is None:
            return None, (
                f"slice on line {lineno} has a custom receiver, but "
                f"{class_reason}, so its __getitem__ cost is unresolved "
                "instead of the built-in O(k) slice model"
            )
        if not entry.get("receiver_exact") and self._subclass_binds_getitem(class_def):
            return None, (
                f"slice on line {lineno} receiver is annotated "
                f"'{receiver_class}', but a subclass in this source binds its "
                "own __getitem__, so the dispatch target is ambiguous"
            )
        if entry.get("receiver_exact"):
            # A direct constructor call is exact evidence only when
            # instantiating the class provably produces an instance of
            # it: a custom __new__ (own or inherited, including on a
            # list/str subclass) can return an object of another type,
            # whose __getitem__ is not the resolved method.
            allocator = self._unestablished_allocator(class_def)
            if allocator is not None:
                return None, (
                    f"slice on line {lineno} has a constructed receiver, but "
                    f"{allocator}, so its __getitem__ cost is unresolved "
                    "instead of the built-in O(k) slice model"
                )
        method, method_basis, _ = self._resolve_getitem_method(class_def)
        if method is None:
            return None, (
                f"slice on line {lineno} dispatches to class "
                f"'{class_def.name}', but {method_basis}, so its cost is "
                "unresolved instead of the built-in O(k) slice model"
            )
        # _length_method_cost is the shared on-demand composition for a
        # special method that is not a call-graph edge.
        method_cost = self._length_method_cost(method)
        if method_cost is None:
            return None, (
                f"slice on line {lineno} dispatches to {method_basis}, whose "
                "own cost depends on work that is not composed yet, so the "
                "slice is left unresolved"
            )
        if (
            not method_cost.cost_model_complete
            or method_cost.time_complexity.category in ("unknown", "unsupported")
        ):
            return None, (
                f"slice on line {lineno} dispatches to {method_basis}, whose "
                f"own composed cost is {method_cost.time_complexity.big_o} "
                f"with a known contribution of "
                f"{method_cost.known_time_complexity}; the total slice cost "
                "is therefore unresolved"
            )
        if method_cost.space_complexity.big_o != "O(1)":
            return None, (
                f"slice on line {lineno} dispatches to {method_basis} with "
                f"{method_cost.space_complexity.big_o} space, which slice "
                "composition does not charge to the caller, so the slice is "
                "left unresolved"
            )

        def constant_iter(node: ast.AST) -> bool:
            if isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
                return True
            if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
                return True
            return (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "range"
                and "range" not in self.index.name_origins
                and not node.keywords
                and bool(node.args)
                and all(
                    isinstance(arg, ast.Constant) and isinstance(arg.value, int)
                    for arg in node.args
                )
            )

        factor = ComplexityClass.constant()
        node_on_path: ast.AST = slice_node
        for ancestor in ancestors:
            if isinstance(ancestor, (ast.For, ast.AsyncFor)):
                if isinstance(node_on_path, ast.stmt) or node_on_path in ancestor.body or node_on_path in ancestor.orelse:
                    if not constant_iter(ancestor.iter):
                        factor = ComplexityClass.multiply(factor, ComplexityClass.linear())
            elif isinstance(ancestor, ast.While):
                loop_info = next(
                    (loop for loop in loops if loop.lineno == ancestor.lineno), None
                )
                loop_class = (
                    ComplexityClass.from_big_o(loop_info.complexity_class)
                    if loop_info is not None
                    else ComplexityClass.linear()
                )
                if loop_class.category in ("unknown", "unsupported"):
                    if method_cost.time_complexity.category != "constant":
                        return None, (
                            f"slice on line {lineno} dispatches to "
                            f"{method_basis} inside a loop whose iteration "
                            "count is unresolved, so the composed slice cost "
                            "is unresolved"
                        )
                    loop_class = ComplexityClass.constant()
                factor = ComplexityClass.multiply(factor, loop_class)
            elif isinstance(
                ancestor, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
            ):
                for index, generator in enumerate(ancestor.generators):
                    if node_on_path is generator.iter:
                        generators = ancestor.generators[:index]
                        break
                    if node_on_path in generator.ifs:
                        generators = ancestor.generators[: index + 1]
                        break
                else:
                    generators = ancestor.generators
                for generator in generators:
                    if not constant_iter(generator.iter):
                        factor = ComplexityClass.multiply(
                            factor, ComplexityClass.linear()
                        )
            node_on_path = ancestor
        scaled = ComplexityClass.multiply(factor, method_cost.time_complexity)
        basis = (
            "constructed receiver"
            if entry.get("receiver_exact")
            else f"receiver annotated '{receiver_class}'"
        )
        return scaled, (
            f"slice on line {lineno} dispatches to {method_basis} "
            f"({basis}); its composed cost "
            f"{method_cost.time_complexity.big_o} is charged to the caller "
            f"as {scaled.big_o} without executing the method"
        )

    def _resolve_len_cost(self, site: CallSite) -> Tuple[ComplexityClass, bool, str]:
        """Cost of a built-in ``len()`` call, derived from the receiver's type.

        Returns a constant cost for a receiver established as a supported
        built-in sized object, the composed cost of a statically identified
        class's ``__len__`` method, and an unresolved cost otherwise. The
        argument expression is not charged here: a nested call such as
        ``len(list(values))`` is its own call site and already contributes its
        construction cost to the enclosing scope, so charging it again would
        count the same work twice.
        """
        return self._resolve_length_call_cost(site.caller_id, site.call_node, site.lineno)

    def _resolve_length_call_cost(
        self,
        scope_id: str,
        call: Optional[ast.Call],
        lineno: int,
        local_receivers: Optional[Dict[str, LengthReceiver]] = None,
    ) -> Tuple[ComplexityClass, bool, str]:
        """The same resolution for one ``len()`` expression, wherever it is written.

        A call site passes the scope that executes it; a deferred lambda body
        passes the enclosing scope together with ``local_receivers``, the
        evidence of the names the lambda itself binds.
        """
        # The call is matched by callee name, which an attribute access
        # also produces: ``helper.len(...)`` calls a method that happens to be
        # named len, not the built-in.
        if call is None or not (isinstance(call.func, ast.Name) and call.func.id == "len"):
            return (
                ComplexityClass.unknown(f"non-builtin 'len' target on line {lineno}"),
                False,
                f"the call '{self._unparse(call)}' on line {lineno} reaches 'len' through "
                "an attribute rather than the built-in name, so the cost of the method it "
                "resolves to is unresolved",
            )

        if local_receivers is not None and "len" in local_receivers:
            return (
                ComplexityClass.unknown(f"'len' on line {lineno} is not the built-in"),
                False,
                f"len() on line {lineno} is not provably the Python built-in: the lambda binds "
                "the name 'len' itself; the cost of the call it actually performs is unresolved",
            )

        rebound, why = self._builtin_len_is_rebound(scope_id)
        if rebound:
            return (
                ComplexityClass.unknown(f"'len' on line {lineno} is not the built-in"),
                False,
                f"len() on line {lineno} is not provably the Python built-in: {why}; "
                "the cost of the call it actually performs is unresolved",
            )

        if (
            len(call.args) != 1
            or call.keywords
            or any(isinstance(argument, ast.Starred) for argument in call.args)
        ):
            return (
                ComplexityClass.unknown(f"unsupported len() call shape on line {lineno}"),
                False,
                f"len() call '{self._unparse(call)}' on line {lineno} does not pass exactly "
                "one plain positional argument, so its receiver cannot be established",
            )

        argument = call.args[0]
        argument_source = self._unparse(argument)
        receiver = self._resolve_length_receiver(scope_id, argument, 0, local_receivers)

        if receiver.kind == "builtin":
            strength = "modelled as" if receiver.assumed else "established as"
            return (
                ComplexityClass.constant(),
                True,
                f"len({argument_source}) is O(1): receiver {strength} built-in "
                f"'{receiver.detail}' from {receiver.basis}. Built-in sized objects store their "
                "length; the bound holds for the exact built-in type and does not cover a "
                "subclass overriding __len__",
            )

        if receiver.kind == "class":
            class_def: ast.ClassDef = receiver.detail
            method, method_basis, _ = self._resolve_length_method(class_def)
            if method is None:
                return (
                    ComplexityClass.unknown(
                        f"unresolved __len__ for class '{class_def.name}' on line {lineno}"
                    ),
                    False,
                    f"len({argument_source}) dispatches to class '{class_def.name}' "
                    f"(from {receiver.basis}), but {method_basis}, so the cost of the length "
                    "operation is unresolved",
                )

            method_cost = self._length_method_cost(method)
            if method_cost is None:
                return (
                    ComplexityClass.unknown(
                        f"cost of {method_basis} is not composable at line {lineno}"
                    ),
                    False,
                    f"len({argument_source}) dispatches to {method_basis} (from "
                    f"{receiver.basis}), whose own cost depends on work that is not composed "
                    "yet, so the length operation is left unresolved",
                )
            if (
                not method_cost.cost_model_complete
                or method_cost.time_complexity.category in ("unknown", "unsupported")
            ):
                return (
                    ComplexityClass.unknown(
                        f"{method_basis} has unresolved work at line {lineno}"
                    ),
                    False,
                    f"len({argument_source}) dispatches to {method_basis} (from "
                    f"{receiver.basis}), whose own composed cost is "
                    f"{method_cost.time_complexity.big_o} with a known contribution of "
                    f"{method_cost.known_time_complexity}; the total cost of the length "
                    "operation is therefore unresolved",
                )

            strength = "modelled to dispatch" if receiver.assumed else "dispatches"
            return (
                method_cost.time_complexity,
                True,
                f"len({argument_source}) {strength} to {method_basis} (from "
                f"{receiver.basis}); its composed cost "
                f"{method_cost.time_complexity.big_o} is charged to the caller without "
                "executing the method",
            )

        return (
            ComplexityClass.unknown(
                f"unproven len() receiver '{argument_source}' on line {lineno}"
            ),
            False,
            f"len({argument_source}) on line {lineno} has an unproven receiver type: "
            f"{receiver.basis}. Python resolves len() through type(obj).__len__, which may "
            "perform input-proportional work, so the constant-time model is not applied",
        )

    def _shadowed_names_for_caller(self, caller_id: str, call_node: Optional[ast.AST] = None) -> Set[str]:
        caller_info = self.index.functions.get(caller_id)
        if caller_info is None:
            return set()
        module_tree = self.index.module_func.node if self.index.module_func is not None else None
        body, _ = _scope_body(caller_info.node)
        return self.operation_analyzer.get_shadowed_names(
            body,
            tree=caller_info.node,
            module_tree=module_tree,
            target_node=call_node,
        )

    def _resolve_builtin_function_cost(
        self, site: CallSite
    ) -> Tuple[ComplexityClass, bool, str]:
        """Resolves built-in function calls under explicit, documented assumptions."""
        fname = site.callee_name
        call = site.call_node
        scope_info = self.index.functions.get(site.caller_id)
        scope = scope_info.node if scope_info else (
            self.index.module_func.node if self.index.module_func else None
        )

        if fname == "next" and call and call.args and isinstance(call.args[0], ast.GeneratorExp):
            return ComplexityClass.unknown(), False, "Work before the first yield of a generator expression is unresolved"

        if fname == "print":
            scope_info = self.index.functions.get(site.caller_id)
            scope = scope_info.node if scope_info else (
                self.index.module_func.node if self.index.module_func else None
            )
            module_tree = (
                self.index.module_func.node if self.index.module_func else None
            )

            def module_name_rebound(name):
                if module_tree is None:
                    return True
                for node in ast.walk(module_tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                        return True
                    if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del)):
                        return True
                return False

            # A stream is trusted only when its binding is established by a
            # direct sys import and has not been shadowed or redirected.
            def is_standard_stream(expr):
                if scope is None or module_tree is None:
                    return False

                # A module-level stream reassignment or redirect makes the
                # standard stream identity uncertain.
                for node in ast.walk(module_tree):
                    if (
                        isinstance(node, ast.Assign)
                        and any(
                            isinstance(target, ast.Attribute)
                            and target.attr in ("stdout", "stderr")
                            and isinstance(target.value, ast.Name)
                            for target in node.targets
                        )
                    ):
                        return False
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id in ("redirect_stdout", "redirect_stderr")
                    ):
                        return False

                if expr is None:
                    return True  # default sys.stdout, unless redirected above

                if isinstance(expr, ast.Constant) and expr.value is None:
                    return True

                if isinstance(expr, ast.Attribute) and expr.attr in ("stdout", "stderr"):
                    if not isinstance(expr.value, ast.Name):
                        return False
                    alias = expr.value.id
                    imported = any(
                        isinstance(node, ast.Import)
                        and any(
                            item.name == "sys"
                            and (item.asname or "sys") == alias
                            for item in node.names
                        )
                        for node in ast.walk(module_tree)
                    )
                    return (
                        imported
                        and not _name_is_rebound(scope, alias)
                        and not any(
                            isinstance(node, ast.Name)
                            and node.id == alias
                            and isinstance(node.ctx, (ast.Store, ast.Del))
                            for node in ast.walk(module_tree)
                        )
                    )

                if isinstance(expr, ast.Name):
                    alias = expr.id
                    imported = any(
                        isinstance(node, ast.ImportFrom)
                        and node.module == "sys"
                        and any(
                            item.name in ("stdout", "stderr")
                            and (item.asname or item.name) == alias
                            for item in node.names
                        )
                        for node in ast.walk(module_tree)
                    )
                    return (
                        imported
                        and not _name_is_rebound(scope, alias)
                        and not any(
                            isinstance(node, ast.Name)
                            and node.id == alias
                            and isinstance(node.ctx, (ast.Store, ast.Del))
                            for node in ast.walk(module_tree)
                        )
                    )

                return False

            stream_expr = None
            if call:
                for keyword in call.keywords:
                    if keyword.arg == "file":
                        stream_expr = keyword.value
                        break

            if not is_standard_stream(stream_expr):
                return (
                    ComplexityClass.unknown("custom print() stream writer is unresolved"),
                    False,
                    "custom print() stream identity or write() cost is unresolved",
                )

            if call:
                for arg in call.args:
                    if isinstance(arg, ast.Constant):
                        continue

                    scalar_type = self._known_scalar_type(arg, scope)
                    if scalar_type in ("str", "int", "float", "bool"):
                        continue

                    if isinstance(arg, (ast.List, ast.Tuple, ast.Set)):
                        elements = list(arg.elts)
                        if all(
                            isinstance(item, ast.Constant)
                            or self._known_scalar_type(item, scope)
                            in ("str", "int", "float", "bool")
                            for item in elements
                        ):
                            return (
                                ComplexityClass.linear(),
                                True,
                                "print() formats a literal primitive collection in O(n)",
                            )

                    if isinstance(arg, ast.Dict):
                        elements = list(arg.keys) + list(arg.values)
                        if all(
                            item is None
                            or isinstance(item, ast.Constant)
                            or self._known_scalar_type(item, scope)
                            in ("str", "int", "float", "bool")
                            for item in elements
                        ):
                            return (
                                ComplexityClass.linear(),
                                True,
                                "print() formats a literal primitive dictionary in O(n)",
                            )

                    if isinstance(arg, ast.Name):
                        annotation = _receiver_annotation(scope, arg.id)
                        primitive_types = ("int", "str", "float", "bool")

                        # Do not assume primitive contents if the collection
                        # is mutated through an operation we cannot prove safe.
                        mutating_methods = {
                            "append", "extend", "insert", "add",
                            "update", "setdefault",
                        }
                        has_unproven_mutation = any(
                            (
                                isinstance(node, ast.Call)
                                and isinstance(node.func, ast.Attribute)
                                and isinstance(node.func.value, ast.Name)
                                and node.func.value.id == arg.id
                                and node.func.attr in mutating_methods
                            )
                            or (
                                isinstance(node, ast.Subscript)
                                and isinstance(node.value, ast.Name)
                                and node.value.id == arg.id
                                and isinstance(node.ctx, (ast.Store, ast.Del))
                            )
                            or (
                                isinstance(node, ast.AugAssign)
                                and isinstance(node.target, ast.Name)
                                and node.target.id == arg.id
                            )
                            for node in ast.walk(scope)
                        )
                        if (
                            not has_unproven_mutation
                            and _is_builtin_container_local(scope, arg.id, self.index)
                            and isinstance(annotation, ast.Subscript)
                            and isinstance(annotation.slice, ast.Name)
                            and annotation.slice.id in primitive_types
                        ):
                            return (
                                ComplexityClass.linear(),
                                True,
                                "print() formats an annotated primitive collection in O(n)",
                            )

                        # Also accept local containers whose every construction
                        # is visibly populated with primitive values.
                        bindings = []
                        for node in ast.walk(scope):
                            if isinstance(node, ast.Assign) and any(
                                isinstance(target, ast.Name) and target.id == arg.id
                                for target in node.targets
                            ):
                                bindings.append(node.value)
                            elif (
                                isinstance(node, ast.AnnAssign)
                                and isinstance(node.target, ast.Name)
                                and node.target.id == arg.id
                                and node.value is not None
                            ):
                                bindings.append(node.value)

                        def primitive_value(value):
                            return (
                                isinstance(value, ast.Constant)
                                or self._known_scalar_type(value, scope) in primitive_types
                            )

                        def primitive_container(value):
                            if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
                                return all(primitive_value(item) for item in value.elts)
                            if isinstance(value, ast.Dict):
                                return all(
                                    item is None or primitive_value(item)
                                    for item in list(value.keys) + list(value.values)
                                )
                            if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Mult):
                                sequence = value.left if isinstance(value.left, (ast.List, ast.Tuple)) else value.right
                                return (
                                    isinstance(sequence, (ast.List, ast.Tuple))
                                    and all(primitive_value(item) for item in sequence.elts)
                                )
                            if isinstance(value, ast.ListComp):
                                return primitive_value(value.elt)
                            return False

                        if (
                            not has_unproven_mutation
                            and bindings
                            and all(primitive_container(value) for value in bindings)
                        ):
                            return (
                                ComplexityClass.linear(),
                                True,
                                "print() formats a locally constructed primitive collection in O(n)",
                            )

                    target = (
                        arg.id if isinstance(arg, ast.Name)
                        else ast.unparse(arg) if hasattr(ast, "unparse")
                        else "argument"
                    )
                    return (
                        ComplexityClass.unknown(
                            f"unresolved representation for '{target}'"
                        ),
                        False,
                        f"print() argument '{target}' may invoke arbitrary __str__/__repr__ code",
                    )

            return (
                ComplexityClass.constant(),
                True,
                "print() with scalar or constant arguments evaluates in O(1)",
            )

        if fname == "len":
            return self._resolve_len_cost(site)

        if fname == "range":
            return ComplexityClass.constant(), True, "range() constructor returns iterator object in O(1) time and space"

        if fname in ("min", "max", "sum") and call and call.args and (
            any(isinstance(arg, ast.Starred) for arg in call.args)
            or any(kw.arg is None for kw in call.keywords)
        ):
            return (
                ComplexityClass.unknown(f"dynamic argument expansion in {fname}()"),
                False,
                f"{fname}() with starred/unpacked arguments has unresolved arity",
            )

        if fname == "sum" and call and len(call.args) >= 2:
            start_arg = call.args[1]
            if isinstance(start_arg, (ast.List, ast.Tuple)) or (
                isinstance(start_arg, ast.Call)
                and isinstance(start_arg.func, ast.Name)
                and start_arg.func.id in ("list", "tuple")
            ):
                first_arg = call.args[0]
                if isinstance(first_arg, ast.ListComp):
                    outer_var = "n"
                    loop_target_name = None
                    if first_arg.generators:
                        gen = first_arg.generators[0]
                        if isinstance(gen.target, ast.Name):
                            loop_target_name = gen.target.id
                        if isinstance(gen.iter, ast.Call) and gen.iter.args:
                            a0 = gen.iter.args[0]
                            if isinstance(a0, ast.Name):
                                outer_var = a0.id

                    # 1. Empty inner lists: sum([[] for _ in range(n)], []) -> Theta(k)
                    if (isinstance(first_arg.elt, (ast.List, ast.Tuple)) and len(first_arg.elt.elts) == 0) or (
                        isinstance(first_arg.elt, ast.Call)
                        and isinstance(first_arg.elt.func, ast.Name)
                        and first_arg.elt.func.id in ("list", "tuple")
                        and len(first_arg.elt.args) == 0
                    ):
                        return (
                            ComplexityClass.linear(outer_var),
                            True,
                            f"sum() with container start argument on {outer_var} empty inner lists evaluates in Theta({outer_var}) (zero elements copied, Theta({outer_var}) list allocation/dispatch operations: T(k) = Theta(k + sum sum 0) = Theta(k))",
                        )

                    # 2. Unequal / ragged inner lists depending on loop index (e.g. [0] * i or list(range(i)))
                    is_ragged = False
                    if loop_target_name:
                        for n in ast.walk(first_arg.elt):
                            if isinstance(n, ast.Name) and n.id == loop_target_name:
                                is_ragged = True
                                break
                    if is_ragged:
                        return (
                            ComplexityClass.polynomial(3.0, outer_var),
                            True,
                            f"sum() with container start argument on {outer_var} ragged inner lists (l_i = {loop_target_name}) repeatedly concatenates in T({outer_var}) = Theta({outer_var} + sum_{{i=1}}^{{{outer_var}}} sum_{{j=1}}^i j) = Theta({outer_var}^3)",
                        )

                    # 3. Parameterized equal-size inner lists: [[0] * m for _ in range(k)]
                    if isinstance(first_arg.elt, ast.BinOp) and isinstance(first_arg.elt.op, ast.Mult):
                        inner_var = None
                        if isinstance(first_arg.elt.left, ast.Name):
                            inner_var = first_arg.elt.left.id
                        elif isinstance(first_arg.elt.right, ast.Name):
                            inner_var = first_arg.elt.right.id

                        if inner_var and inner_var != outer_var:
                            return (
                                ComplexityClass.multi_variable(f"{inner_var}*{outer_var}^2"),
                                True,
                                f"sum() with container start argument on {outer_var} parameterized inner lists of length {inner_var} scales as Theta({outer_var} + {inner_var}*{outer_var}^2) = Theta({inner_var}*{outer_var}^2)",
                            )
                        return (
                            ComplexityClass.polynomial(3.0, outer_var),
                            True,
                            f"sum() with container start argument on {outer_var} parameterized inner lists of length {outer_var} scales as Theta({outer_var} + {outer_var}*{outer_var}^2) = Theta({outer_var}^3)",
                        )
                    elif isinstance(first_arg.elt, ast.ListComp):
                        return (
                            ComplexityClass.polynomial(3.0, outer_var),
                            True,
                            f"sum() with container start argument on 2D nested comprehension scales as Theta({outer_var}^3)",
                        )

                    # 4. Fixed positive bounded inner lists: [[1, 2] for _ in range(n)]
                    return (
                        ComplexityClass.polynomial(2.0, outer_var),
                        True,
                        f"sum() with container start argument on {outer_var} inner lists of fixed bounded length c=O(1) repeatedly concatenates in T({outer_var}) = Theta({outer_var} + sum_{{i=1}}^{{{outer_var}}} sum_{{j=1}}^i l_j) = Theta({outer_var}^2)",
                    )

                # 5. Literal constant nested list
                if isinstance(first_arg, (ast.List, ast.Tuple)):
                    return (
                        ComplexityClass.constant(),
                        True,
                        "sum() on literal constant nested list concatenates bounded constant elements in O(1)",
                    )

                # 6. Generic / unannotated parameter: def flatten(nested): return sum(nested, [])
                param_name = first_arg.id if isinstance(first_arg, ast.Name) else "nested"
                return (
                    ComplexityClass.linear(),
                    False,
                    (
                        f"sum() with container start argument on unannotated parameter '{param_name}' evaluates "
                        "repeated list concatenation under formal input model assumptions: "
                        "(1) finite outer iterable of length k, "
                        "(2) controlled/amortized outer iteration cost with iterator-generation overhead excluded, "
                        "(3) exact compatible built-in Python list semantics, "
                        "(4) no unmodeled overloaded list operations. "
                        "Under these semantics, CPython repeatedly re-allocates and copies accumulator contents, yielding "
                        "exact total work T(k) = Theta(k + sum_{i=1}^k sum_{j=1}^i l_j). "
                        "This establishes a proven lower bound of Omega(k) and a modeled outer work contribution of O(k) "
                        "for outer iterator dispatch. However, total time complexity is statically Unknown because "
                        "inner sublist lengths l_j are unconstrained."
                    ),
                )

        if fname in ("min", "max", "sum"):
            if call and call.args:
                if fname in ("min", "max") and len(call.args) >= 2:
                    key_kw = next((kw.value for kw in call.keywords if kw.arg == "key"), None)
                    if key_kw is not None and not (isinstance(key_kw, ast.Constant) and key_kw.value is None):
                        return (
                            ComplexityClass.unknown(f"unproven key callback in {fname}()"),
                            False,
                            f"Fixed-arity {fname}() with non-None key callback has unresolved key() cost",
                        )
                    return (
                        ComplexityClass.constant(),
                        True,
                        f"Fixed-arity {fname}() over {len(call.args)} scalar arguments evaluates in O(1)",
                    )
                arg = call.args[0]
                if isinstance(arg, (ast.GeneratorExp, ast.ListComp)):
                    elt_cost = ComplexityClass.constant()
                    for n in ast.walk(arg.elt):
                        if isinstance(n, ast.Call):
                            cname = n.func.id if isinstance(n.func, ast.Name) else (n.func.attr if isinstance(n.func, ast.Attribute) else "")
                            for fid, fcost in self.computed_costs.items():
                                if fcost.name == cname and fid != "<module>":
                                    elt_cost = ComplexityClass.dominant_of(elt_cost, fcost.time_complexity)
                    if elt_cost > ComplexityClass.constant():
                        total_cost = ComplexityClass.multiply(ComplexityClass.linear(), elt_cost)
                        return total_cost, True, f"{fname}() consuming generator yielding '{elt_cost.big_o}' elements in {total_cost.big_o}"
                    return ComplexityClass.linear(), True, f"{fname}() consuming comprehension/generator iterable in O(n)"
                if isinstance(arg, ast.Call):
                    nested_cname = arg.func.id if isinstance(arg.func, ast.Name) else "nested"
                    found_cost = None
                    for fid, fcost in self.computed_costs.items():
                        if fcost.name == nested_cname and fid != "<module>":
                            found_cost = fcost.time_complexity
                            break
                    if found_cost:
                        return ComplexityClass.dominant_of(ComplexityClass.linear(), found_cost), True, f"{fname}() over '{nested_cname}()' result"
            return ComplexityClass.linear(), True, f"Built-in '{fname}()' iterates over collection in O(n) time"

        if fname == "sorted":
            key_kw = None
            if call:
                for kw in call.keywords:
                    if kw.arg == "key":
                        key_kw = kw.value
            if key_kw is not None:
                key_name = ast.unparse(key_kw) if hasattr(ast, "unparse") else "key"
                if isinstance(key_kw, ast.Name):
                    found_cost = None
                    for fid, fcost in self.computed_costs.items():
                        if fcost.name == key_kw.id and fid != "<module>":
                            found_cost = fcost.time_complexity
                            break
                    if found_cost:
                        total = ComplexityClass.dominant_of(ComplexityClass.linearithmic(), ComplexityClass.multiply(ComplexityClass.linear(), found_cost))
                        return total, True, f"sorted() with key function '{key_name}' ({total.big_o})"
                    elif (
                        key_kw.id in BUILTIN_COST_MODEL
                        and BUILTIN_COST_MODEL[key_kw.id] == ComplexityClass.constant()
                        and not _name_is_rebound_in_enclosing_functions(scope, key_kw.id, self.index)
                        and self.index.resolve_origin(key_kw) == f"builtins.{key_kw.id}"
                    ):
                        return ComplexityClass.linearithmic(), True, f"sorted() with constant-cost built-in key '{key_name}' in O(n log n)"
                    elif (
                        key_kw.id in BUILTIN_COST_MODEL
                        and BUILTIN_COST_MODEL[key_kw.id] > ComplexityClass.constant()
                        and not _name_is_rebound_in_enclosing_functions(scope, key_kw.id, self.index)
                        and self.index.resolve_origin(key_kw) == f"builtins.{key_kw.id}"
                    ):
                        return ComplexityClass.unknown(
                            f"non-constant built-in key callback '{key_name}' has unknown input size"
                        ), False, f"sorted() key '{key_name}' is not constant-cost; callback input size is unknown"
                    else:
                        return ComplexityClass.unknown(f"unresolved key function '{key_name}'"), False, f"sorted() with unresolved key function '{key_name}'"
            return (
                ComplexityClass.linearithmic(),
                True,
                "sorted() Timsort worst-case O(n log n) (assuming O(1) comparison cost for primitive elements; non-constant __lt__ scales total time as O(n log n * T_cmp))",
            )

        if (
            fname in MATERIALIZING_COLLECTION_CONSTRUCTORS
            and call is not None
            and is_constant_sized_materializing_call(call, self._shadowed_names_for_caller(site.caller_id, call))
        ):
            return (
                ComplexityClass.constant(),
                True,
                f"Built-in '{fname}()' on constant-sized iterable evaluates in O(1)",
            )

        if fname in BUILTIN_COST_MODEL:
            return BUILTIN_COST_MODEL[fname], True, f"Built-in function '{fname}'"

        return ComplexityClass.unknown(f"unknown built-in '{fname}'"), False, f"Unknown built-in '{fname}'"

    def _has_constant_first_generator_step(self, callee_info: FunctionInfo) -> bool:
        """Recognize a scalar yield, including the first iteration of builtin range."""
        body = list(callee_info.node.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body = body[1:]
        if not body:
            return False

        first = body[0]
        if isinstance(first, ast.For):
            iterator = first.iter
            if not isinstance(first.target, ast.Name) or not (
                isinstance(iterator, ast.Call)
                and isinstance(iterator.func, ast.Name)
                and iterator.func.id == "range"
                and 1 <= len(iterator.args) <= 3
                and not iterator.keywords
                and all(isinstance(arg, (ast.Name, ast.Constant)) for arg in iterator.args)
            ):
                return False
            _, reason = self.index.resolve_call(callee_info.func_id, iterator)
            if (
                reason != "builtin:range"
                or "range" in self._shadowed_names_for_caller(callee_info.func_id, iterator)
                or first.orelse
                or len(body) != 1
                or not first.body
            ):
                return False
            first = first.body[0]
        return (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Yield)
            and (first.value.value is None or isinstance(first.value.value, (ast.Name, ast.Constant)))
        )

    def _sequence_operation(
        self, site: CallSite
    ) -> Tuple[Optional[str], Optional[ast.expr], Optional[ComplexityClass], str]:
        call = site.call_node
        if call is None:
            return None, None, None, ""
        if id(call) in self._sequence_operation_cache:
            return self._sequence_operation_cache[id(call)]

        origin = self._sequence_operation_origins.resolve(site.caller_id, call)
        sequence = sequence_argument(origin, call) if origin else None
        bound = None
        detail = ""
        if origin and sequence is None:
            detail = "unsupported argument form, search bounds, or custom key callback"
        elif origin and sequence is not None:
            operation = SEQUENCE_OPERATIONS[origin]
            receiver = self._resolve_length_receiver(site.caller_id, sequence)
            allowed = ("list",) if operation.mutable else ("list", "tuple")
            if operation.grows and site.is_in_loop and self._sequence_operation_origins.grows_iterated_list(call, sequence):
                detail = "grows the list being traversed; the loop cardinality is unresolved"
            elif receiver.kind != "builtin" or receiver.detail not in allowed:
                detail = f"requires evidence of a built-in {' or '.join(allowed)} argument"
            else:
                bound = sequence_time_bound(origin, call, sequence)
                evidence = f"{receiver.detail} established by {receiver.basis}"
                if receiver.assumed:
                    evidence += "; assumes the built-in runtime type"
                detail = (
                    f"{bound.big_o} time, O(1) auxiliary work space; {operation.effect} "
                    f"({evidence}; unit-cost comparisons, excludes input storage and resizing)"
                )
        result = (origin, sequence, bound, detail)
        self._sequence_operation_cache[id(call)] = result
        return result

    def _scale_loop_call(self, site: CallSite, cost: ComplexityClass) -> ComplexityClass:
        depth = max(1, site.loop_depth)
        multiplier = ComplexityClass.polynomial(float(depth))
        origin, sequence, intrinsic_cost, _ = self._sequence_operation(site)
        if origin and sequence is not None and intrinsic_cost and cost.big_o == intrinsic_cost.big_o:
            # Only the sequence argument supplies the size to these models;
            # the inserted/search item is not an independent size dimension.
            call = site.call_node
            assert call is not None
            args = [*call.args, *(kw.value for kw in call.keywords)]
            independent = any(
                arg is sequence and profile.get("category") == "INDEPENDENT_INPUT_SIZE"
                for arg, profile in zip(args, site.arg_classifications)
            )
            if independent and cost.category in ("linear", "logarithmic"):
                factor = "m" if cost.category == "linear" else "log m"
                return ComplexityClass.from_big_o(f"O({multiplier._raw_expression()}*{factor})")
            if cost.category == "logarithmic" and depth > 1:
                return ComplexityClass("polynomial", poly_degree=float(depth), log_degree=1.0, is_tight=False)
            return ComplexityClass.from_big_o(ComplexityClass.multiply(multiplier, cost).big_o)
        elif cost.category == "linear" and any(
            profile.get("category") == "INDEPENDENT_INPUT_SIZE" for profile in site.arg_classifications
        ):
            return ComplexityClass.multi_variable("n*m")
        return ComplexityClass.multiply(multiplier, cost)

    @staticmethod
    def _string_loop_bounds(loops: List[LoopInfo]) -> Dict[Tuple[str, int], ComplexityClass]:
        """Use known per-loop bounds instead of treating each depth as linear."""
        result: Dict[Tuple[str, int], ComplexityClass] = {}
        pending = [(loop, ComplexityClass.constant(), 1) for loop in loops]
        while pending:
            loop, outer, depth = pending.pop()
            bound = scale_string_call(outer, ComplexityClass.from_big_o(loop.complexity_class))
            result[(f"loop@{loop.lineno}", depth)] = bound
            pending.extend((child, bound, depth + 1) for child in loop.children)
        return result

    def _expression_parents(self) -> Dict[int, ast.AST]:
        if self._expression_parent_cache is None:
            root = self.index.module_func.node if self.index.module_func else None
            self._expression_parent_cache = {
                id(child): node
                for node in ast.walk(root)
                for child in ast.iter_child_nodes(node)
            } if root is not None else {}
        return self._expression_parent_cache

    def _string_call_profile(self, site: CallSite) -> Optional[StringMethodCost]:
        call = site.call_node
        if (
            call is None or (site.is_resolved and site.callee_id)
            or not isinstance(call.func, ast.Attribute)
            or call.func.attr not in STRING_METHODS
        ):
            return None
        key = (site.caller_id, id(call))
        if key in self._string_call_cache:
            return self._string_call_cache[key]

        # Existing receiver inference is function scoped. Do not reuse that
        # evidence in an implicit comprehension, lambda or class scope.
        parents = self._expression_parents()
        parent = parents.get(id(call))
        implicit_scope = False
        while parent is not None and not isinstance(
            parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)
        ):
            if isinstance(parent, (ast.ClassDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                implicit_scope = True
                break
            parent = parents.get(id(parent))

        def builtin_type(value: ast.AST) -> Optional[str]:
            if (implicit_scope or self._source_may_hide_bindings()) and any(
                isinstance(node, ast.Name) for node in ast.walk(value)
            ):
                return None
            evidence = self._resolve_length_receiver(
                site.caller_id, value, strict_string_conversion=True
            )
            if evidence.kind != "builtin":
                return None
            if evidence.assumed:
                if self._string_contract_ambiguous is None:
                    # A non-object base may be an alias, imported hierarchy,
                    # or factory the local resolver cannot prove unrelated.
                    self._string_contract_ambiguous = any(
                        not isinstance(base, ast.Name) or base.id != "object"
                        or self._name_is_rebound_outside("object", None)
                        for cls in self._class_definitions().values()
                        for base in cls.bases
                    )
                if self._string_contract_ambiguous:
                    return None
            return evidence.detail

        profile = model_string_method(call, builtin_type)
        self._string_call_cache[key] = profile
        return profile

    def _resolve_call_site_cost(
        self, site: CallSite
    ) -> Tuple[ComplexityClass, bool, str]:
        """Resolve call cost, including eagerly evaluated argument expressions."""
        if site.delegation is not None:
            profile = site.delegation
            if profile.kind == "unknown":
                reason = f"Unresolved yield from on line {site.lineno}: {profile.description}"
                return ComplexityClass.unknown(reason), False, reason
            if profile.kind in ("constant", "linear"):
                bound = ComplexityClass.linear() if profile.kind == "linear" else ComplexityClass.constant()
                return bound, True, f"Delegated iteration over {profile.description}: {bound.big_o}"
            if site.callee_id == site.caller_id:
                reason = "Recursive yield from delegation has no verified exhaustion bound"
                return ComplexityClass.unknown(reason), False, reason

        arg_time, _, args_complete, args_reason = (
            self._evaluate_call_argument_profile(site.call_node, site.caller_id)
        )

        def include_arguments(base_cost, description):
            if not args_complete:
                reason = args_reason or "argument evaluation cost is unresolved"
                return ComplexityClass.unknown(reason), False, f"{description}; {reason}"
            combined = ComplexityClass.dominant_of(base_cost, arg_time)
            if arg_time > ComplexityClass.constant():
                description += f"; eager call arguments add {arg_time.big_o} work"
            return combined, True, description

        origin, _, sequence_cost, detail = self._sequence_operation(site)
        if origin is not None:
            description = f"Standard-library {origin}: {detail}"
            if sequence_cost is None:
                return ComplexityClass.unknown(description), False, description
            return include_arguments(sequence_cost, description)

        if site.is_resolved and site.callee_id:
            callee_info = self.index.functions.get(site.callee_id)

            # Source-defined string-named methods must never inherit the
            # built-in string cost model. Keep their cost explicitly unresolved
            # when receiver-specific semantics are not established.
            if (
                site.call_node is not None
                and isinstance(site.call_node.func, ast.Attribute)
                and site.callee_name in STRING_METHODS
            ):
                reason = f"Cost of custom method '{site.callee_name}' requires receiver-specific evidence"
                return ComplexityClass.unknown(reason), False, reason

            if callee_info and callee_info.is_generator:
                if site.generator_consumption == "one":
                    if self._has_constant_first_generator_step(callee_info):
                        return include_arguments(
                            ComplexityClass.constant(),
                            f"Generator '{site.callee_name}' advances once with constant body work",
                        )
                    reason = f"Work before the first yield of generator '{site.callee_name}' cannot be bounded statically"
                    return ComplexityClass.unknown(), False, reason
                if site.generator_consumption == "unknown":
                    reason = f"Consumption of generator '{site.callee_name}' by a dynamic consumer is unresolved"
                    return ComplexityClass.unknown(), False, reason
                if not site.is_consumed_generator:
                    return include_arguments(
                        ComplexityClass.constant(),
                        f"Generator '{site.callee_name}' instantiated without consumption; body deferred",
                    )

            if callee_info and callee_info.is_async_generator and not site.is_consumed_generator:
                return include_arguments(arg_time, f"Async generator '{site.callee_name}' created without advancement; body deferred")

            if callee_info and callee_info.is_async and not site.is_awaited:
                return include_arguments(arg_time, f"Coroutine '{site.callee_name}' created without await; execution deferred")

            callee_cost = self.computed_costs.get(site.callee_id)
            if callee_cost:
                if (callee_info and callee_info.is_generator and site.generator_consumption == "full"
                        and (not callee_cost.cost_model_complete or callee_cost.time_complexity.category in ("unknown", "unsupported"))):
                    reason = f"Full iteration cost of generator '{site.callee_name}' is unresolved"
                    return ComplexityClass.unknown(reason), False, reason
                resolved_cost = callee_cost.time_complexity
                node = callee_info.node if callee_info else None

                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    parameters = list(node.args.posonlyargs) + list(node.args.args)
                    if (
                        len(parameters) == 1
                        and not node.args.vararg
                        and not node.args.kwarg
                        and not node.args.kwonlyargs
                        and len(node.body) == 1
                        and isinstance(node.body[0], ast.For)
                    ):
                        parameter_name = parameters[0].arg
                        loop = node.body[0]
                        call = site.call_node
                        argument = None

                        if call is not None:
                            if len(call.args) == 1 and not call.keywords:
                                argument = call.args[0]
                            elif (
                                not call.args
                                and len(call.keywords) == 1
                                and call.keywords[0].arg == parameter_name
                            ):
                                argument = call.keywords[0].value

                        if (
                            isinstance(argument, ast.Constant)
                            and isinstance(argument.value, int)
                            and not isinstance(argument.value, bool)
                            and isinstance(loop.iter, ast.Call)
                            and isinstance(loop.iter.func, ast.Name)
                            and loop.iter.func.id == "range"
                            and len(loop.iter.args) == 1
                            and not loop.iter.keywords
                            and isinstance(loop.iter.args[0], ast.Name)
                            and loop.iter.args[0].id == parameter_name
                            and len(loop.body) == 1
                            and isinstance(loop.body[0], ast.Pass)
                            and not loop.orelse
                        ):
                            resolved_cost = ComplexityClass.constant()

                if not callee_cost.cost_model_complete or resolved_cost.category == "unknown":
                    reason = f"Cost of resolved user function '{site.callee_name}' cannot be bounded statically"
                    return ComplexityClass.unknown(reason), False, reason

                description = (f"Full delegated iteration of generator '{site.callee_name}'"
                               if site.delegation is not None else f"Resolved to user function '{site.callee_name}'")
                return include_arguments(resolved_cost, description)

            return include_arguments(ComplexityClass.constant(), f"Self or mutual recursive call to '{site.callee_name}'")

        if (site.unresolved_reason or "").startswith(f"{UNRESOLVED_PREFIX}:"):
            # A property getter may run here but which one is not established
            # (issue #118): report that instead of an external-call message.
            reason = (
                f"unresolved property access '{site.callee_name}' on line {site.lineno}: "
                f"{describe_unresolved_reason(site.unresolved_reason)}"
            )
            return ComplexityClass.unknown(reason), False, reason

        is_super_call = bool(
            site.call_node
            and self.index.is_canonical_builtin_super_call(
                site.caller_id, site.call_node
            )
        )

        if site.unresolved_reason == "builtin:deque_constructor":
            call = site.call_node
            iterable = bool(call.args or any(k.arg != "maxlen" for k in call.keywords))
            return include_arguments(
                ComplexityClass.linear() if iterable else ComplexityClass.constant(),
                "collections.deque() construction with established standard-library origin",
            )

        # Resolve built-in functions without misclassifying super() calls.
        if not is_super_call and (
            site.callee_name in BUILTIN_OPERATIONS
            or site.callee_name in BUILTIN_COST_MODEL
        ):
            cost, valid, description = self._resolve_builtin_function_cost(site)
            if not valid:
                return cost, False, description
            return include_arguments(cost, description)

        if not is_super_call:
            string_cost = self._string_call_profile(site)
            if string_cost is not None:
                return include_arguments(string_cost.time, string_cost.explanation)

        # Apply a container model only to the type/method pair established
        # by the call graph. Unknown and incompatible receivers stay partial.
        if (not is_super_call and site.call_node
                and isinstance(site.call_node.func, ast.Attribute)
                and site.callee_name in BUILTIN_CONTAINER_METHODS):
            receiver = site.container_receiver
            if receiver is None:
                reason = f"{site.callee_name}() receiver has no established compatible built-in container or source-method target"
                return ComplexityClass.unknown(reason), False, reason
            caller_info = self.index.functions.get(site.caller_id)
            cost, valid, description = self._resolve_container_method_cost(
                site.call_node, site.callee_name, caller_info.node if caller_info else None,
                receiver.kind,
            )
            if valid:
                return include_arguments(cost, f"{description}; receiver evidence: {receiver.basis}")
            return cost, False, description

        return (
            ComplexityClass.unknown(f"unresolved external call '{site.callee_name}'"),
            False,
            f"unresolved external call '{site.callee_name}' on line {site.lineno}",
        )
