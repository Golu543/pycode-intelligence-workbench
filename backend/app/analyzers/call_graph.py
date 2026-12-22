import ast
from collections import deque
from typing import Dict, Any, Iterator, List, Optional, Set, Tuple
from app.analyzers.function_index import (
    FunctionIndex,
    FunctionInfo,
    TRUSTED_CLASS_DECORATORS,
    TRUSTED_FUNCTION_DECORATORS,
    _function_annotations,
    _immediately_invoked_lambdas,
    bound_names,
    iter_binding_nodes,
)
from app.analyzers.property_resolution import (
    PropertyResolver,
    unresolved_reason_code,
)

from app.analyzers.generator_delegation import Delegation, DelegationResolver

from app.analyzers.container_receivers import BUILTIN_CONTAINER_METHODS, ContainerReceivers, Receiver


class CallSite:
    """Represents a specific function invocation site in the AST."""

    def __init__(
        self,
        caller_id: str,
        callee_id: Optional[str],
        callee_name: str,
        lineno: int,
        col_offset: int,
        is_in_loop: bool = False,
        loop_depth: int = 0,
        enclosing_loop_id: Optional[str] = None,
        arg_descriptions: Optional[List[str]] = None,
        arg_classifications: Optional[List[Dict[str, Any]]] = None,
        is_resolved: bool = True,
        unresolved_reason: Optional[str] = None,
        call_node: Optional[ast.Call] = None,
        is_awaited: bool = False,
        is_consumed_generator: bool = False,
        is_builtin: bool = False,
        is_in_async_loop: bool = False,
        generator_consumption: str = "deferred",
        container_receiver: Optional[Receiver] = None,
        delegation: Optional[Delegation] = None,
    ):
        self.caller_id = caller_id
        self.callee_id = callee_id
        self.callee_name = callee_name
        self.lineno = lineno
        self.col_offset = col_offset
        self.is_in_loop = is_in_loop
        self.loop_depth = loop_depth
        self.enclosing_loop_id = enclosing_loop_id
        self.arg_descriptions = arg_descriptions or []
        self.arg_classifications = arg_classifications or []
        self.is_resolved = is_resolved
        self.unresolved_reason = unresolved_reason
        self.call_node = call_node
        self.is_awaited = is_awaited
        self.is_consumed_generator = is_consumed_generator
        self.generator_consumption = generator_consumption
        self.delegation = delegation
        self.is_builtin = is_builtin
        self.container_receiver = container_receiver
        self.is_in_async_loop = is_in_async_loop

    def to_dict(self) -> Dict[str, Any]:
        return {
            "caller_id": self.caller_id,
            "callee_id": self.callee_id,
            "callee_name": self.callee_name,
            "lineno": self.lineno,
            "col_offset": self.col_offset,
            "is_in_loop": self.is_in_loop,
            "loop_depth": self.loop_depth,
            "is_resolved": self.is_resolved,
            "unresolved_reason": self.unresolved_reason,
            "args": self.arg_descriptions,
            "arg_classifications": self.arg_classifications,
            "is_awaited": self.is_awaited,
            "is_consumed_generator": self.is_consumed_generator,
            "generator_consumption": self.generator_consumption,
            "is_builtin": self.is_builtin,
            "is_in_async_loop": self.is_in_async_loop,
        }


class RecursionComponent:
    """Represents a recursion strongly connected component (direct or mutual)."""

    def __init__(self, component_id: int, functions: List[str], is_mutual: bool = False):
        self.component_id = component_id
        self.functions = functions
        self.is_mutual = is_mutual
        self.is_solvable: bool = False
        self.solved_complexity: Optional[str] = None
        self.explanation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "component_id": self.component_id,
            "functions": self.functions,
            "is_mutual": self.is_mutual,
            "is_solvable": self.is_solvable,
            "solved_complexity": self.solved_complexity,
            "explanation": self.explanation,
        }


class CallGraph:
    """Constructs and analyzes the interprocedural static call graph."""

    def __init__(self, function_index: FunctionIndex):
        self.index = function_index
        self.container_receivers = ContainerReceivers(function_index)
        self.delegation_resolver = DelegationResolver(function_index)
        self.call_sites: List[CallSite] = []
        self.adj_list: Dict[str, Set[str]] = {fid: set() for fid in self.index.functions}
        self.reverse_adj_list: Dict[str, Set[str]] = {fid: set() for fid in self.index.functions}
        self.unresolved_calls: List[CallSite] = []
        # Class-creation behaviour (custom metaclass, class decorator,
        # __init_subclass__) whose cost is not modelled, per executing scope:
        # {"caller_id", "line", "class_name", "reason"}.
        self.dynamic_class_definitions: List[Dict[str, Any]] = []
        # Resolves non-call attribute reads to the property getter they run.
        self.property_resolver = PropertyResolver(self.index)
        self.sccs: List[List[str]] = []
        self.recursion_components: List[RecursionComponent] = []
        self.func_to_scc: Dict[str, int] = {}
        self._build_graph()
        self._compute_sccs()

    def _build_graph(self):
        """Extracts call sites from each function (and module) body and links resolved edges."""
        # Process module-level statements
        self._extract_calls_from_scope(
            caller_id="<module>",
            statements=self.index.module_statements
        )

        # Process each indexed function body
        for func_id, func_info in self.index.functions.items():
            if func_id == "<module>":
                continue
            if isinstance(func_info.node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._extract_calls_from_scope(
                    caller_id=func_id,
                    statements=func_info.node.body
                )

    def _extract_calls_from_scope(self, caller_id: str, statements: List[ast.stmt]):
        """Walks statements within a function or module scope, tracking loop nesting and call sites."""
        loop_stack: List[ast.AST] = []
        # Lambdas whose body runs right away (see function_index); all other
        # lambda bodies are deferred and their calls are not this scope's.
        immediate_lambdas: Set[int] = set()
        parent_stack: List[ast.AST] = []
        # Depth of class bodies being walked: their variable annotations run.
        class_depth = [0]
        # Names bound by an enclosing comprehension, immediately invoked lambda
        # or class body being walked: they hide the scope's own bindings, so
        # they carry no receiver evidence from the enclosing function.
        shadow_frames: List[Set[str]] = []

        def shadowed_now() -> frozenset:
            return frozenset().union(*shadow_frames) if shadow_frames else frozenset()

        caller_info = self.index.functions.get(caller_id)
        caller_params = set(caller_info.parameters) if caller_info else set()

        class ScopeCallVisitor(ast.NodeVisitor):
            def __init__(self, outer: "CallGraph"):
                self.outer = outer

            def visit(self, node: ast.AST):
                parent_stack.append(node)
                try:
                    super().visit(node)
                finally:
                    parent_stack.pop()

            def visit_For(self, node: ast.For):
                self.visit(node.iter)
                self.visit(node.target)
                loop_stack.append(node)
                for stmt in node.body:
                    self.visit(stmt)
                loop_stack.pop()
                for stmt in node.orelse:
                    self.visit(stmt)

            def visit_AsyncFor(self, node: ast.AsyncFor):
                self.visit(node.iter)
                self.visit(node.target)
                loop_stack.append(node)
                for stmt in node.body:
                    self.visit(stmt)
                loop_stack.pop()
                for stmt in node.orelse:
                    self.visit(stmt)

            def visit_While(self, node: ast.While):
                loop_stack.append(node)
                self.visit(node.test)
                for stmt in node.body:
                    self.visit(stmt)
                loop_stack.pop()
                for stmt in node.orelse:
                    self.visit(stmt)

            def _visit_comprehension_construct(self, generators: List[ast.comprehension], inner_nodes: List[ast.AST]):
                pushed = 0
                targets: Set[str] = set()
                shadow_frames.append(targets)
                try:
                    for gen in generators:
                        self.visit(gen.iter)
                        loop_stack.append(gen)
                        pushed += 1
                        self.visit(gen.target)
                        for n in ast.walk(gen.target):
                            if isinstance(n, ast.Name):
                                targets.add(n.id)
                        for if_expr in gen.ifs:
                            self.visit(if_expr)
                    for n in inner_nodes:
                        self.visit(n)
                finally:
                    shadow_frames.pop()
                    for _ in range(pushed):
                        loop_stack.pop()

            def visit_GeneratorExp(self, node: ast.GeneratorExp):
                if any(gen.is_async for gen in node.generators) or self._generator_consumption(node) == "full":
                    self._visit_comprehension_construct(node.generators, [node.elt])
                else:
                    # Creating a generator expression evaluates its outer iterable,
                    # while filters, later clauses and its element stay deferred.
                    self.visit(node.generators[0].iter)

            def visit_ListComp(self, node: ast.ListComp):
                self._visit_comprehension_construct(node.generators, [node.elt])

            def visit_SetComp(self, node: ast.SetComp):
                self._visit_comprehension_construct(node.generators, [node.elt])

            def visit_DictComp(self, node: ast.DictComp):
                self._visit_comprehension_construct(node.generators, [node.key, node.value])

            # Decorator expressions and default argument expressions evaluate at definition time in the enclosing scope
            def visit_FunctionDef(self, node: ast.FunctionDef):
                # A trusted decorator's application is understood; its
                # arguments still run. Other decorators run as written.
                for dec in node.decorator_list:
                    for part in self.outer.index.decorator_executable_parts(dec, TRUSTED_FUNCTION_DECORATORS):
                        self.visit(part)
                for d in node.args.defaults + [kd for kd in node.args.kw_defaults if kd]:
                    self.visit(d)
                if self.outer.index.eager_annotations:
                    for ann in _function_annotations(node):
                        self.visit(ann)
                # Function body is deferred, so do not visit node.body here

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
                # A trusted decorator's application is understood; its
                # arguments still run. Other decorators run as written.
                for dec in node.decorator_list:
                    for part in self.outer.index.decorator_executable_parts(dec, TRUSTED_FUNCTION_DECORATORS):
                        self.visit(part)
                for d in node.args.defaults + [kd for kd in node.args.kw_defaults if kd]:
                    self.visit(d)
                if self.outer.index.eager_annotations:
                    for ann in _function_annotations(node):
                        self.visit(ann)
                # Async function body is deferred, so do not visit node.body here

            # A class statement runs its decorators, bases, keywords and body
            # in the enclosing scope when it executes. Methods defined in the
            # body are handled by visit_FunctionDef (definition-time parts only).
            def visit_ClassDef(self, node: ast.ClassDef):
                for dec in node.decorator_list:
                    for part in self.outer.index.decorator_executable_parts(dec, TRUSTED_CLASS_DECORATORS):
                        self.visit(part)
                for base in node.bases:
                    self.visit(base)
                for kw in node.keywords:
                    self.visit(kw.value)
                class_depth[0] += 1
                # Names the class body binds hide module/function names of the
                # same spelling for the statements in that body.
                body_names: Set[str] = set()
                for bound in iter_binding_nodes(node.body, eager_annotations=self.outer.index.eager_annotations):
                    if isinstance(bound, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        body_names.add(bound.name)
                    else:
                        body_names.update(bound_names(bound))
                shadow_frames.append(body_names)
                try:
                    for stmt in node.body:
                        self.visit(stmt)
                finally:
                    shadow_frames.pop()
                    class_depth[0] -= 1
                for line, reason in self.outer.index.class_definition_effects(node):
                    self.outer.dynamic_class_definitions.append({
                        "caller_id": caller_id,
                        "line": line,
                        "class_name": node.name,
                        "loop_depth": len(loop_stack),
                        "reason": reason,
                    })

            def visit_Lambda(self, node: ast.Lambda):
                # Defaults run when the lambda is created; the body only when
                # it is invoked, which is recognised for (lambda: ...)() and
                # key= callbacks of sorted/min/max/.sort.
                for d in node.args.defaults + [kd for kd in node.args.kw_defaults if kd]:
                    self.visit(d)
                if id(node) in immediate_lambdas:
                    params = {
                        a.arg
                        for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                    }
                    params.update(a.arg for a in (node.args.vararg, node.args.kwarg) if a is not None)
                    shadow_frames.append(params)
                    try:
                        self.visit(node.body)
                    finally:
                        shadow_frames.pop()

            def visit_AnnAssign(self, node: ast.AnnAssign):
                self.visit(node.target)
                # Local variable annotations never run; module- and class-level
                # ones run unless annotations are postponed.
                if (caller_id == "<module>" or class_depth[0]) and self.outer.index.eager_annotations:
                    self.visit(node.annotation)
                if node.value is not None:
                    self.visit(node.value)

            def visit_AugAssign(self, node: ast.AugAssign):
                # ``obj.prop += 1`` reads the current value (the getter) and
                # then writes it back; the receiver expression runs once.
                if isinstance(node.target, ast.Attribute):
                    self._record_property_read(node.target, as_read=True)
                    self.visit(node.target.value)
                else:
                    self.visit(node.target)
                self.visit(node.value)

            def visit_Attribute(self, node: ast.Attribute):
                # A non-call attribute read may run a property getter. Writes and
                # deletions run a setter/deleter instead and are not getter calls.
                is_call_func = len(parent_stack) >= 2 and isinstance(parent_stack[-2], ast.Call) and parent_stack[-2].func is node
                if not is_call_func:
                    self._record_property_read(node)
                if not is_call_func and self.outer.index.is_canonical_builtin_super_receiver(caller_id, node.value):
                    # Canonical `super()` has no arguments; skipping generic_visit avoids
                    # emitting a spurious `unresolved_external:super` site on `super().prop`.
                    return
                self.generic_visit(node)

            def _record_property_read(self, node: ast.Attribute, as_read: bool = False):
                access = self.outer.property_resolver.resolve(
                    caller_id, node, shadowed_now(), as_read=as_read
                )
                if not (access.is_resolved or access.is_unresolved):
                    return
                is_in_loop = len(loop_stack) > 0
                loop_depth = len(loop_stack)
                enclosing_loop_id = (
                    f"loop@{getattr(loop_stack[-1], 'lineno', node.lineno)}" if loop_stack else None
                )
                if access.getter is not None:
                    getter = access.getter
                    site = CallSite(
                        caller_id=caller_id,
                        callee_id=getter.func_id,
                        callee_name=f"{getter.name}",
                        lineno=node.lineno,
                        col_offset=node.col_offset,
                        is_in_loop=is_in_loop,
                        loop_depth=loop_depth,
                        enclosing_loop_id=enclosing_loop_id,
                        arg_descriptions=[],
                        arg_classifications=[],
                        is_resolved=True,
                        call_node=None,
                        is_builtin=False,
                    )
                    self.outer.call_sites.append(site)
                    self.outer.adj_list.setdefault(caller_id, set()).add(getter.func_id)
                    self.outer.reverse_adj_list.setdefault(getter.func_id, set()).add(caller_id)
                    self.outer.index.functions[caller_id].call_sites.append(site)
                    return
                # A property of this name exists but the receiver or member is not
                # established: one unresolved site, never one edge per candidate.
                # The dotted name keeps it from matching a built-in by name.
                try:
                    expression = ast.unparse(node)
                except Exception:  # pragma: no cover - unparse failure on odd trees
                    expression = f"<expr>.{node.attr}"
                if "." not in expression:
                    expression = f"<expr>.{node.attr}"
                site = CallSite(
                    caller_id=caller_id,
                    callee_id=None,
                    callee_name=expression[:80],
                    lineno=node.lineno,
                    col_offset=node.col_offset,
                    is_in_loop=is_in_loop,
                    loop_depth=loop_depth,
                    enclosing_loop_id=enclosing_loop_id,
                    arg_descriptions=[],
                    arg_classifications=[],
                    is_resolved=False,
                    unresolved_reason=unresolved_reason_code(node.attr, access.reason),
                    call_node=None,
                    is_builtin=False,
                )
                self.outer.call_sites.append(site)
                self.outer.unresolved_calls.append(site)
                self.outer.index.functions[caller_id].call_sites.append(site)

            def visit_YieldFrom(self, node: ast.YieldFrom):
                profile = self.outer.delegation_resolver.resolve(caller_id, node.value)
                # Eager operand evaluation is still visited normally. For a
                # proven generator, its existing call site carries the cost;
                # otherwise one separate site represents delegated advancement.
                first = len(self.outer.call_sites)
                self.visit(node.value)
                if profile.kind == "generator":
                    return
                operand = next((s for s in self.outer.call_sites[first:] if s.call_node is node.value), None)
                known = profile.kind != "unknown"
                site = CallSite(
                    caller_id=caller_id, callee_id=None, callee_name="yield from",
                    lineno=node.lineno, col_offset=node.col_offset,
                    is_in_loop=bool(loop_stack), loop_depth=len(loop_stack),
                    enclosing_loop_id=(f"loop@{getattr(loop_stack[-1], 'lineno', node.lineno)}" if loop_stack else None),
                    arg_classifications=operand.arg_classifications if operand else [],
                    is_resolved=False, is_builtin=known,
                    unresolved_reason="builtin:yield_from" if known else "unresolved_yield_from",
                    is_in_async_loop=any(isinstance(loop, ast.AsyncFor) for loop in loop_stack),
                    delegation=profile,
                )
                self.outer.call_sites.append(site)
                self.outer.index.functions[caller_id].call_sites.append(site)
                if not known:
                    self.outer.unresolved_calls.append(site)

            def _generator_consumption(self, node: ast.AST) -> str:
                """Follow direct iterator arguments without assuming consumption by dynamic calls."""
                current = node
                for parent in reversed(parent_stack[:-1]):
                    if isinstance(parent, ast.YieldFrom) and parent.value is current:
                        profile = self.outer.delegation_resolver.resolve(caller_id, parent.value)
                        return "full" if current is node and profile.kind == "generator" else "unknown"
                    if isinstance(parent, (ast.For, ast.AsyncFor)) and parent.iter is current:
                        return "full"
                    if isinstance(parent, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                        if any(gen.iter is current for gen in parent.generators):
                            if not isinstance(parent, ast.GeneratorExp):
                                return "full"
                            current = parent
                            continue
                    if isinstance(parent, ast.Call) and current in parent.args:
                        _, reason = self.outer.index.resolve_call(caller_id, parent)
                        if not reason or not reason.startswith("builtin:"):
                            return "unknown"
                        name = reason.removeprefix("builtin:")
                        scope = caller_info
                        while scope is not None:
                            if name in scope.local_variables:
                                return "unknown"
                            scope = self.outer.index.functions.get(scope.parent_scope_id)
                        module = self.outer.index.module_func
                        if module is not None and name in module.local_variables:
                            return "unknown"
                        if name == "zip" or (
                            parent.args[0] is current
                            and (name == "enumerate" or (name in ("iter", "aiter") and len(parent.args) == 1))
                        ):
                            current = parent
                            continue
                        if parent.args[0] is current:
                            if name in ("next", "anext"):
                                return "one"
                            if name in ("min", "max") and len(parent.args) != 1:
                                return "deferred"
                            if name in ("list", "set", "tuple", "sum", "sorted", "min", "max", "all", "any"):
                                return "full"
                        return "unknown"
                    if isinstance(parent, (ast.keyword, ast.Starred)):
                        return "unknown"
                    return "deferred"
                return "deferred"

            def visit_Call(self, node: ast.Call):
                immediate_lambdas.update(id(lam) for lam in _immediately_invoked_lambdas(node))
                callee_info, unresolved_reason = self.outer.index.resolve_call(caller_id, node)
                callee_name = self.outer._extract_callee_name(node.func)
                delegation = None
                if len(parent_stack) >= 2 and isinstance(parent_stack[-2], ast.YieldFrom):
                    profile = self.outer.delegation_resolver.resolve(caller_id, node)
                    if profile.kind == "generator":
                        delegation = profile
                    elif callee_info is not None and callee_info.is_generator:
                        # The ordinary name resolver alone is insufficient proof
                        # that this call invokes a particular generator.
                        callee_info, unresolved_reason = None, "unproven_yield_from_target"

                # Check if this call is the iterator expression of the innermost loop
                is_in_iter_header = False
                if loop_stack:
                    innermost = loop_stack[-1]
                    if isinstance(innermost, (ast.For, ast.AsyncFor, ast.comprehension)):
                        if innermost.iter is node or any(n is node for n in ast.walk(innermost.iter)):
                            is_in_iter_header = True

                effective_loop_stack = loop_stack[:-1] if is_in_iter_header else loop_stack
                is_in_loop = len(effective_loop_stack) > 0
                loop_depth = len(effective_loop_stack)
                is_in_async_loop = any(
                    isinstance(l, ast.AsyncFor)
                    or (isinstance(l, ast.comprehension) and getattr(l, "is_async", 0) == 1)
                    for l in effective_loop_stack
                )
                enclosing_loop_id = (
                    f"loop@{getattr(effective_loop_stack[-1], 'lineno', node.lineno)}"
                    if effective_loop_stack
                    else None
                )

                # Extract loop iteration variables and bound variables
                active_loop_vars: Set[str] = set()
                enclosing_loop_bound_vars: Set[str] = set()
                for loop in effective_loop_stack:
                    if isinstance(loop, (ast.For, ast.AsyncFor, ast.comprehension)):
                        if isinstance(loop.target, ast.Name):
                            active_loop_vars.add(loop.target.id)
                        elif isinstance(loop.target, ast.Tuple):
                            for elt in loop.target.elts:
                                if isinstance(elt, ast.Name):
                                    active_loop_vars.add(elt.id)
                        for n in ast.walk(loop.iter):
                            if isinstance(n, ast.Name):
                                enclosing_loop_bound_vars.add(n.id)
                    elif isinstance(loop, ast.While):
                        for n in ast.walk(loop.test):
                            if isinstance(n, ast.Name):
                                enclosing_loop_bound_vars.add(n.id)

                # Keyword arguments are call arguments too: a keyword-only
                # parameter can only be supplied by keyword, so classifying
                # node.args alone could never propagate it (issue #42). The
                # **kwargs unpacking (a keyword with arg=None) is included as well.
                call_args = list(node.args) + [kw.value for kw in node.keywords]
                arg_descs = [self.outer._describe_argument(a) for a in call_args]
                arg_classifications = self.outer._classify_call_arguments(
                    call_args, caller_params, active_loop_vars, enclosing_loop_bound_vars
                )

                # Check if call is directly awaited
                is_awaited = False
                if len(parent_stack) >= 2 and isinstance(parent_stack[-2], ast.Await):
                    is_awaited = True

                consumption = self._generator_consumption(node)
                is_super_call = self.outer.index.is_canonical_builtin_super_call(caller_id, node)

                receiver = None
                # Preserve already resolved source targets (including super).
                # Lambda/class/comprehension-local bindings are not represented
                # by the caller's lexical function id.
                if (callee_info is None and not is_super_call
                        and isinstance(node.func, ast.Attribute)
                        and callee_name in BUILTIN_CONTAINER_METHODS
                        and not class_depth[0]
                        and not any(isinstance(p, (ast.Lambda, ast.ListComp, ast.SetComp,
                                                   ast.DictComp, ast.GeneratorExp))
                                    for p in parent_stack[:-1])):
                    receiver, target = self.outer.container_receivers.method(caller_id, node)
                    if target is not None:
                        callee_info, unresolved_reason = target, None
                    elif receiver is not None:
                        unresolved_reason = f"builtin_container:{receiver.kind}.{callee_name}"

                if (callee_info is None and not class_depth[0]
                        and not any(isinstance(p, (ast.Lambda, ast.ListComp, ast.SetComp,
                                                   ast.DictComp, ast.GeneratorExp))
                                    for p in parent_stack[:-1])
                        and self.outer.container_receivers.is_deque_constructor(node)):
                    unresolved_reason = "builtin:deque_constructor"

                is_builtin = bool(
                    (unresolved_reason and unresolved_reason.startswith("builtin:"))
                    or receiver is not None
                )

                if callee_info is not None:
                    callee_id = callee_info.func_id
                    site = CallSite(
                        caller_id=caller_id,
                        callee_id=callee_id,
                        callee_name=callee_info.name,
                        lineno=node.lineno,
                        col_offset=node.col_offset,
                        is_in_loop=is_in_loop,
                        loop_depth=loop_depth,
                        enclosing_loop_id=enclosing_loop_id,
                        arg_descriptions=arg_descs,
                        arg_classifications=arg_classifications,
                        is_resolved=True,
                        call_node=node,
                        is_awaited=is_awaited,
                        is_consumed_generator=consumption in ("one", "full"),
                        generator_consumption=consumption,
                        delegation=delegation,
                        is_builtin=False,
                        is_in_async_loop=is_in_async_loop,
                    )
                    self.outer.call_sites.append(site)
                    self.outer.adj_list.setdefault(caller_id, set()).add(callee_id)
                    self.outer.reverse_adj_list.setdefault(callee_id, set()).add(caller_id)
                    self.outer.index.functions[caller_id].call_sites.append(site)
                else:
                    site = CallSite(
                        caller_id=caller_id,
                        callee_id=None,
                        callee_name=callee_name,
                        lineno=node.lineno,
                        col_offset=node.col_offset,
                        is_in_loop=is_in_loop,
                        loop_depth=loop_depth,
                        enclosing_loop_id=enclosing_loop_id,
                        arg_descriptions=arg_descs,
                        arg_classifications=arg_classifications,
                        is_resolved=False,
                        unresolved_reason=unresolved_reason,
                        call_node=node,
                        is_awaited=is_awaited,
                        is_consumed_generator=consumption in ("one", "full"),
                        generator_consumption=consumption,
                        is_builtin=is_builtin,
                        container_receiver=receiver,
                        is_in_async_loop=is_in_async_loop,
                    )
                    self.outer.call_sites.append(site)
                    # Only register true unresolved external calls without cost models
                    if not is_builtin:
                        self.outer.unresolved_calls.append(site)
                    self.outer.index.functions[caller_id].call_sites.append(site)

                if is_super_call:
                    # Visit call arguments only so the inner `super()` expression
                    # does not create a spurious unresolved_external:super site.
                    for arg in node.args:
                        self.visit(arg)
                    for kw in node.keywords:
                        self.visit(kw)
                else:
                    self.generic_visit(node)

        visitor = ScopeCallVisitor(self)
        for stmt in statements:
            visitor.visit(stmt)

    def _classify_call_arguments(
        self,
        args: List[ast.AST],
        caller_params: Set[str],
        active_loop_vars: Set[str],
        enclosing_loop_bound_vars: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        enclosing_loop_bound_vars = enclosing_loop_bound_vars or set()
        classifications: List[Dict[str, Any]] = []
        for a in args:
            # Unpack *args so the wrapped name is classified like a plain
            # argument (issue #42); a Starred node alone fell through to UNKNOWN.
            if isinstance(a, ast.Starred):
                a = a.value
            if isinstance(a, ast.Constant):
                classifications.append({"category": "CONSTANT", "detail": str(a.value)})
            elif isinstance(a, ast.Name):
                if a.id in active_loop_vars:
                    classifications.append({"category": "LOOP_VARIABLE_SIZE", "detail": a.id})
                elif a.id in caller_params:
                    if enclosing_loop_bound_vars and a.id not in enclosing_loop_bound_vars:
                        classifications.append({"category": "INDEPENDENT_INPUT_SIZE", "detail": a.id})
                    else:
                        classifications.append({"category": "SAME_INPUT_SIZE", "detail": a.id})
                else:
                    classifications.append({"category": "COLLECTION_ALIAS", "detail": a.id})
            elif isinstance(a, ast.Subscript) and isinstance(a.slice, ast.Slice):
                slice_vars = {n.id for n in ast.walk(a.slice) if isinstance(n, ast.Name)}
                if slice_vars & active_loop_vars:
                    classifications.append({"category": "LOOP_VARIABLE_SIZE", "detail": "slice_with_loop_var"})
                else:
                    classifications.append({"category": "COLLECTION_SLICE", "detail": "slice"})
            elif isinstance(a, ast.BinOp):
                bin_vars = {n.id for n in ast.walk(a) if isinstance(n, ast.Name)}
                if bin_vars & active_loop_vars:
                    classifications.append({"category": "LOOP_VARIABLE_SIZE", "detail": "binop_loop_var"})
                elif bin_vars & caller_params:
                    classifications.append({"category": "DERIVED_SYMBOLIC_SIZE", "detail": "binop_caller_param"})
                else:
                    classifications.append({"category": "UNKNOWN", "detail": "binop_unknown"})
            else:
                classifications.append({"category": "UNKNOWN", "detail": "complex_expr"})
        return classifications

    def _extract_callee_name(self, func_node: ast.AST) -> str:
        if isinstance(func_node, ast.Name):
            return func_node.id
        elif isinstance(func_node, ast.Attribute):
            return func_node.attr
        return "<dynamic>"

    def _describe_argument(self, arg_node: ast.AST) -> str:
        """Classifies an argument passed at a call site to evaluate input size scaling."""
        if isinstance(arg_node, ast.Constant):
            return f"constant:{arg_node.value}"
        if isinstance(arg_node, ast.Name):
            return f"var:{arg_node.id}"
        if isinstance(arg_node, ast.Subscript) and isinstance(arg_node.slice, ast.Slice):
            return "slice"
        if isinstance(arg_node, ast.BinOp):
            if isinstance(arg_node.op, (ast.Sub, ast.FloorDiv, ast.Div, ast.RShift)):
                return "reduced_expression"
            return "binary_op"
        if isinstance(arg_node, ast.Call):
            return "nested_call"
        return "unknown"

    def _compute_sccs(self):
        """Finds Strongly Connected Components using Tarjan's algorithm.

        Produces SCCs in topological order (callees before callers / bottom-up).

        The traversal is iterative: it keeps an explicit work stack instead of
        recursing once per call-chain level, so its depth is not bounded by
        Python's interpreter recursion limit. Callees are visited in the same
        order as the classic recursive formulation, so SCC membership and
        ordering are unchanged.
        """
        index_counter = 0
        stack: List[str] = []
        on_stack: Set[str] = set()
        indices: Dict[str, int] = {}
        lowlinks: Dict[str, int] = {}
        scc_list: List[List[str]] = []

        vertices = [fid for fid in self.index.functions.keys() if fid != "<module>"]

        def visit(v: str) -> Tuple[str, Iterator[str]]:
            """Assigns v its DFS index and returns its frame for the work stack."""
            nonlocal index_counter
            indices[v] = index_counter
            lowlinks[v] = index_counter
            index_counter += 1
            stack.append(v)
            on_stack.add(v)
            return v, iter(sorted(self.adj_list.get(v, set())))

        for root in vertices:
            if root in indices:
                continue
            # Each frame is (vertex, iterator over its remaining callees); the
            # iterator remembers where to resume after a callee is finished.
            work: List[Tuple[str, Iterator[str]]] = [visit(root)]
            while work:
                v, callees = work[-1]
                descended = False
                for w in callees:
                    if w == "<module>":
                        continue
                    if w not in indices:
                        work.append(visit(w))
                        descended = True
                        break
                    elif w in on_stack:
                        lowlinks[v] = min(lowlinks[v], indices[w])
                if descended:
                    continue

                # All callees of v are done: v's frame returns.
                work.pop()
                if lowlinks[v] == indices[v]:
                    scc = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        scc.append(w)
                        if w == v:
                            break
                    scc.sort()
                    scc_list.append(scc)
                if work:
                    parent = work[-1][0]
                    lowlinks[parent] = min(lowlinks[parent], lowlinks[v])

        self.sccs = scc_list
        # Map each function to its SCC index
        for scc_idx, scc in enumerate(self.sccs):
            for fid in scc:
                self.func_to_scc[fid] = scc_idx

            # Check if this SCC represents recursion
            if len(scc) > 1:
                # Mutual recursion
                for fid in scc:
                    if fid in self.index.functions:
                        self.index.functions[fid].is_recursive = True
                comp = RecursionComponent(
                    component_id=scc_idx,
                    functions=scc,
                    is_mutual=True
                )
                comp.explanation = f"Mutual recursion cycle detected across {len(scc)} functions: {', '.join(scc)}"
                self.recursion_components.append(comp)
            elif len(scc) == 1:
                fid = scc[0]
                # Direct recursion if self-loop exists
                if fid in self.adj_list.get(fid, set()):
                    if fid in self.index.functions:
                        self.index.functions[fid].is_recursive = True
                    comp = RecursionComponent(
                        component_id=scc_idx,
                        functions=scc,
                        is_mutual=False
                    )
                    comp.explanation = f"Direct recursive function '{self.index.functions[fid].name}'"
                    self.recursion_components.append(comp)

    def get_reachable_from(self, root_id: str) -> Set[str]:
        """Returns the set of all function IDs reachable from root_id in the call graph."""
        visited: Set[str] = {root_id}
        queue = deque([root_id])
        while queue:
            curr = queue.popleft()
            for callee in self.adj_list.get(curr, set()):
                if callee not in visited:
                    visited.add(callee)
                    queue.append(callee)
        return visited

    def get_root_functions(self) -> List[str]:
        """Identifies functions that are not called by any other user function (in-degree 0 from user functions)."""
        roots = []
        for fid in self.index.functions:
            if fid == "<module>":
                continue
            # Look at callers other than itself
            external_callers = {c for c in self.reverse_adj_list.get(fid, set()) if c != fid and c != "<module>"}
            if not external_callers:
                roots.append(fid)
        return roots

    def to_mermaid(self) -> str:
        """Generates a GitHub-flavored Mermaid flowchart diagram of the call graph."""
        lines = ["flowchart TD"]
        # Nodes
        for fid, finfo in self.index.functions.items():
            if fid == "<module>":
                lines.append('    module["&lt;module&gt; (Module Entry)"]')
            else:
                rec_label = " [Recursive]" if finfo.is_recursive else ""
                clean_id = fid.replace("@", "_").replace(":", "_").replace(".", "_")
                lines.append(f'    {clean_id}["{finfo.name} ({finfo.func_type}){rec_label}"]')

        # Edges
        for site in self.call_sites:
            if site.is_resolved and site.callee_id:
                src = "module" if site.caller_id == "<module>" else site.caller_id.replace("@", "_").replace(":", "_").replace(".", "_")
                tgt = "module" if site.callee_id == "<module>" else site.callee_id.replace("@", "_").replace(":", "_").replace(".", "_")
                label = f"line {site.lineno}"
                if site.is_in_loop:
                    label += f" (in loop d={site.loop_depth})"
                lines.append(f'    {src} -->|"{label}"| {tgt}')

        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "functions": [f.to_dict() for f in self.index.functions.values()],
            "call_sites": [c.to_dict() for c in self.call_sites],
            "unresolved_calls": [c.to_dict() for c in self.unresolved_calls],
            "recursion_components": [r.to_dict() for r in self.recursion_components],
            "scc_count": len(self.sccs),
            "mermaid": self.to_mermaid(),
        }
