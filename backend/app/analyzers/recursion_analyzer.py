import ast
from typing import Dict, Any, List, Optional, Tuple, Set
from app.analyzers.complexity_classes import ComplexityClass
from app.analyzers.function_index import (
    FunctionIndex,
    _extract_parameters,
    _function_annotations,
    annotations_evaluated_eagerly,
    iter_execution_nodes,
    iter_scope_nodes,
)
from app.analyzers.operation_analyzer import _constant_int_value
from app.analyzers.recurrence_solver import LoopBranching, RecurrenceRelation, RecurrenceSolver

_TRUSTED_MEMOIZATION_DECORATORS = frozenset({"functools.cache", "functools.lru_cache"})


class RecursionCallSite:
    """Detailed record of a single recursive call site in the AST."""

    def __init__(
        self,
        call_id: str,
        lineno: int,
        arg_snippets: List[str],
        is_in_loop: bool = False,
        loop_bound: Optional[str] = None,
        branch_context: str = "main",
    ):
        self.call_id = call_id
        self.lineno = lineno
        self.arg_snippets = arg_snippets
        self.is_in_loop = is_in_loop
        self.loop_bound = loop_bound
        self.branch_context = branch_context


class AllocationInfo:
    """Holds cost and structural type invariants for heap allocations."""

    def __init__(self, cost: ComplexityClass, is_exact_builtin: bool = True, has_primitive_elements: bool = True):
        self.cost = cost
        self.is_exact_builtin = is_exact_builtin
        self.has_primitive_elements = has_primitive_elements


class RecursionAnalyzer:
    """Extracts call sites, control-flow execution paths, argument transformations, and symbolic recurrences."""

    def analyze(self, tree: ast.AST) -> List[RecurrenceRelation]:
        results: List[RecurrenceRelation] = []
        function_index = FunctionIndex.from_ast(tree)

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func_name = node.name
                rel = self._analyze_function(node, func_name, tree, function_index=function_index)
                if rel is not None:
                    # Solve the extracted recurrence relation
                    solved_rel = RecurrenceSolver.solve(rel)
                    results.append(solved_rel)

        return results

    @staticmethod
    def _is_recursive_call(node: ast.AST, func_name: str) -> bool:
        return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == func_name

    def _is_func_name_shadowed(self, func_node: ast.AST, func_name: str) -> bool:
        """Returns True if func_name is rebound locally inside func_node's own lexical scope."""
        if not isinstance(func_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return False
        if func_name in _extract_parameters(func_node.args)["parameters"]:
            return True
        global_or_nonlocal: Set[str] = set()
        bound_names: Set[str] = set()
        for child in iter_scope_nodes(func_node.body):
            if isinstance(child, (ast.Global, ast.Nonlocal)):
                global_or_nonlocal.update(child.names)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound_names.add(child.name)
            elif isinstance(child, (ast.Import, ast.ImportFrom)):
                for alias in child.names:
                    bound_names.add(alias.asname or alias.name)
            else:
                bound_names.update(self._extract_targets_from_node(child))
        return func_name in (bound_names - global_or_nonlocal)

    def _analyze_function(
        self,
        func_node: ast.FunctionDef,
        func_name: str,
        module_node: Optional[ast.AST] = None,
        function_index: Optional[FunctionIndex] = None,
    ) -> Optional[RecurrenceRelation]:
        if self._is_func_name_shadowed(func_node, func_name):
            return None

        eager = annotations_evaluated_eagerly(module_node) if isinstance(module_node, ast.Module) else True

        # 1. Collect all recursive calls within this function's own execution scope
        recursive_calls: List[ast.Call] = [
            child
            for child in iter_execution_nodes(func_node.body, scope="function", eager_annotations=eager)
            if self._is_recursive_call(child, func_name)
        ]

        if not recursive_calls:
            return None

        param_names = (
            [arg.arg for arg in getattr(func_node.args, "posonlyargs", [])]
            + [arg.arg for arg in func_node.args.args]
            + ([func_node.args.vararg.arg] if func_node.args.vararg is not None else [])
            + [arg.arg for arg in func_node.args.kwonlyargs]
            + ([func_node.args.kwarg.arg] if func_node.args.kwarg is not None else [])
        )
        total_call_sites = len(recursive_calls)

        # 2. Calculate worst-case branching factor along any single execution path
        worst_case_branches = self._calculate_worst_case_branches(
            func_node.body, func_name, eager_annotations=eager
        )
        if worst_case_branches == 0:
            worst_case_branches = total_call_sites

        if function_index is None and module_node is not None:
            function_index = FunctionIndex.from_ast(module_node)

        # 3. Check if any recursive call executes repeatedly inside a loop (e.g. for i in range(n): f(n-1)).
        # This is needed before memoization detection: a bounded cache that
        # is safe for a single chain can still evict states a loop revisits.
        in_loop, loop_bound = self._check_recursion_in_loop(
            func_node, func_name, eager_annotations=eager
        )

        # 4. Check for memoization (e.g. @functools.cache, @functools.lru_cache, or memo[key] dictionary usage)
        (
            has_memoization,
            state_space,
            is_bounded_cache,
            bounded_cache_capacity,
            cache_eviction_risk,
            memoization_status,
            memoization_evidence,
        ) = self._inspect_memoization(
            func_node,
            param_names,
            worst_case_branches,
            eager_annotations=eager,
            function_index=function_index,
            recursion_in_loop=in_loop,
        )

        # 5. Analyze argument transformations across recursive calls
        reduction_type, step_size = self._analyze_argument_transformations(
            func_node, recursive_calls, param_names, worst_case_branches, eager_annotations=eager
        )

        if in_loop:
            reduction_type = "in_loop"
            loop_branching = self._derive_loop_branching(func_node, recursive_calls, module_node)
        else:
            loop_branching = None

        # 6. Check for leaf output materialization and full output retention
        # e.g. result.append(list(current)) -> leaf output work O(n), retains all outputs
        leaf_output_work, retains_all = self._inspect_leaf_and_output(
            func_node, param_names, eager_annotations=eager
        )

        # 7. Check local non-recursive work per frame (e.g. slicing, loop, etc.)
        local_work = self._inspect_local_work(func_node)

        # 8. Check local allocations per frame and whether they are released before recursive calls
        local_alloc, alloc_released = self._inspect_recursive_local_allocations(func_node, func_name, module_node)

        # 9. Check cache payload semantics (shared vs unique argument/return allocations)
        has_shared_arg, has_unique_arg, has_shared_ret, has_fresh_ret, has_cross_role_alias, arg_payload, ret_payload = (
            self._inspect_cache_payload_semantics(func_node, param_names, func_name, eager_annotations=eager)
        )

        # Canonical input size variable
        canonical_var = "n"
        if param_names:
            first_p = param_names[0]
            if first_p in ("m", "k", "W"):
                canonical_var = first_p

        cache_params = {"memo", "cache", "dp", "visited", "seen", "table", "store"}
        input_params = [p for p in param_names if p.lower() not in cache_params]
        if not input_params:
            input_params = [canonical_var]
        elif len(input_params) == 1 and input_params[0].lower() in ("arr", "lst", "nums", "items", "data", "values"):
            input_params = [canonical_var]

        rel = RecurrenceRelation(
            func_name=func_name,
            branching_factor=worst_case_branches,
            total_call_sites=total_call_sites,
            reduction_type=reduction_type,
            step_size=step_size,
            local_work=local_work,
            has_memoization=has_memoization,
            state_space=state_space,
            parameter_names=input_params,
            leaf_output_work=leaf_output_work,
            retains_all_outputs=retains_all,
            recursion_inside_loop_size=loop_bound,
            is_bounded_cache=is_bounded_cache,
            bounded_cache_capacity=bounded_cache_capacity,
            cache_eviction_risk=cache_eviction_risk,
            memoization_status=memoization_status,
            memoization_evidence=memoization_evidence,
            local_allocation_work=local_alloc,
            allocation_released_before_recursion=alloc_released,
            has_shared_argument=has_shared_arg,
            has_unique_argument_allocation=has_unique_arg,
            has_shared_return_object=has_shared_ret,
            has_fresh_return_allocation=has_fresh_ret,
            argument_payload_class=arg_payload,
            return_payload_class=ret_payload,
            has_cross_role_alias=has_cross_role_alias,
            loop_branching=loop_branching,
        )

        return rel

    @staticmethod
    def _loop_repeated_nodes(loop_node: ast.AST) -> List[ast.AST]:
        """Returns AST nodes evaluated repeatedly per loop iteration.

        For ``for`` and ``async for``, only ``body`` repeats across iterations
        (``iter`` runs once before looping and ``orelse`` runs at most once after).
        For ``while``, both ``test`` and ``body`` repeat on every iteration while
        ``orelse`` runs at most once after loop termination.
        """
        if isinstance(loop_node, ast.While):
            return [loop_node.test, *loop_node.body]
        if isinstance(loop_node, (ast.For, ast.AsyncFor)):
            return list(loop_node.body)
        return []

    def _calculate_worst_case_branches(
        self, stmts: List[ast.stmt], func_name: str, eager_annotations: bool = True
    ) -> int:
        """Computes the maximum number of recursive calls that execute along any single control-flow path."""
        calls_on_path = 0
        try_types: Tuple[type, ...] = (ast.Try,) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())

        for stmt in stmts:
            if isinstance(stmt, ast.If):
                # Count calls in the test condition (always evaluated)
                test_calls = self._count_calls_in_expr(stmt.test, func_name, eager_annotations=eager_annotations)
                # Either body executes OR orelse executes
                body_calls = self._calculate_worst_case_branches(
                    stmt.body, func_name, eager_annotations=eager_annotations
                )
                orelse_calls = (
                    self._calculate_worst_case_branches(stmt.orelse, func_name, eager_annotations=eager_annotations)
                    if stmt.orelse
                    else 0
                )
                calls_on_path += test_calls + max(body_calls, orelse_calls)

            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                iter_calls = self._count_calls_in_expr(stmt.iter, func_name, eager_annotations=eager_annotations)
                loop_calls = self._calculate_worst_case_branches(
                    stmt.body, func_name, eager_annotations=eager_annotations
                )
                orelse_calls = (
                    self._calculate_worst_case_branches(stmt.orelse, func_name, eager_annotations=eager_annotations)
                    if stmt.orelse
                    else 0
                )
                calls_on_path += iter_calls + loop_calls + orelse_calls

            elif isinstance(stmt, ast.While):
                test_calls = self._count_calls_in_expr(stmt.test, func_name, eager_annotations=eager_annotations)
                loop_calls = self._calculate_worst_case_branches(
                    stmt.body, func_name, eager_annotations=eager_annotations
                )
                orelse_calls = (
                    self._calculate_worst_case_branches(stmt.orelse, func_name, eager_annotations=eager_annotations)
                    if stmt.orelse
                    else 0
                )
                calls_on_path += test_calls + loop_calls + orelse_calls

            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                ctx_calls = sum(
                    self._count_calls_in_expr(item.context_expr, func_name, eager_annotations=eager_annotations)
                    for item in stmt.items
                )
                body_calls = self._calculate_worst_case_branches(
                    stmt.body, func_name, eager_annotations=eager_annotations
                )
                calls_on_path += ctx_calls + body_calls

            elif isinstance(stmt, try_types):
                try_normal = self._calculate_worst_case_branches(
                    stmt.body, func_name, eager_annotations=eager_annotations
                ) + (
                    self._calculate_worst_case_branches(stmt.orelse, func_name, eager_annotations=eager_annotations)
                    if stmt.orelse
                    else 0
                )
                handler_max = max(
                    (
                        self._calculate_worst_case_branches(h.body, func_name, eager_annotations=eager_annotations)
                        for h in stmt.handlers
                    ),
                    default=0,
                )
                final_calls = (
                    self._calculate_worst_case_branches(stmt.finalbody, func_name, eager_annotations=eager_annotations)
                    if stmt.finalbody
                    else 0
                )
                calls_on_path += max(try_normal, handler_max) + final_calls

            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                subj_calls = self._count_calls_in_expr(stmt.subject, func_name, eager_annotations=eager_annotations)
                case_max = max(
                    (
                        (
                            self._count_calls_in_expr(c.guard, func_name, eager_annotations=eager_annotations)
                            if c.guard
                            else 0
                        )
                        + self._calculate_worst_case_branches(c.body, func_name, eager_annotations=eager_annotations)
                        for c in stmt.cases
                    ),
                    default=0,
                )
                calls_on_path += subj_calls + case_max

            elif isinstance(stmt, (ast.Assign, ast.AugAssign)):
                calls_on_path += self._count_calls_in_expr(stmt.value, func_name, eager_annotations=eager_annotations)

            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value:
                    calls_on_path += self._count_calls_in_expr(stmt.value, func_name, eager_annotations=eager_annotations)

            elif isinstance(stmt, ast.Expr):
                calls_on_path += self._count_calls_in_expr(stmt.value, func_name, eager_annotations=eager_annotations)

            elif isinstance(stmt, ast.Return):
                if stmt.value:
                    calls_on_path += self._count_calls_in_expr(stmt.value, func_name, eager_annotations=eager_annotations)

            elif isinstance(stmt, ast.Raise):
                if stmt.exc:
                    calls_on_path += self._count_calls_in_expr(stmt.exc, func_name, eager_annotations=eager_annotations)

            elif isinstance(stmt, ast.Assert):
                calls_on_path += self._count_calls_in_expr(stmt.test, func_name, eager_annotations=eager_annotations)

            elif isinstance(stmt, ast.ClassDef):
                header_exprs = list(stmt.decorator_list) + list(stmt.bases) + [kw.value for kw in stmt.keywords]
                header_calls = sum(
                    self._count_calls_in_expr(expr, func_name, eager_annotations=eager_annotations)
                    for expr in header_exprs
                )
                body_calls = self._calculate_worst_case_branches(
                    stmt.body, func_name, eager_annotations=eager_annotations
                )
                calls_on_path += header_calls + body_calls

            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                def_exprs = (
                    list(stmt.decorator_list)
                    + list(stmt.args.defaults)
                    + [d for d in stmt.args.kw_defaults if d is not None]
                )
                if eager_annotations:
                    def_exprs += _function_annotations(stmt)
                calls_on_path += sum(
                    self._count_calls_in_expr(expr, func_name, eager_annotations=eager_annotations)
                    for expr in def_exprs
                )

        return calls_on_path

    def _count_calls_in_expr(self, node: ast.AST, func_name: str, eager_annotations: bool = True) -> int:
        count = 0
        for child in iter_execution_nodes([node], scope="function", eager_annotations=eager_annotations):
            if self._is_recursive_call(child, func_name):
                count += 1
        return count

    def _check_recursion_in_loop(
        self, func_node: ast.AST, func_name: str, eager_annotations: bool = True
    ) -> Tuple[bool, Optional[str]]:
        roots = (
            list(func_node.body)
            if isinstance(func_node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module))
            else [func_node]
        )
        for node in iter_execution_nodes(roots, scope="function", eager_annotations=eager_annotations):
            if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                repeated = self._loop_repeated_nodes(node)
                for child in iter_execution_nodes(repeated, scope="function", eager_annotations=eager_annotations):
                    if self._is_recursive_call(child, func_name):
                        # Extract loop bound
                        bound = "n"
                        if isinstance(node, (ast.For, ast.AsyncFor)) and isinstance(node.iter, ast.Call):
                            if isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range" and node.iter.args:
                                bound = ast.unparse(node.iter.args[-1]) if hasattr(ast, "unparse") else "n"
                        return True, bound
        return False, None

    def _derive_loop_branching(
        self, func_node: ast.FunctionDef, recursive_calls: List[ast.Call], module_node: Optional[ast.AST]
    ) -> LoopBranching:
        """Prove cardinality for a single, unconditionally iterated recursive loop."""
        if (not isinstance(func_node, ast.FunctionDef) or not isinstance(module_node, ast.Module)
                or func_node not in module_node.body):
            return None

        loops = [
            stmt for stmt in func_node.body
            if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While))
            and set(recursive_calls).issubset(iter_execution_nodes(self._loop_repeated_nodes(stmt)))
        ]
        if len(loops) != 1:
            return None

        loop = loops[0]
        if isinstance(loop, ast.AsyncFor):
            # Dynamic async streams have unknown cardinality and must remain unresolved.
            return None

        if isinstance(loop, ast.For) and self._is_static_empty_iterable(loop.iter):
            return 0
        if isinstance(loop, ast.While) and isinstance(loop.test, ast.Constant) and not loop.test.value:
            return 0

        if func_node.args.posonlyargs or not func_node.args.args:
            return None
        parameter = func_node.args.args[0].arg
        for node in iter_execution_nodes(func_node.body):
            if isinstance(node, (ast.Yield, ast.YieldFrom)):
                return None
            if (isinstance(node, ast.Name) and node.id in (parameter, func_node.name)
                    and isinstance(node.ctx, (ast.Store, ast.Del))):
                return None

        straight_line = (ast.Expr, ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Pass)
        prefix = func_node.body[:func_node.body.index(loop)]
        base_cases = [stmt for stmt in prefix if self._is_countdown_base_case(stmt, parameter)]
        if any(not isinstance(stmt, straight_line) and stmt not in base_cases for stmt in prefix):
            return None

        if isinstance(loop, ast.For):
            iterations = self._static_range_iterations(loop, func_node, module_node)
            if iterations == 0:
                return 0

        if loop.orelse:
            return None
        # These straight-line statements make each recursive call run once per iteration.
        if any(not isinstance(stmt, straight_line) for stmt in loop.body):
            return None
        if any(isinstance(node, (ast.BoolOp, ast.IfExp, ast.comprehension, ast.Lambda, ast.Yield, ast.YieldFrom))
               for node in ast.walk(loop)):
            return None
        for call in recursive_calls:
            arg = call.args[0] if call.args else next((kw.value for kw in call.keywords if kw.arg == parameter), None)
            if not (isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Sub)
                    and isinstance(arg.left, ast.Name) and arg.left.id == parameter
                    and _constant_int_value(arg.right) == 1):
                return None

        if isinstance(loop, ast.For):
            return self._derive_for_range_branching(
                loop, func_node, module_node, parameter, base_cases, len(recursive_calls)
            )
        return self._derive_while_counter_branching(
            loop, prefix, parameter, base_cases, len(recursive_calls)
        )

    @staticmethod
    def _is_static_empty_iterable(iterable: ast.AST) -> bool:
        if isinstance(iterable, (ast.List, ast.Tuple, ast.Set)):
            return len(iterable.elts) == 0
        if isinstance(iterable, ast.Dict):
            return len(iterable.keys) == 0
        if isinstance(iterable, ast.Constant) and isinstance(iterable.value, (str, bytes)):
            return len(iterable.value) == 0
        return False

    def _has_unshadowed_range(self, func_node: ast.FunctionDef, module_node: ast.Module) -> bool:
        shadowed, _, _, _, _ = self._collect_shadowed_builtins_and_sys(func_node, module_node)
        if "range" in shadowed:
            return False
        return not any(
            isinstance(node, ast.Name) and node.id == "range" and isinstance(node.ctx, (ast.Store, ast.Del))
            for node in iter_execution_nodes(module_node.body, scope="module")
        )

    def _parse_range_parts(
        self, loop: ast.For, func_node: ast.FunctionDef, module_node: ast.Module
    ) -> Optional[Tuple[int, ast.AST, int]]:
        iterable = loop.iter
        if not (isinstance(iterable, ast.Call) and isinstance(iterable.func, ast.Name)
                and iterable.func.id == "range" and 1 <= len(iterable.args) <= 3 and not iterable.keywords):
            return None
        if not self._has_unshadowed_range(func_node, module_node):
            return None
        args = iterable.args
        start = 0 if len(args) == 1 else _constant_int_value(args[0])
        stop = args[0] if len(args) == 1 else args[1]
        step = _constant_int_value(args[2]) if len(args) == 3 else 1
        if start is None or step is None or step == 0:
            return None
        return start, stop, step

    def _static_range_iterations(
        self, loop: ast.For, func_node: ast.FunctionDef, module_node: ast.Module
    ) -> Optional[int]:
        parts = self._parse_range_parts(loop, func_node, module_node)
        if parts is None:
            return None
        start, stop, step = parts
        stop_value = _constant_int_value(stop)
        if stop_value is None:
            return None
        try:
            return len(range(start, stop_value, step))
        except OverflowError:
            return None

    def _derive_for_range_branching(
        self,
        loop: ast.For,
        func_node: ast.FunctionDef,
        module_node: ast.Module,
        parameter: str,
        base_cases: List[ast.stmt],
        call_count: int,
    ) -> LoopBranching:
        parts = self._parse_range_parts(loop, func_node, module_node)
        if parts is None:
            return None
        start, stop, step = parts
        iterations = self._static_range_iterations(loop, func_node, module_node)
        if iterations is not None:
            if iterations == 0:
                return 0
            # A constant-sized loop needs a base case before recursion starts.
            if not base_cases:
                return None
            branches = iterations * call_count
            # ComplexityClass stores numeric exponential bases as floats.
            return branches if int(float(branches)) == branches else None

        if (start, step, call_count) == (0, 1, 1) and isinstance(stop, ast.Name) and stop.id == parameter:
            return "input_size"
        return None

    @staticmethod
    def _parse_while_counter_test(test: ast.AST, parameter: str) -> Optional[Tuple[str, str, ast.AST]]:
        if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1):
            return None
        op = test.ops[0]
        left, right = test.left, test.comparators[0]

        def _is_one_or_zero(node: ast.AST, expected: int) -> bool:
            return _constant_int_value(node) == expected

        # Countdown: counter > 0 / 0 < counter / counter >= 1 / 1 <= counter
        if isinstance(op, ast.Gt) and isinstance(left, ast.Name) and _is_one_or_zero(right, 0):
            return (left.id, "down", right) if left.id != parameter else None
        if isinstance(op, ast.Lt) and isinstance(right, ast.Name) and _is_one_or_zero(left, 0):
            return (right.id, "down", left) if right.id != parameter else None
        if isinstance(op, ast.GtE) and isinstance(left, ast.Name) and _is_one_or_zero(right, 1):
            return (left.id, "down", right) if left.id != parameter else None
        if isinstance(op, ast.LtE) and isinstance(right, ast.Name) and _is_one_or_zero(left, 1):
            return (right.id, "down", left) if right.id != parameter else None

        # Countup: counter < bound / bound > counter
        if isinstance(op, ast.Lt) and isinstance(left, ast.Name):
            return (left.id, "up", right) if left.id != parameter else None
        if isinstance(op, ast.Gt) and isinstance(right, ast.Name):
            return (right.id, "up", left) if right.id != parameter else None
        return None

    @staticmethod
    def _is_unit_counter_update(stmt: ast.stmt, counter: str, direction: str) -> bool:
        expected_op = ast.Sub if direction == "down" else ast.Add
        if isinstance(stmt, ast.AugAssign):
            return (
                isinstance(stmt.target, ast.Name)
                and stmt.target.id == counter
                and isinstance(stmt.op, expected_op)
                and _constant_int_value(stmt.value) == 1
            )
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            t = stmt.targets[0]
            if isinstance(t, ast.Name) and t.id == counter and isinstance(stmt.value, ast.BinOp):
                return (
                    isinstance(stmt.value.op, expected_op)
                    and isinstance(stmt.value.left, ast.Name)
                    and stmt.value.left.id == counter
                    and _constant_int_value(stmt.value.right) == 1
                )
        return False

    def _derive_while_counter_branching(
        self,
        loop: ast.While,
        prefix: List[ast.stmt],
        parameter: str,
        base_cases: List[ast.stmt],
        call_count: int,
    ) -> LoopBranching:
        parsed = self._parse_while_counter_test(loop.test, parameter)
        if parsed is None:
            return None
        counter, direction, bound_node = parsed

        # Find the initial assignment to `counter` in the straight-line prefix.
        init_expr: Optional[ast.AST] = None
        for stmt in prefix:
            mutated = any(
                isinstance(n, ast.Name) and n.id == counter and isinstance(n.ctx, (ast.Store, ast.Del))
                for n in iter_execution_nodes([stmt])
            )
            if not mutated:
                continue
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                init_expr = stmt.value
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                init_expr = stmt.value
            else:
                return None

        if init_expr is None:
            return None

        # Verify `counter` is updated exactly once in loop.body via unit step in the right direction.
        counter_mut_stmts = [
            stmt for stmt in loop.body
            if any(
                isinstance(n, ast.Name) and n.id == counter and isinstance(n.ctx, (ast.Store, ast.Del))
                for n in iter_execution_nodes([stmt])
            )
        ]
        if len(counter_mut_stmts) != 1 or not self._is_unit_counter_update(counter_mut_stmts[0], counter, direction):
            return None

        if direction == "down":
            if isinstance(init_expr, ast.Name) and init_expr.id == parameter and call_count == 1:
                return "input_size"
            init_val = _constant_int_value(init_expr)
            if init_val is not None:
                if init_val <= 0:
                    return 0
                if not base_cases:
                    return None
                branches = init_val * call_count
                return branches if int(float(branches)) == branches else None
            return None

        # direction == "up"
        if _constant_int_value(init_expr) != 0:
            return None
        if isinstance(bound_node, ast.Name) and bound_node.id == parameter and call_count == 1:
            return "input_size"
        bound_val = _constant_int_value(bound_node)
        if bound_val is not None:
            if bound_val <= 0:
                return 0
            if not base_cases:
                return None
            branches = bound_val * call_count
            return branches if int(float(branches)) == branches else None
        return None

    @staticmethod
    def _is_countdown_base_case(stmt: ast.stmt, parameter: str) -> bool:
        if (not isinstance(stmt, ast.If) or stmt.orelse or len(stmt.body) != 1
                or not isinstance(stmt.body[0], ast.Return)):
            return False
        condition = stmt.test
        return (
            isinstance(condition, ast.Compare) and len(condition.ops) == 1
            and isinstance(condition.ops[0], (ast.Eq, ast.Lt, ast.LtE))
            and isinstance(condition.left, ast.Name) and condition.left.id == parameter
            and _constant_int_value(condition.comparators[0]) is not None
        )

    @staticmethod
    def _lru_cache_capacity(
        dec: ast.expr,
    ) -> Tuple[str, Optional[int]]:
        """Classify a trusted ``functools.lru_cache`` decorator's capacity.

        Returns ``("unbounded", None)`` only for ``maxsize=None``,
        ``("bounded", capacity)`` for a proven constant capacity (the
        functools default of 128 applies to a bare decorator and to a call
        without ``maxsize``; non-positive capacities disable caching and are
        normalised to 0), and ``("unknown", None)`` when the capacity is not
        a proven constant.
        """
        if not isinstance(dec, ast.Call):
            return "bounded", 128

        maxsize_node: Optional[ast.expr] = None
        if dec.args:
            if len(dec.args) > 2 or isinstance(dec.args[0], ast.Starred):
                return "unknown", None
            maxsize_node = dec.args[0]
        for kw in dec.keywords:
            if kw.arg == "maxsize":
                if maxsize_node is not None:
                    return "unknown", None
                maxsize_node = kw.value
            elif kw.arg != "typed":
                # ``**kwargs`` or an unrecognised keyword: capacity unproven.
                return "unknown", None

        if maxsize_node is None:
            return "bounded", 128
        if isinstance(maxsize_node, ast.Constant) and maxsize_node.value is None:
            return "unbounded", None
        if isinstance(maxsize_node, ast.Constant) and isinstance(
            maxsize_node.value, bool
        ):
            return "bounded", int(maxsize_node.value)
        capacity = _constant_int_value(maxsize_node)
        if capacity is not None:
            return "bounded", max(capacity, 0)
        return "unknown", None

    def _bounded_cache_working_set_fits(
        self,
        func_node: ast.FunctionDef,
        capacity: int,
        eager_annotations: bool = True,
        function_index: Optional[FunctionIndex] = None,
    ) -> bool:
        """Prove every recursive state's cache key fits in ``capacity``.

        Sound, deliberately narrow proof: for each parameter, every
        recursive-call argument must be the parameter passed unchanged
        (one inherited value), a constant, or ``expr % K`` for a positive
        constant ``K`` where ``expr`` is proven integer-valued with
        built-in modulo semantics (values in ``range(K)``). The integer
        proof is essential: ``value % K`` bounds the result count only
        for built-in integers -- a float operand yields many distinct
        residues and a custom ``__mod__`` can return anything -- so an
        annotated ``float`` parameter, an unannotated parameter, or any
        other unproven operand stays conservative. Integer evidence is
        an ``int``/``bool`` parameter annotation whose name is proven
        to resolve to the built-in type -- a source class, assignment
        or import rebinding ``int`` (or an alias imported from anywhere
        but ``builtins``) withdraws it, as does rebinding the parameter
        to an unproven value -- an integer constant,
        arithmetic composed from proven integers, a local bound once to
        a proven-integer expression, or an unshadowed ``int()``/``len()``
        call (``abs``/``min``/``max`` of proven integers likewise). The
        product of the per-parameter distinct-value bounds then bounds
        the distinct recursive states; if it does not exceed the
        capacity, no completed recursive state can be evicted by another
        recursive state. Anything else is unproven.
        """
        if capacity <= 0:
            return False
        if func_node.args.vararg is not None or func_node.args.kwarg is not None:
            return False

        positional = list(getattr(func_node.args, "posonlyargs", [])) + list(
            func_node.args.args
        )
        params = [arg.arg for arg in positional] + [
            arg.arg for arg in func_node.args.kwonlyargs
        ]
        if not params:
            return False

        defaults: Dict[str, ast.expr] = {}
        positional_defaults = func_node.args.defaults
        for arg, default in zip(
            positional[len(positional) - len(positional_defaults):],
            positional_defaults,
        ):
            defaults[arg.arg] = default
        for arg, default in zip(
            func_node.args.kwonlyargs, func_node.args.kw_defaults
        ):
            if default is not None:
                defaults[arg.arg] = default

        # --- Proven-integer evidence for modulo operands (see docstring).
        all_args = positional + list(func_node.args.kwonlyargs)
        if func_node.args.vararg is not None:
            all_args.append(func_node.args.vararg)
        if func_node.args.kwarg is not None:
            all_args.append(func_node.args.kwarg)

        # Names bound anywhere in the function: a parameter rebound to an
        # unproven value loses its annotation evidence, and a built-in
        # name bound locally is not the built-in.
        bound_names: Set[str] = set()
        store_counts: Dict[str, int] = {}
        shadow_names: Set[str] = set()
        aug_assignments: List[ast.AugAssign] = []
        plain_assignments: Dict[str, List[ast.expr]] = {}
        for node in ast.walk(func_node):
            if isinstance(node, ast.AugAssign) and isinstance(
                node.target, ast.Name
            ):
                aug_assignments.append(node)
            elif isinstance(node, ast.Name) and isinstance(
                node.ctx, (ast.Store, ast.Del)
            ):
                bound_names.add(node.id)
                store_counts[node.id] = store_counts.get(node.id, 0) + 1
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node is not func_node:
                    bound_names.add(node.name)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                bound_names.add(node.name)
            elif isinstance(node, ast.alias):
                bound_names.add((node.asname or node.name).split(".")[0])
        for node in ast.walk(func_node):
            if isinstance(node, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef)) and node is not func_node:
                nested_args = (
                    list(getattr(node.args, "posonlyargs", []))
                    + list(node.args.args)
                    + list(node.args.kwonlyargs)
                )
                if node.args.vararg is not None:
                    nested_args.append(node.args.vararg)
                if node.args.kwarg is not None:
                    nested_args.append(node.args.kwarg)
                shadow_names.update(arg.arg for arg in nested_args)
        for stmt in ast.walk(func_node):
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(
                stmt.targets[0], ast.Name
            ):
                plain_assignments.setdefault(stmt.targets[0].id, []).append(stmt.value)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(
                stmt.target, ast.Name
            ) and stmt.value is not None:
                plain_assignments.setdefault(stmt.target.id, []).append(stmt.value)
        def _builtin_is_proven(name: str) -> bool:
            if name in bound_names or name in params:
                return False
            if function_index is not None:
                # resolve_origin only tracks decorator built-ins, so check
                # the binding map directly: no source binding (or an
                # explicit builtins import) and no wildcard import.
                origins = function_index.name_origins.get(name, set())
                return not getattr(
                    function_index, "_has_module_wildcard_import", False
                ) and origins in (set(), {f"builtins.{name}"})
            return True

        def _annotation_is_int(annotation: Optional[ast.expr]) -> bool:
            """Whether an annotation names the built-in ``int``/``bool``.

            Spelling alone is not proof: a source ``class int``, an
            assignment, or ``from elsewhere import int`` makes the
            annotation name a custom type whose ``__mod__`` need not
            produce a finite residue set. The name must be proven to
            resolve to the built-in -- unbound in this source (or an
            explicit ``builtins`` import, possibly aliased) with no
            wildcard import that could rebind it. Without a function
            index the resolution cannot be verified, so the annotation
            is not trusted.
            """
            if function_index is None:
                return False
            name: Optional[str] = None
            if isinstance(annotation, ast.Name):
                name = annotation.id
            elif isinstance(annotation, ast.Constant) and isinstance(
                annotation.value, str
            ):
                declared = annotation.value.strip()
                name = declared if declared.isidentifier() else None
            elif (
                isinstance(annotation, ast.Attribute)
                and isinstance(annotation.value, ast.Name)
                and annotation.value.id == "builtins"
                and annotation.attr in ("int", "bool")
            ):
                origins = function_index.name_origins.get("builtins", set())
                return (
                    not getattr(
                        function_index, "_has_module_wildcard_import", False
                    )
                    and origins == {"builtins"}
                    and "builtins" not in bound_names
                    and "builtins" not in params
                )
            if name is None or name in bound_names or name in params:
                return False
            if name in ("int", "bool"):
                return _builtin_is_proven(name)
            # An alias is proof only when it is imported from builtins
            # itself: ``from builtins import int as Integer``.
            origins = function_index.name_origins.get(name, set())
            return not getattr(
                function_index, "_has_module_wildcard_import", False
            ) and origins in ({"builtins.int"}, {"builtins.bool"})

        int_names: Set[str] = {
            arg.arg for arg in all_args if _annotation_is_int(arg.annotation)
        }
        # A parameter rebound to an unproven value (or shadowed by a
        # nested parameter) loses its annotation evidence.
        int_names -= shadow_names
        int_names -= bound_names

        def _is_proven_int(expr: ast.expr) -> bool:
            if isinstance(expr, ast.Constant):
                return isinstance(expr.value, (int, bool))
            if isinstance(expr, ast.Name):
                return expr.id in int_names
            if isinstance(expr, ast.UnaryOp):
                if isinstance(expr.op, ast.Not):
                    return True
                return isinstance(
                    expr.op, (ast.UAdd, ast.USub, ast.Invert)
                ) and _is_proven_int(expr.operand)
            if isinstance(expr, ast.BinOp):
                if isinstance(expr.op, ast.Pow):
                    exponent = _constant_int_value(expr.right)
                    return (
                        exponent is not None
                        and exponent >= 0
                        and _is_proven_int(expr.left)
                    )
                return isinstance(
                    expr.op,
                    (
                        ast.Add,
                        ast.Sub,
                        ast.Mult,
                        ast.FloorDiv,
                        ast.Mod,
                        ast.BitAnd,
                        ast.BitOr,
                        ast.BitXor,
                        ast.LShift,
                        ast.RShift,
                    ),
                ) and _is_proven_int(expr.left) and _is_proven_int(expr.right)
            if isinstance(expr, ast.BoolOp):
                return all(_is_proven_int(value) for value in expr.values)
            if isinstance(expr, ast.IfExp):
                return _is_proven_int(expr.body) and _is_proven_int(expr.orelse)
            if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
                fname = expr.func.id
                if fname in ("int", "len") and _builtin_is_proven(fname):
                    return True
                if fname == "abs" and _builtin_is_proven(fname):
                    return len(expr.args) == 1 and _is_proven_int(expr.args[0])
                if fname in ("min", "max") and _builtin_is_proven(fname):
                    return bool(expr.args) and all(
                        _is_proven_int(arg) for arg in expr.args
                    ) and not expr.keywords
            return False

        # Augmented assignment preserves integer evidence only when the
        # operation and right-hand side are proven integer; anything else
        # withdraws it. Locals bound exactly once to a proven-integer
        # expression (and never otherwise rebound) gain evidence. Iterate
        # to a fixpoint so chains of such locals resolve.
        changed = True
        while changed:
            changed = False
            for node in aug_assignments:
                target = node.target.id  # type: ignore[attr-defined]
                if target in int_names and not (
                    isinstance(
                        node.op,
                        (
                            ast.Add,
                            ast.Sub,
                            ast.Mult,
                            ast.FloorDiv,
                            ast.Mod,
                            ast.BitAnd,
                            ast.BitOr,
                            ast.BitXor,
                            ast.LShift,
                            ast.RShift,
                        ),
                    )
                    and _is_proven_int(node.value)
                ):
                    int_names.discard(target)
                    changed = True
            for name, values in plain_assignments.items():
                if (
                    name not in int_names
                    and name not in params
                    and len(values) == 1
                    and store_counts.get(name, 0) == 1
                    and name not in shadow_names
                    and _is_proven_int(values[0])
                    and not any(
                        isinstance(node, ast.AugAssign)
                        and isinstance(node.target, ast.Name)
                        and node.target.id == name
                        for node in aug_assignments
                    )
                ):
                    int_names.add(name)
                    changed = True

        rec_calls = [
            node
            for node in iter_execution_nodes(
                func_node.body, scope="function", eager_annotations=eager_annotations
            )
            if self._is_recursive_call(node, func_node.name)
        ]
        if not rec_calls:
            return False

        constants: Dict[str, Set[Tuple[str, str]]] = {param: set() for param in params}
        modulo_bounds: Dict[str, int] = {param: 0 for param in params}
        unchanged: Set[str] = set()

        for call in rec_calls:
            mapped: Dict[str, List[ast.expr]] = {}
            for parameter_name, argument in self._iter_mapped_call_arguments(
                func_node, call
            ):
                if parameter_name not in constants:
                    return False
                mapped.setdefault(parameter_name, []).append(argument)

            for param in params:
                arguments = mapped.get(param)
                if not arguments:
                    if param not in defaults:
                        return False
                    arguments = [defaults[param]]
                for argument in arguments:
                    if isinstance(argument, ast.Name) and argument.id == param:
                        unchanged.add(param)
                    elif isinstance(argument, ast.Constant) and isinstance(
                        argument.value, (int, float, str, bytes, bool, type(None))
                    ):
                        constants[param].add(
                            (type(argument.value).__name__, repr(argument.value))
                        )
                    elif _constant_int_value(argument) is not None:
                        constants[param].add(
                            ("int", repr(_constant_int_value(argument)))
                        )
                    elif (
                        isinstance(argument, ast.BinOp)
                        and isinstance(argument.op, ast.Mod)
                        and (_constant_int_value(argument.right) or 0) > 0
                        and _is_proven_int(argument.left)
                    ):
                        modulo_bounds[param] = max(
                            modulo_bounds[param],
                            _constant_int_value(argument.right) or 0,
                        )
                    else:
                        return False

        working_set_bound = 1
        for param in params:
            distinct_bound = (
                len(constants[param])
                + modulo_bounds[param]
                + (1 if param in unchanged else 0)
            )
            if distinct_bound <= 0:
                return False
            working_set_bound *= distinct_bound
            if working_set_bound > capacity:
                return False
        return True

    def _recursion_repeated_in_comprehension(
        self, func_node: ast.FunctionDef, eager_annotations: bool = True
    ) -> bool:
        """True when a recursive call sits inside a comprehension, where it
        may execute once per element rather than once per path."""
        for node in iter_execution_nodes(
            func_node.body, scope="function", eager_annotations=eager_annotations
        ):
            if isinstance(
                node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
            ) and any(
                self._is_recursive_call(child, func_node.name)
                for child in ast.walk(node)
            ):
                return True
        return False

    def _detect_memoization(
        self,
        func_node: ast.FunctionDef,
        param_names: List[str],
        worst_case_branches: int = 1,
        eager_annotations: bool = True,
        function_index: Optional[FunctionIndex] = None,
        recursion_in_loop: bool = False,
    ) -> Tuple[bool, Optional[str], bool, Optional[int], bool]:
        """Compatibility wrapper returning the historical five-field result."""
        (
            has_memoization,
            state_space,
            is_bounded_cache,
            bounded_cache_capacity,
            cache_eviction_risk,
            _status,
            _evidence,
        ) = self._inspect_memoization(
            func_node,
            param_names,
            worst_case_branches,
            eager_annotations=eager_annotations,
            function_index=function_index,
            recursion_in_loop=recursion_in_loop,
        )
        return (
            has_memoization,
            state_space,
            is_bounded_cache,
            bounded_cache_capacity,
            cache_eviction_risk,
        )

    @staticmethod
    def _memo_key_dump(node: ast.AST) -> str:
        return ast.dump(node, annotate_fields=False, include_attributes=False)

    @staticmethod
    def _memo_key_snippet(node: ast.AST) -> str:
        try:
            return ast.unparse(node)
        except Exception:
            return ast.dump(node, annotate_fields=False, include_attributes=False)

    def _inspect_memoization(
        self,
        func_node: ast.FunctionDef,
        param_names: List[str],
        worst_case_branches: int = 1,
        eager_annotations: bool = True,
        function_index: Optional[FunctionIndex] = None,
        recursion_in_loop: bool = False,
    ) -> Tuple[bool, Optional[str], bool, Optional[int], bool, str, List[str]]:
        """Detect proven memoization.

        Returns ``(has_memoization, state_space, is_bounded_cache,
        bounded_cache_capacity, cache_eviction_risk)``. A bounded
        ``functools.lru_cache`` (including the default ``maxsize=128``) is
        credited only when eviction cannot force recomputation: a single
        recursive call per path with no loop/comprehension repetition, or a
        recursive working set proven to fit the capacity. Otherwise the
        cache is reported through ``cache_eviction_risk`` and the caller
        keeps the conservative unmemoized recurrence (issue #184).
        """
        repeated_recursion = recursion_in_loop or (
            self._recursion_repeated_in_comprehension(
                func_node, eager_annotations=eager_annotations
            )
        )
        # (is_bounded_cache, capacity) of a trusted cache that was present
        # but not credited; another decorator or an in-body memo dict may
        # still prove memoization.
        uncredited_cache: Optional[Tuple[bool, Optional[int]]] = None

        # Check decorators: only trust @functools.cache / @functools.lru_cache with proven origin
        for dec in func_node.decorator_list:
            target = dec.func if isinstance(dec, ast.Call) else dec
            origin = function_index.resolve_origin(target) if function_index is not None else None
            if origin not in _TRUSTED_MEMOIZATION_DECORATORS:
                continue

            if origin == "functools.cache":
                capacity_kind, capacity = "unbounded", None
            else:
                capacity_kind, capacity = self._lru_cache_capacity(dec)

            if capacity_kind == "bounded" and (capacity or 0) <= 0:
                # maxsize=0 (or negative) disables caching entirely.
                uncredited_cache = (True, 0)
                continue

            if capacity_kind != "unbounded":
                if worst_case_branches > 1 or repeated_recursion:
                    if capacity_kind == "bounded" and capacity is not None and (
                        self._bounded_cache_working_set_fits(
                            func_node,
                            capacity,
                            eager_annotations=eager_annotations,
                            function_index=function_index,
                        )
                    ):
                        return (
                            True,
                            "Θ(1)",
                            True,
                            capacity,
                            False,
                            "proven",
                            [
                                f"Bounded cache decorator '{origin}' retains the proven recursive working set (capacity {capacity})."
                            ],
                        )
                    uncredited_cache = (
                        capacity_kind == "bounded",
                        capacity if capacity_kind == "bounded" else None,
                    )
                    continue
                if capacity_kind == "unknown":
                    # Neither unbounded caching nor a sufficient capacity
                    # is proven; do not claim memoization.
                    uncredited_cache = (False, None)
                    continue
                # Bounded cache, single non-repeated recursive call per
                # path: eviction cannot force recomputation of branching
                # subproblems, so the state-space bound and bounded
                # retained-space accounting below still apply.

            cache_params = {"memo", "cache", "dp", "visited", "seen", "table", "store"}
            input_params = [p for p in param_names if p.lower() not in cache_params]
            is_bounded = capacity_kind == "bounded"

            container_payload_names = {
                "path", "acc", "accumulator", "prefix", "suffix", "curr", "current",
                "trail", "history", "shared", "arr", "lst", "items", "data", "nums",
                "seq", "values", "tuple", "list", "matrix", "grid", "board", "table",
                "graph", "payload"
            }

            if len(input_params) >= 2:
                p1, p2 = input_params[:2]
                if p2.lower() in container_payload_names:
                    state = f"Θ({p1})"
                elif p1.lower() in container_payload_names:
                    state = f"Θ({p2})"
                else:
                    rec_calls = [
                        n for n in iter_execution_nodes(func_node.body, scope="function", eager_annotations=eager_annotations)
                        if self._is_recursive_call(n, func_node.name)
                    ]
                    p1_modified = False
                    p2_modified = False
                    all_calls_modify_both = bool(rec_calls)
                    any_call_modifies_only_one = False

                    for rc in rec_calls:
                        c_p1_mod = False
                        c_p2_mod = False
                        mapped_arguments: Dict[str, List[ast.expr]] = {}

                        for parameter_name, argument in self._iter_mapped_call_arguments(
                            func_node, rc
                        ):
                            mapped_arguments.setdefault(parameter_name, []).append(argument)

                        if p1 in mapped_arguments:
                            if any(
                                not (isinstance(argument, ast.Name) and argument.id == p1)
                                for argument in mapped_arguments[p1]
                            ):
                                c_p1_mod = True

                        if p2 in mapped_arguments:
                            if any(
                                not (isinstance(argument, ast.Name) and argument.id == p2)
                                for argument in mapped_arguments[p2]
                            ):
                                c_p2_mod = True

                        if c_p1_mod:
                            p1_modified = True
                        if c_p2_mod:
                            p2_modified = True

                        if c_p1_mod and c_p2_mod:
                            pass
                        elif c_p1_mod or c_p2_mod:
                            all_calls_modify_both = False
                            any_call_modifies_only_one = True
                        else:
                            all_calls_modify_both = False

                    if not p2_modified:
                        state = f"Θ({p1})"
                    elif all_calls_modify_both and not any_call_modifies_only_one:
                        state = f"Θ(min({p1},{p2}))"
                    else:
                        state = f"Θ({p1}*{p2})"
            else:
                state = "Θ(n)"
            return (
                True,
                state,
                is_bounded,
                capacity if capacity_kind == "bounded" else None,
                False,
                "proven",
                [
                    f"Verified memoization decorator '{origin}' with proven origin and capacity."
                ],
            )

        in_body = self._analyze_in_body_memoization(
            func_node, param_names, eager_annotations
        )
        if in_body[0]:
            # An unbounded explicit memo mapping is independent proof and is
            # not masked by an uncredited bounded decorator on the same function.
            return in_body[0], in_body[1], False, None, False, in_body[3], in_body[4]
        if uncredited_cache is not None:
            evidence = in_body[4] if in_body[3] == "ambiguous" else []
            if not evidence:
                evidence = [
                    "A trusted bounded cache decorator is present, but eviction risk prevents crediting memoization."
                ]
            return (
                False,
                None,
                uncredited_cache[0],
                uncredited_cache[1],
                True,
                "ambiguous",
                evidence,
            )
        return in_body[0], in_body[1], in_body[2], None, False, in_body[3], in_body[4]

    def _analyze_in_body_memoization(
        self,
        func_node: ast.FunctionDef,
        param_names: List[str],
        eager_annotations: bool,
    ) -> Tuple[bool, Optional[str], bool, str, List[str]]:
        """Detect only coherent same-mapping in-body memoization patterns.

        A cache proof requires one mapping name to be used by both a lookup and a
        subscript store, with structurally matching keys tied to recursive state
        and stored values that include recursive results. Incoherent or ambiguous
        cache-like accesses preserve the ordinary recurrence and report diagnostics.
        """
        def is_cache_name(name: str) -> bool:
            lowered = name.lower()
            return any(kw in lowered for kw in ("memo", "cache", "dp"))

        local_exprs: Dict[str, List[ast.expr]] = {}
        for node in iter_execution_nodes(
            func_node.body, scope="function", eager_annotations=eager_annotations
        ):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        local_exprs.setdefault(target.id, []).append(node.value)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                local_exprs.setdefault(node.target.id, []).append(node.value)
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                local_exprs.setdefault(node.target.id, []).append(node.value)

        reads: Dict[str, List[Tuple[str, ast.expr]]] = {}
        guards: Dict[str, List[Tuple[str, ast.expr]]] = {}
        stores: Dict[str, List[Tuple[str, ast.expr, ast.expr, int]]] = {}
        rebinds: Dict[str, List[int]] = {}

        def add_read(map_name: str, key: ast.expr) -> None:
            reads.setdefault(map_name, []).append((self._memo_key_dump(key), key))

        def add_guard(map_name: str, key: ast.expr) -> None:
            guards.setdefault(map_name, []).append((self._memo_key_dump(key), key))

        def add_store(map_name: str, key: ast.expr, value: ast.expr, lineno: int) -> None:
            stores.setdefault(map_name, []).append((self._memo_key_dump(key), key, value, lineno))

        def add_rebind(name: str, lineno: int) -> None:
            rebinds.setdefault(name, []).append(lineno)

        def record_plain_target(target: ast.AST, lineno: int) -> None:
            if isinstance(target, ast.Name) and is_cache_name(target.id):
                add_rebind(target.id, lineno)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for element in target.elts:
                    if isinstance(element, ast.Name) and is_cache_name(element.id):
                        add_rebind(element.id, lineno)

        for node in iter_execution_nodes(
            func_node.body, scope="function", eager_annotations=eager_annotations
        ):
            lineno = getattr(node, "lineno", getattr(func_node, "lineno", 1))
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                if is_cache_name(node.value.id) and isinstance(node.ctx, ast.Load):
                    add_read(node.value.id, node.slice)
            elif isinstance(node, ast.Call):
                func = node.func
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr == "get"
                    and isinstance(func.value, ast.Name)
                    and is_cache_name(func.value.id)
                    and node.args
                ):
                    add_read(func.value.id, node.args[0])
            elif isinstance(node, ast.Compare):
                for op, comparator in zip(node.ops, node.comparators):
                    if (
                        isinstance(op, (ast.In, ast.NotIn))
                        and isinstance(comparator, ast.Name)
                        and is_cache_name(comparator.id)
                    ):
                        add_guard(comparator.id, node.left)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Subscript)
                        and isinstance(target.value, ast.Name)
                        and is_cache_name(target.value.id)
                    ):
                        add_store(target.value.id, target.slice, node.value, lineno)
                    else:
                        record_plain_target(target, lineno)
            elif isinstance(node, ast.AnnAssign):
                if (
                    isinstance(node.target, ast.Subscript)
                    and isinstance(node.target.value, ast.Name)
                    and is_cache_name(node.target.value.id)
                    and node.value is not None
                ):
                    add_store(node.target.value.id, node.target.slice, node.value, lineno)
                else:
                    record_plain_target(node.target, lineno)
            elif isinstance(node, ast.AugAssign):
                record_plain_target(node.target, lineno)
            elif isinstance(node, ast.Delete):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        record_plain_target(target, lineno)

        read_maps = {name for name, entries in reads.items() if entries}
        guard_maps = {name for name, entries in guards.items() if entries}
        store_maps = {name for name, entries in stores.items() if entries}
        lookup_maps = read_maps | guard_maps
        active_maps = lookup_maps | store_maps

        if not active_maps:
            return False, None, False, "none", []

        def expr_depends_on_state(expr: ast.AST, visited: Set[str]) -> bool:
            for sub in iter_execution_nodes(
                [expr], scope="function", eager_annotations=eager_annotations
            ):
                if isinstance(sub, ast.Name):
                    if sub.id in param_names:
                        return True
                    if sub.id in local_exprs and sub.id not in visited:
                        if any(
                            expr_depends_on_state(value, visited | {sub.id})
                            for value in local_exprs[sub.id]
                        ):
                            return True
            return False

        def expr_contains_recursive_result(expr: ast.AST, visited: Set[str]) -> bool:
            for sub in iter_execution_nodes(
                [expr], scope="function", eager_annotations=eager_annotations
            ):
                if self._is_recursive_call(sub, func_node.name):
                    return True
                if isinstance(sub, ast.Name) and sub.id in local_exprs and sub.id not in visited:
                    if any(
                        expr_contains_recursive_result(value, visited | {sub.id})
                        for value in local_exprs[sub.id]
                    ):
                        return True
            return False

        execution_nodes = list(iter_execution_nodes(
            func_node.body, scope="function", eager_annotations=eager_annotations
        ))
        recursive_lines = [
            getattr(node, "lineno", 10**9)
            for node in execution_nodes
            if self._is_recursive_call(node, func_node.name)
        ]
        first_recursive_line = min(recursive_lines) if recursive_lines else None

        def is_direct_cache_read(node: ast.AST, target_map: str, target_key: str) -> bool:
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                return (
                    node.value.id == target_map
                    and self._memo_key_dump(node.slice) == target_key
                )
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == target_map
                and node.args
            ):
                return self._memo_key_dump(node.args[0]) == target_key
            return False

        # Control-flow-aware must-alias tracking. An alias is cache-derived at a
        # use only when every path reaching that use last bound the name to a
        # matching cache read. Branch and loop paths are joined by keeping only
        # bindings proven on both sides, so reassignment, deletion, augmented
        # assignment, and branch- or loop-local rebinding invalidate evidence.
        env_snapshots: Dict[int, Dict[str, List[Tuple[str, str]]]] = {}

        def cache_read_matches_in(expr: Optional[ast.expr]) -> List[Tuple[str, str]]:
            if expr is None:
                return []
            matches: List[Tuple[str, str]] = []
            for sub in iter_execution_nodes(
                [expr], scope="function", eager_annotations=eager_annotations
            ):
                if (
                    isinstance(sub, ast.Subscript)
                    and isinstance(sub.value, ast.Name)
                    and is_cache_name(sub.value.id)
                ):
                    matches.append((sub.value.id, self._memo_key_dump(sub.slice)))
                elif (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "get"
                    and isinstance(sub.func.value, ast.Name)
                    and is_cache_name(sub.func.value.id)
                    and sub.args
                ):
                    matches.append(
                        (sub.func.value.id, self._memo_key_dump(sub.args[0]))
                    )
            return matches

        def clear_target(env: Dict[str, List[Tuple[str, str]]], target: ast.AST) -> None:
            if isinstance(target, ast.Name):
                env.pop(target.id, None)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for element in target.elts:
                    clear_target(env, element)

        def assign_target(
            env: Dict[str, List[Tuple[str, str]]],
            target: ast.AST,
            matches: List[Tuple[str, str]],
        ) -> None:
            if isinstance(target, ast.Name):
                if matches:
                    env[target.id] = list(dict.fromkeys(matches))
                else:
                    env.pop(target.id, None)
            else:
                clear_target(env, target)

        def join_env(
            left: Dict[str, List[Tuple[str, str]]],
            right: Dict[str, List[Tuple[str, str]]],
        ) -> Dict[str, List[Tuple[str, str]]]:
            joined: Dict[str, List[Tuple[str, str]]] = {}
            for name in set(left) & set(right):
                common = [m for m in left[name] if m in right[name]]
                if common:
                    joined[name] = common
            return joined

        def snapshot_tree(nodes: List[ast.AST], env: Dict[str, List[Tuple[str, str]]]) -> None:
            snapshot = {name: list(matches) for name, matches in env.items() if matches}
            for root in nodes:
                if root is None:
                    continue
                env_snapshots[id(root)] = snapshot
                for sub in iter_execution_nodes(
                    [root], scope="function", eager_annotations=eager_annotations
                ):
                    env_snapshots[id(sub)] = snapshot

        def apply_named_exprs(
            expr: Optional[ast.AST], env: Dict[str, List[Tuple[str, str]]]
        ) -> None:
            if expr is None:
                return
            for sub in iter_execution_nodes(
                [expr], scope="function", eager_annotations=eager_annotations
            ):
                if isinstance(sub, ast.NamedExpr):
                    assign_target(env, sub.target, cache_read_matches_in(sub.value))

        try_types: Tuple[type, ...] = (
            (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
        )

        def pattern_names(pattern: ast.AST) -> List[str]:
            names: List[str] = []
            for sub in ast.walk(pattern):
                if isinstance(sub, ast.MatchAs) and sub.name:
                    names.append(sub.name)
                elif isinstance(sub, ast.MatchStar) and sub.name:
                    names.append(sub.name)
                elif isinstance(sub, ast.MatchMapping) and sub.rest:
                    names.append(sub.rest)
            return names

        def block_env(
            stmts: List[ast.stmt], env: Dict[str, List[Tuple[str, str]]]
        ) -> Dict[str, List[Tuple[str, str]]]:
            current = dict(env)
            for stmt in stmts:
                current = statement_env(stmt, current)
            return current

        def statement_env(
            node: ast.AST, env: Dict[str, List[Tuple[str, str]]]
        ) -> Dict[str, List[Tuple[str, str]]]:
            current = dict(env)
            if isinstance(node, ast.Assign):
                snapshot_tree([node.value], current)
                apply_named_exprs(node.value, current)
                read_matches = cache_read_matches_in(node.value)
                for target in node.targets:
                    assign_target(current, target, read_matches)
            elif isinstance(node, ast.AnnAssign):
                if node.value is not None:
                    snapshot_tree([node.value], current)
                    apply_named_exprs(node.value, current)
                assign_target(current, node.target, cache_read_matches_in(node.value))
            elif isinstance(node, ast.AugAssign):
                snapshot_tree([node.value], current)
                apply_named_exprs(node.value, current)
                clear_target(current, node.target)
            elif isinstance(node, ast.Delete):
                for target in node.targets:
                    clear_target(current, target)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    current.pop(bound, None)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "*":
                        # A wildcard import can rebind any local name.
                        current.clear()
                        break
                    current.pop(alias.asname or alias.name, None)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # Defining a nested function or class rebinds its name in this scope;
                # its body belongs to another scope and does not run here.
                current.pop(node.name, None)
            elif isinstance(node, ast.Return):
                if node.value is not None:
                    snapshot_tree([node.value], current)
                    apply_named_exprs(node.value, current)
            elif isinstance(node, ast.Expr):
                snapshot_tree([node.value], current)
                apply_named_exprs(node.value, current)
            elif isinstance(node, ast.Assert):
                snapshot_tree([node.test], current)
                apply_named_exprs(node.test, current)
            elif isinstance(node, ast.Raise) and node.exc is not None:
                snapshot_tree([node.exc], current)
                apply_named_exprs(node.exc, current)
            elif isinstance(node, ast.If):
                snapshot_tree([node.test], current)
                apply_named_exprs(node.test, current)
                body_env = block_env(node.body, current)
                else_env = block_env(node.orelse, current)
                return join_env(body_env, else_env)
            elif isinstance(node, ast.While):
                snapshot_tree([node.test], current)
                apply_named_exprs(node.test, current)
                body_env = block_env(node.body, current)
                after_loop = join_env(current, body_env)
                else_env = block_env(node.orelse, after_loop)
                return join_env(after_loop, else_env)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                snapshot_tree([node.iter], current)
                apply_named_exprs(node.iter, current)
                loop_entry = dict(current)
                clear_target(loop_entry, node.target)
                body_env = block_env(node.body, loop_entry)
                after_loop = join_env(current, body_env)
                else_env = block_env(node.orelse, after_loop)
                return join_env(after_loop, else_env)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    snapshot_tree([item.context_expr], current)
                    apply_named_exprs(item.context_expr, current)
                    if item.optional_vars is not None:
                        clear_target(current, item.optional_vars)
                return block_env(node.body, current)
            elif isinstance(node, try_types):
                body_env = block_env(node.body, current)
                normal_env = block_env(node.orelse, body_env)
                outcomes = [normal_env]
                for handler in node.handlers:
                    handler_env = dict(join_env(current, body_env))
                    if handler.type is not None:
                        snapshot_tree([handler.type], handler_env)
                    if handler.name:
                        handler_env.pop(handler.name, None)
                    outcomes.append(block_env(handler.body, handler_env))
                merged = outcomes[0]
                for outcome in outcomes[1:]:
                    merged = join_env(merged, outcome)
                return block_env(node.finalbody, merged)
            elif isinstance(node, ast.Match):
                snapshot_tree([node.subject], current)
                apply_named_exprs(node.subject, current)
                outcomes = [current]
                for case in node.cases:
                    case_env = dict(current)
                    for name in pattern_names(case.pattern):
                        case_env.pop(name, None)
                    if case.guard is not None:
                        snapshot_tree([case.guard], case_env)
                        apply_named_exprs(case.guard, case_env)
                    outcomes.append(block_env(case.body, case_env))
                merged = outcomes[0]
                for outcome in outcomes[1:]:
                    merged = join_env(merged, outcome)
                return merged
            return current

        block_env(func_node.body, {})

        def alias_matches_at(name: str, use_node: ast.AST) -> List[Tuple[str, str]]:
            snapshot = env_snapshots.get(id(use_node))
            if snapshot is None:
                return []
            return snapshot.get(name, [])

        def expr_is_cache_derived(
            expr: Optional[ast.expr],
            target_map: str,
            target_key: str,
        ) -> bool:
            if expr is None:
                return False
            snapshot = env_snapshots.get(id(expr), {})
            for sub in iter_execution_nodes(
                [expr], scope="function", eager_annotations=eager_annotations
            ):
                if is_direct_cache_read(sub, target_map, target_key):
                    return True
                if isinstance(sub, ast.Name) and any(
                    m == target_map and k == target_key
                    for m, k in snapshot.get(sub.id, [])
                ):
                    return True
            return False

        def subtree_has_recursive_call(nodes: List[ast.AST]) -> bool:
            return any(
                self._is_recursive_call(sub, func_node.name)
                for root in nodes
                for sub in iter_execution_nodes(
                    [root], scope="function", eager_annotations=eager_annotations
                )
            )

        def subtree_has_store(
            nodes: List[ast.AST], target_map: str, target_key: str
        ) -> bool:
            for root in nodes:
                for sub in iter_execution_nodes(
                    [root], scope="function", eager_annotations=eager_annotations
                ):
                    if isinstance(sub, ast.Assign):
                        targets = sub.targets
                    elif isinstance(sub, ast.AnnAssign):
                        targets = [sub.target]
                    else:
                        continue
                    for target in targets:
                        if (
                            isinstance(target, ast.Subscript)
                            and isinstance(target.value, ast.Name)
                            and target.value.id == target_map
                            and self._memo_key_dump(target.slice) == target_key
                        ):
                            return True
            return False

        def branch_has_safe_cached_return(
            nodes: List[ast.AST], target_map: str, target_key: str
        ) -> bool:
            if subtree_has_recursive_call(nodes):
                return False
            for root in nodes:
                for sub in iter_execution_nodes(
                    [root], scope="function", eager_annotations=eager_annotations
                ):
                    if isinstance(sub, ast.Return) and expr_is_cache_derived(
                        sub.value,
                        target_map,
                        target_key,
                    ):
                        return True
            return False

        def has_effective_lookup(target_map: str, target_key: str) -> bool:
            """Prove the cache read guards a path that returns without recursive work."""
            if first_recursive_line is None:
                return True

            def has_later_cached_return(after_line: int) -> bool:
                return any(
                    isinstance(sub, ast.Return)
                    and getattr(sub, "lineno", 0) > after_line
                    and expr_is_cache_derived(
                        sub.value,
                        target_map,
                        target_key,
                    )
                    for sub in execution_nodes
                )

            for node in execution_nodes:
                if not isinstance(node, ast.If):
                    continue
                if getattr(node, "lineno", 10**9) >= first_recursive_line:
                    continue
                test_nodes = list(iter_execution_nodes(
                    [node.test], scope="function", eager_annotations=eager_annotations
                ))
                membership_ops = [
                    sub.ops[0]
                    for sub in test_nodes
                    if isinstance(sub, ast.Compare)
                    and len(sub.ops) == 1
                    and isinstance(sub.ops[0], (ast.In, ast.NotIn))
                    and isinstance(sub.comparators[0], ast.Name)
                    and sub.comparators[0].id == target_map
                    and self._memo_key_dump(sub.left) == target_key
                ]
                if membership_ops:
                    if isinstance(membership_ops[0], ast.In) and branch_has_safe_cached_return(
                        node.body, target_map, target_key
                    ):
                        return True
                    if (
                        isinstance(membership_ops[0], ast.NotIn)
                        and subtree_has_recursive_call(node.body)
                        and subtree_has_store(node.body, target_map, target_key)
                        and has_later_cached_return(
                            getattr(node, "end_lineno", node.lineno)
                        )
                    ):
                        return True

                test_uses_value = any(
                    is_direct_cache_read(sub, target_map, target_key)
                    or (
                        isinstance(sub, ast.Name)
                        and any(
                            m == target_map and k == target_key
                            for m, k in alias_matches_at(sub.id, node.test)
                        )
                    )
                    for sub in test_nodes
                )
                if not test_uses_value:
                    continue
                if branch_has_safe_cached_return(node.body, target_map, target_key):
                    return True
                if branch_has_safe_cached_return(node.orelse, target_map, target_key):
                    return True
                if (
                    (
                        subtree_has_recursive_call(node.body)
                        and subtree_has_store(node.body, target_map, target_key)
                    )
                    or (
                        subtree_has_recursive_call(node.orelse)
                        and subtree_has_store(node.orelse, target_map, target_key)
                    )
                ) and has_later_cached_return(getattr(node, "end_lineno", node.lineno)):
                    return True
            return False

        coherent: List[Tuple[str, ast.expr]] = []
        ambiguity_reasons: List[str] = []

        if lookup_maps and store_maps and (lookup_maps != store_maps or not (lookup_maps & store_maps)):
            ambiguity_reasons.append(
                "Ambiguous memoization pattern: cache-like reads/guards target "
                f"{sorted(lookup_maps)} while stores target {sorted(store_maps)}; "
                "reads and writes must use the same mapping."
            )

        for map_name in sorted(active_maps):
            map_reads = reads.get(map_name, [])
            map_guards = guards.get(map_name, [])
            map_stores = stores.get(map_name, [])

            if map_name in rebinds and (map_reads or map_guards or map_stores):
                ambiguity_reasons.append(
                    f"Ambiguous memoization pattern: mapping '{map_name}' is rebound by an ordinary assignment inside the function."
                )
                continue

            if not map_stores:
                ambiguity_reasons.append(
                    f"Ambiguous memoization pattern: mapping '{map_name}' is read/checked but never populated by a subscript store."
                )
                continue

            if not map_reads:
                ambiguity_reasons.append(
                    f"Ambiguous memoization pattern: mapping '{map_name}' is written but never read as a cached value."
                )
                continue

            if guard_maps and guard_maps != {map_name}:
                ambiguity_reasons.append(
                    f"Ambiguous memoization pattern: membership guards target {sorted(guard_maps)} "
                    f"instead of the stored mapping '{map_name}'."
                )
                continue

            lookup_entries = map_reads + map_guards
            key_dumps = {dump for dump, _ in lookup_entries} | {dump for dump, _, _, _ in map_stores}
            if len(key_dumps) != 1:
                snippets = []
                for _, key in lookup_entries:
                    snippets.append(self._memo_key_snippet(key))
                for _, key, _, _ in map_stores:
                    snippets.append(self._memo_key_snippet(key))
                unique_snippets = list(dict.fromkeys(snippets))
                ambiguity_reasons.append(
                    f"Ambiguous memoization pattern: mapping '{map_name}' uses mismatched lookup/store keys "
                    f"({', '.join(unique_snippets)})."
                )
                continue

            _, key_node = map_reads[0]
            if not expr_depends_on_state(key_node, set()):
                ambiguity_reasons.append(
                    f"Ambiguous memoization pattern: key '{self._memo_key_snippet(key_node)}' for mapping '{map_name}' "
                    "does not depend on a recursive state parameter."
                )
                continue

            if not all(
                expr_contains_recursive_result(value, set())
                for _, _, value, _ in map_stores
            ):
                ambiguity_reasons.append(
                    f"Ambiguous memoization pattern: stores into mapping '{map_name}' do not include a recursive call "
                    f"to '{func_node.name}'."
                )
                continue

            key_dump = next(iter(key_dumps))
            if not has_effective_lookup(map_name, key_dump):
                ambiguity_reasons.append(
                    f"Ambiguous memoization pattern: cache lookup on mapping '{map_name}' "
                    "is not used on a return or control-flow path that avoids recursive work."
                )
                continue

            coherent.append((map_name, key_node))

        if coherent:
            map_name, key_node = sorted(coherent, key=lambda item: item[0])[0]
            evidence = [
                f"In-body memoization mapping '{map_name}' has matching lookup/store keys "
                f"'{self._memo_key_snippet(key_node)}' and stores recursive-result values."
            ]
            if any("cap" in p.lower() or "weight" in p.lower() for p in param_names) and isinstance(key_node, ast.Tuple):
                return True, "Θ(n*W)", False, "proven", evidence
            return True, "Θ(n)", False, "proven", evidence

        deduped_reasons = list(dict.fromkeys(ambiguity_reasons))
        if not deduped_reasons:
            deduped_reasons = [
                "Ambiguous memoization pattern: cache-like mapping accesses do not form a coherent same-mapping lookup/store proof."
            ]
        return False, None, False, "ambiguous", deduped_reasons

    def _analyze_argument_transformations(
        self,
        func_node: ast.FunctionDef,
        recursive_calls: List[ast.Call],
        param_names: List[str],
        worst_case_branches: int = 1,
        eager_annotations: bool = True,
    ) -> Tuple[str, float]:
        is_halving = False
        is_subtraction = False
        is_addition_to_bound = False
        step = 1.0

        # Detect local variables assigned from halving expressions (e.g. mid = (low + high) // 2)
        halving_vars: Set[str] = set()
        for node in iter_execution_nodes(func_node.body, scope="function", eager_annotations=eager_annotations):
            if isinstance(node, ast.Assign):
                if isinstance(node.value, ast.BinOp) and isinstance(node.value.op, (ast.FloorDiv, ast.Div, ast.RShift)):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            halving_vars.add(t.id)
                elif isinstance(node.value, ast.Name) and "mid" in node.value.id.lower():
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            halving_vars.add(t.id)

        for call in recursive_calls:
            for _, arg in self._iter_mapped_call_arguments(func_node, call):
                # Check for halving variable in argument (e.g. mid - 1, mid + 1, mid)
                for n in ast.walk(arg):
                    if isinstance(n, ast.Name) and (n.id in halving_vars or "mid" in n.id.lower()):
                        is_halving = True
                        step = 2.0

                # Halving: n // 2, n / 2, mid - 1
                if isinstance(arg, ast.BinOp):
                    if isinstance(arg.op, (ast.FloorDiv, ast.Div, ast.RShift)):
                        is_halving = True
                        step = 2.0
                    elif isinstance(arg.op, ast.Sub):
                        is_subtraction = True
                        if isinstance(arg.right, ast.Constant) and isinstance(arg.right.value, (int, float)):
                            step = max(step, float(arg.right.value))
                    elif isinstance(arg.op, ast.Add):
                        is_addition_to_bound = True
                        if isinstance(arg.right, ast.Constant) and isinstance(arg.right.value, (int, float)):
                            step = max(step, float(arg.right.value))

                # Slicing: arr[:mid], arr[mid:] -> halving; arr[1:] -> linear decrement
                elif isinstance(arg, ast.Subscript) and isinstance(arg.slice, ast.Slice):
                    sl = arg.slice
                    is_slice_half = False
                    for slice_bound in (sl.lower, sl.upper):
                        if slice_bound is not None:
                            if isinstance(slice_bound, ast.Name) and ("mid" in slice_bound.id.lower() or slice_bound.id in halving_vars):
                                is_slice_half = True
                            elif isinstance(slice_bound, ast.BinOp) and isinstance(slice_bound.op, (ast.FloorDiv, ast.Div, ast.RShift)):
                                is_slice_half = True

                    if is_slice_half:
                        is_halving = True
                        step = 2.0
                    elif sl.lower is not None:
                        is_subtraction = True
                        step = 1.0

        # Check for multi-term decrement like fib(n-1) + fib(n-2) along the SAME execution path
        distinct_steps: Set[float] = set()
        for call in recursive_calls:
            for _, arg in self._iter_mapped_call_arguments(func_node, call):
                if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Sub):
                    if isinstance(arg.right, ast.Constant) and isinstance(arg.right.value, (int, float)):
                        distinct_steps.add(float(arg.right.value))

        if worst_case_branches > 1 and len(distinct_steps) >= 2 and 1.0 in distinct_steps and 2.0 in distinct_steps:
            return "multi_term", 1.0

        if is_halving:
            return "divide_and_conquer", 2.0

        if is_subtraction or is_addition_to_bound:
            return "linear_decrement", step

        # Default linear decrement
        return "linear_decrement", 1.0

    def _inspect_leaf_and_output(
        self, func_node: ast.FunctionDef, param_names: List[str], eager_annotations: bool = True
    ) -> Tuple[Optional[ComplexityClass], bool]:
        """Detects if base case or body copies/materializes output items (e.g. list(current))."""
        has_list_copy = False
        retains_all = False

        for node in iter_execution_nodes(func_node.body, scope="function", eager_annotations=eager_annotations):
            if isinstance(node, ast.Call):
                # Check list(current) or copy.copy(current)
                if isinstance(node.func, ast.Name) and node.func.id == "list":
                    has_list_copy = True
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "copy":
                    has_list_copy = True
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "append":
                    # result.append(...)
                    if isinstance(node.func.value, ast.Name) and "result" in node.func.value.id.lower():
                        retains_all = True
            elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
                # current[:] full slice copy
                if node.slice.lower is None and node.slice.upper is None:
                    has_list_copy = True

        leaf_work = ComplexityClass.linear("n") if has_list_copy else None
        return leaf_work, retains_all

    def _inspect_local_work(self, func_node: ast.FunctionDef) -> ComplexityClass:
        """Inspects non-recursive work per execution frame (e.g. loops or slicing)."""
        from app.analyzers.loop_analyzer import LoopAnalyzer
        loops = LoopAnalyzer().analyze(func_node, skip_nested_functions=True)
        if not loops:
            return ComplexityClass.constant()

        max_class = ComplexityClass.constant()
        for loop in loops:
            c = loop.compute_tree_complexity()
            max_class = ComplexityClass.dominant_of(max_class, c)
        return max_class

    def _inspect_recursive_local_allocations(
        self, func_node: ast.FunctionDef, func_name: str, module_node: Optional[ast.AST] = None
    ) -> Tuple[Optional[ComplexityClass], bool]:
        """Detects whether this recursive function allocates heap structures per frame,
        and whether those allocations are deleted/released before recursive call(s) without surviving aliases or escaping.
        """
        allocations: Dict[int, ComplexityClass] = {}
        alloc_metadata: Dict[int, AllocationInfo] = {}
        var_to_allocs: Dict[str, Set[int]] = {}
        escaped_allocs: Set[int] = set()
        next_alloc_id = 1

        shadowed_builtins, valid_sys, valid_sys_streams, is_redirected, is_uncertain = (
            self._collect_shadowed_builtins_and_sys(func_node, module_node)
        )
        eager = annotations_evaluated_eagerly(module_node) if isinstance(module_node, ast.Module) else True

        def _process_call_expr(expr: Optional[ast.AST]) -> None:
            if expr is None:
                return
            for child in self._walk_local_scope(expr):
                if isinstance(child, ast.Call):
                    if isinstance(child.func, ast.Attribute) and child.func.attr in ("append", "extend", "insert", "add", "update"):
                        for a in child.args:
                            if isinstance(a, ast.Name) and a.id in var_to_allocs:
                                escaped_allocs.update(var_to_allocs[a.id])
                    cname = ""
                    if isinstance(child.func, ast.Name):
                        cname = child.func.id
                    elif isinstance(child.func, ast.Attribute):
                        cname = child.func.attr

                    all_call_args = list(child.args) + [kw.value for kw in child.keywords if kw.arg != "file"]
                    if cname == func_name:
                        # Self-recursive call: passing an allocated object into the callee frame escapes
                        # the caller's local scope, retaining the object across the child frame's lifetime.
                        for a in all_call_args:
                            for sub in ast.walk(a):
                                if isinstance(sub, ast.Name) and sub.id in var_to_allocs:
                                    escaped_allocs.update(var_to_allocs[sub.id])
                    elif cname == "print":
                        if "print" in shadowed_builtins or is_uncertain:
                            for a in all_call_args:
                                for sub in ast.walk(a):
                                    if isinstance(sub, ast.Name) and sub.id in var_to_allocs:
                                        escaped_allocs.update(var_to_allocs[sub.id])
                        else:
                            for a in all_call_args:
                                for sub in ast.walk(a):
                                    if isinstance(sub, ast.Name) and sub.id in var_to_allocs:
                                        aids = var_to_allocs[sub.id]
                                        if any(
                                            not alloc_metadata[aid].is_exact_builtin
                                            or not alloc_metadata[aid].has_primitive_elements
                                            for aid in aids if aid in alloc_metadata
                                        ):
                                            escaped_allocs.update(aids)
                    elif cname in ("len", "id", "type"):
                        if cname in shadowed_builtins or is_uncertain:
                            for a in all_call_args:
                                for sub in ast.walk(a):
                                    if isinstance(sub, ast.Name) and sub.id in var_to_allocs:
                                        escaped_allocs.update(var_to_allocs[sub.id])
                        elif cname == "len":
                            for a in all_call_args:
                                for sub in ast.walk(a):
                                    if isinstance(sub, ast.Name) and sub.id in var_to_allocs:
                                        aids = var_to_allocs[sub.id]
                                        if any(
                                            not alloc_metadata[aid].is_exact_builtin
                                            for aid in aids if aid in alloc_metadata
                                        ):
                                            escaped_allocs.update(aids)
                        else:
                            pass
                    else:
                        for a in all_call_args:
                            for sub in ast.walk(a):
                                if isinstance(sub, ast.Name) and sub.id in var_to_allocs:
                                    escaped_allocs.update(var_to_allocs[sub.id])

        def _visit_suite(stmts: List[ast.stmt], in_conditional: bool = False) -> None:
            nonlocal next_alloc_id
            for stmt in stmts:
                # Never descend into nested callable/class definitions for local frame accounting
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue

                # 1. Explicit deletion: del x, y
                if isinstance(stmt, ast.Delete):
                    if not in_conditional:
                        for target in stmt.targets:
                            if isinstance(target, ast.Name):
                                var_to_allocs.pop(target.id, None)

                # 2. Assignment: target = value
                elif isinstance(stmt, ast.Assign):
                    is_heap_store = any(isinstance(t, (ast.Attribute, ast.Subscript)) for t in stmt.targets)
                    if is_heap_store:
                        for child in ast.walk(stmt.value):
                            if isinstance(child, ast.Name) and child.id in var_to_allocs:
                                escaped_allocs.update(var_to_allocs[child.id])
                    else:
                        alloc_info = self._evaluate_allocation_node(stmt.value, func_name=func_name)
                        if alloc_info:
                            aid = next_alloc_id
                            next_alloc_id += 1
                            allocations[aid] = alloc_info.cost
                            alloc_metadata[aid] = alloc_info
                            for t in stmt.targets:
                                if isinstance(t, ast.Name):
                                    if in_conditional:
                                        var_to_allocs.setdefault(t.id, set()).add(aid)
                                    else:
                                        var_to_allocs[t.id] = {aid}
                        elif isinstance(stmt.value, ast.Name) and stmt.value.id in var_to_allocs:
                            src_allocs = set(var_to_allocs[stmt.value.id])
                            for t in stmt.targets:
                                if isinstance(t, ast.Name):
                                    if in_conditional:
                                        var_to_allocs.setdefault(t.id, set()).update(src_allocs)
                                    else:
                                        var_to_allocs[t.id] = set(src_allocs)
                        elif not in_conditional:
                            for t in stmt.targets:
                                if isinstance(t, ast.Name):
                                    var_to_allocs.pop(t.id, None)
                    _process_call_expr(stmt.value)
                    continue

                # 3. Annotated assignment: target: Type = value
                elif isinstance(stmt, ast.AnnAssign) and stmt.value:
                    if isinstance(stmt.target, (ast.Attribute, ast.Subscript)):
                        for child in ast.walk(stmt.value):
                            if isinstance(child, ast.Name) and child.id in var_to_allocs:
                                escaped_allocs.update(var_to_allocs[child.id])
                    else:
                        alloc_info = self._evaluate_allocation_node(stmt.value, func_name=func_name)
                        if alloc_info and isinstance(stmt.target, ast.Name):
                            aid = next_alloc_id
                            next_alloc_id += 1
                            allocations[aid] = alloc_info.cost
                            alloc_metadata[aid] = alloc_info
                            if in_conditional:
                                var_to_allocs.setdefault(stmt.target.id, set()).add(aid)
                            else:
                                var_to_allocs[stmt.target.id] = {aid}
                        elif isinstance(stmt.value, ast.Name) and stmt.value.id in var_to_allocs and isinstance(stmt.target, ast.Name):
                            if in_conditional:
                                var_to_allocs.setdefault(stmt.target.id, set()).update(var_to_allocs[stmt.value.id])
                            else:
                                var_to_allocs[stmt.target.id] = set(var_to_allocs[stmt.value.id])
                        elif not in_conditional and isinstance(stmt.target, ast.Name):
                            var_to_allocs.pop(stmt.target.id, None)
                    _process_call_expr(stmt.value)
                    continue

                # 4. Global / Nonlocal
                elif isinstance(stmt, (ast.Global, ast.Nonlocal)):
                    for name in stmt.names:
                        if name in var_to_allocs:
                            escaped_allocs.update(var_to_allocs[name])

                # 5. Compound control-flow suites: recurse into owned executable suites
                elif isinstance(stmt, ast.If):
                    _process_call_expr(stmt.test)
                    _visit_suite(stmt.body, in_conditional=True)
                    _visit_suite(stmt.orelse, in_conditional=True)
                    continue
                elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                    _process_call_expr(stmt.iter)
                    _visit_suite(stmt.body, in_conditional=True)
                    _visit_suite(stmt.orelse, in_conditional=True)
                    continue
                elif isinstance(stmt, ast.While):
                    _process_call_expr(stmt.test)
                    _visit_suite(stmt.body, in_conditional=True)
                    _visit_suite(stmt.orelse, in_conditional=True)
                    continue
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        _process_call_expr(item.context_expr)
                    _visit_suite(stmt.body, in_conditional=in_conditional)
                    continue
                elif isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
                    _visit_suite(stmt.body, in_conditional=True)
                    for handler in stmt.handlers:
                        _visit_suite(handler.body, in_conditional=True)
                    _visit_suite(stmt.orelse, in_conditional=True)
                    _visit_suite(stmt.finalbody, in_conditional=in_conditional)
                    continue
                elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                    _process_call_expr(stmt.subject)
                    for case in stmt.cases:
                        _process_call_expr(case.guard)
                        _visit_suite(case.body, in_conditional=True)
                    continue

                # 6. Other simple statements (Expr, Return, etc.): inspect call arguments
                _process_call_expr(stmt)

        _visit_suite(func_node.body, in_conditional=False)

        # 6. Check all return and yield statements across branches for returned allocations (which escape into caller/cache)
        for node in iter_execution_nodes(func_node.body, scope="function", eager_annotations=eager):
            if isinstance(node, ast.Return) and node.value:
                alloc_info = self._evaluate_allocation_node(node.value, func_name=func_name)
                if alloc_info:
                    aid = next_alloc_id
                    next_alloc_id += 1
                    allocations[aid] = alloc_info.cost
                    alloc_metadata[aid] = alloc_info
                    escaped_allocs.add(aid)
                for child in ast.walk(node.value):
                    if isinstance(child, ast.Name) and child.id in var_to_allocs:
                        escaped_allocs.update(var_to_allocs[child.id])
            elif isinstance(node, (ast.Yield, ast.YieldFrom)) and node.value:
                for child in ast.walk(node.value):
                    if isinstance(child, ast.Name) and child.id in var_to_allocs:
                        escaped_allocs.update(var_to_allocs[child.id])

        if not allocations:
            return None, False

        max_alloc = max(allocations.values(), key=lambda c: c.rank_score())

        # An allocation is released if and only if it has not escaped and no live variable references it
        all_released = True
        for aid in allocations:
            if aid in escaped_allocs:
                all_released = False
                break
            surviving = [v for v, aids in var_to_allocs.items() if aid in aids]
            if surviving:
                all_released = False
                break

        return max_alloc, all_released

    def _walk_local_scope(self, node: ast.AST):
        """Walks AST nodes in the current local scope without descending into nested function or class bodies.
        In Python 3 (including inlined comprehensions in Python 3.12+ per PEP 709), comprehension generator
        targets remain isolated to comprehension iteration and do not bind in or shadow the enclosing function scope.
        PEP 572 assignment expressions (NamedExpr) inside comprehensions are yielded as they bind in the enclosing scope.
        """
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node
            return

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            yield node
            for gen in node.generators:
                yield from self._walk_local_scope(gen.iter)
                for if_clause in gen.ifs:
                    yield from self._walk_local_scope(if_clause)
            if isinstance(node, ast.DictComp):
                yield from self._walk_local_scope(node.key)
                yield from self._walk_local_scope(node.value)
            else:
                yield from self._walk_local_scope(node.elt)
            return

        yield node
        for child in ast.iter_child_nodes(node):
            yield from self._walk_local_scope(child)

    def _extract_all_target_names(self, node: Optional[ast.AST]) -> List[str]:
        names: List[str] = []
        if node is None:
            return names
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                names.extend(self._extract_all_target_names(elt))
        elif isinstance(node, ast.Starred):
            names.extend(self._extract_all_target_names(node.value))
        return names

    def _extract_pattern_targets(self, pattern: Optional[ast.AST]) -> List[str]:
        names: List[str] = []
        if pattern is None:
            return names
        pname = getattr(pattern, "name", None)
        if pname and isinstance(pname, str):
            names.append(pname)
        prest = getattr(pattern, "rest", None)
        if prest and isinstance(prest, str):
            names.append(prest)
        for child in ast.iter_child_nodes(pattern):
            names.extend(self._extract_pattern_targets(child))
        return names

    def _extract_targets_from_node(self, node: ast.AST) -> List[str]:
        targets: List[str] = []
        if isinstance(node, ast.Assign):
            for t in node.targets:
                targets.extend(self._extract_all_target_names(t))
        elif isinstance(node, ast.AnnAssign):
            targets.extend(self._extract_all_target_names(node.target))
        elif isinstance(node, ast.AugAssign):
            targets.extend(self._extract_all_target_names(node.target))
        elif isinstance(node, ast.For):
            targets.extend(self._extract_all_target_names(node.target))
        elif isinstance(node, ast.NamedExpr):
            targets.extend(self._extract_all_target_names(node.target))
        elif hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias):
            if isinstance(node.name, ast.Name):
                targets.append(node.name.id)
        elif isinstance(node, ast.With):
            for item in node.items:
                if item.optional_vars:
                    targets.extend(self._extract_all_target_names(item.optional_vars))
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                targets.append(node.name)
        elif hasattr(ast, "Match") and isinstance(node, ast.Match):
            for case in node.cases:
                targets.extend(self._extract_pattern_targets(case.pattern))
        return targets

    def _collect_shadowed_builtins_and_sys(
        self, func_node: ast.FunctionDef, module_node: Optional[ast.AST] = None
    ) -> Tuple[Set[str], Set[str], Set[str], bool, bool]:
        """Collects shadowed built-in names (len, id, type, print), valid sys module aliases,
        valid directly imported stream bindings, stream redirection status, and environment uncertainty.
        """
        shadowed: Set[str] = set()
        valid_sys: Set[str] = {"sys"}
        valid_sys_streams: Set[str] = set()
        is_redirected: bool = False
        is_uncertain: bool = False

        builtins_tracked = (
            "len", "id", "type", "print", "range",
            "list", "dict", "set", "sorted",
            "tuple", "frozenset", "str", "bytes", "bytearray",
        )

        # 1. Inspect module-level imports and assignments if module AST is available
        if module_node and isinstance(module_node, ast.Module):
            for stmt in module_node.body:
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        if alias.name == "sys":
                            if alias.asname:
                                valid_sys.add(alias.asname)
                                valid_sys.discard("sys")
                            else:
                                valid_sys.add("sys")
                        elif alias.asname == "sys":
                            valid_sys.discard("sys")
                        if alias.asname in builtins_tracked:
                            shadowed.add(alias.asname)
                        elif alias.name in builtins_tracked and not alias.asname:
                            shadowed.add(alias.name)
                elif isinstance(stmt, ast.ImportFrom):
                    if any(alias.name == "*" for alias in stmt.names):
                        is_uncertain = True
                    if stmt.module == "sys":
                        for alias in stmt.names:
                            bound = alias.asname or alias.name
                            if alias.name in ("stdout", "stderr"):
                                valid_sys_streams.add(bound)
                    for alias in stmt.names:
                        name_bound = alias.asname or alias.name
                        if name_bound in builtins_tracked:
                            shadowed.add(name_bound)
                        if name_bound in valid_sys:
                            valid_sys.discard(name_bound)
                        if name_bound in valid_sys_streams and (stmt.module != "sys" or alias.name not in ("stdout", "stderr")):
                            valid_sys_streams.discard(name_bound)
                elif isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                    for t in targets:
                        if (
                            isinstance(t, (ast.Attribute, ast.Subscript))
                            and isinstance(t.value, ast.Name)
                            and t.value.id in ("builtins", "__builtins__")
                        ):
                            is_uncertain = True
                        if (
                            isinstance(t, ast.Attribute)
                            and t.attr in ("stdout", "stderr")
                            and isinstance(t.value, ast.Name)
                            and t.value.id in valid_sys
                        ):
                            is_redirected = True
                            valid_sys_streams.discard(t.attr)
                    for target in self._extract_targets_from_node(stmt):
                        if target in builtins_tracked:
                            shadowed.add(target)
                        if target in valid_sys:
                            valid_sys.discard(target)
                        if target in valid_sys_streams:
                            valid_sys_streams.discard(target)
                elif hasattr(ast, "TypeAlias") and isinstance(stmt, ast.TypeAlias):
                    if isinstance(stmt.name, ast.Name):
                        name_str = stmt.name.id
                        if name_str in builtins_tracked:
                            shadowed.add(name_str)
                        if name_str in valid_sys:
                            valid_sys.discard(name_str)
                        if name_str in valid_sys_streams:
                            valid_sys_streams.discard(name_str)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if stmt.name in builtins_tracked:
                        shadowed.add(stmt.name)
                    if stmt.name in valid_sys:
                        valid_sys.discard(stmt.name)
                    if stmt.name in valid_sys_streams:
                        valid_sys_streams.discard(stmt.name)
                elif isinstance(stmt, ast.With):
                    for item in stmt.items:
                        if isinstance(item.context_expr, ast.Call):
                            call = item.context_expr
                            if (isinstance(call.func, ast.Name) and call.func.id in ("redirect_stdout", "redirect_stderr")) or (
                                isinstance(call.func, ast.Attribute) and call.func.attr in ("redirect_stdout", "redirect_stderr")
                            ):
                                is_redirected = True
                elif isinstance(stmt, ast.Delete):
                    for t in stmt.targets:
                        for name in self._extract_all_target_names(t):
                            valid_sys.discard(name)
                            valid_sys_streams.discard(name)

                # Dynamic mutations: setattr(sys, "stdout", ...) or globals()/locals() calls
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Call):
                        if isinstance(node.func, ast.Name):
                            if node.func.id in ("globals", "locals"):
                                is_uncertain = True
                            elif node.func.id == "setattr" and len(node.args) >= 2:
                                first, second = node.args[0], node.args[1]
                                if isinstance(first, ast.Name) and first.id in ("builtins", "__builtins__"):
                                    is_uncertain = True
                                elif isinstance(first, ast.Name) and first.id in valid_sys:
                                    if isinstance(second, ast.Constant) and second.value in ("stdout", "stderr"):
                                        is_redirected = True
                                        valid_sys_streams.discard(str(second.value))

        # 2. Inspect function parameters
        for arg in (
            func_node.args.posonlyargs
            + func_node.args.args
            + ([func_node.args.vararg] if func_node.args.vararg else [])
            + func_node.args.kwonlyargs
            + ([func_node.args.kwarg] if func_node.args.kwarg else [])
        ):
            if arg and arg.arg:
                if arg.arg in builtins_tracked:
                    shadowed.add(arg.arg)
                if arg.arg in valid_sys:
                    valid_sys.discard(arg.arg)
                if arg.arg in valid_sys_streams:
                    valid_sys_streams.discard(arg.arg)

        # 3. Inspect local statements inside function body adhering strictly to lexical scoping
        for stmt in func_node.body:
            for child in self._walk_local_scope(stmt):
                if isinstance(child, ast.Import):
                    for alias in child.names:
                        if alias.name == "sys":
                            if alias.asname:
                                valid_sys.add(alias.asname)
                                valid_sys.discard("sys")
                            else:
                                valid_sys.add("sys")
                        elif alias.asname == "sys":
                            valid_sys.discard("sys")
                        if alias.asname in builtins_tracked:
                            shadowed.add(alias.asname)
                        elif alias.name in builtins_tracked and not alias.asname:
                            shadowed.add(alias.name)
                elif isinstance(child, ast.ImportFrom):
                    if any(alias.name == "*" for alias in child.names):
                        is_uncertain = True
                    if child.module == "sys":
                        for alias in child.names:
                            bound = alias.asname or alias.name
                            if alias.name in ("stdout", "stderr"):
                                valid_sys_streams.add(bound)
                    for alias in child.names:
                        name_bound = alias.asname or alias.name
                        if name_bound in builtins_tracked:
                            shadowed.add(name_bound)
                        if name_bound in valid_sys:
                            valid_sys.discard(name_bound)
                        if name_bound in valid_sys_streams and (child.module != "sys" or alias.name not in ("stdout", "stderr")):
                            valid_sys_streams.discard(name_bound)
                elif isinstance(child, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For, ast.NamedExpr, ast.With, ast.ExceptHandler)) or (
                    hasattr(ast, "Match") and isinstance(child, ast.Match)
                ):
                    if isinstance(child, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                        targets = child.targets if isinstance(child, ast.Assign) else [child.target]
                        for t in targets:
                            if (
                                isinstance(t, (ast.Attribute, ast.Subscript))
                                and isinstance(t.value, ast.Name)
                                and t.value.id in ("builtins", "__builtins__")
                            ):
                                is_uncertain = True
                            if (
                                isinstance(t, ast.Attribute)
                                and t.attr in ("stdout", "stderr")
                                and isinstance(t.value, ast.Name)
                                and t.value.id in valid_sys
                            ):
                                is_redirected = True
                                valid_sys_streams.discard(t.attr)
                    for target in self._extract_targets_from_node(child):
                        if target in builtins_tracked:
                            shadowed.add(target)
                        if target in valid_sys:
                            valid_sys.discard(target)
                        if target in valid_sys_streams:
                            valid_sys_streams.discard(target)
                elif hasattr(ast, "TypeAlias") and isinstance(child, ast.TypeAlias):
                    if isinstance(child.name, ast.Name):
                        name_str = child.name.id
                        if name_str in builtins_tracked:
                            shadowed.add(name_str)
                        if name_str in valid_sys:
                            valid_sys.discard(name_str)
                        if name_str in valid_sys_streams:
                            valid_sys_streams.discard(name_str)
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if child.name in builtins_tracked:
                        shadowed.add(child.name)
                    if child.name in valid_sys:
                        valid_sys.discard(child.name)
                    if child.name in valid_sys_streams:
                        valid_sys_streams.discard(child.name)
                elif isinstance(child, ast.With):
                    for item in child.items:
                        if isinstance(item.context_expr, ast.Call):
                            call = item.context_expr
                            if (isinstance(call.func, ast.Name) and call.func.id in ("redirect_stdout", "redirect_stderr")) or (
                                isinstance(call.func, ast.Attribute) and call.func.attr in ("redirect_stdout", "redirect_stderr")
                            ):
                                is_redirected = True
                elif isinstance(child, ast.Delete):
                    for t in child.targets:
                        for name in self._extract_all_target_names(t):
                            valid_sys.discard(name)
                            valid_sys_streams.discard(name)

                # Dynamic mutations: setattr or globals()/locals() calls inside function
                if isinstance(child, ast.Call):
                    if isinstance(child.func, ast.Name):
                        if child.func.id in ("globals", "locals"):
                            is_uncertain = True
                        elif child.func.id == "setattr" and len(child.args) >= 2:
                            first, second = child.args[0], child.args[1]
                            if isinstance(first, ast.Name) and first.id in ("builtins", "__builtins__"):
                                is_uncertain = True
                            elif isinstance(first, ast.Name) and first.id in valid_sys:
                                if isinstance(second, ast.Constant) and second.value in ("stdout", "stderr"):
                                    is_redirected = True
                                    valid_sys_streams.discard(str(second.value))

        if is_uncertain:
            shadowed.update(builtins_tracked)

        return shadowed, valid_sys, valid_sys_streams, is_redirected, is_uncertain

    def _evaluate_allocation_node(
        self, node: Optional[ast.AST], func_name: Optional[str] = None
    ) -> Optional[AllocationInfo]:
        if node is None:
            return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            if isinstance(node.left, ast.List) or isinstance(node.right, ast.List):
                list_op = node.left if isinstance(node.left, ast.List) else node.right
                mult_operand = node.right if isinstance(node.left, ast.List) else node.left
                all_prims = all(isinstance(elt, ast.Constant) for elt in list_op.elts)
                if isinstance(mult_operand, ast.BinOp) and isinstance(mult_operand.op, ast.Mult):
                    return AllocationInfo(ComplexityClass.polynomial(2.0), is_exact_builtin=True, has_primitive_elements=all_prims)
                if isinstance(mult_operand, ast.Name):
                    return AllocationInfo(ComplexityClass.linear(mult_operand.id), is_exact_builtin=True, has_primitive_elements=all_prims)
                return AllocationInfo(ComplexityClass.linear(), is_exact_builtin=True, has_primitive_elements=all_prims)
        elif isinstance(node, ast.ListComp):
            has_custom_elt = isinstance(node.elt, ast.Call)
            if isinstance(node.elt, (ast.ListComp, ast.BinOp)):
                cost = ComplexityClass.polynomial(2.0)
            else:
                cost = ComplexityClass.linear()
            return AllocationInfo(cost, is_exact_builtin=True, has_primitive_elements=not has_custom_elt)
        elif isinstance(node, (ast.DictComp, ast.SetComp)):
            has_custom_elt = isinstance(node.value if isinstance(node, ast.DictComp) else node.elt, ast.Call)
            return AllocationInfo(ComplexityClass.linear(), is_exact_builtin=True, has_primitive_elements=not has_custom_elt)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if func_name and node.func.id == func_name:
                return None
            if node.func.id in ("list", "tuple", "dict", "set"):
                if node.args:
                    return AllocationInfo(ComplexityClass.linear(), is_exact_builtin=True, has_primitive_elements=True)
            elif node.func.id and node.func.id[0].isupper():
                # Custom object instantiation (e.g. CustomClass(), CustomList())
                return AllocationInfo(ComplexityClass.linear(), is_exact_builtin=False, has_primitive_elements=False)
        return None

    def _inspect_cache_payload_semantics(
        self,
        func_node: ast.FunctionDef,
        param_names: List[str],
        func_name: str,
        eager_annotations: bool = True,
    ) -> Tuple[bool, bool, bool, bool, bool, Optional[ComplexityClass], Optional[ComplexityClass]]:
        """Inspects whether a memoized/cached function exhibits:
        - has_shared_argument: argument payload passed unmodified across recursive calls.
        - has_unique_argument_allocation: fresh argument payload allocated per recursive call/state.
        - has_shared_return_object: return value references a pre-existing/shared container payload.
        - has_fresh_return_allocation: return value allocates a fresh container per call/state.
        - has_cross_role_alias: argument and return payload reference the exact same underlying shared allocation.
        - argument_payload_class: complexity class of argument payload (if any).
        - return_payload_class: complexity class of return payload (if any).
        """
        container_param_candidates = {
            p for p in param_names
            if any(kw in p.lower() for kw in (
                "shared", "arr", "lst", "list", "items", "data", "nums", "seq",
                "values", "path", "grid", "matrix", "table", "tuple", "payload", "container"
            ))
        }

        rec_calls = [
            n for n in iter_execution_nodes(func_node.body, scope="function", eager_annotations=eager_annotations)
            if isinstance(n, ast.Call) and (
                (isinstance(n.func, ast.Name) and n.func.id == func_name)
                or (isinstance(n.func, ast.Attribute) and n.func.attr == func_name)
            )
        ]

        if len(param_names) > 1:
            for p in param_names[1:]:
                found_invariant = False
                for rc in rec_calls:
                    for a in rc.args:
                        if isinstance(a, ast.Name) and a.id == p:
                            found_invariant = True
                if found_invariant:
                    container_param_candidates.add(p)

        var_to_allocs: Dict[str, Set[str]] = {p: {f"param:{p}"} for p in param_names}
        fresh_alloc_vars: Dict[str, ComplexityClass] = {}

        def _inspect_expr_allocations(
            expr: Optional[ast.AST],
        ) -> Tuple[bool, Set[str], bool, Optional[ComplexityClass]]:
            if expr is None:
                return False, set(), False, None

            if isinstance(expr, ast.Name):
                allocs = var_to_allocs.get(expr.id, set())
                shared_ids = {a for a in allocs if a.startswith("param:") and a[len("param:"):] in container_param_candidates}
                if shared_ids:
                    return True, shared_ids, False, None
                if expr.id in fresh_alloc_vars:
                    return False, set(), True, fresh_alloc_vars[expr.id]
                if expr.id in container_param_candidates or "shared" in expr.id.lower() or any(kw in expr.id.lower() for kw in ("result", "data", "table", "arr")):
                    return True, {f"global:{expr.id}"}, False, None
                return False, set(), False, None

            alloc_info = self._evaluate_allocation_node(expr, func_name=func_name)
            if alloc_info:
                return False, set(), True, alloc_info.cost

            if isinstance(expr, ast.BinOp):
                if isinstance(expr.op, ast.Mult):
                    if isinstance(expr.left, (ast.List, ast.Tuple)) or isinstance(expr.right, (ast.List, ast.Tuple)):
                        return False, set(), True, ComplexityClass.linear("n")
                elif isinstance(expr.op, ast.Add):
                    if isinstance(expr.left, (ast.List, ast.Tuple)) or isinstance(expr.right, (ast.List, ast.Tuple)):
                        return False, set(), True, ComplexityClass.linear("n")

            if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
                if len(expr.elts) <= 32:
                    has_sh = False
                    sh_ids: Set[str] = set()
                    has_fr = False
                    fr_cost: Optional[ComplexityClass] = None
                    for elt in expr.elts:
                        s, s_ids, f, f_c = _inspect_expr_allocations(elt)
                        if s:
                            has_sh = True
                            sh_ids.update(s_ids)
                        if f:
                            has_fr = True
                            fr_cost = ComplexityClass.dominant_of(fr_cost or ComplexityClass.constant(), f_c or ComplexityClass.linear("n"))
                    if has_fr:
                        return has_sh, sh_ids, True, fr_cost
                    if has_sh:
                        return True, sh_ids, False, None
                    return False, set(), False, None
                else:
                    return False, set(), True, ComplexityClass.linear("n")

            if isinstance(expr, ast.Dict):
                if len(expr.keys) <= 32:
                    has_sh = False
                    sh_ids: Set[str] = set()
                    has_fr = False
                    fr_cost: Optional[ComplexityClass] = None
                    for k, v in zip(expr.keys, expr.values):
                        for item in (k, v):
                            if item is not None:
                                s, s_ids, f, f_c = _inspect_expr_allocations(item)
                                if s:
                                    has_sh = True
                                    sh_ids.update(s_ids)
                                if f:
                                    has_fr = True
                                    fr_cost = ComplexityClass.dominant_of(fr_cost or ComplexityClass.constant(), f_c or ComplexityClass.linear("n"))
                    if has_fr:
                        return has_sh, sh_ids, True, fr_cost
                    if has_sh:
                        return True, sh_ids, False, None
                    return False, set(), False, None
                else:
                    return False, set(), True, ComplexityClass.linear("n")

            return False, set(), False, None

        for stmt in iter_execution_nodes(func_node.body, scope="function", eager_annotations=eager_annotations):
            if isinstance(stmt, ast.Assign):
                targets = stmt.targets
                val = stmt.value
                s, s_ids, f, f_c = _inspect_expr_allocations(val)
                for t in targets:
                    if isinstance(t, ast.Name):
                        if f:
                            alloc_id = f"alloc:{getattr(stmt, 'lineno', 0)}:{getattr(stmt, 'col_offset', 0)}:{t.id}"
                            var_to_allocs[t.id] = {alloc_id}
                            fresh_alloc_vars[t.id] = f_c or ComplexityClass.linear("n")
                        elif s:
                            var_to_allocs[t.id] = set(s_ids)
                        elif isinstance(val, ast.Name):
                            var_to_allocs[t.id] = set(var_to_allocs.get(val.id, {f"var:{val.id}"}))
                            if val.id in fresh_alloc_vars:
                                fresh_alloc_vars[t.id] = fresh_alloc_vars[val.id]
            elif isinstance(stmt, ast.AnnAssign) and stmt.value:
                t = stmt.target
                val = stmt.value
                s, s_ids, f, f_c = _inspect_expr_allocations(val)
                if isinstance(t, ast.Name):
                    if f:
                        alloc_id = f"alloc:{getattr(stmt, 'lineno', 0)}:{getattr(stmt, 'col_offset', 0)}:{t.id}"
                        var_to_allocs[t.id] = {alloc_id}
                        fresh_alloc_vars[t.id] = f_c or ComplexityClass.linear("n")
                    elif s:
                        var_to_allocs[t.id] = set(s_ids)
                    elif isinstance(val, ast.Name):
                        var_to_allocs[t.id] = set(var_to_allocs.get(val.id, {f"var:{val.id}"}))
                        if val.id in fresh_alloc_vars:
                            fresh_alloc_vars[t.id] = fresh_alloc_vars[val.id]

        has_unique_argument_allocation = False
        has_shared_argument = False
        argument_payload_class: Optional[ComplexityClass] = None
        arg_shared_allocs: Set[str] = set()

        for rc in rec_calls:
            for a in rc.args:
                s, s_ids, f, f_c = _inspect_expr_allocations(a)
                if f:
                    has_unique_argument_allocation = True
                    argument_payload_class = ComplexityClass.dominant_of(argument_payload_class or ComplexityClass.constant(), f_c or ComplexityClass.linear("n"))
                elif s:
                    has_shared_argument = True
                    arg_shared_allocs.update(s_ids)
                    argument_payload_class = ComplexityClass.dominant_of(argument_payload_class or ComplexityClass.constant(), ComplexityClass.linear("n"))

        if not has_unique_argument_allocation and container_param_candidates:
            for rc in rec_calls:
                for a in rc.args:
                    s, s_ids, f, f_c = _inspect_expr_allocations(a)
                    if s:
                        has_shared_argument = True
                        arg_shared_allocs.update(s_ids)
                        argument_payload_class = ComplexityClass.dominant_of(argument_payload_class or ComplexityClass.constant(), ComplexityClass.linear("n"))

        has_fresh_return_allocation = False
        has_shared_return_object = False
        return_payload_class: Optional[ComplexityClass] = None
        ret_shared_allocs: Set[str] = set()

        for node in iter_execution_nodes(func_node.body, scope="function", eager_annotations=eager_annotations):
            if isinstance(node, ast.Return) and node.value:
                val = node.value
                if isinstance(val, ast.Call) and (
                    (isinstance(val.func, ast.Name) and val.func.id == func_name)
                    or (isinstance(val.func, ast.Attribute) and val.func.attr == func_name)
                ):
                    continue

                s, s_ids, f, f_c = _inspect_expr_allocations(val)
                if f:
                    has_fresh_return_allocation = True
                    return_payload_class = ComplexityClass.dominant_of(return_payload_class or ComplexityClass.constant(), f_c or ComplexityClass.linear("n"))
                if s:
                    has_shared_return_object = True
                    ret_shared_allocs.update(s_ids)
                    return_payload_class = ComplexityClass.dominant_of(return_payload_class or ComplexityClass.constant(), ComplexityClass.linear("n"))

        has_cross_role_alias = bool(
            has_shared_argument
            and has_shared_return_object
            and (arg_shared_allocs & ret_shared_allocs)
            and not has_fresh_return_allocation
        )

        return (
            has_shared_argument,
            has_unique_argument_allocation,
            has_shared_return_object,
            has_fresh_return_allocation,
            has_cross_role_alias,
            argument_payload_class,
            return_payload_class,
        )

    def _iter_mapped_call_arguments(
        self, func_node: ast.FunctionDef, call: ast.Call
    ):
        """Yield named and variadic argument expressions for a recursive call.

        Named parameters retain their effective value. Multiple *args and **kwargs
        values are yielded separately instead of overwriting one another.

        Dynamic positional unpacking makes subsequent positional parameter mappings
        ambiguous, so those mappings are deliberately skipped.
        """
        positional_params = (
            list(getattr(func_node.args, "posonlyargs", []))
            + list(func_node.args.args)
        )
        positional_names = [arg.arg for arg in positional_params]
        poskw_names = [arg.arg for arg in func_node.args.args]
        kwonly_names = [arg.arg for arg in func_node.args.kwonlyargs]
        vararg_name = (
            func_node.args.vararg.arg
            if func_node.args.vararg is not None
            else None
        )
        kwarg_name = (
            func_node.args.kwarg.arg
            if func_node.args.kwarg is not None
            else None
        )

        effective: Dict[str, ast.expr] = {}
        vararg_values: List[ast.expr] = []
        kwarg_values: Dict[str, ast.expr] = {}
        unknown_kwarg_values: List[ast.expr] = []

        positional_index = 0
        positional_mapping_uncertain = False

        for arg in call.args:
            if positional_mapping_uncertain:
                continue

            if isinstance(arg, ast.Starred):
                unpacked = arg.value

                if isinstance(unpacked, (ast.Tuple, ast.List)):
                    for unpacked_arg in unpacked.elts:
                        if positional_index < len(positional_names):
                            effective[positional_names[positional_index]] = (
                                unpacked_arg
                            )
                        elif vararg_name is not None:
                            vararg_values.append(unpacked_arg)

                        positional_index += 1
                else:
                    if positional_index < len(positional_names):
                        # The expansion may fill any remaining positional
                        # parameter, shifting all subsequent positional arguments.
                        positional_mapping_uncertain = True
                    elif vararg_name is not None:
                        # All fixed positional parameters are already filled.
                        vararg_values.append(unpacked)

                continue

            if positional_index < len(positional_names):
                effective[positional_names[positional_index]] = arg
            elif vararg_name is not None:
                vararg_values.append(arg)

            positional_index += 1

        named_parameters = set(poskw_names) | set(kwonly_names)

        def process_literal_dict(dictionary: ast.Dict) -> None:
            for dict_key, dict_value in zip(
                dictionary.keys, dictionary.values
            ):
                if dict_key is None:
                    # An unknown dictionary expansion can overwrite any
                    # named keyword parameter.
                    for parameter_name in named_parameters:
                        effective.pop(parameter_name, None)

                    if kwarg_name is not None:
                        unknown_kwarg_values.append(dict_value)
                    continue

                if (
                    isinstance(dict_key, ast.Constant)
                    and isinstance(dict_key.value, str)
                ):
                    parameter_name = dict_key.value

                    if parameter_name in named_parameters:
                        effective[parameter_name] = dict_value
                    elif kwarg_name is not None:
                        # A dictionary preserves the last value for duplicate
                        # keys while retaining separate entries for distinct keys.
                        kwarg_values[parameter_name] = dict_value
                else:
                    # Dynamic keys may resolve to any named parameter.
                    for parameter_name in named_parameters:
                        effective.pop(parameter_name, None)

                    if kwarg_name is not None:
                        unknown_kwarg_values.append(dict_value)

        for keyword in call.keywords:
            if keyword.arg is not None:
                if (
                    keyword.arg in poskw_names
                    or keyword.arg in kwonly_names
                ):
                    effective[keyword.arg] = keyword.value
                elif kwarg_name is not None:
                    kwarg_values[keyword.arg] = keyword.value

            elif isinstance(keyword.value, ast.Dict):
                process_literal_dict(keyword.value)

            else:
                # Dynamic **mapping expressions may overwrite any named parameter.
                for parameter_name in named_parameters:
                    effective.pop(parameter_name, None)

                if kwarg_name is not None:
                    unknown_kwarg_values.append(keyword.value)

        for parameter_name, argument in effective.items():
            yield parameter_name, argument

        if vararg_name is not None:
            for argument in vararg_values:
                yield vararg_name, argument

        if kwarg_name is not None:
            for argument in kwarg_values.values():
                yield kwarg_name, argument

            for argument in unknown_kwarg_values:
                yield kwarg_name, argument
