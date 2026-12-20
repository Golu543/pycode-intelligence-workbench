import ast
from typing import List, Dict, Any, Optional, Set, Tuple

from app.analyzers.function_index import iter_scope_nodes


def _has_own_break(loop: ast.AST) -> bool:
    """True if ``break`` appears in the loop, ignoring nested def/class/lambda bodies."""
    return any(isinstance(c, ast.Break) for c in iter_scope_nodes([loop]))


class LoopInfo:
    def __init__(
        self,
        loop_id: str,
        loop_type: str,
        lineno: int,
        depth: int = 1,
        parent_id: Optional[str] = None,
        variable: Optional[str] = None,
        iterable_str: Optional[str] = None,
        bound_symbol: str = "n",
        complexity_class: str = "O(n)",
        reasoning: str = "",
        is_halving: bool = False,
        is_doubling: bool = False,
        is_binary_search: bool = False,
        is_dependent_on_outer: bool = False,
        dependent_degree: float = 1.0,
        has_break: bool = False,
        column: int = 0,
    ):
        self.loop_id = loop_id
        self.loop_type = loop_type
        self.lineno = lineno
        self.column = column
        self.depth = depth
        self.parent_id = parent_id
        self.variable = variable
        self.iterable_str = iterable_str
        self.bound_symbol = bound_symbol
        self.complexity_class = complexity_class
        self.reasoning = reasoning
        self.is_halving = is_halving
        self.is_doubling = is_doubling
        self.is_binary_search = is_binary_search
        self.is_dependent_on_outer = is_dependent_on_outer
        self.dependent_degree = dependent_degree
        self.has_break = has_break
        self.children: List["LoopInfo"] = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "loop_id": self.loop_id,
            "type": self.loop_type,
            "lineno": self.lineno,
            "column": self.column,
            "depth": self.depth,
            "parent_id": self.parent_id,
            "variable": self.variable,
            "iterable_str": self.iterable_str,
            "bound_symbol": self.bound_symbol,
            "complexity_class": self.complexity_class,
            "reasoning": self.reasoning,
            "is_halving": self.is_halving,
            "is_binary_search": self.is_binary_search,
            "is_dependent_on_outer": self.is_dependent_on_outer,
            "dependent_degree": self.dependent_degree,
            "has_break": self.has_break,
            "children": [child.to_dict() for child in self.children],
        }

    def compute_tree_complexity(self) -> Any:
        """Calculates the combined asymptotic complexity of this loop and all nested children."""
        from app.analyzers.complexity_classes import ComplexityClass

        base_class = ComplexityClass.from_big_o(self.complexity_class)
        if not self.children:
            return base_class

        max_child_class = ComplexityClass.constant()
        for child in self.children:
            ch_class = child.compute_tree_complexity()
            max_child_class = ComplexityClass.dominant_of(max_child_class, ch_class)

        first_child = self.children[0]
        if base_class.category in ("unknown", "unsupported"):
            return base_class

        if first_child.is_dependent_on_outer:
            if first_child.dependent_degree == 2.0:
                return ComplexityClass.polynomial(3.0)
            return ComplexityClass.polynomial(2.0)

        return ComplexityClass.multiply(base_class, max_child_class)


class LoopAnalyzer:
    """Analyzes loops in Python AST to determine individual, dependent, and nested asymptotic complexity."""

    def __init__(self):
        self.loops: List[LoopInfo] = []
        self._loop_counter = 0
        self._root: Optional[ast.AST] = None
        self._shadowed_names: Set[str] = set()
        self._module_shadow_cache: Dict[int, Set[str]] = {}
        self._scope_shadow_cache: Dict[int, Set[str]] = {}
        self._len_is_bound_anywhere: bool = False
        self._len_binding_cache: Dict[int, bool] = {}

    def analyze(self, tree: ast.AST, skip_nested_functions: bool = False, module_tree: Optional[ast.Module] = None) -> List[LoopInfo]:
        self.loops = []
        self._loop_counter = 0
        self._root = tree

        scope_key = id(tree)
        if scope_key in self._scope_shadow_cache:
            self._shadowed_names = set(self._scope_shadow_cache[scope_key])
            if module_tree is not None:
                module_key = id(module_tree)
                if module_key in self._module_shadow_cache:
                    self._shadowed_names.update(self._module_shadow_cache[module_key])
        else:
            self._shadowed_names = self._collect_shadowed_names(tree, module_tree)
            self._scope_shadow_cache[scope_key] = set(self._shadowed_names)

        len_root = module_tree if module_tree is not None else tree
        len_key = id(len_root)
        if len_key not in self._len_binding_cache:
            self._len_binding_cache[len_key] = self._collect_len_binding(len_root)
        self._len_is_bound_anywhere = self._len_binding_cache[len_key]

        self._traverse(tree, current_parent=None, current_depth=1, outer_vars=[], skip_nested_functions=skip_nested_functions)
        return self.loops

    def _get_next_id(self) -> str:
        self._loop_counter += 1
        return f"loop_{self._loop_counter}"

    def _traverse(
        self,
        node: ast.AST,
        current_parent: Optional[LoopInfo],
        current_depth: int,
        outer_vars: List[str],
        skip_nested_functions: bool = False,
    ):
        for child in ast.iter_child_nodes(node):
            self._process_node(child, current_parent, current_depth, outer_vars, skip_nested_functions)

    def _process_node(
        self,
        node: ast.AST,
        current_parent: Optional[LoopInfo],
        current_depth: int,
        outer_vars: List[str],
        skip_nested_functions: bool = False,
    ):
        if skip_nested_functions and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if skip_nested_functions and isinstance(node, ast.ClassDef):
            # The class body runs when the class statement executes, at the
            # current loop depth; methods inside it are skipped above.
            for stmt in node.body:
                self._process_node(stmt, current_parent, current_depth, outer_vars, skip_nested_functions)
            return

        if isinstance(node, ast.For):
            loop_info = self._analyze_for_loop(node, current_parent, current_depth, outer_vars)
            if current_parent is not None:
                current_parent.children.append(loop_info)
            else:
                self.loops.append(loop_info)

            new_outer = list(outer_vars)
            if loop_info.variable:
                new_outer.append(loop_info.variable)

            for stmt in node.body:
                self._process_node(stmt, current_parent=loop_info, current_depth=current_depth + 1, outer_vars=new_outer, skip_nested_functions=skip_nested_functions)
            for stmt in node.orelse:
                self._process_node(stmt, current_parent=current_parent, current_depth=current_depth, outer_vars=outer_vars, skip_nested_functions=skip_nested_functions)

        elif isinstance(node, ast.AsyncFor):
            loop_info = self._analyze_async_for_loop(node, current_parent, current_depth, outer_vars)
            if current_parent is not None:
                current_parent.children.append(loop_info)
            else:
                self.loops.append(loop_info)

            new_outer = list(outer_vars)
            if loop_info.variable:
                new_outer.append(loop_info.variable)

            for stmt in node.body:
                self._process_node(stmt, current_parent=loop_info, current_depth=current_depth + 1, outer_vars=new_outer, skip_nested_functions=skip_nested_functions)
            for stmt in node.orelse:
                self._process_node(stmt, current_parent=current_parent, current_depth=current_depth, outer_vars=outer_vars, skip_nested_functions=skip_nested_functions)

        elif isinstance(node, ast.While):
            loop_info = self._analyze_while_loop(node, current_parent, current_depth)
            if current_parent is not None:
                current_parent.children.append(loop_info)
            else:
                self.loops.append(loop_info)

            for stmt in node.body:
                self._process_node(stmt, current_parent=loop_info, current_depth=current_depth + 1, outer_vars=outer_vars, skip_nested_functions=skip_nested_functions)
            for stmt in node.orelse:
                self._process_node(stmt, current_parent=current_parent, current_depth=current_depth, outer_vars=outer_vars, skip_nested_functions=skip_nested_functions)

        else:
            for child in ast.iter_child_nodes(node):
                self._process_node(child, current_parent, current_depth, outer_vars, skip_nested_functions)

    def _analyze_async_for_loop(
        self,
        node: ast.AsyncFor,
        parent: Optional[LoopInfo],
        depth: int,
        outer_vars: List[str]
    ) -> LoopInfo:
        loop_id = self._get_next_id()
        lineno = getattr(node, "lineno", 0)
        var_name = self._get_target_name(node.target)
        iterable_str = ast.unparse(node.iter) if hasattr(ast, "unparse") else "iterable"

        has_break = _has_own_break(node)

        bound_symbol = "unknown"
        complexity_class = "Unknown"
        reasoning = f"Asynchronous iteration over '{iterable_str}' with statically unbounded cardinality."

        return LoopInfo(
            loop_id=loop_id,
            loop_type="async_for",
            lineno=lineno,
            depth=depth,
            column=getattr(node, "col_offset", 0) + 1,
            parent_id=parent.loop_id if parent else None,
            variable=var_name,
            iterable_str=iterable_str,
            bound_symbol=bound_symbol,
            complexity_class=complexity_class,
            reasoning=reasoning,
            is_dependent_on_outer=False,
            dependent_degree=1.0,
            has_break=has_break,
        )

    def _analyze_for_loop(
        self,
        node: ast.For,
        parent: Optional[LoopInfo],
        depth: int,
        outer_vars: List[str]
    ) -> LoopInfo:
        loop_id = self._get_next_id()
        lineno = getattr(node, "lineno", 0)
        var_name = self._get_target_name(node.target)

        # Check for break statement in body
        has_break = _has_own_break(node)

        # Inspect iterable
        bound_symbol, complexity_class, reasoning, iterable_str, is_dep, dep_deg = self._inspect_for_iterable(
            node.iter, outer_vars
        )

        return LoopInfo(
            loop_id=loop_id,
            loop_type="for",
            lineno=lineno,
            depth=depth,
            column=getattr(node, "col_offset", 0) + 1,
            parent_id=parent.loop_id if parent else None,
            variable=var_name,
            iterable_str=iterable_str,
            bound_symbol=bound_symbol,
            complexity_class=complexity_class,
            reasoning=reasoning,
            is_dependent_on_outer=is_dep,
            dependent_degree=dep_deg,
            has_break=has_break,
        )

    def _inspect_for_iterable(
        self, iter_node: ast.AST, outer_vars: List[str]
    ) -> Tuple[str, str, str, str, bool, float]:
        iterable_str = ast.unparse(iter_node) if hasattr(ast, "unparse") else "iterable"

        # Check if iter_node is range(...)
        if isinstance(iter_node, ast.Call):
            func_name = ""
            if isinstance(iter_node.func, ast.Name):
                func_name = iter_node.func.id

            if func_name == "range" and func_name not in self._shadowed_names:
                bound = self._range_count_bound(iter_node.args, iter_node.keywords, iterable_str)
                if isinstance(bound, tuple):
                    return bound
                # From here on, `bound_arg` is the argument whose size bounds the iteration count
                bound_arg = bound

                # range() rejects non-integer arguments; a float/complex
                # constant anywhere in the bounding expression (e.g.
                # range(n * 2.0)) cannot be a valid iteration bound.
                if any(
                    isinstance(part, ast.Constant) and isinstance(part.value, (float, complex))
                    for part in ast.walk(bound_arg)
                ):
                    return (
                        "unknown",
                        "Unknown",
                        f"Range bound '{iterable_str}' uses a non-integer constant; growth cannot be classified statically.",
                        iterable_str,
                        False,
                        1.0,
                    )

                # Check if bound_arg depends on an outer loop variable
                dep_var, dep_deg = self._check_outer_var_dependence(bound_arg, outer_vars)
                if dep_var:
                    if dep_deg == 2.0:
                        return (
                            dep_var,
                            "O(n²)",
                            f"Dependent quadratic loop bound '{iterable_str}' bounded by {dep_var}².",
                            iterable_str,
                            True,
                            2.0,
                        )
                    return (
                        dep_var,
                        "O(n)",
                        f"Dependent triangular loop bound '{iterable_str}' bounded by outer variable '{dep_var}'.",
                        iterable_str,
                        True,
                        1.0,
                    )

                # Classify bound expressions recursively so nested
                # arithmetic keeps its growth class: range(n * n - n) -> O(n²).
                # Unclassifiable arithmetic reports explicit Unknown instead of
                # silently degrading to O(n).
                if isinstance(bound_arg, ast.BinOp):
                    classified = self._classify_stop_expr(bound_arg)
                    if classified is None:
                        return (
                            "unknown",
                            "Unknown",
                            f"Range bound '{iterable_str}' uses unsupported arithmetic; growth cannot be classified statically.",
                            iterable_str,
                            False,
                            1.0,
                        )
                    expr, big_o, degree = classified
                    if degree > 1:
                        reasoning = f"Range bounded by polynomial growth ({expr})."
                    elif "+" in expr or "*" in expr:
                        reasoning = f"Range bounded by multi-variable expression ({expr})."
                    else:
                        reasoning = f"Range loop running {expr} times."
                    return (expr, big_o, reasoning, iterable_str, False, degree)

                # A bare call bound is linear only for a proven-builtin
                # len(<name>); any other call form is unproven.
                if isinstance(bound_arg, ast.Call) and not self._is_proven_len_call(bound_arg):
                    return (
                        "unknown",
                        "Unknown",
                        f"Range bound '{iterable_str}' calls a function whose cost is not proven linear; growth cannot be classified statically.",
                        iterable_str,
                        False,
                        1.0,
                    )

                # Non-arithmetic bound (range(k), range(len(arr))):
                # preserve the original symbolic linear fallback.
                symbol = self._extract_symbol(bound_arg)
                return symbol, "O(n)", f"Range loop running {symbol} times.", iterable_str, False, 1.0

            elif func_name == "enumerate":
                if iter_node.args:
                    inner_symbol = self._extract_symbol(iter_node.args[0])
                    return inner_symbol, "O(n)", f"Enumerating over {inner_symbol}.", iterable_str, False, 1.0

        # Iterating over collection: for x in arr:
        symbol = self._extract_symbol(iter_node)
        if symbol == "constant":
            return "constant", "O(1)", "Iterating over constant collection.", iterable_str, False, 0.0

        return "n", "O(n)", f"Iterating over elements of collection '{symbol}'.", iterable_str, False, 1.0

    def _is_proven_len_call(self, node: ast.AST) -> bool:
        """True only for len(<name>) where `len` still refers to the builtin.

        A locally rebound `len` (parameter, assignment, nested/module-level
        def, import) is a user callable with arbitrary cost, so it must not
        receive the builtin's proven-linear classification.
        """
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "len"
            and "len" not in self._shadowed_names
            and not self._len_is_bound_anywhere
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], ast.Name)
        )

    def _classify_stop_expr(self, node: ast.AST) -> Optional[Tuple[str, str, float]]:
        """Return (bound_symbol, big_o, dependent_degree) or None if growth cannot be established.

        The stop expression is first reduced to a polynomial (monomial ->
        coefficient). Keeping the individual terms is essential for safe
        cancellation: range(n * n + n - n * n) simplifies to O(n), it must
        not collapse the equal-degree subtraction to a constant.
        """
        polynomial = self._stop_polynomial(node)
        if polynomial is None:
            return None
        return self._polynomial_bound(polynomial)

    def _stop_polynomial(
        self, node: ast.AST
    ) -> Optional[Dict[Tuple[Tuple[Tuple[str, str], float], ...], float]]:
        """Reduce a range stop expression to {monomial: coefficient} form.

        A monomial is a tuple of ((kind, name), exponent) pairs in first-use
        order, e.g. n * m -> ((("var", "n"), 1), (("var", "m"), 1)). The
        empty monomial () is the constant term. Returns None when the growth
        of any sub-expression cannot be established (unsupported calls or
        operators), so the caller can report an explicit Unknown.
        """
        if isinstance(node, ast.Constant):
            # range() requires integer arguments; float/complex constants
            # (e.g. n * 2.0) are TypeErrors at runtime, never valid bounds.
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                return None
            return {(): node.value} if node.value != 0 else {}

        if isinstance(node, ast.Name):
            return {((("var", node.id), 1),): 1}

        if isinstance(node, ast.Call):
            # Only a proven-builtin len(<name>) has a statically proven
            # linear bound. Every other call is unproven -> Unknown.
            if self._is_proven_len_call(node):
                arg = node.args[0]
                assert isinstance(arg, ast.Name)
                return {((("len", arg.id), 1),): 1}
            return None

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = self._stop_polynomial(node.operand)
            if operand is None:
                return None
            if isinstance(node.op, ast.USub):
                return {monomial: -coefficient for monomial, coefficient in operand.items()}
            return operand

        if not isinstance(node, ast.BinOp):
            return None

        left = self._stop_polynomial(node.left)
        right = self._stop_polynomial(node.right)
        if left is None or right is None:
            return None

        if isinstance(node.op, (ast.Add, ast.Sub)):
            sign = 1 if isinstance(node.op, ast.Add) else -1
            result = dict(left)
            for monomial, coefficient in right.items():
                merged = result.get(monomial, 0) + sign * coefficient
                if merged == 0:
                    result.pop(monomial, None)
                else:
                    result[monomial] = merged
            return result

        if isinstance(node.op, ast.Mult):
            if len(left) * len(right) > 256:
                return None
            result: Dict[Tuple[Tuple[Tuple[str, str], float], ...], float] = {}
            for l_monomial, l_coefficient in left.items():
                for r_monomial, r_coefficient in right.items():
                    monomial = self._merge_stop_monomials(l_monomial, r_monomial)
                    coefficient = result.get(monomial, 0) + l_coefficient * r_coefficient
                    if coefficient == 0:
                        result.pop(monomial, None)
                    else:
                        result[monomial] = coefficient
                    if len(result) > 256:
                        return None
            return result

        if isinstance(node.op, ast.Pow):
            if not isinstance(node.left, ast.Name) or not isinstance(node.right, ast.Constant):
                return None
            exp_val = node.right.value
            if isinstance(exp_val, bool) or not isinstance(exp_val, int) or exp_val < 0:
                return None
            exponent = exp_val
            if exponent == 0:
                return {(): 1}
            return {((("var", node.left.id), exponent),): 1}

        # Division / floor-division / modulo and every other operator (bitwise
        # ops, shifts, ...) cannot be classified statically.
        return None

    @staticmethod
    def _normalize_stop_exponent(value: float) -> float:
        return int(value) if float(value).is_integer() else value

    @staticmethod
    def _merge_stop_monomials(
        left: Tuple[Tuple[Tuple[str, str], float], ...],
        right: Tuple[Tuple[Tuple[str, str], float], ...],
    ) -> Tuple[Tuple[Tuple[str, str], float], ...]:
        exponents: Dict[Tuple[str, str], float] = {}
        order: List[Tuple[str, str]] = []
        for atom, exponent in left + right:
            if atom not in exponents:
                order.append(atom)
                exponents[atom] = exponent
            else:
                exponents[atom] += exponent
        return tuple(
            (atom, LoopAnalyzer._normalize_stop_exponent(exponents[atom]))
            for atom in order
            if exponents[atom] != 0
        )

    @staticmethod
    def _polynomial_bound(
        polynomial: Dict[Tuple[Tuple[Tuple[str, str], float], ...], float]
    ) -> Optional[Tuple[str, str, float]]:
        """Map a reduced stop polynomial to its dominant bound, if representable."""

        def monomial_degree(monomial: Tuple[Tuple[Tuple[str, str], float], ...]) -> float:
            return sum(exponent for _atom, exponent in monomial)

        def represent(
            monomial: Tuple[Tuple[Tuple[str, str], float], ...]
        ) -> Optional[Tuple[str, str, float]]:
            if not monomial:
                return ("constant", "O(1)", 0.0)
            if len(monomial) == 1:
                (kind, name), exponent = monomial[0]
                if exponent == 1:
                    if kind == "len":
                        return (name, "O(n)", 1.0)
                    return (name, f"O({name})", 1.0)
                if exponent == 2:
                    return (name, f"O({name}²)", 2.0)
                if exponent == 3:
                    return (name, f"O({name}³)", 3.0)
                exp_str = int(exponent) if float(exponent).is_integer() else exponent
                return (name, f"O({name}^{exp_str})", float(exponent))
            if all(exponent == 1 for _atom, exponent in monomial):
                expr = "*".join(name for (_kind, name), _exponent in monomial)
                return (expr, f"O({expr})", 1.0)
            return None

        if not polynomial:
            return ("constant", "O(1)", 0.0)

        max_degree = max(monomial_degree(monomial) for monomial in polynomial)
        if max_degree == 0:
            return ("constant", "O(1)", 0.0)

        dominant = [
            (monomial, coefficient)
            for monomial, coefficient in polynomial.items()
            if monomial_degree(monomial) == max_degree
        ]
        if len(dominant) == 1:
            return represent(dominant[0][0])

        if all(coefficient > 0 for _monomial, coefficient in dominant):
            if max_degree == 1:
                parts = []
                for monomial, _coefficient in dominant:
                    represented = represent(monomial)
                    if represented is None:
                        return None
                    parts.append(represented[0])
                expr = "+".join(parts)
                return (expr, f"O({expr})", 1.0)
            if all(
                len(monomial) > 1 and all(exponent == 1 for _atom, exponent in monomial)
                for monomial, _coefficient in dominant
            ):
                parts = []
                for monomial, _coefficient in dominant:
                    represented = represent(monomial)
                    if represented is None:
                        return None
                    parts.append(represented[0])
                expr = "+".join(parts)
                return (expr, f"O({expr})", 1.0)

        # Several distinct dominant terms (e.g. n * n + m * m, n - m) have no
        # single representable bound under the bound_symbol contract.
        return None

    @staticmethod
    def _int_literal(node: ast.AST) -> Optional[int]:
        """Value of an integer literal such as ``3`` or ``-1``; None for anything else."""
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            inner = LoopAnalyzer._int_literal(node.operand)
            if inner is None:
                return None
            return -inner if isinstance(node.op, ast.USub) else inner
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return int(node.value)
        return None

    @staticmethod
    def _non_int_literal(node: ast.AST) -> bool:
        """True for a literal that range() rejects with TypeError, such as ``3.0``, ``-1.5`` or ``"3"``."""
        while isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            node = node.operand
        return isinstance(node, ast.Constant) and not isinstance(node.value, int)

    def _range_count_bound(self, args: List[ast.expr], keywords: List[ast.keyword], iterable_str: str):
        """Relate ``range(start, stop, step)`` to its iteration count.

        Returns either a finished ``_inspect_for_iterable`` result (a fixed
        count, or an unknown bound for forms that cannot be read), or the
        argument whose size bounds the count: ``stop`` for an ascending range,
        ``start`` for a descending one. Symbolic endpoints are assumed to be
        non-negative, as elsewhere in the analyzer.
        """
        if keywords or len(args) not in (1, 2, 3) or any(isinstance(a, ast.Starred) for a in args):
            return (
                "unknown",
                "Unknown",
                f"Cannot read the start, stop and step of '{iterable_str}' statically.",
                iterable_str,
                False,
                1.0,
            )
        if any(self._non_int_literal(a) for a in args):
            return (
                "unknown",
                "Unknown",
                f"'{iterable_str}' has a non-integer argument, which raises TypeError at runtime.",
                iterable_str,
                False,
                1.0,
            )

        if len(args) == 1:
            start, stop, step = ast.Constant(value=0), args[0], ast.Constant(value=1)
        else:
            start, stop = args[0], args[1]
            step = args[2] if len(args) == 3 else ast.Constant(value=1)

        start_v, stop_v, step_v = self._int_literal(start), self._int_literal(stop), self._int_literal(step)

        def fixed(count: int, reasoning: str):
            return "constant", "O(1)", reasoning.format(count=count), iterable_str, False, 0.0

        if step_v == 0:
            return (
                "unknown",
                "Unknown",
                f"'{iterable_str}' has a zero step, which raises ValueError at runtime.",
                iterable_str,
                False,
                1.0,
            )

        if start_v is not None and stop_v is not None:
            if step_v is None:
                # Whatever the step's sign, at most |stop - start| iterations
                return fixed(abs(stop_v - start_v), "Fixed range of at most {count} iterations.")
            # ceil((stop - start) / step), clamped at zero
            return fixed(max(0, -((start_v - stop_v) // step_v)), "Fixed range of {count} iterations.")

        if step_v is not None and step_v > 0:
            if stop_v is not None:
                # Ascending towards a fixed stop from a non-negative start
                return fixed(max(0, -(-stop_v // step_v)), "Fixed range of at most {count} iterations.")
            return stop

        if step_v is not None and step_v < 0:
            if start_v is not None:
                # Descending from a fixed start towards a non-negative stop
                return fixed(max(0, -(-start_v // -step_v)), "Fixed range of at most {count} iterations (descending).")
            return start

        # Unknown step sign: the count is at most |stop - start|
        if stop_v is not None:
            return start
        if start_v is not None or self._extract_symbol(start) == self._extract_symbol(stop):
            return stop
        # Both ends symbolic: either one may bound the count (range(m, n, k) runs
        # about m times for a negative k), so bound it by their sum.
        return ast.BinOp(left=start, op=ast.Add(), right=stop)

    def _check_outer_var_dependence(self, node: ast.AST, outer_vars: List[str]) -> Tuple[Optional[str], float]:
        """Detects if a loop bound depends on an outer loop variable, and at what polynomial power."""
        if not outer_vars:
            return None, 1.0

        for var in outer_vars:
            # Direct name: range(i)
            if isinstance(node, ast.Name) and node.id == var:
                return var, 1.0

            # Quadratic: range(i * i) or range(i ** 2)
            if isinstance(node, ast.BinOp):
                if isinstance(node.op, ast.Mult):
                    if isinstance(node.left, ast.Name) and node.left.id == var:
                        if isinstance(node.right, ast.Name) and node.right.id == var:
                            return var, 2.0
                if isinstance(node.op, ast.Pow):
                    if isinstance(node.left, ast.Name) and node.left.id == var:
                        if isinstance(node.right, ast.Constant) and node.right.value == 2:
                            return var, 2.0

            # Linear arithmetic: range(i + 1), range(n - i)
            for child in ast.walk(node):
                if isinstance(child, ast.Name) and child.id == var:
                    return var, 1.0

        return None, 1.0

    def _extract_symbol(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Constant):
            return "constant"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "len" and node.args:
                if isinstance(node.args[0], ast.Name):
                    return node.args[0].id
                return "n"
            return "n"
        elif isinstance(node, ast.BinOp):
            # n // 2, 2 * n, n - 1 -> keep dominant symbol
            left = self._extract_symbol(node.left)
            right = self._extract_symbol(node.right)
            if left not in ("constant", ""):
                return left
            if right not in ("constant", ""):
                return right
            return "n"
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            if all(isinstance(elt, ast.Constant) for elt in node.elts):
                return "constant"
            return "n"
        return "n"

    def _analyze_while_loop(
        self, node: ast.While, parent: Optional[LoopInfo], depth: int
    ) -> LoopInfo:
        loop_id = self._get_next_id()
        lineno = getattr(node, "lineno", 0)
        cond_str = ast.unparse(node.test) if hasattr(ast, "unparse") else "condition"
        has_break = _has_own_break(node)

        is_halving, is_doubling, is_binary_search, var_modified = self._inspect_while_body(node)
        bound_symbol = var_modified or "n"

        if is_binary_search:
            complexity_class = "O(log n)"
            reasoning = "Binary search pointer adjustment halves search range in each iteration."
        elif is_halving:
            complexity_class = "O(log n)"
            reasoning = f"Loop repeatedly halves variable '{bound_symbol}', yielding logarithmic O(log n) iterations."
        elif is_doubling:
            complexity_class = "O(log n)"
            reasoning = f"Loop repeatedly doubles variable '{bound_symbol}', reaching boundary in O(log n) steps."
        else:
            complexity_class = "O(n)"
            reasoning = f"While loop condition '{cond_str}' appears to iterate proportionally to input size."
            deferred = self._deferred_condition_updates(node)
            if deferred:
                reasoning += (
                    " " + "; ".join(deferred) + ". Interprocedural loop-bound effects are not modelled, "
                    "so no logarithmic bound is assumed (conservative fallback)."
                )

        return LoopInfo(
            loop_id=loop_id,
            loop_type="while",
            lineno=lineno,
            depth=depth,
            column=getattr(node, "col_offset", 0) + 1,
            parent_id=parent.loop_id if parent else None,
            variable=var_modified,
            iterable_str=cond_str,
            bound_symbol=bound_symbol,
            complexity_class=complexity_class,
            reasoning=reasoning,
            is_halving=is_halving,
            is_doubling=is_doubling,
            is_binary_search=is_binary_search,
            has_break=has_break,
        )

    def _inspect_while_body(self, while_node: ast.While) -> Tuple[bool, bool, bool, Optional[str]]:
        is_halving = False
        is_doubling = False
        is_binary_search = False
        target_var = None

        has_mid_calc = False
        updates_low_or_high = False

        # Only updates that run in this loop's own scope can bound it. Bodies of
        # nested functions and lambdas are deferred, and assignments in a class
        # body bind class attributes, so none of them update the loop variable.
        for body_node in iter_scope_nodes([while_node]):
            if isinstance(body_node, ast.Assign):
                for t in body_node.targets:
                    if isinstance(t, ast.Name):
                        name = t.id
                        if name == "mid":
                            has_mid_calc = True
                        if name in ("low", "high", "left", "right"):
                            updates_low_or_high = True

                        if isinstance(body_node.value, ast.BinOp):
                            if isinstance(body_node.value.op, (ast.FloorDiv, ast.Div, ast.RShift)):
                                if isinstance(body_node.value.left, ast.Name) and body_node.value.left.id == name:
                                    is_halving = True
                                    target_var = name
                            elif isinstance(body_node.value.op, (ast.Mult, ast.LShift)):
                                if isinstance(body_node.value.left, ast.Name) and body_node.value.left.id == name:
                                    is_doubling = True
                                    target_var = name

            elif isinstance(body_node, ast.AugAssign):
                if isinstance(body_node.target, ast.Name):
                    name = body_node.target.id
                    if isinstance(body_node.op, (ast.FloorDiv, ast.Div, ast.RShift)):
                        is_halving = True
                        target_var = name
                    elif isinstance(body_node.op, (ast.Mult, ast.LShift)):
                        is_doubling = True
                        target_var = name
                    elif name in ("low", "high", "left", "right"):
                        updates_low_or_high = True

        if has_mid_calc and updates_low_or_high:
            is_binary_search = True
            is_halving = True
            target_var = "search_interval"

        return is_halving, is_doubling, is_binary_search, target_var

    def _deferred_condition_updates(self, while_node: ast.While) -> List[str]:
        """Notes for loop-condition variables updated only via a called nested callable.

        A helper declared with ``nonlocal``/``global`` can rebind a variable of
        the loop condition when it is invoked from the loop. That effect is
        interprocedural, so it is reported rather than used as a bound.
        """
        cond_vars = {n.id for n in ast.walk(while_node.test) if isinstance(n, ast.Name)}
        called = {
            n.func.id for n in iter_scope_nodes(while_node.body)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        if not cond_vars or not called or self._root is None:
            return []
        notes = []
        for func in ast.walk(self._root):
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) or func.name not in called:
                continue
            rebinds = set()
            for n in iter_scope_nodes(func.body):
                if isinstance(n, (ast.Nonlocal, ast.Global)):
                    rebinds.update(n.names)
            updated = set()
            for n in iter_scope_nodes(func.body):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AugAssign) else []
                updated.update(t.id for t in targets if isinstance(t, ast.Name))
            for var in sorted(cond_vars & rebinds & updated):
                notes.append(f"Condition variable '{var}' is updated only through nested callable '{func.name}'")
        return list(dict.fromkeys(notes))

    def _get_target_name(self, target: ast.AST) -> str:
        if isinstance(target, ast.Name):
            return target.id
        elif isinstance(target, (ast.Tuple, ast.List)):
            names = [elt.id for elt in target.elts if isinstance(elt, ast.Name)]
            return ", ".join(names) if names else "item"
        return "item"

    @staticmethod
    def _collect_len_binding(root: ast.AST) -> bool:
        """True if `len` is bound anywhere under `root` (any scope).

        Provenance for the builtin `len` must consider enclosing scopes: a
        `len` rebound in an outer function is captured by inner functions,
        and scope-local collection cannot see it. Any binding anywhere in
        the analyzed root therefore disqualifies the builtin proof.
        """
        for node in ast.walk(root):
            if isinstance(node, ast.Name) and node.id == "len" and isinstance(node.ctx, ast.Store):
                return True
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == "len":
                return True
            if isinstance(node, ast.arg) and node.arg == "len":
                return True
            if isinstance(node, ast.Import):
                if any((alias.asname or alias.name.split(".")[0]) == "len" for alias in node.names):
                    return True
            if isinstance(node, ast.ImportFrom):
                if any((alias.asname or alias.name) == "len" for alias in node.names):
                    return True
        return False

    def _collect_shadowed_names(self, tree: ast.AST, module_tree: Optional[ast.Module]) -> Set[str]:
        shadowed: Set[str] = set()

        if isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = tree.args
            for arg in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
                shadowed.add(arg.arg)
            if args.vararg:
                shadowed.add(args.vararg.arg)
            if args.kwarg:
                shadowed.add(args.kwarg.arg)

            for node in iter_scope_nodes(list(tree.body) if isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef)) else [tree.body]):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    shadowed.add(node.id)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    shadowed.add(node.name)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        shadowed.add(alias.asname or alias.name.split('.')[0])
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        shadowed.add(alias.asname or alias.name)

        effective_module = module_tree
        if effective_module is None and isinstance(tree, ast.Module):
            effective_module = tree

        if effective_module is not None:
            cache_key = id(effective_module)
            if cache_key in self._module_shadow_cache:
                shadowed.update(self._module_shadow_cache[cache_key])
            else:
                module_shadowed: Set[str] = set()
                for node in iter_scope_nodes(effective_module.body):
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                        module_shadowed.add(node.id)
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        module_shadowed.add(node.name)
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            module_shadowed.add(alias.asname or alias.name.split('.')[0])
                    elif isinstance(node, ast.ImportFrom):
                        for alias in node.names:
                            module_shadowed.add(alias.asname or alias.name)
                self._module_shadow_cache[cache_key] = module_shadowed
                shadowed.update(module_shadowed)
        return shadowed
