import math
from typing import Dict, Any, List, Literal, Optional
from app.analyzers.complexity_classes import ComplexityClass

LoopBranching = int | Literal["input_size"] | None


# Local-work shapes the Master Theorem is stated for: f(n) = n^d log^k n.
# Anything else (exponential, factorial, multi-variable sums, unresolved
# costs) has no (d, k) for the case comparison to use.
_MASTER_THEOREM_WORK_CATEGORIES = frozenset(
    {"constant", "logarithmic", "linear", "linearithmic", "polynomial"}
)

# Largest integer local-work degree for which a == c**d is evaluated exactly.
# Well above any degree the analyzer derives, and keeps the power bounded.
_MAX_EXACT_DEGREE = 64


class RecurrenceRelation:
    """Holds structural recurrence parameters, derivation steps, and solved complexities."""

    def __init__(
        self,
        func_name: str,
        branching_factor: int,
        total_call_sites: int,
        reduction_type: str,  # "linear_decrement", "divide_and_conquer", "multi_term", "in_loop", "memoized", "unknown"
        step_size: float = 1.0,
        local_work: Optional[ComplexityClass] = None,
        has_memoization: bool = False,
        state_space: Optional[str] = None,
        parameter_names: Optional[List[str]] = None,
        leaf_output_work: Optional[ComplexityClass] = None,
        retains_all_outputs: bool = False,
        recursion_inside_loop_size: Optional[str] = None,
        is_bounded_cache: bool = False,
        bounded_cache_capacity: Optional[int] = None,
        cache_eviction_risk: bool = False,
        local_allocation_work: Optional[ComplexityClass] = None,
        allocation_released_before_recursion: bool = False,
        has_shared_argument: bool = False,
        has_unique_argument_allocation: bool = False,
        has_shared_return_object: bool = False,
        has_fresh_return_allocation: bool = False,
        argument_payload_class: Optional[ComplexityClass] = None,
        return_payload_class: Optional[ComplexityClass] = None,
        has_cross_role_alias: bool = False,
        loop_branching: LoopBranching = None,
        memoization_status: str = "none",
        memoization_evidence: Optional[List[str]] = None,
    ):
        self.func_name = func_name
        self.branching_factor = branching_factor
        self.total_call_sites = total_call_sites
        self.reduction_type = reduction_type
        self.step_size = step_size
        self.local_work = local_work or ComplexityClass.constant()
        self.has_memoization = has_memoization
        self.state_space = state_space
        self.parameter_names = parameter_names or ["n"]
        self.leaf_output_work = leaf_output_work
        self.retains_all_outputs = retains_all_outputs
        self.recursion_inside_loop_size = recursion_inside_loop_size
        self.loop_branching = loop_branching
        self.is_bounded_cache = is_bounded_cache
        # Proven constant LRU capacity (None when unbounded, unknown, or
        # absent). cache_eviction_risk marks a trusted cache that was not
        # credited as memoization because eviction may force recomputation.
        self.bounded_cache_capacity = bounded_cache_capacity
        self.cache_eviction_risk = cache_eviction_risk
        self.local_allocation_work = local_allocation_work
        self.allocation_released_before_recursion = allocation_released_before_recursion
        self.has_shared_argument = has_shared_argument
        self.has_unique_argument_allocation = has_unique_argument_allocation
        self.has_shared_return_object = has_shared_return_object
        self.has_fresh_return_allocation = has_fresh_return_allocation
        self.argument_payload_class = argument_payload_class
        self.return_payload_class = return_payload_class
        self.has_cross_role_alias = has_cross_role_alias
        self.memoization_status = memoization_status
        self.memoization_evidence = list(memoization_evidence or [])

        # Output derivation artifacts
        self.is_solved: bool = False
        self.recurrence_str: str = ""
        self.traversal_complexity: ComplexityClass = ComplexityClass.constant()
        self.materialization_complexity: Optional[ComplexityClass] = None
        self.solved_complexity: ComplexityClass = ComplexityClass.constant()
        self.stack_depth_class: ComplexityClass = ComplexityClass.constant()
        self.auxiliary_space_class: ComplexityClass = ComplexityClass.constant()
        self.output_space_class: ComplexityClass = ComplexityClass.constant()
        self.total_retained_space_class: ComplexityClass = ComplexityClass.constant()
        self.peak_live_heap_class: ComplexityClass = ComplexityClass.constant()
        self.active_frames_class: ComplexityClass = ComplexityClass.constant()
        self.cache_retained_class: ComplexityClass = ComplexityClass.constant()
        self.derivation_steps: List[str] = []
        self.confidence: str = "HIGH"
        self.confidence_reasons: List[str] = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "func_name": self.func_name,
            "branching_factor": self.branching_factor,
            "total_call_sites": self.total_call_sites,
            "reduction_type": self.reduction_type,
            "step_size": self.step_size,
            "recurrence_expression": self.recurrence_str,
            "has_memoization": self.has_memoization,
            "memoization_status": self.memoization_status,
            "memoization_evidence": self.memoization_evidence,
            "is_solved": self.is_solved,
            "solved_time": self.solved_complexity.big_o,
            "tight_bound": self.solved_complexity.tight_bound,
            "stack_depth": self.stack_depth_class.big_o,
            "auxiliary_space": self.auxiliary_space_class.big_o,
            "output_space": self.output_space_class.big_o,
            "total_retained_space": self.total_retained_space_class.big_o,
            "peak_live_heap": self.peak_live_heap_class.big_o,
            "active_frames": self.active_frames_class.big_o,
            "cache_retained": self.cache_retained_class.big_o,
            "confidence": self.confidence,
            "derivation_steps": self.derivation_steps,
            "confidence_reasons": self.confidence_reasons,
        }


class RecurrenceSolver:
    """Symbolic recurrence solver applying closed-form analysis, recursion trees, and Master Theorem."""

    @staticmethod
    def _format_local_work(local_work: ComplexityClass) -> str:
        if local_work.tight_bound != "Unknown":
            return local_work.tight_bound
        if local_work.category in ("unknown", "unsupported"):
            return "Unknown"
        return local_work.big_o

    @classmethod
    def solve(cls, rel: RecurrenceRelation) -> RecurrenceRelation:
        var = "n"
        if rel.parameter_names:
            first_p = rel.parameter_names[0]
            if first_p in ("m", "k", "W"):
                var = first_p
            elif first_p != "n" and len(rel.parameter_names) == 1 and first_p.lower() not in ("arr", "lst", "nums", "items", "data", "values"):
                var = first_p

        # 1. Memoized Recursion
        if rel.has_memoization:
            cls._solve_memoized(rel, var)
            return rel

        # 2. Recursive calls repeated by a loop
        if rel.reduction_type == "in_loop":
            cls._solve_in_loop(rel, var)

        # 3. Multi-term decrement: T(n) = T(n-1) + T(n-2) + ...
        elif rel.reduction_type == "multi_term":
            cls._solve_multi_term(rel, var)

        # 4. Divide-and-Conquer: T(n) = a T(n / c) + f(n)
        elif rel.reduction_type == "divide_and_conquer":
            cls._solve_divide_and_conquer(rel, var)

        # 5. Linear decrement: T(n) = a T(n - b) + f(n)
        elif rel.reduction_type == "linear_decrement":
            cls._solve_linear_decrement(rel, var)

        # 6. Fallback / Unsupported recurrence
        else:
            rel.is_solved = False
            rel.recurrence_str = f"T({var}) = {rel.branching_factor}T(...) + f({var})"
            rel.solved_complexity = ComplexityClass.unsupported("Non-standard recurrence relation")
            rel.confidence = "UNSUPPORTED"
            rel.derivation_steps = [
                f"Recursive structure detected for function '{rel.func_name}'.",
                "Recurrence relation could not be safely mapped to a supported symbolic closed form.",
                "In accordance with rigorous static analysis principles, exact asymptotic bound is reported as Unsupported.",
            ]
            rel.confidence_reasons = ["Complex recurrence parameters cannot be proven statically without dynamic bounds."]

        if rel.cache_eviction_risk:
            cls._note_uncredited_bounded_cache(rel)
        return rel

    @staticmethod
    def _note_uncredited_bounded_cache(rel: RecurrenceRelation):
        """Record why a trusted bounded/unknown-capacity cache did not
        reduce the recurrence: eviction may force recomputation, so the
        conservative unmemoized recurrence above is retained."""
        if rel.bounded_cache_capacity is not None:
            if rel.bounded_cache_capacity <= 0:
                detail = "functools.lru_cache with maxsize=0 disables caching"
            else:
                detail = (
                    f"functools.lru_cache is bounded to "
                    f"maxsize={rel.bounded_cache_capacity} entries"
                )
        else:
            detail = (
                "functools.lru_cache capacity is not a proven constant, so "
                "neither unbounded caching nor a sufficient capacity is proven"
            )
        note = (
            f"Bounded-cache eviction not credited as memoization: {detail}, "
            "and the recursive working set is not proven to fit, so evicted "
            "states may be recomputed. The conservative unmemoized recurrence "
            "is reported instead of the state-space bound."
        )
        rel.derivation_steps.append(note)
        rel.confidence_reasons.append(note)

    @classmethod
    def _solve_linear_decrement(cls, rel: RecurrenceRelation, var: str):
        a = rel.branching_factor
        b = int(rel.step_size) if rel.step_size.is_integer() else rel.step_size
        local_work_str = cls._format_local_work(rel.local_work)
        rel.recurrence_str = f"T({var}) = {a if a > 1 else ''}T({var} - {b}) + {local_work_str}"

        # Stack depth is n / b -> O(n)
        rel.stack_depth_class = ComplexityClass.linear(var)
        rel.active_frames_class = ComplexityClass.linear(var)

        # Peak simultaneously live heap
        if rel.local_allocation_work is not None and rel.local_allocation_work > ComplexityClass.constant():
            alloc = rel.local_allocation_work
            if rel.allocation_released_before_recursion:
                rel.peak_live_heap_class = alloc
                rel.auxiliary_space_class = ComplexityClass.dominant_of(rel.active_frames_class, alloc)
                rel.derivation_steps.append(
                    f"Frame allocates {alloc.big_o} heap memory, verified released before recursive invocation with no surviving aliases or escaped references. "
                    f"Peak live heap is bounded by a single frame ({alloc.big_o}). "
                    "(Note: static analysis evaluates reachability of unique live heap objects, not process RSS or operating-system page reclamation)."
                )
            else:
                if alloc.category == "linear":
                    accumulated_heap = ComplexityClass.polynomial(2.0, var)
                elif alloc.category == "polynomial":
                    accumulated_heap = ComplexityClass.polynomial(alloc.poly_degree + 1.0, var)
                else:
                    accumulated_heap = ComplexityClass.multiply(ComplexityClass.linear(var), alloc)
                rel.peak_live_heap_class = accumulated_heap
                rel.auxiliary_space_class = accumulated_heap
                rel.derivation_steps.append(
                    f"Each active recursive frame retains {alloc.big_o} heap memory across {var} levels without prior deallocation. "
                    f"Simultaneously live heap memory accumulates to {accumulated_heap.big_o}. "
                    "(Note: static analysis evaluates reachability of unique live heap objects, not process RSS or operating-system page reclamation)."
                )
        else:
            rel.peak_live_heap_class = ComplexityClass.constant()
            rel.auxiliary_space_class = rel.active_frames_class

        if a == 1:
            # Single linear recurrence: T(n) = T(n-b) + f(n)
            # If f(n) is constant -> Θ(n)
            # If f(n) is O(n) -> Θ(n²)
            if rel.local_work.category == "constant":
                rel.solved_complexity = ComplexityClass.linear(var)
                rel.traversal_complexity = ComplexityClass.linear(var)
            elif rel.local_work.category in ("linear", "polynomial"):
                new_deg = rel.local_work.poly_degree + 1.0
                rel.solved_complexity = ComplexityClass.polynomial(new_deg, var)
                rel.traversal_complexity = rel.solved_complexity
            else:
                rel.solved_complexity = ComplexityClass.multiply(ComplexityClass.linear(var), rel.local_work)
                rel.traversal_complexity = rel.solved_complexity

            rel.is_solved = True
            rel.confidence = "HIGH"
            rel.derivation_steps = [
                f"Extracted linear recurrence: {rel.recurrence_str}.",
                f"Execution path invokes exactly 1 recursive subproblem of size ({var} - {b}).",
                f"Recursion depth reaches {var}/{b} levels.",
                f"Local non-recursive work per level is {local_work_str}.",
                f"Summing over {var} levels yields {rel.solved_complexity.tight_bound}.",
            ]
            rel.confidence_reasons = [
                "Single recursive invocation per path verified by control-flow analysis.",
                f"Consistent linear decrement of parameter by {b}.",
            ]
            rel.output_space_class = ComplexityClass.constant()
            rel.total_retained_space_class = rel.auxiliary_space_class
            return

        # a >= 2: Branching linear decrement (Exponential)
        # e.g., T(n) = 2T(n-1) + O(1) -> Θ(2^n)
        # e.g., T(n) = 3T(n-1) + O(1) -> Θ(3^n)
        base = float(a) ** (1.0 / b)
        rel.traversal_complexity = ComplexityClass.exponential(base=base, var=var)
        rel.solved_complexity = rel.traversal_complexity

        rel.derivation_steps = [
            f"Extracted branching linear recurrence: {rel.recurrence_str}.",
            f"Each invocation branches into {a} recursive subproblems executing sequentially on the worst-case path.",
            f"Call tree has depth {var}/{b} and branching factor {a}.",
            f"Number of recursive calls grows as {a}^({var}/{b}) = {rel.traversal_complexity.tight_bound}.",
        ]

        # Check leaf output construction / materialization
        # In Power Set, each of the 2^n leaves copies a subset of size up to n: Θ(n * 2^n)
        if rel.leaf_output_work and rel.leaf_output_work.category != "constant":
            rel.materialization_complexity = ComplexityClass.multiply(rel.traversal_complexity, rel.leaf_output_work)
            rel.derivation_steps.append(
                f"Leaf operations construct/copy output collections of size {rel.leaf_output_work.tight_bound}. "
                f"Total materialization complexity is {rel.materialization_complexity.tight_bound}."
            )
            # The headline time is the materialization cost if dominant
            rel.solved_complexity = rel.materialization_complexity

        if rel.retains_all_outputs:
            # Retaining all subsets in a list -> output space Θ(n * 2^n) or Θ(2^n)
            leaf_size = rel.leaf_output_work or ComplexityClass.linear(var)
            rel.output_space_class = ComplexityClass.multiply(rel.traversal_complexity, leaf_size)
            rel.total_retained_space_class = rel.output_space_class
            rel.derivation_steps.append(
                f"All {rel.traversal_complexity.tight_bound} generated results are accumulated in memory, "
                f"requiring {rel.output_space_class.tight_bound} output storage."
            )
        else:
            rel.output_space_class = ComplexityClass.constant()
            rel.total_retained_space_class = rel.auxiliary_space_class

        rel.is_solved = True
        rel.confidence = "HIGH"
        rel.confidence_reasons = [
            f"Verified {a} sequential recursive calls per invocation on the worst-case control-flow path.",
            f"Linear parameter reduction step of {b}.",
            f"Closed-form recursion-tree evaluation: sum_(i=0)^({var}/{b}) {a}^i = Θ({base}^{var}).",
        ]

    @classmethod
    def _solve_multi_term(cls, rel: RecurrenceRelation, var: str):
        # e.g., T(n) = T(n-1) + T(n-2) + Θ(1)
        rel.recurrence_str = f"T({var}) = T({var} - 1) + T({var} - 2) + Θ(1)"
        rel.stack_depth_class = ComplexityClass.linear(var)
        rel.auxiliary_space_class = ComplexityClass.linear(var)
        # The numeric serializer rounds nonintegral bases, so keep the
        # existing compatibility upper bound without claiming it is tight.
        rel.solved_complexity = ComplexityClass(
            "exponential", exp_base=2.0, variables=(var,), is_tight=False
        )
        rel.traversal_complexity = rel.solved_complexity
        rel.output_space_class = ComplexityClass.constant()
        rel.total_retained_space_class = rel.auxiliary_space_class
        rel.is_solved = True
        rel.confidence = "HIGH"
        rel.derivation_steps = [
            f"Extracted multi-term linear recurrence: {rel.recurrence_str}.",
            "Characteristic equation r² - r - 1 = 0 yields dominant root r = (1 + √5)/2 ≈ 1.618.",
            f"The solution grows as Θ(φ^{var}). The structured result reports the "
            f"coarser upper bound O(2^{var}) with no serialized tight bound.",
            f"The longest recursive path uses a linear O({var}) call stack.",
        ]
        rel.confidence_reasons = [
            "Distinct recursive calls decrementing by 1 and 2 respectively.",
            "Closed-form solution via characteristic roots.",
        ]

    @classmethod
    def _solve_divide_and_conquer(cls, rel: RecurrenceRelation, var: str):
        a = rel.branching_factor
        c = rel.step_size
        divisor = int(c) if isinstance(c, float) and c.is_integer() else c

        local_work_str = cls._format_local_work(rel.local_work)
        rel.recurrence_str = f"T({var}) = {'' if a == 1 else a}T({var} / {divisor}) + {local_work_str}"
        extracted = f"Extracted divide-and-conquer recurrence: {rel.recurrence_str}."

        if type(a) is not int or a < 1 or not (isinstance(c, (int, float)) and 1 < c < math.inf):
            reason = (
                f"The Master Theorem does not apply to a={a}, c={divisor}. "
                "It requires a positive integer branching factor and a finite divisor greater than one."
            )
            unresolved = ComplexityClass.unknown(
                f"unsupported divide-and-conquer parameters a={a}, c={divisor}"
            )
            rel.solved_complexity = rel.traversal_complexity = unresolved
            rel.stack_depth_class = rel.active_frames_class = unresolved
            rel.auxiliary_space_class = rel.total_retained_space_class = unresolved
            rel.is_solved = False
            rel.confidence = "LOW"
            rel.derivation_steps = [extracted, reason]
            rel.confidence_reasons = [reason]
            return

        stack = ComplexityClass.logarithmic()
        rel.stack_depth_class = rel.active_frames_class = stack
        rel.auxiliary_space_class = rel.total_retained_space_class = stack
        if c == 2 and a == 2 and rel.local_work.category == "linear":
            # The merge-sort model also includes a linear merge buffer.
            rel.auxiliary_space_class = rel.total_retained_space_class = ComplexityClass.linear(var)

        levels = f"log_{divisor}({var})"
        stack_step = f"Each subproblem divides the input size by {divisor}, giving {levels} stack levels."
        p = math.log(a, c)
        exponent_step = f"Master Theorem exponent p = log_{divisor}({a}) ≈ {p}."

        # Every case of the theorem is stated for local work of the form
        # f(n) = n^d log^k n, and compares d with p = log_c(a). Local work the
        # analyzer models as exponential, factorial, a multi-variable sum or an
        # unresolved cost has no such (d, k), so the recurrence is reported
        # unsolved rather than forced into a polynomial answer it does not have.
        if rel.local_work.category not in _MASTER_THEOREM_WORK_CATEGORIES:
            reason = (
                f"Local work {rel.local_work.big_o} is not of the form n^d log^k n, so the "
                "Master Theorem does not determine this recurrence."
            )
            unknown = ComplexityClass.unknown(
                f"local work {rel.local_work.big_o} is not polynomially bounded"
            )
            rel.solved_complexity = rel.traversal_complexity = unknown
            rel.is_solved = False
            rel.confidence = "LOW"
            rel.derivation_steps = [extracted, stack_step, exponent_step, reason]
            rel.confidence_reasons = [reason]
            return

        d = rel.local_work.poly_degree
        k = rel.local_work.log_degree
        case = cls._compare_master_exponent(a, c, d)

        if case == "greater":
            # Case 1: the leaves dominate. f is polynomially smaller than n^p,
            # and a log^k factor does not close a polynomial gap.
            solved = ComplexityClass.polynomial(p, var)
            case_step = (
                f"Master Theorem Case 1: p > d = {d:g}, so the recursion tree's leaves dominate."
            )
        elif case == "equal":
            # Summing n^p log^k n over the levels adds one logarithmic factor.
            solved = ComplexityClass.polynomial(d, var, log_degree=k + 1.0)
            case_step = (
                f"Master Theorem Case 2: p equals d = {d:g}. Summing the work across "
                f"{levels} levels adds one logarithmic factor."
            )
        else:
            # Case 3: the root work dominates, so T(n) = Θ(f(n)) and f's own
            # logarithmic factor is carried through. The regularity condition
            # a*f(n/c) <= q*f(n) for some q < 1 holds for every f admitted
            # here: for f = n^d log^k n it reduces to a / c^d < 1, which is
            # exactly p < d.
            solved = ComplexityClass.polynomial(d, var, log_degree=k)
            case_step = (
                f"Master Theorem Case 3: p < d = {d:g}, so local work determines the time bound. "
                f"Regularity holds for this growth rate because a / {divisor}^d < 1."
            )

        # Tightness depends on the case, not only on f.
        #
        # Case 1 concludes Θ(n^p) from f(n) = O(n^(p-ε)): the bound comes from
        # the leaf count a^(log_c n) = n^p, which a and c fix exactly, so an
        # upper bound on f is enough and the result stays tight.
        #
        # Cases 2 and 3 read f's own growth into the answer -- case 2 needs
        # f = Θ(n^d log^k n) for the per-level argument, and case 3 concludes
        # Θ(f(n)) directly -- so an f known only as an upper bound yields an
        # upper bound, never a proven Θ. This mirrors the Fibonacci bound's
        # handling of tightness.
        if case != "greater" and not rel.local_work.is_tight:
            solved = ComplexityClass(
                solved.category,
                poly_degree=solved.poly_degree,
                log_degree=solved.log_degree,
                exp_base=solved.exp_base,
                variables=solved.variables,
                is_tight=False,
            )
            case_step += (
                " The local work is known only as an upper bound."
            )
        bound = solved.tight_bound if solved.is_tight else solved.big_o
        result_step = f"T({var}) = {bound}." if solved.is_tight else f"T({var}) is {bound}."

        rel.solved_complexity = solved
        rel.traversal_complexity = rel.solved_complexity
        rel.is_solved = True
        rel.confidence = "HIGH"
        rel.derivation_steps = [
            extracted,
            stack_step,
            exponent_step,
            case_step,
            result_step,
        ]
        rel.confidence_reasons = [
            f"Master Theorem applied with divisor {divisor} and local work {local_work_str}."
        ]

    @staticmethod
    def _compare_master_exponent(a: int, c: float, d: float) -> str:
        """Compare p = log_c(a) with d, exactly whenever the comparison can be.

        Returns ``"greater"``, ``"equal"`` or ``"less"`` for p against d.

        For c > 1 the comparison of log_c(a) with d is the comparison of a with
        c**d, and for an integer d that is exact in the arithmetic available
        here. The float logarithm is not consulted at all, which matters
        because it is not reliable at the boundary: ``math.log(243, 3)`` is
        ``4.999999999999999``, not ``5``. A fractional degree has no exact
        form, so it falls back to the computed exponent compared with the
        module's existing tolerance -- tight enough not to merge genuinely
        different exponents such as log_2(3) = 1.585 and 1.5.
        """
        if c <= 1 or a <= 0:
            return "less"
        if float(d).is_integer() and 0 <= d <= _MAX_EXACT_DEGREE:
            # Compare exact integer powers of the divisor's ratio to avoid
            # floating-point overflow or rounding at the case boundary.
            numerator, denominator = c.as_integer_ratio()
            degree = int(d)
            scaled_branching = a * denominator**degree
            threshold = numerator**degree
            if threshold == scaled_branching:
                return "equal"
            return "greater" if scaled_branching > threshold else "less"
        p = math.log(a, c)
        if abs(p - d) < 1e-9:
            return "equal"
        return "greater" if p > d else "less"

    @classmethod
    def _solve_in_loop(cls, rel: RecurrenceRelation, var: str):
        branching = rel.loop_branching
        local_work = rel.local_work.tight_bound if rel.local_work.is_tight else rel.local_work.big_o
        if branching is None:
            reason = "Recursive loop branching could not be proven from the loop cardinality and recursive call paths."
            unknown = ComplexityClass.unknown("unresolved recursive loop branching")
            rel.recurrence_str = f"T({var}) = b(...) * T(...) + {local_work}"
            rel.solved_complexity = rel.traversal_complexity = unknown
            rel.stack_depth_class = rel.active_frames_class = unknown
            rel.auxiliary_space_class = rel.total_retained_space_class = unknown
            rel.confidence = "LOW"
            rel.derivation_steps = rel.confidence_reasons = [reason]
            return

        if isinstance(branching, int):
            rel.branching_factor = branching
            if branching == 0:
                rel.recurrence_str = f"T({var}) = {local_work}"
                rel.solved_complexity = rel.traversal_complexity = rel.local_work
                rel.is_solved = True
                rel.derivation_steps = ["The recursive loop has zero iterations, so only local work executes."]
            else:
                rel.step_size = 1.0
                cls._solve_linear_decrement(rel, var)
                rel.confidence_reasons.insert(0, f"The fixed loop cardinality yields {branching} recursive calls per frame.")
            return

        rel.recurrence_str = f"T({var}) = {var} * T({var} - 1) + {local_work}"
        rel.stack_depth_class = ComplexityClass.linear(var)
        rel.active_frames_class = rel.stack_depth_class
        rel.auxiliary_space_class = ComplexityClass.linear(var)
        rel.solved_complexity = ComplexityClass.factorial(var)
        rel.traversal_complexity = rel.solved_complexity
        rel.output_space_class = ComplexityClass.constant()
        rel.total_retained_space_class = rel.auxiliary_space_class
        rel.is_solved = True
        rel.confidence = "HIGH"
        rel.derivation_steps = [
            f"Extracted factorial recurrence: {rel.recurrence_str}.",
            f"Each of the {var} loop iterations invokes one subproblem of size ({var} - 1).",
            f"Multiplying the branching factors across the levels gives {var}! leaf calls.",
            f"Time complexity is {rel.solved_complexity.tight_bound} with Θ({var}) stack depth.",
        ]
        rel.confidence_reasons = [
            f"Loop cardinality is tied to the decreasing parameter '{var}'.",
            "Exactly one recursive invocation executes per loop iteration.",
        ]

    @classmethod
    def _solve_memoized(cls, rel: RecurrenceRelation, var: str):
        state_desc = rel.state_space or f"Θ({var})"
        rel.recurrence_str = f"T({var}) = {rel.branching_factor}T(...) with Memoization/Cache"
        rel.stack_depth_class = ComplexityClass.linear(var)
        rel.active_frames_class = ComplexityClass.linear(var)

        # Check multi-dimensional state space
        if state_desc.startswith("Θ(") and state_desc.endswith(")"):
            inner_expr = state_desc[2:-1].strip()
        else:
            inner_expr = state_desc.strip()

        if inner_expr == "1":
            # Proven finite recursive working set (e.g. modulo-bounded
            # states retained by a sufficient bounded cache).
            state_class = ComplexityClass.constant()
        elif "min(" in state_desc:
            state_class = ComplexityClass.multi_variable(inner_expr)
        elif "*" in state_desc:
            state_class = ComplexityClass.multi_variable(inner_expr)
        elif "W" in state_desc:
            state_class = ComplexityClass.multi_variable(f"{var}*W")
        elif len(rel.parameter_names) >= 1:
            state_class = ComplexityClass.linear(rel.parameter_names[0])
        else:
            state_class = ComplexityClass.linear(var)

        # Distinguish state space cardinality from total execution time:
        # T_total = sum_{s in R} T_local(s) + T_transition/cache overhead
        if rel.local_work and rel.local_work > ComplexityClass.constant():
            rel.solved_complexity = ComplexityClass.multiply(state_class, rel.local_work)
            rel.traversal_complexity = rel.solved_complexity
        else:
            rel.solved_complexity = state_class
            rel.traversal_complexity = state_class

        # Check cache memory accounting:
        # A cache entry retains a mapping: key -> value.
        # Key structures retain:
        # 1. Unique argument payloads allocated per state: |R| * arg_payload (unbounded) or O(arg_payload) (bounded)
        # 2. Shared argument payloads: single shared object of size arg_payload (deduplicated across entries)
        # Value structures retain:
        # 3. Unique return payloads allocated per state: |R| * ret_payload (unbounded) or O(ret_payload) (bounded)
        # 4. Shared return objects: single shared object of size ret_payload (deduplicated across entries)
        # Table structure retains:
        # 5. Entry table overhead: |R| * O(1) = O(|R|) (unbounded) or O(1) (bounded)
        has_fresh_ret = rel.has_fresh_return_allocation
        has_shared_ret = rel.has_shared_return_object
        has_unique_arg = rel.has_unique_argument_allocation
        has_shared_arg = rel.has_shared_argument
        has_cross_role_alias = getattr(rel, "has_cross_role_alias", False)

        ret_payload = rel.return_payload_class
        arg_payload = rel.argument_payload_class

        if not ret_payload and rel.local_allocation_work and rel.local_allocation_work > ComplexityClass.constant():
            ret_payload = rel.local_allocation_work
            if not has_fresh_ret and not has_shared_ret and not has_unique_arg and not has_shared_arg:
                has_fresh_ret = True

        if rel.is_bounded_cache:
            # Bounded cache (fixed LRU capacity K = O(1) entries):
            # Entry count is O(1). Retained byte-memory is bounded by K * (arg_payload + ret_payload) + shared objects.
            retained_components: List[ComplexityClass] = [ComplexityClass.constant()]
            if has_unique_arg and arg_payload and arg_payload > ComplexityClass.constant():
                retained_components.append(arg_payload)
            if has_fresh_ret and ret_payload and ret_payload > ComplexityClass.constant():
                retained_components.append(ret_payload)
            if has_cross_role_alias:
                shared_obj = arg_payload or ret_payload
                if shared_obj and shared_obj > ComplexityClass.constant():
                    retained_components.append(shared_obj)
            else:
                if has_shared_arg and arg_payload and arg_payload > ComplexityClass.constant():
                    retained_components.append(arg_payload)
                if has_shared_ret and ret_payload and ret_payload > ComplexityClass.constant():
                    retained_components.append(ret_payload)

            combined_cache_mem = ComplexityClass.dominant_of(*retained_components)
            rel.cache_retained_class = combined_cache_mem
            rel.auxiliary_space_class = ComplexityClass.dominant_of(rel.active_frames_class, combined_cache_mem)
            rel.total_retained_space_class = rel.auxiliary_space_class
            entry_count_desc = "Bounded by fixed LRU capacity (O(1) entries)"
            b_qualifications: List[str] = ["fixed LRU capacity bounds table entry count to O(1)"]
            if has_unique_arg:
                b_qualifications.append(f"unique freshly allocated argument payload of size {arg_payload.big_o if arg_payload else 'O(1)'}")
            if has_fresh_ret:
                b_qualifications.append(f"unique freshly allocated return payload of size {ret_payload.big_o if ret_payload else 'O(1)'}")
            if has_cross_role_alias:
                shared_obj = arg_payload or ret_payload
                b_qualifications.append(f"shared argument and return object reference identical underlying allocation of size {shared_obj.big_o if shared_obj else 'O(1)'} (cross-role alias deduplicated)")
            else:
                if has_shared_arg:
                    b_qualifications.append(f"share references to external/passed argument payload of size {arg_payload.big_o if arg_payload else 'O(1)'}")
                if has_shared_ret:
                    b_qualifications.append(f"store references to a shared return object of size {ret_payload.big_o if ret_payload else 'O(1)'}")
            mem_note = (
                f"Retained byte-memory: {combined_cache_mem.big_o} "
                f"(Note: {'; '.join(b_qualifications)}; retained byte-memory combines payload sizes retained across cached entries)."
            )
        else:
            # Unbounded cache: entry count is |R| = state_class
            retained_components: List[ComplexityClass] = [state_class]  # Table entry overhead |R| * O(1)

            if has_unique_arg and arg_payload and arg_payload > ComplexityClass.constant():
                m_unique_arg = ComplexityClass.multiply(state_class, arg_payload)
                retained_components.append(m_unique_arg)
            if has_fresh_ret and ret_payload and ret_payload > ComplexityClass.constant():
                m_fresh_ret = ComplexityClass.multiply(state_class, ret_payload)
                retained_components.append(m_fresh_ret)
            if has_cross_role_alias:
                shared_obj = arg_payload or ret_payload
                if shared_obj and shared_obj > ComplexityClass.constant():
                    retained_components.append(shared_obj)
            else:
                if has_shared_arg and arg_payload and arg_payload > ComplexityClass.constant():
                    retained_components.append(arg_payload)  # Deduplicated: counted once on heap
                if has_shared_ret and ret_payload and ret_payload > ComplexityClass.constant():
                    retained_components.append(ret_payload)  # Deduplicated: counted once on heap

            combined_cache_mem = ComplexityClass.dominant_of(*retained_components)
            rel.cache_retained_class = combined_cache_mem
            rel.auxiliary_space_class = ComplexityClass.dominant_of(rel.active_frames_class, combined_cache_mem)
            rel.total_retained_space_class = combined_cache_mem
            entry_count_desc = f"Bounded by reachable state count |R| = {state_desc} entries"
            u_qualifications: List[str] = [f"table entry overhead {state_class.big_o}"]
            if has_unique_arg:
                u_qualifications.append(f"unique freshly allocated argument payload of size {arg_payload.big_o if arg_payload else 'O(1)'} per entry accumulating to {m_unique_arg.big_o if 'm_unique_arg' in locals() else 'O(1)'}")
            if has_fresh_ret:
                u_qualifications.append(f"unique freshly allocated return payload of size {ret_payload.big_o if ret_payload else 'O(1)'} per entry accumulating to {m_fresh_ret.big_o if 'm_fresh_ret' in locals() else 'O(1)'}")
            if has_cross_role_alias:
                shared_obj = arg_payload or ret_payload
                u_qualifications.append(f"shared argument and return object reference identical underlying allocation of size {shared_obj.big_o if shared_obj else 'O(1)'} (cross-role alias deduplicated)")
            else:
                if has_shared_arg:
                    u_qualifications.append(f"share references to external/passed argument payload of size {arg_payload.big_o if arg_payload else 'O(1)'} deduplicated across entries")
                if has_shared_ret:
                    u_qualifications.append(f"store references to a shared return object of size {ret_payload.big_o if ret_payload else 'O(1)'} deduplicated across entries")
            if not has_unique_arg and not has_fresh_ret and not has_shared_arg and not has_shared_ret and not has_cross_role_alias:
                u_qualifications.append("scalar argument and return values")
            mem_note = (
                f"Retained byte-memory: {combined_cache_mem.big_o} "
                f"(Note: combines {'; '.join(u_qualifications)})."
            )

        rel.is_solved = True
        rel.confidence = "HIGH"
        local_work_str = cls._format_local_work(rel.local_work)
        rel.derivation_steps = [
            "Memoization table / cache detected for recursive state transitions.",
            f"State space cardinality is bounded by distinct reachable states: |R| = {state_desc}.",
            f"Local non-recursive work per state: T_local(s) = {local_work_str}.",
            f"Cache entry count: {entry_count_desc}. Each entry retains references to argument keys and computed return values.",
            mem_note,
            (
                "Each reachable state is computed at most once on cache miss; repeated calls or transitions to previously "
                "cached states resolve in expected O(1) cache lookup overhead (conditional on standard hash-table "
                "collision-free assumptions and primitive scalar key hashing and equality comparison under the unit-cost assumption "
                "for primitive integer keys; in the presence of adversarial hash collisions, worst-case dictionary lookup degrades "
                "toward O(|R|); compound or sequence keys of dimension k require O(k) hashing and equality comparison overhead)."
            ),
            f"Total execution time: T_total = sum_{{s in R}} T_local(s) + T_overhead = {rel.solved_complexity.tight_bound}.",
        ]
        rel.confidence_reasons = [
            "Cache lookup / assignment verified in AST.",
            f"State space cardinality bounded by {state_desc}.",
        ]
