import ast
import pytest
from app.analyzers.ast_parser import SafeASTParser
from app.analyzers.complexity_analyzer import ComplexityAnalyzer
from app.analyzers.recursion_analyzer import RecursionAnalyzer
from app.analyzers.complexity_classes import ComplexityClass


@pytest.fixture
def analyzer():
    return ComplexityAnalyzer()


@pytest.fixture
def parser():
    return SafeASTParser()


# ========================================================
# KNOWN REGRESSION FAILURE CASES
# ========================================================

def test_power_set_regression(analyzer, parser):
    """Case 1: Power Set must be recognized as exponential, with n*2^n materialization/output."""
    code = """
def generate_power_set(arr, index=0, current=None, result=None):
    if result is None:
        result = []
    if current is None:
        current = []

    if index == len(arr):
        result.append(list(current))
        return result

    current.append(arr[index])
    generate_power_set(arr, index + 1, current, result)

    current.pop()
    generate_power_set(arr, index + 1, current, result)

    return result
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    # Both 2^n and n * 2^n reflect the exponential recurrence. len(arr) on an
    # unannotated parameter is an unproven receiver (issue #125), so the solved
    # recurrence is reported as the known bound and the total is unresolved.
    assert "2^n" in res.known_time_complexity
    assert res.time_complexity.startswith("Unknown")
    assert res.analysis_status == "PARTIAL"
    assert res.recurrence.present is True
    assert res.recurrence.branching_factor == 2
    assert res.confidence == "HIGH"
    # Space breakdown separates auxiliary stack from stored output
    assert res.space_breakdown.recursion_stack in ("O(n)", "O(arr)")
    assert "2^n" in res.space_breakdown.output


def test_knapsack_regression(analyzer, parser):
    """Case 2: Naive Knapsack worst-case recursive computation is exponential in item dimension."""
    code = """
def knapsack(capacity, weights, values, n):
    if n == 0 or capacity == 0:
        return 0

    if weights[n - 1] <= capacity:
        include_item = values[n - 1] + knapsack(
            capacity - weights[n - 1],
            weights,
            values,
            n - 1
        )

        exclude_item = knapsack(
            capacity,
            weights,
            values,
            n - 1
        )

        return max(include_item, exclude_item)

    else:
        return knapsack(
            capacity,
            weights,
            values,
            n - 1
        )
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(2^n)"
    assert res.recurrence.present is True
    assert res.recurrence.branching_factor == 2
    assert res.confidence == "HIGH"


def test_3way_combinations_regression(analyzer, parser):
    """Case 3: 3-Way combinations generator branches into 3 subproblems per invocation -> O(3^n)."""
    code = """
def generate_combinations(n, current_string=""):
    if len(current_string) == n:
        print(current_string)
        return

    generate_combinations(n, current_string + "A")
    generate_combinations(n, current_string + "B")
    generate_combinations(n, current_string + "C")
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    # len(current_string) receives an unannotated parameter, so the solved
    # recurrence is the known bound and the total is unresolved (issue #125).
    assert res.known_time_complexity == "O(3^n)"
    assert res.time_complexity.startswith("Unknown")
    assert res.analysis_status == "PARTIAL"
    assert res.recurrence.present is True
    assert res.recurrence.branching_factor == 3
    assert res.confidence == "HIGH"


# ========================================================
# RECURSIVE PATTERNS & MASTER THEOREM
# ========================================================

def test_single_recursion_step_3(analyzer, parser):
    """T(n) = T(n-3) + O(1) -> O(n)"""
    code = """
def countdown_by_3(n):
    if n <= 0:
        return 0
    return 1 + countdown_by_3(n - 3)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n)"
    assert res.recurrence.branching_factor == 1


def test_half_size_logarithmic(analyzer, parser):
    """T(n) = T(n/2) + O(1) -> O(log n)"""
    code = """
def recursive_halve(n):
    if n <= 1:
        return 1
    return 1 + recursive_halve(n // 2)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(log n)"
    assert res.space_breakdown.recursion_stack == "O(log n)"


def test_binary_divide_conquer_linear(analyzer, parser):
    """T(n) = 2T(n/2) + O(1) -> O(n)"""
    code = """
def divide_and_conquer_count(arr):
    if len(arr) <= 1:
        return 1
    mid = len(arr) // 2
    return divide_and_conquer_count(arr[:mid]) + divide_and_conquer_count(arr[mid:])
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    # len(arr) on an unannotated parameter is unproven (issue #125); the master
    # theorem result stays the known bound.
    assert res.known_time_complexity == "O(n)"
    assert res.time_complexity.startswith("Unknown")
    assert res.analysis_status == "PARTIAL"


def test_merge_sort_recurrence(analyzer, parser):
    """T(n) = 2T(n/2) + O(n) -> O(n log n)"""
    code = """
def merge_sort(arr):
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    
    # Linear merge work
    merged = []
    i = 0
    while i < len(left):
        merged.append(left[i])
        i += 1
    return merged
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    # len(arr) and len(left) receive unannotated parameters and locals derived
    # from them (issue #125), so O(n log n) is reported as the known bound.
    assert res.known_time_complexity == "O(n log n)"
    assert res.time_complexity.startswith("Unknown")
    assert res.analysis_status == "PARTIAL"


def test_divide_conquer_4_parts_quadratic(analyzer, parser):
    """T(n) = 4T(n/2) + O(1) -> O(n^2)"""
    code = """
def quad_tree(n):
    if n <= 1:
        return 1
    return quad_tree(n // 2) + quad_tree(n // 2) + quad_tree(n // 2) + quad_tree(n // 2)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n²)"


def test_multi_term_fibonacci(analyzer, parser):
    """The compatibility bound is exponential and upper-bound only."""
    code = """
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(2^n)"
    assert res.tight_bound == "Unknown"
    assert res.confidence == "HIGH"
    assert res.space_breakdown.recursion_stack == "O(n)"
    assert res.recurrence.expression == "T(n) = T(n - 1) + T(n - 2) + Θ(1)"
    assert any("Θ(φ^n)" in step for step in res.recurrence.derivation_steps)



def test_exponential_upper_bound_stays_loose_after_linear_scaling():
    upper_bound = ComplexityClass.from_big_o("O(2^m)")
    linear = ComplexityClass.linear("m")

    for left, right in ((upper_bound, linear), (linear, upper_bound)):
        product = ComplexityClass.multiply(left, right)
        assert product.big_o == "O(m * 2^m)"
        assert product.tight_bound == "Unknown"


def test_recursion_inside_loop_factorial(analyzer, parser):
    """for i in range(n): f(n-1) -> O(n!)"""
    code = """
def generate_permutations(n):
    if n <= 1:
        return 1
    total = 0
    for i in range(n):
        total += generate_permutations(n - 1)
    return total
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n!)"
    assert res.recurrence.is_solved
    assert res.recurrence.expression.startswith("T(n) = n * T(n - 1) +")


@pytest.mark.parametrize(
    "loop, multiplier, complexity",
    [
        ("range(1)", 1, "n"),
        ("range(2)", 2, "2^n"),
        ("range(3)", 3, "3^n"),
        ("range(5, 0, -2)", 3, "3^n"),
        ("range(0)", 0, "1"),
    ],
)
def test_recursion_inside_fixed_range(analyzer, parser, loop, multiplier, complexity):
    tree, err = parser.parse_code(f"""
def repeat(n):
    if n <= 0:
        return 0
    for _ in {loop}:
        repeat(n - 1)
    return 0
""")
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == f"O({complexity})"
    assert res.tight_bound == f"Θ({complexity})"
    assert res.recurrence.is_solved
    assert res.recurrence.branching_factor == multiplier
    if multiplier:
        term = "T(n - 1)" if multiplier == 1 else f"{multiplier}T(n - 1)"
        assert res.recurrence.expression == f"T(n) = {term} + Θ(1)"
    else:
        assert res.recurrence.expression == "T(n) = Θ(1)"
        assert res.space_breakdown.recursion_stack == "O(1)"


@pytest.mark.parametrize("loop", ["range(m)", "range(n - m)", "range(0, n, 2)", "items"])
def test_recursion_inside_unresolved_loop_is_partial(analyzer, parser, loop):
    tree, err = parser.parse_code(f"""
def repeat(n, m, items):
    if n <= 0:
        return 0
    for _ in {loop}:
        repeat(n - 1, m, items)
    return 0
""")
    assert err is None
    res = analyzer.analyze(tree)
    assert res.analysis_status == "PARTIAL"
    assert res.time_complexity.startswith("Unknown")
    assert res.tight_bound == "Unknown"
    assert not res.recurrence.is_solved
    assert "n!" not in res.recurrence.expression


def test_recursive_range_counts_multiple_calls_per_iteration(analyzer, parser):
    tree, err = parser.parse_code("""
def repeat(k):
    if k <= 0:
        return 0
    for _ in range(2):
        repeat(k - 1)
        repeat(k - 1)
""")
    assert err is None
    res = analyzer.analyze(tree)
    assert res.recurrence.branching_factor == 4
    assert res.recurrence.expression == "T(k) = 4T(k - 1) + Θ(1)"
    assert res.time_complexity == "O(4^k)"


@pytest.mark.parametrize("body", ["return repeat(n - 1)", "repeat(n // 2)"])
def test_recursive_range_with_unproven_call_paths_is_partial(analyzer, parser, body):
    tree, err = parser.parse_code(f"""
def repeat(n):
    if n <= 0:
        return 0
    for _ in range(3):
        {body}
""")
    assert err is None
    res = analyzer.analyze(tree)
    assert res.analysis_status == "PARTIAL"
    assert not res.recurrence.is_solved


# ========================================================
# LOOP & DEPENDENT BOUND PATTERNS
# ========================================================

def test_dependent_triangular_loop(analyzer, parser):
    """for i in range(n): for j in range(i): -> O(n^2)"""
    code = """
def triangular(n):
    count = 0
    for i in range(n):
        for j in range(i):
            count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n²)"


def test_dependent_quadratic_loop(analyzer, parser):
    """for i in range(n): for j in range(i * i): -> O(n^3)"""
    code = """
def quadratic_inner(n):
    count = 0
    for i in range(n):
        for j in range(i * i):
            count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n³)"


def test_quartic_loop_nesting(analyzer, parser):
    """4 nested loops -> O(n^4)"""
    code = """
def four_loops(n):
    count = 0
    for a in range(n):
        for b in range(n):
            for c in range(n):
                for d in range(n):
                    count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n^4)"


def test_multi_variable_sum_range(analyzer, parser):
    """range(n + m) -> O(n+m)"""
    code = """
def sum_bounds(n, m):
    count = 0
    for i in range(n + m):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert "n+m" in res.time_complexity


# ========================================================
# MEMOIZATION & DYNAMIC PROGRAMMING
# ========================================================

def test_memoized_fibonacci(analyzer, parser):
    """Fibonacci with explicit memo dictionary -> O(n)"""
    code = """
memo = {}
def fib_memo(n):
    if n in memo:
        return memo[n]
    if n <= 1:
        return n
    memo[n] = fib_memo(n - 1) + fib_memo(n - 2)
    return memo[n]
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n)"
    assert res.recurrence.is_solved is True
    assert res.recurrence.has_memoization is True
    assert res.recurrence.memoization_status == "proven"
    assert any("mapping 'memo'" in item for item in res.recurrence.memoization_evidence)


def test_memoization_requires_same_mapping_lookup_and_store(analyzer, parser):
    """Issue #185: reads from cache must not combine with writes to memo."""
    code = """
def recurse(n, cache, memo):
    if n in cache:
        return recurse(n - 1, cache, memo)
    memo[n] = n
    if n <= 0:
        return 0
    return recurse(n - 1, cache, memo)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    rel = analyzer.recursion_analyzer.analyze(tree)[0]
    assert rel.has_memoization is False
    assert rel.memoization_status == "ambiguous"
    assert any("cache" in item and "memo" in item for item in rel.memoization_evidence)

    res = analyzer.analyze(tree)
    assert "Memoization" not in (res.recurrence.expression or "")
    assert res.recurrence.has_memoization is False
    assert res.recurrence.memoization_status == "ambiguous"
    assert res.recurrence.memoization_evidence
    assert res.time_complexity == "O(2^n)"
    assert res.analysis_status == "PARTIAL"
    assert res.analysis_complete is False
    assert any("memoization" in item.lower() for item in res.limitations)
    assert any(item["operation"] == "memoization" for item in res.unresolved_costs)

    cache_hit_code = """
memo = {}
cache = {}
def recurse(n):
    if n in cache:
        return cache[n]
    if n <= 1:
        return n
    memo[n] = recurse(n - 1) + recurse(n - 2)
    return memo[n]
"""
    tree2, err2 = parser.parse_code(cache_hit_code)
    assert err2 is None
    rel2 = analyzer.recursion_analyzer.analyze(tree2)[0]
    assert rel2.has_memoization is False
    assert rel2.memoization_status == "ambiguous"
    assert any("membership guards" in item for item in rel2.memoization_evidence)
    res2 = analyzer.analyze(tree2)
    assert res2.time_complexity == "O(2^n)"
    assert res2.analysis_status == "PARTIAL"


def test_memoization_same_mapping_with_local_result_variable(analyzer, parser):
    """Issue #185: same mapping with recursive result stored through a local variable is proven."""
    code = """
memo = {}
def fib(n):
    if n in memo:
        return memo[n]
    if n <= 1:
        return n
    result = fib(n - 1) + fib(n - 2)
    memo[n] = result
    return result
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.recurrence.has_memoization is True
    assert res.recurrence.memoization_status == "proven"
    assert res.time_complexity == "O(n)"
    assert res.analysis_status == "COMPLETE"


def test_memoization_same_mapping_tuple_keys(analyzer, parser):
    """Issue #185: same tuple key in guard, lookup, and store is coherent."""
    code = """
def grid(r, c, memo):
    if (r, c) in memo:
        return memo[(r, c)]
    if r == 0 or c == 0:
        return 1
    memo[(r, c)] = grid(r - 1, c, memo) + grid(r, c - 1, memo)
    return memo[(r, c)]
"""
    tree, err = parser.parse_code(code)
    assert err is None
    rel = analyzer.recursion_analyzer.analyze(tree)[0]
    assert rel.has_memoization is True
    assert rel.memoization_status == "proven"
    assert rel.has_cross_role_alias is False


def test_memoization_mismatched_keys_are_partial(analyzer, parser):
    """Issue #185: lookup and store keys must match before proving memoization."""
    code = """
def recurse(n, memo):
    if n in memo:
        return memo[n]
    if n <= 1:
        return n
    memo[n + 1] = recurse(n - 1, memo) + recurse(n - 2, memo)
    return memo[n + 1]
"""
    tree, err = parser.parse_code(code)
    assert err is None
    rel = analyzer.recursion_analyzer.analyze(tree)[0]
    assert rel.has_memoization is False
    assert rel.memoization_status == "ambiguous"
    assert any("mismatched lookup/store keys" in item for item in rel.memoization_evidence)

    res = analyzer.analyze(tree)
    assert res.recurrence.has_memoization is False
    assert res.time_complexity == "O(2^n)"
    assert res.analysis_status == "PARTIAL"


def test_memoization_store_without_recursive_result_is_partial(analyzer, parser):
    """Issue #185: storing unrelated values in the same mapping is not a memo proof."""
    code = """
def recurse(n, memo):
    if n in memo:
        return memo[n]
    if n <= 0:
        return 0
    memo[n] = n
    return recurse(n - 1, memo)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    rel = analyzer.recursion_analyzer.analyze(tree)[0]
    assert rel.has_memoization is False
    assert rel.memoization_status == "ambiguous"
    assert any("do not include a recursive call" in item for item in rel.memoization_evidence)

    res = analyzer.analyze(tree)
    assert res.recurrence.has_memoization is False
    assert "Memoization" not in (res.recurrence.expression or "")
    assert res.analysis_status == "PARTIAL"


# Cache-path fixtures below explicitly declare dictionary receivers (issue #86).
def test_memoization_discarded_get_does_not_prove_memoization(analyzer, parser):
    """Issue #185: a discarded memo.get(n) must not prove that the cache reduces recursion."""
    code = """
def fib(n, memo: dict):
    if n <= 1:
        return n
    memo.get(n)
    memo[n] = fib(n - 1, memo) + fib(n - 2, memo)
    return memo[n]
"""
    tree, err = parser.parse_code(code)
    assert err is None
    rel = analyzer.recursion_analyzer.analyze(tree)[0]
    assert rel.has_memoization is False
    assert rel.memoization_status == "ambiguous"
    assert any(
        "control-flow path" in item for item in rel.memoization_evidence
    )

    res = analyzer.analyze(tree)
    assert res.recurrence.has_memoization is False
    assert res.recurrence.memoization_status == "ambiguous"
    assert res.time_complexity == "O(2^n)"
    assert res.analysis_status == "PARTIAL"
    assert any("memoization" in item.lower() for item in res.limitations)


def test_memoization_get_return_fast_path_is_proven(analyzer, parser):
    """Issue #185: memo.get(n) used by a return fast path proves memoization."""
    code = """
def fib(n, memo: dict):
    cached = memo.get(n)
    if cached is not None:
        return cached
    if n <= 1:
        return n
    result = fib(n - 1, memo) + fib(n - 2, memo)
    memo[n] = result
    return result
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.recurrence.has_memoization is True
    assert res.recurrence.memoization_status == "proven"
    assert res.time_complexity == "O(n)"
    assert res.analysis_status == "COMPLETE"


def test_memoization_unrelated_map_rebind_and_assignment_are_partial(analyzer, parser):
    """Issue #185: unrelated map rebinding or unrelated mapping assignment cannot prove memoization."""
    rebound_code = """
def recurse(n, memo):
    if n in memo:
        return memo[n]
    if n <= 1:
        return n
    memo = {}
    memo[n] = recurse(n - 1, memo) + recurse(n - 2, memo)
    return memo[n]
"""
    unrelated_store_code = """
def recurse(n, memo, scratch):
    if n in memo:
        return memo[n]
    if n <= 1:
        return n
    scratch[n] = n
    memo[n] = recurse(n - 1, memo, scratch) + recurse(n - 2, memo, scratch)
    return memo[n]
"""
    for code in (rebound_code, unrelated_store_code):
        tree, err = parser.parse_code(code)
        assert err is None
        rel = analyzer.recursion_analyzer.analyze(tree)[0]
        if code is rebound_code:
            assert rel.has_memoization is False
            assert rel.memoization_status == "ambiguous"
            assert any("rebound by an ordinary assignment" in item for item in rel.memoization_evidence)
            res = analyzer.analyze(tree)
            assert res.analysis_status == "PARTIAL"
        else:
            assert rel.has_memoization is True
            assert rel.memoization_status == "proven"
            res = analyzer.analyze(tree)
            assert res.time_complexity == "O(n)"


def test_memoization_overwritten_cache_alias_is_partial(analyzer, parser):
    """Issue #185: reassigning a cache-read alias invalidates the alias proof."""
    code = """
def fib(n, memo: dict):
    cached = memo.get(n)
    cached = None
    if cached is not None:
        return cached
    if n <= 1:
        return n
    result = fib(n - 1, memo) + fib(n - 2, memo)
    memo[n] = result
    return result
"""
    tree, err = parser.parse_code(code)
    assert err is None
    rel = analyzer.recursion_analyzer.analyze(tree)[0]
    assert rel.has_memoization is False
    assert rel.memoization_status == "ambiguous"
    assert any("control-flow path" in item for item in rel.memoization_evidence)

    res = analyzer.analyze(tree)
    assert res.recurrence.has_memoization is False
    assert res.recurrence.memoization_status == "ambiguous"
    assert res.time_complexity == "O(2^n)"
    assert res.analysis_status == "PARTIAL"


@pytest.mark.parametrize(
    "middle_lines",
    [
        "    del cached\n",
        "    if n > 1:\n        cached = None\n",
        "    cached += 1\n",
    ],
)
def test_memoization_deleted_or_branch_rebound_cache_alias_is_partial(
    analyzer, parser, middle_lines
):
    """Issue #185: deletion or branch-local rebinding invalidates a cache alias."""
    code = (
        "def fib(n, memo: dict):\n"
        "    cached = memo.get(n)\n"
        + middle_lines
        + "    if cached is not None:\n"
        "        return cached\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    result = fib(n - 1, memo) + fib(n - 2, memo)\n"
        "    memo[n] = result\n"
        "    return result\n"
    )
    tree, err = parser.parse_code(code)
    assert err is None
    rel = analyzer.recursion_analyzer.analyze(tree)[0]
    assert rel.has_memoization is False
    assert rel.memoization_status == "ambiguous"


def test_memoization_cache_alias_rebound_on_alternate_branch_is_partial(analyzer, parser):
    """Issue #185: a later cache read in another branch cannot prove the alias."""
    code = """
def fib(n, memo: dict, flag):
    cached = None
    if flag:
        cached = 0
    else:
        cached = memo.get(n)
    if cached is not None:
        return cached
    if n <= 1:
        return n
    result = fib(n - 1, memo, flag) + fib(n - 2, memo, flag)
    memo[n] = result
    return result
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.recurrence.has_memoization is False
    assert res.recurrence.memoization_status == "ambiguous"
    assert res.time_complexity == "O(2^n)"
    assert res.analysis_status == "PARTIAL"


def test_memoization_cache_alias_in_loop_body_is_not_proof_after_loop(analyzer, parser):
    """Issue #185: a cache read inside a loop does not prove an alias after it."""
    code = """
def fib(n, memo: dict):
    for _ in range(1):
        cached = memo.get(n)
    if cached is not None:
        return cached
    if n <= 1:
        return n
    result = fib(n - 1, memo) + fib(n - 2, memo)
    memo[n] = result
    return result
"""
    tree, err = parser.parse_code(code)
    assert err is None
    rel = analyzer.recursion_analyzer.analyze(tree)[0]
    assert rel.has_memoization is False
    assert rel.memoization_status == "ambiguous"


def test_memoization_cache_alias_bound_on_every_branch_is_proven(analyzer, parser):
    """Issue #185: matching cache reads on all branches preserve alias evidence."""
    code = """
def fib(n, memo: dict, flag):
    if flag:
        cached = memo.get(n)
    else:
        cached = memo.get(n)
    if cached is not None:
        return cached
    if n <= 1:
        return n
    result = fib(n - 1, memo, flag) + fib(n - 2, memo, flag)
    memo[n] = result
    return result
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.recurrence.has_memoization is True
    assert res.recurrence.memoization_status == "proven"
    assert res.time_complexity == "O(n)"
    assert res.analysis_status == "COMPLETE"


def test_memoization_reassigned_alias_from_cache_read_is_proven(analyzer, parser):
    """Issue #185: a later cache read independently re-establishes the alias proof."""
    code = """
def fib(n, memo: dict):
    cached = None
    cached = memo.get(n)
    if cached is not None:
        return cached
    if n <= 1:
        return n
    result = fib(n - 1, memo) + fib(n - 2, memo)
    memo[n] = result
    return result
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.recurrence.has_memoization is True
    assert res.recurrence.memoization_status == "proven"
    assert res.time_complexity == "O(n)"
    assert res.analysis_status == "COMPLETE"


@pytest.mark.parametrize(
    "middle_lines",
    [
        "    import os as cached\n",
        "    from os import path as cached\n",
        "    from os import *\n",
        "    def cached():\n        return None\n",
        "    async def cached():\n        return None\n",
        "    class cached:\n        pass\n",
    ],
)
def test_memoization_alias_rebound_by_import_or_nested_definition_is_partial(
    analyzer, parser, middle_lines
):
    """Issue #185: imports and nested definitions invalidate a cache-read alias."""
    code = (
        "def fib(n, memo: dict):\n"
        "    cached = memo.get(n)\n"
        + middle_lines
        + "    if cached is not None:\n"
        "        return cached\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    result = fib(n - 1, memo) + fib(n - 2, memo)\n"
        "    memo[n] = result\n"
        "    return result\n"
    )
    tree, err = parser.parse_code(code)
    assert err is None
    rel = analyzer.recursion_analyzer.analyze(tree)[0]
    assert rel.has_memoization is False
    assert rel.memoization_status == "ambiguous"

    res = analyzer.analyze(tree)
    assert res.recurrence.has_memoization is False
    assert res.recurrence.memoization_status == "ambiguous"
    assert res.time_complexity == "O(2^n)"
    assert res.analysis_status == "PARTIAL"


def test_memoization_unrelated_import_keeps_cache_alias(analyzer, parser):
    """Issue #185: importing an unrelated name does not invalidate a cache alias."""
    code = """
def fib(n, memo: dict):
    cached = memo.get(n)
    import os
    if cached is not None:
        return cached
    if n <= 1:
        return n
    result = fib(n - 1, memo) + fib(n - 2, memo)
    memo[n] = result
    return result
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.recurrence.has_memoization is True
    assert res.recurrence.memoization_status == "proven"
    assert res.time_complexity == "O(n)"


# ========================================================
# PROPERTY & METAMORPHIC TESTS
# ========================================================

def test_keyword_only_halving_and_decrement(analyzer, parser):
    """Keyword-only recursive arguments must be mapped to their parameters."""
    halve_code = """
def halve(*, n):
    if n <= 1:
        return 1
    return halve(n=n // 2)
"""
    decrement_code = """
def decrement(*, n):
    if n <= 0:
        return 0
    return decrement(n=n - 1)
"""

    for code, expected_time, expected_stack in (
        (halve_code, "O(log n)", "O(log n)"),
        (decrement_code, "O(n)", "O(n)"),
    ):
        tree, err = parser.parse_code(code)
        assert err is None
        res = analyzer.analyze(tree)
        assert res.time_complexity == expected_time
        assert res.space_breakdown.recursion_stack == expected_stack


def test_literal_dictionary_unpacking_keyword_only(analyzer, parser):
    """Literal ** dictionaries map statically known keys to keyword-only parameters."""
    halve_code = """
def halve(*, n):
    if n <= 1:
        return 1
    return halve(**{"n": n // 2})
"""
    decrement_code = """
def decrement(*, n):
    if n <= 0:
        return 0
    return decrement(**{"n": n - 1})
"""

    halve_tree, err = parser.parse_code(halve_code)
    assert err is None
    halve_result = analyzer.analyze(halve_tree)
    assert halve_result.time_complexity == "O(log n)"
    assert halve_result.space_breakdown.recursion_stack == "O(log n)"

    decrement_tree, err = parser.parse_code(decrement_code)
    assert err is None
    decrement_result = analyzer.analyze(decrement_tree)
    assert decrement_result.time_complexity == "O(n)"
    assert decrement_result.space_breakdown.recursion_stack == "O(n)"


def test_literal_dictionary_unpacking_positional_or_keyword(analyzer, parser):
    """Literal ** dictionaries map named keys to positional-or-keyword parameters."""
    code = """
def halve(n, step=1):
    if n <= 1:
        return 1
    return halve(**{"n": n // 2, "step": 1})
"""
    tree, err = parser.parse_code(code)
    assert err is None
    result = analyzer.analyze(tree)
    assert result.time_complexity == "O(log n)"
    assert result.space_breakdown.recursion_stack == "O(log n)"


def test_literal_dictionary_unpacking_with_kwargs(analyzer, parser):
    """Literal ** dictionaries map named keys and preserve **kwargs fallback."""
    code = """
def halve(*, n, **kwargs):
    if n <= 1:
        return 1
    return halve(**{"n": n // 2, "unused": 1})
"""
    tree, err = parser.parse_code(code)
    assert err is None
    result = analyzer.analyze(tree)
    assert result.time_complexity == "O(log n)"
    assert result.space_breakdown.recursion_stack == "O(log n)"


def test_dynamic_dictionary_unpacking_is_conservative(analyzer, parser):
    """Unresolvable ** expressions do not infer a transformation from unknown keys."""
    code = """
def halve(*, n, **kwargs):
    payload = {"n": n // 2}
    if n <= 1:
        return 1
    return halve(**payload)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    result = analyzer.analyze(tree)
    assert result.time_complexity == "O(n)"
    assert result.space_breakdown.recursion_stack == "O(n)"


def test_duplicate_dictionary_key_uses_last_value(analyzer, parser):
    """Duplicate ** dictionary keys use Python's last-write-wins semantics."""
    code = """
def halve(*, n):
    if n <= 1:
        return 1
    return halve(**{"n": n // 2, "n": n})
"""
    tree, err = parser.parse_code(code)
    assert err is None
    result = analyzer.analyze(tree)
    assert result.time_complexity == "O(n)"
    assert result.space_breakdown.recursion_stack == "O(n)"


def test_unknown_unpacking_after_known_key_is_conservative(analyzer, parser):
    """An unresolved expansion after a known n key may overwrite n."""
    code = """
def halve(*, n):
    payload = {"n": n}
    if n <= 1:
        return 1
    return halve(**{"n": n // 2, **payload})
"""
    tree, err = parser.parse_code(code)
    assert err is None
    result = analyzer.analyze(tree)
    assert result.time_complexity == "O(n)"
    assert result.space_breakdown.recursion_stack == "O(n)"


def test_unknown_unpacking_before_known_key_remains_resolvable(analyzer, parser):
    """A later known key wins after an earlier unresolved expansion."""
    code = """
def halve(*, n):
    payload = {"m": 1}
    if n <= 1:
        return 1
    return halve(**{**payload, "n": n // 2})
"""
    tree, err = parser.parse_code(code)
    assert err is None
    result = analyzer.analyze(tree)
    assert result.time_complexity == "O(log n)"
    assert result.space_breakdown.recursion_stack == "O(log n)"


def test_positional_only_variadic_and_kwargs_arguments(analyzer, parser):
    """All Python parameter kinds participate in recursive argument mapping."""
    posonly_code = """
def poshalve(n, /):
    if n <= 1:
        return 1
    return poshalve(n // 2)
"""
    varargs_code = """
def argshalve(*args):
    if args[0] <= 1:
        return 1
    return argshalve(*(args[0] // 2,))
"""
    kwargs_code = """
def kwargshalve(**kwargs):
    if kwargs["n"] <= 1:
        return 1
    return kwargshalve(n=kwargs["n"] // 2)
"""

    for code in (posonly_code, varargs_code, kwargs_code):
        tree, err = parser.parse_code(code)
        assert err is None
        res = analyzer.analyze(tree)
        assert res.time_complexity == "O(log n)"
        assert res.space_breakdown.recursion_stack == "O(log n)"


def test_mixed_keyword_and_default_argument_mapping(analyzer, parser):
    """Defaults and mixed positional/keyword calls keep parameter dimensions separate."""
    code = """
def mixed(n, m=1, *, limit=1):
    if n <= limit:
        return 1
    return mixed(n=n // 2, m=m - 1)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(log n)"


def test_metamorphic_variable_renaming(analyzer, parser):
    """Renaming variables must not change derived complexity."""
    code1 = """
def f(n):
    for i in range(n):
        for j in range(n):
            x = i + j
"""
    code2 = """
def f(total_size):
    for outer_idx in range(total_size):
        for inner_idx in range(total_size):
            accumulator = outer_idx + inner_idx
"""
    res1 = analyzer.analyze(parser.parse_code(code1)[0])
    res2 = analyzer.analyze(parser.parse_code(code2)[0])
    assert res1.time_complexity == res2.time_complexity == "O(n²)"


def test_metamorphic_whitespace_and_comments(analyzer, parser):
    """Adding comments and whitespace must not change derived complexity."""
    code1 = """def f(n):\n    return n * 2"""
    code2 = """
# This is a comment
def f(n):

    # Another comment inside
    return n * 2

"""
    res1 = analyzer.analyze(parser.parse_code(code1)[0])
    res2 = analyzer.analyze(parser.parse_code(code2)[0])
    assert res1.time_complexity == res2.time_complexity == "O(1)"


def test_metamorphic_second_recursive_call_exponential(analyzer, parser):
    """Adding a second recursive call must transform O(n) linear recursion into O(2^n)."""
    single_call = """
def f(n):
    if n <= 1:
        return 1
    return f(n - 1)
"""
    two_calls = """
def f(n):
    if n <= 1:
        return 1
    return f(n - 1) + f(n - 1)
"""
    res1 = analyzer.analyze(parser.parse_code(single_call)[0])
    res2 = analyzer.analyze(parser.parse_code(two_calls)[0])
    assert res1.time_complexity == "O(n)"
    assert res2.time_complexity == "O(2^n)"


def test_metamorphic_n_minus_1_to_n_div_2(analyzer, parser):
    """Changing parameter transformation from n-1 to n//2 transforms O(n) into O(log n)."""
    linear_call = """
def f(n):
    if n <= 1:
        return 1
    return 1 + f(n - 1)
"""
    halving_call = """
def f(n):
    if n <= 1:
        return 1
    return 1 + f(n // 2)
"""
    res1 = analyzer.analyze(parser.parse_code(linear_call)[0])
    res2 = analyzer.analyze(parser.parse_code(halving_call)[0])
    assert res1.time_complexity == "O(n)"
    assert res2.time_complexity == "O(log n)"


# ========================================================
# LOOP-BODY VS ITER / TEST / ELSE / NESTED SCOPE (ISSUE #113)
# ========================================================

ISSUE_113_REPRO_SOURCE = """
def descend(n):
    if n <= 0:
        return []
    for _ in descend(n - 1):
        pass
    return []

def descend_else(n):
    if n <= 0:
        return 0
    for _ in range(0):
        pass
    else:
        descend_else(n - 1)
    return 0
"""


def test_for_iter_recursive_call_is_not_in_loop(analyzer, parser):
    """Call in For.iter runs once before looping, not once per iteration."""
    code = """
def descend(n):
    if n <= 0:
        return []
    for _ in descend(n - 1):
        pass
    return []
"""
    tree, err = parser.parse_code(code)
    assert err is None

    rels = RecursionAnalyzer().analyze(tree)
    assert len(rels) == 1
    assert rels[0].reduction_type == "linear_decrement"
    assert rels[0].branching_factor == 1
    assert rels[0].solved_complexity.big_o == "O(n²)"
    assert rels[0].recurrence_str == "T(n) = T(n - 1) + O(n)"

    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n²)"
    assert res.recurrence.expression == "T(n) = T(n - 1) + O(n)"


def test_for_else_recursive_call_is_not_in_loop(analyzer, parser):
    """Call in For.orelse runs at most once after loop completion, not per iteration."""
    code = """
def descend_else(n):
    if n <= 0:
        return 0
    for _ in range(0):
        pass
    else:
        descend_else(n - 1)
    return 0
"""
    tree, err = parser.parse_code(code)
    assert err is None

    rels = RecursionAnalyzer().analyze(tree)
    assert len(rels) == 1
    assert rels[0].reduction_type == "linear_decrement"
    assert rels[0].branching_factor == 1
    assert rels[0].solved_complexity.big_o == "O(n)"
    assert rels[0].recurrence_str == "T(n) = T(n - 1) + Θ(1)"

    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n)"
    assert res.recurrence.expression == "T(n) = T(n - 1) + Θ(1)"


def test_for_body_recursive_call_remains_in_loop(analyzer, parser):
    """Only calls inside the repeated loop body multiply by the loop bound."""
    code = """
def descend_body(n):
    if n <= 0:
        return 0
    for _ in range(n):
        descend_body(n - 1)
    return 0
"""
    tree, err = parser.parse_code(code)
    assert err is None

    rels = RecursionAnalyzer().analyze(tree)
    assert len(rels) == 1
    assert rels[0].reduction_type == "in_loop"
    assert rels[0].solved_complexity.big_o == "O(n!)"

    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n!)"


# ========================================================
# LEXICAL SCOPE BOUNDARIES IN RECURSION ANALYZER (ISSUE #115)
# ========================================================

ISSUE_115_REPRO_SOURCE = """
def outer(n):
    def dormant_callback():
        return outer(n - 1)
    return 1
"""


def test_dormant_nested_callback_does_not_make_outer_recursive(analyzer, parser):
    """Unused nested function calling outer must not mark outer recursive."""
    tree, err = parser.parse_code(ISSUE_115_REPRO_SOURCE)
    assert err is None

    assert RecursionAnalyzer().analyze(tree) == []

    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(1)"
    assert res.space_complexity == "O(1)"
    assert res.recurrence.present is False
    fa = {f["name"]: f for f in res.function_analyses}
    assert fa["outer"]["is_recursive"] is False
    assert fa["outer"]["time_complexity"] == "O(1)"
    assert fa["dormant_callback"]["is_recursive"] is False
    assert fa["dormant_callback"]["time_complexity"] == "O(1)"


def test_nested_recursive_function_isolated_from_outer_unless_called(analyzer, parser):
    """Nested function's own recursion stays isolated and reaches outer only via resolved calls."""
    unused_inner = """
def outer(n):
    def inner(k):
        if k <= 0:
            return 0
        return inner(k - 1) + inner(k - 1)
    return 1
"""
    tree1, err1 = parser.parse_code(unused_inner)
    assert err1 is None
    rels1 = RecursionAnalyzer().analyze(tree1)
    assert len(rels1) == 1
    assert rels1[0].func_name == "inner"
    assert rels1[0].branching_factor == 2

    res1 = analyzer.analyze(tree1)
    fa1 = {f["name"]: f for f in res1.function_analyses}
    assert fa1["outer"]["is_recursive"] is False
    assert fa1["outer"]["time_complexity"] == "O(1)"
    assert fa1["inner"]["is_recursive"] is True
    assert fa1["inner"]["time_complexity"] == "O(2^k)"

    called_inner = """
def outer(n):
    def inner(k):
        if k <= 0:
            return 0
        return inner(k - 1)
    return inner(n)
"""
    tree2, err2 = parser.parse_code(called_inner)
    assert err2 is None
    rels2 = RecursionAnalyzer().analyze(tree2)
    assert len(rels2) == 1
    assert rels2[0].func_name == "inner"

    res2 = analyzer.analyze(tree2)
    fa2 = {f["name"]: f for f in res2.function_analyses}
    assert fa2["inner"]["is_recursive"] is True
    assert fa2["inner"]["time_complexity"] == "O(k)"
    assert fa2["outer"]["is_recursive"] is False
    assert fa2["outer"]["time_complexity"] == "O(k)"


def test_nested_class_method_does_not_leak_recursion_to_outer(analyzer, parser):
    """Methods inside a nested class belong to their own scopes, not the enclosing function."""
    code = """
def outer(n):
    class Box:
        @staticmethod
        def rec(k):
            if k <= 0:
                return 0
            return rec(k - 1)

        def call_outer(self, k):
            return outer(k - 1)
    return 1
"""
    tree, err = parser.parse_code(code)
    assert err is None

    rels = RecursionAnalyzer().analyze(tree)
    assert [r.func_name for r in rels] == ["rec"]

    res = analyzer.analyze(tree)
    fa = {f["name"]: f for f in res.function_analyses}
    assert fa["outer"]["is_recursive"] is False
    assert fa["outer"]["time_complexity"] == "O(1)"
    assert fa["rec"]["is_recursive"] is True
    assert fa["call_outer"]["is_recursive"] is False


def test_nested_function_inside_loop_body_is_not_repeated_recursion(analyzer, parser):
    """An uncalled nested function inside a loop body does not make the outer loop recursive."""
    deferred_only = """
def outer(n):
    if n <= 0:
        return 0
    for _ in range(n):
        def helper():
            return outer(n - 1)
    return 0
"""
    tree1, err1 = parser.parse_code(deferred_only)
    assert err1 is None
    assert RecursionAnalyzer().analyze(tree1) == []
    res1 = analyzer.analyze(tree1)
    assert res1.time_complexity == "O(n)"
    assert res1.recurrence.present is False

    # Even when the outer function also recurses sequentially after the loop,
    # the uncalled nested helper inside the loop body does not trigger O(n!).
    with_outer_tail_call = """
def outer(n):
    if n <= 0:
        return 0
    for _ in range(n):
        def helper():
            return outer(n - 1)
    return outer(n - 1)
"""
    tree2, err2 = parser.parse_code(with_outer_tail_call)
    assert err2 is None
    rels2 = RecursionAnalyzer().analyze(tree2)
    assert len(rels2) == 1
    assert rels2[0].reduction_type == "linear_decrement"
    assert rels2[0].branching_factor == 1
    assert rels2[0].solved_complexity.big_o == "O(n²)"

    res2 = analyzer.analyze(tree2)
    assert res2.time_complexity == "O(n²)"


def test_while_condition_else_body_and_nested_function(analyzer, parser):
    """While loops distinguish proven counter bounds from unprovable conditions, else suites, and nested defs."""
    while_cond = """
def while_cond(n):
    if n <= 0:
        return False
    while while_cond(n - 1):
        pass
    return False
"""
    cond_rels = RecursionAnalyzer().analyze(ast.parse(while_cond))
    assert len(cond_rels) == 1
    assert cond_rels[0].reduction_type == "in_loop"
    assert cond_rels[0].loop_branching is None
    assert cond_rels[0].is_solved is False
    assert cond_rels[0].solved_complexity.category == "unknown"
    assert "n!" not in cond_rels[0].recurrence_str
    cond_res = analyzer.analyze(ast.parse(while_cond))
    assert cond_res.analysis_status == "PARTIAL"
    assert "Unknown" in cond_res.time_complexity
    assert "n!" not in cond_res.recurrence.expression

    while_counter_down = """
def while_counter_down(n):
    if n <= 0:
        return 0
    i = n
    while i > 0:
        while_counter_down(n - 1)
        i -= 1
    return 0
"""
    down_rels = RecursionAnalyzer().analyze(ast.parse(while_counter_down))
    assert len(down_rels) == 1
    assert down_rels[0].reduction_type == "in_loop"
    assert down_rels[0].loop_branching == "input_size"
    assert down_rels[0].solved_complexity.big_o == "O(n!)"
    assert analyzer.analyze(ast.parse(while_counter_down)).time_complexity == "O(n!)"

    while_counter_up = """
def while_counter_up(n):
    if n <= 0:
        return 0
    i = 0
    while i < n:
        while_counter_up(n - 1)
        i += 1
    return 0
"""
    up_rels = RecursionAnalyzer().analyze(ast.parse(while_counter_up))
    assert len(up_rels) == 1
    assert up_rels[0].reduction_type == "in_loop"
    assert up_rels[0].loop_branching == "input_size"
    assert up_rels[0].solved_complexity.big_o == "O(n!)"
    assert analyzer.analyze(ast.parse(while_counter_up)).time_complexity == "O(n!)"

    while_mutating_param = """
def while_mutating_param(n):
    if n <= 0:
        return 0
    while n > 0:
        while_mutating_param(n - 1)
        n -= 1
    return 0
"""
    mut_rels = RecursionAnalyzer().analyze(ast.parse(while_mutating_param))
    assert len(mut_rels) == 1
    assert mut_rels[0].reduction_type == "in_loop"
    assert mut_rels[0].loop_branching is None
    assert mut_rels[0].is_solved is False
    assert "n!" not in mut_rels[0].recurrence_str
    mut_res = analyzer.analyze(ast.parse(while_mutating_param))
    assert mut_res.analysis_status == "PARTIAL"
    assert "n!" not in mut_res.recurrence.expression

    while_else = """
def while_else(n):
    if n <= 0:
        return 0
    while False:
        pass
    else:
        while_else(n - 1)
    return 0
"""
    else_rels = RecursionAnalyzer().analyze(ast.parse(while_else))
    assert len(else_rels) == 1
    assert else_rels[0].reduction_type == "linear_decrement"
    assert else_rels[0].branching_factor == 1
    assert else_rels[0].solved_complexity.big_o == "O(n²)"
    assert analyzer.analyze(ast.parse(while_else)).time_complexity == "O(n²)"

    while_nested = """
def while_nested(n):
    if n <= 0:
        return 0
    while n > 0:
        def helper():
            return while_nested(n - 1)
        n -= 1
    return 0
"""
    assert RecursionAnalyzer().analyze(ast.parse(while_nested)) == []
    assert analyzer.analyze(ast.parse(while_nested)).time_complexity == "O(n)"


def test_async_for_iter_else_body_and_nested_function(analyzer, parser):
    """AsyncFor has unknown stream cardinality; iter/else are non-repeated and body stays unresolved."""
    async_iter = """
async def async_iter(n):
    if n <= 0:
        return []
    async for _ in await async_iter(n - 1):
        pass
    return []
"""
    iter_rels = RecursionAnalyzer().analyze(ast.parse(async_iter))
    assert len(iter_rels) == 1
    assert iter_rels[0].reduction_type == "linear_decrement"
    assert iter_rels[0].branching_factor == 1
    iter_res = analyzer.analyze(ast.parse(async_iter))
    assert "Unknown" in iter_res.time_complexity
    assert iter_res.known_time_complexity == "O(1)"

    async_else = """
async def async_else(n, stream):
    if n <= 0:
        return 0
    async for _ in stream:
        pass
    else:
        await async_else(n - 1, stream)
    return 0
"""
    else_rels = RecursionAnalyzer().analyze(ast.parse(async_else))
    assert len(else_rels) == 1
    assert else_rels[0].reduction_type == "linear_decrement"
    assert else_rels[0].branching_factor == 1
    else_res = analyzer.analyze(ast.parse(async_else))
    assert "Unknown" in else_res.time_complexity
    assert else_res.known_time_complexity == "O(1)"

    async_body = """
async def async_body(n, stream):
    if n <= 0:
        return 0
    async for _ in stream:
        await async_body(n - 1, stream)
    return 0
"""
    body_rels = RecursionAnalyzer().analyze(ast.parse(async_body))
    assert len(body_rels) == 1
    assert body_rels[0].reduction_type == "in_loop"
    assert body_rels[0].loop_branching is None
    assert body_rels[0].is_solved is False
    assert body_rels[0].solved_complexity.category == "unknown"
    assert "n!" not in body_rels[0].recurrence_str
    body_res = analyzer.analyze(ast.parse(async_body))
    assert body_res.analysis_status == "PARTIAL"
    assert "Unknown" in body_res.time_complexity
    assert body_res.recurrence.is_solved is False
    assert "n!" not in body_res.recurrence.expression
    assert body_res.known_time_complexity == "O(1)"

    async_nested = """
async def async_nested(n, stream):
    if n <= 0:
        return 0
    async for _ in stream:
        def helper():
            return async_nested(n - 1, stream)
    return 0
"""
    assert RecursionAnalyzer().analyze(ast.parse(async_nested)) == []
    nested_res = analyzer.analyze(ast.parse(async_nested))
    nested_fa = {fa["name"]: fa for fa in nested_res.function_analyses}
    assert "Unknown" in nested_fa["async_nested"]["time_complexity"]
    assert nested_fa["async_nested"]["is_recursive"] is False
    assert nested_fa["helper"]["is_recursive"] is False

    async_nested_with_outer = """
async def async_nested_outer(n, stream):
    if n <= 0:
        return 0
    async for _ in stream:
        def helper():
            return async_nested_outer(n - 1, stream)
    return await async_nested_outer(n - 1, stream)
"""
    nested_outer_rels = RecursionAnalyzer().analyze(ast.parse(async_nested_with_outer))
    assert len(nested_outer_rels) == 1
    assert nested_outer_rels[0].reduction_type == "linear_decrement"
    assert nested_outer_rels[0].branching_factor == 1
    nested_outer_res = analyzer.analyze(ast.parse(async_nested_with_outer))
    nested_outer_fa = {fa["name"]: fa for fa in nested_outer_res.function_analyses}
    assert "Unknown" in nested_outer_fa["async_nested_outer"]["time_complexity"]
    assert nested_outer_fa["async_nested_outer"]["known_time_complexity"] == "O(1)"


def test_loop_branching_factor_counts_iter_and_orelse_paths(parser):
    """Worst-case branching counts calls in iter and mutually exclusive branches in orelse."""
    both_iter_and_else = """
def both(n):
    if n <= 0:
        return []
    for _ in both(n - 1):
        pass
    else:
        both(n - 1)
    return []
"""
    rels1 = RecursionAnalyzer().analyze(ast.parse(both_iter_and_else))
    assert len(rels1) == 1
    assert rels1[0].reduction_type == "linear_decrement"
    assert rels1[0].branching_factor == 2
    assert rels1[0].solved_complexity.big_o == "O(2^n)"

    exclusive_in_else = """
def branched_else(n, flag):
    if n <= 0:
        return 0
    for _ in range(0):
        pass
    else:
        if flag:
            return branched_else(n - 1, flag)
        else:
            return branched_else(n - 1, flag)
"""
    rels2 = RecursionAnalyzer().analyze(ast.parse(exclusive_in_else))
    assert len(rels2) == 1
    assert rels2[0].reduction_type == "linear_decrement"
    assert rels2[0].total_call_sites == 2
    assert rels2[0].branching_factor == 1
    assert rels2[0].solved_complexity.big_o == "O(n)"


def test_issue_113_reproduction_via_analyze_endpoint():
    """Confirm POST /api/analyze classifies descend and descend_else without factorial blowup."""
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as client:
        response = client.post("/api/analyze", json={"title": "Issue 113", "code": ISSUE_113_REPRO_SOURCE})
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True

    by_func = {f["func_name"]: f for f in data["functions"]}
    assert set(by_func) == {"descend", "descend_else"}
    assert by_func["descend"]["reduction_type"] == "linear_decrement"
    assert by_func["descend"]["solved_time"] == "O(n²)"
    assert by_func["descend_else"]["reduction_type"] == "linear_decrement"
    assert by_func["descend_else"]["solved_time"] == "O(n)"

    fa_by_name = {fa["name"]: fa for fa in data["function_analyses"]}
    assert fa_by_name["descend"]["time_complexity"] == "O(n²)"
    assert fa_by_name["descend_else"]["time_complexity"] == "O(n)"
    assert data["time_complexity"] == "O(n²)"


@pytest.mark.parametrize("empty_iter", ["range(0)", "[]", "()", "\"\""])
def test_statically_empty_loop_with_recursive_call_is_not_factorial(analyzer, parser, empty_iter):
    """A recursive call inside a statically empty loop executes zero times and must not become O(n!)."""
    code = f"""
def descend_empty(n):
    if n <= 0:
        return 0
    for _ in {empty_iter}:
        descend_empty(n - 1)
    return 0
"""
    tree, err = parser.parse_code(code)
    assert err is None

    rels = RecursionAnalyzer().analyze(tree)
    assert len(rels) == 1
    assert rels[0].loop_branching == 0
    assert rels[0].branching_factor == 0
    assert rels[0].solved_complexity.big_o == "O(1)"
    assert "n!" not in rels[0].recurrence_str

    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(1)"
    assert res.tight_bound == "Θ(1)"
    assert res.recurrence.branching_factor == 0
    assert res.recurrence.expression == "T(n) = Θ(1)"
    assert "n!" not in res.recurrence.expression


@pytest.mark.parametrize(
    "loop_snippet",
    [
        """
    for _ in range(n):
        descend(n - 1)
        break
""",
        """
    for _ in range(n):
        break
        descend(n - 1)
""",
        """
    i = n
    while i > 0:
        descend(n - 1)
        break
        i -= 1
""",
    ],
)
def test_loop_with_unconditional_break_is_conservative_and_not_factorial(analyzer, parser, loop_snippet):
    """Unconditional break prevents repeated iterations; analyzer stays conservative/partial, never factorial."""
    code = f"""
def descend(n):
    if n <= 0:
        return 0
{loop_snippet}
    return 0
"""
    tree, err = parser.parse_code(code)
    assert err is None

    rels = RecursionAnalyzer().analyze(tree)
    assert len(rels) == 1
    assert rels[0].reduction_type == "in_loop"
    assert rels[0].loop_branching is None
    assert rels[0].is_solved is False
    assert rels[0].solved_complexity.category == "unknown"
    assert "n!" not in rels[0].recurrence_str

    res = analyzer.analyze(tree)
    assert res.analysis_status == "PARTIAL"
    assert res.confidence == "LOW"
    assert "Unknown" in res.time_complexity
    assert res.tight_bound == "Unknown"
    assert res.recurrence.is_solved is False
    assert "n!" not in res.recurrence.expression


def test_empty_range_and_unconditional_break_via_analyze_endpoint():
    """Confirm POST /api/analyze does not produce factorial recurrence for range(0) or unconditional break."""
    from fastapi.testclient import TestClient
    from app.main import app

    empty_code = """
def descend_empty(n):
    if n <= 0:
        return 0
    for _ in range(0):
        descend_empty(n - 1)
    return 0
"""
    break_code = """
def descend(n):
    if n <= 0:
        return 0
    for _ in range(n):
        descend(n - 1)
        break
    return 0
"""
    with TestClient(app) as client:
        empty_res = client.post("/api/analyze", json={"title": "Empty Range", "code": empty_code}).json()
        break_res = client.post("/api/analyze", json={"title": "Unconditional Break", "code": break_code}).json()

    assert empty_res["success"] is True
    assert empty_res["time_complexity"] == "O(1)"
    assert empty_res["recurrence"]["branching_factor"] == 0
    assert "n!" not in empty_res["recurrence"]["expression"]

    assert break_res["analysis_status"] == "PARTIAL"
    assert "Unknown" in break_res["time_complexity"]
    assert break_res["recurrence"]["is_solved"] is False
    assert "n!" not in break_res["recurrence"]["expression"]


def test_deferred_vs_immediate_lambda_scope_boundaries(analyzer, parser):
    """Deferred lambdas do not trigger recursion on outer; immediately invoked lambdas do."""
    deferred = """
def outer(n):
    cb = lambda k: outer(k - 1)
    return 1
"""
    tree1, err1 = parser.parse_code(deferred)
    assert err1 is None
    assert RecursionAnalyzer().analyze(tree1) == []
    res1 = analyzer.analyze(tree1)
    fa1 = {f["name"]: f for f in res1.function_analyses}
    assert fa1["outer"]["is_recursive"] is False
    assert res1.recurrence.present is False

    immediate = """
def outer(n):
    if n <= 0:
        return 0
    return (lambda k: outer(k - 1))(n)
"""
    tree2, err2 = parser.parse_code(immediate)
    assert err2 is None
    rels2 = RecursionAnalyzer().analyze(tree2)
    assert len(rels2) == 1
    assert rels2[0].func_name == "outer"
    assert rels2[0].solved_complexity.big_o == "O(n)"


def test_nested_helpers_do_not_pollute_outer_recurrence_properties(analyzer, parser):
    """Loop, memoization, leaf-copy, and argument-halving scans ignore nested scopes."""
    code = """
def outer(n):
    if n <= 0:
        return 0

    def unused_helper(x):
        memo = {}
        memo[x] = x
        mid = x // 2
        result = []
        result.append(list(result))
        for _ in range(x):
            outer(x - 1)
        return mid

    cb = lambda k: outer(k - 1)
    return outer(n - 1)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    rels = RecursionAnalyzer().analyze(tree)
    assert len(rels) == 1
    rel = rels[0]
    assert rel.func_name == "outer"
    assert rel.total_call_sites == 1
    assert rel.branching_factor == 1
    assert rel.reduction_type == "linear_decrement"
    assert rel.has_memoization is False
    assert rel.retains_all_outputs is False
    assert rel.leaf_output_work is None
    assert rel.solved_complexity.big_o == "O(n)"


def test_shadowed_function_name_is_not_treated_as_self_recursion(analyzer, parser):
    """If func_name is shadowed locally inside its own scope, calling it is not self-recursion."""
    code = """
def outer(n):
    def outer(k):
        return k + 1
    return outer(n - 1)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    assert RecursionAnalyzer().analyze(tree) == []
    res = analyzer.analyze(tree)
    assert res.recurrence.present is False
    fa = [f for f in res.function_analyses if f["name"] == "outer"]
    assert all(f["is_recursive"] is False for f in fa)


def test_issue_115_dormant_callback_via_analyze_endpoint():
    """Confirm POST /api/analyze does not mark outer recursive when only a dormant callback calls it."""
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as client:
        response = client.post("/api/analyze", json={"title": "Issue 115", "code": ISSUE_115_REPRO_SOURCE})
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["time_complexity"] == "O(1)"
    assert data["space_complexity"] == "O(1)"
    assert data["recurrence"]["present"] is False
    assert data["functions"] == []
    fa = {f["name"]: f for f in data["function_analyses"]}
    assert fa["outer"]["is_recursive"] is False
    assert fa["outer"]["time_complexity"] == "O(1)"
def test_memoization_decorator_provenance_verified(analyzer, parser):
    """Only functools.cache / functools.lru_cache with proven origin enable memoized
    recurrence solving; local or unimported cache-named decorators must not (issue #117).
    """
    local_cache_code = """
def cache(function):
    return function

@cache
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)
"""
    custom_cache_code = """
def cache_control(ttl=60):
    return lambda fn: fn

@cache_control(ttl=60)
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)
"""
    stdlib_cache_code = """
from functools import cache

@cache
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)
"""
    stdlib_lru_code = """
import functools

@functools.lru_cache(maxsize=None)
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)
"""
    from app.analyzers.recursion_analyzer import RecursionAnalyzer

    rec = RecursionAnalyzer()
    assert analyzer.analyze(parser.parse_code(local_cache_code)[0]).time_complexity == "O(2^n)"
    local_rel = rec.analyze(parser.parse_code(local_cache_code)[0])[0]
    custom_rel = rec.analyze(parser.parse_code(custom_cache_code)[0])[0]
    stdlib_rel = rec.analyze(parser.parse_code(stdlib_cache_code)[0])[0]
    lru_rel = rec.analyze(parser.parse_code(stdlib_lru_code)[0])[0]

    assert local_rel.has_memoization is False
    assert custom_rel.has_memoization is False
    assert stdlib_rel.has_memoization is True
    assert lru_rel.has_memoization is True
    assert analyzer.analyze(parser.parse_code(stdlib_cache_code)[0]).time_complexity == "O(n)"
    assert analyzer.analyze(parser.parse_code(stdlib_lru_code)[0]).time_complexity == "O(n)"

    # Aliased imports of functools.cache and functools.lru_cache
    aliased_cache_code = """
from functools import cache as memo

@memo
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)
"""
    aliased_lru_code = """
from functools import lru_cache as lru_memo

@lru_memo(maxsize=None)
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)
"""
    assert rec.analyze(parser.parse_code(aliased_cache_code)[0])[0].has_memoization is True
    assert rec.analyze(parser.parse_code(aliased_lru_code)[0])[0].has_memoization is True
    assert analyzer.analyze(parser.parse_code(aliased_cache_code)[0]).time_complexity == "O(n)"
    assert analyzer.analyze(parser.parse_code(aliased_lru_code)[0]).time_complexity == "O(n)"

    # Rebound imported decorator name must not activate memoization
    rebound_cache_code = """
from functools import cache
cache = lambda fn: fn

@cache
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)
"""
    assert rec.analyze(parser.parse_code(rebound_cache_code)[0])[0].has_memoization is False

    # Unresolved external cache-like decorator must mark analysis PARTIAL
    external_cache_code = """
from custom_cache import cache_control

@cache_control
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)
"""
    assert rec.analyze(parser.parse_code(external_cache_code)[0])[0].has_memoization is False
    ext_res = analyzer.analyze(parser.parse_code(external_cache_code)[0])
    fib_analysis = next(f for f in ext_res.function_analyses if f["name"] == "fib")
    assert fib_analysis["analysis_status"] == "PARTIAL"
    assert fib_analysis["analysis_complete"] is False

def test_multiple_positional_values_are_preserved_in_varargs(analyzer, parser):
    """Multiple positional arguments must not overwrite each other in *args."""
    import ast

    tree, err = parser.parse_code("""
def f(*args):
    return f(10, 20, 30)
""")
    assert err is None

    func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
    call = next(n for n in ast.walk(func) if isinstance(n, ast.Call))
    mapped = list(analyzer.recursion_analyzer._iter_mapped_call_arguments(func, call))

    assert [name for name, _ in mapped] == ["args", "args", "args"]
    assert [ast.unparse(arg) for _, arg in mapped] == ["10", "20", "30"]


def test_multiple_keyword_values_are_preserved_in_kwargs(analyzer, parser):
    """Distinct keyword entries must not overwrite each other in **kwargs."""
    import ast

    tree, err = parser.parse_code("""
def f(**kwargs):
    return f(**{"first": 10, "second": 20, "third": 30})
""")
    assert err is None

    func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
    call = next(n for n in ast.walk(func) if isinstance(n, ast.Call))
    mapped = list(analyzer.recursion_analyzer._iter_mapped_call_arguments(func, call))

    assert [name for name, _ in mapped] == ["kwargs", "kwargs", "kwargs"]
    assert [ast.unparse(arg) for _, arg in mapped] == ["10", "20", "30"]


def test_dynamic_starred_arguments_make_later_positional_mapping_ambiguous(
    analyzer, parser
):
    """An unresolved *args expansion must not shift later arguments incorrectly."""
    import ast

    tree, err = parser.parse_code("""
def f(first, second, *rest):
    return f(first, *items, second // 2)
""")
    assert err is None

    func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
    call = next(n for n in ast.walk(func) if isinstance(n, ast.Call))
    mapped = list(analyzer.recursion_analyzer._iter_mapped_call_arguments(func, call))

    assert [name for name, _ in mapped] == ["first"]



# ========================================================
# BOUNDED LRU CACHE EVICTION (issue #184)
# ========================================================

def _bounded_lru_relation(parser, decorator, body=None):
    if body is None:
        body = (
            "def fib(n):\n"
            "    if n < 2:\n"
            "        return n\n"
            "    return fib(n - 1) + fib(n - 2)\n"
        )
    code = f"from functools import cache, lru_cache\n\n{decorator}\n{body}"
    tree, err = parser.parse_code(code)
    assert err is None
    return RecursionAnalyzer().analyze(tree)[0], tree


@pytest.mark.parametrize(
    "decorator,capacity",
    [
        ("@lru_cache(maxsize=1)", 1),
        ("@lru_cache(maxsize=2)", 2),
        ("@lru_cache(2)", 2),
        ("@lru_cache(maxsize=128)", 128),
        # The functools default is maxsize=128, whether the decorator is
        # used bare or called without a maxsize argument.
        ("@lru_cache", 128),
        ("@lru_cache()", 128),
        ("@lru_cache(typed=True)", 128),
    ],
)
def test_bounded_lru_cache_is_not_full_memoization_for_branching_recurrence(
    analyzer, parser, decorator, capacity
):
    """A fixed-capacity cache can evict states a branching recurrence still
    needs, so it must not collapse the recurrence to the state-space bound
    unless the working set is proven to fit (issue #184)."""
    rel, tree = _bounded_lru_relation(parser, decorator)

    assert rel.has_memoization is False
    assert rel.is_bounded_cache is True
    assert rel.bounded_cache_capacity == capacity
    assert rel.cache_eviction_risk is True
    assert rel.solved_complexity.big_o == "O(2^n)"
    assert analyzer.analyze(tree).time_complexity == "O(2^n)"
    assert any("evict" in step.lower() for step in rel.derivation_steps)


def test_nonconstant_lru_maxsize_is_not_proven_memoization(parser):
    """A non-constant maxsize proves neither unbounded caching nor a
    sufficient capacity, so a branching recurrence stays conservative."""
    rel, _ = _bounded_lru_relation(parser, "@lru_cache(maxsize=CACHE_SIZE)")

    assert rel.has_memoization is False
    assert rel.bounded_cache_capacity is None
    assert rel.cache_eviction_risk is True
    assert rel.solved_complexity.big_o == "O(2^n)"


@pytest.mark.parametrize("decorator", ["@lru_cache(maxsize=None)", "@cache"])
def test_unbounded_cache_remains_memoization(parser, decorator):
    rel, _ = _bounded_lru_relation(parser, decorator)

    assert rel.has_memoization is True
    assert rel.is_bounded_cache is False
    assert rel.bounded_cache_capacity is None
    assert rel.cache_eviction_risk is False
    assert rel.solved_complexity.big_o == "O(n)"


def test_bounded_lru_cache_with_proven_working_set_remains_memoization(parser):
    """Recursive states are confined to ``n % 4`` values for a proven-integer
    ``n``, so a capacity of four provably retains the whole recursive
    working set."""
    body = (
        "def f(n: int):\n"
        "    if n < 2:\n"
        "        return n\n"
        "    return f((n - 1) % 4) + f((n - 2) % 4)\n"
    )
    rel, _ = _bounded_lru_relation(parser, "@lru_cache(maxsize=4)", body)

    assert rel.has_memoization is True
    assert rel.is_bounded_cache is True
    assert rel.bounded_cache_capacity == 4
    assert rel.cache_eviction_risk is False
    assert rel.state_space == "Θ(1)"
    assert rel.solved_complexity.big_o == "O(1)"


def test_bounded_lru_cache_below_proven_working_set_is_not_memoization(parser):
    """The same modulo recurrence needs four states; capacity three cannot
    be proven to retain them all."""
    body = (
        "def f(n: int):\n"
        "    if n < 2:\n"
        "        return n\n"
        "    return f((n - 1) % 4) + f((n - 2) % 4)\n"
    )
    rel, _ = _bounded_lru_relation(parser, "@lru_cache(maxsize=3)", body)

    assert rel.has_memoization is False
    assert rel.cache_eviction_risk is True


def test_bounded_lru_cache_single_branch_recurrence_remains_memoization(
    analyzer, parser
):
    """With one recursive call per path there is no branching subproblem for
    eviction to force recomputation of, and bounded-cache retained-space
    accounting still applies."""
    body = (
        "def get_row(n):\n"
        "    if n <= 0:\n"
        "        return [0] * n\n"
        "    return get_row(n - 1)\n"
    )
    rel, tree = _bounded_lru_relation(parser, "@lru_cache(maxsize=128)", body)

    assert rel.has_memoization is True
    assert rel.is_bounded_cache is True
    assert rel.cache_eviction_risk is False
    assert rel.solved_complexity.big_o == "O(n)"
    assert analyzer.analyze(tree).space_breakdown.cache_retained == "O(n)"


def test_lru_cache_maxsize_zero_disables_caching(parser):
    rel, _ = _bounded_lru_relation(parser, "@lru_cache(maxsize=0)")

    assert rel.has_memoization is False
    assert rel.bounded_cache_capacity == 0
    assert rel.cache_eviction_risk is True
    assert rel.solved_complexity.big_o == "O(2^n)"


def test_bounded_lru_cache_recursion_in_loop_is_not_memoization(parser):
    """A recursive call repeated by a loop can revisit evicted states even
    when only one call site appears on a path."""
    body = (
        "def f(n):\n"
        "    if n <= 0:\n"
        "        return 0\n"
        "    total = 0\n"
        "    for i in range(n):\n"
        "        total += f(n - 1)\n"
        "    return total\n"
    )
    rel, _ = _bounded_lru_relation(parser, "@lru_cache(maxsize=128)", body)

    assert rel.has_memoization is False
    assert rel.cache_eviction_risk is True


def test_explicit_memo_dict_still_memoizes_despite_bounded_lru_cache(parser):
    """An unbounded in-body memo dict is separate proof of memoization; a
    bounded decorator on the same function must not mask it."""
    body = (
        "def fib(n, memo={}):\n"
        "    if n in memo:\n"
        "        return memo[n]\n"
        "    if n < 2:\n"
        "        return n\n"
        "    memo[n] = fib(n - 1, memo) + fib(n - 2, memo)\n"
        "    return memo[n]\n"
    )
    rel, _ = _bounded_lru_relation(parser, "@lru_cache(maxsize=2)", body)

    assert rel.has_memoization is True
    assert rel.cache_eviction_risk is False
    assert rel.solved_complexity.big_o == "O(n)"


@pytest.mark.parametrize(
    "body",
    [
        # An annotated float operand has many distinct residues mod 4,
        # so the finite-state bound does not apply.
        (
            "def f(n: float):\n"
            "    if n < 2:\n"
            "        return n\n"
            "    return f((n - 1) % 4) + f((n - 2) % 4)\n"
        ),
        # An unannotated operand may be a float or a custom class at
        # runtime; nothing proves built-in integer modulo semantics.
        (
            "def f(n):\n"
            "    if n < 2:\n"
            "        return n\n"
            "    return f((n - 1) % 4) + f((n - 2) % 4)\n"
        ),
        # A parameter rebound to an unproven value loses its annotation
        # evidence.
        (
            "def f(n: int, scale):\n"
            "    n = n * scale\n"
            "    if n < 2:\n"
            "        return n\n"
            "    return f((n - 1) % 4, scale) + f((n - 2) % 4, scale)\n"
        ),
    ],
)
def test_bounded_lru_cache_modulo_without_proven_integer_operand(parser, body):
    rel, _ = _bounded_lru_relation(parser, "@lru_cache(maxsize=4)", body)

    assert rel.has_memoization is False
    assert rel.cache_eviction_risk is True


def test_bounded_lru_cache_custom_modulo_is_not_finite_state(parser):
    """A custom ``__mod__`` can return arbitrary values, so ``n % 4`` does
    not confine recursive states to four values."""
    code = (
        "from functools import lru_cache\n\n"
        "class Value:\n"
        "    def __mod__(self, other):\n"
        "        return self\n\n"
        "@lru_cache(maxsize=4)\n"
        "def f(n: Value):\n"
        "    if n < 2:\n"
        "        return 0\n"
        "    return f((n - 1) % 4) + f((n - 2) % 4)\n"
    )
    tree, err = parser.parse_code(code)
    assert err is None
    rel = RecursionAnalyzer().analyze(tree)[0]

    assert rel.has_memoization is False
    assert rel.cache_eviction_risk is True


@pytest.mark.parametrize(
    "body",
    [
        # int() conversion proves an integer operand even without an
        # annotation.
        (
            "def f(n):\n"
            "    if n < 2:\n"
            "        return n\n"
            "    return f(int(n - 1) % 4) + f(int(n - 2) % 4)\n"
        ),
        # A local bound once to a proven-integer expression carries the
        # evidence.
        (
            "def f(n: int):\n"
            "    m = n - 1\n"
            "    if n < 2:\n"
            "        return n\n"
            "    return f(m % 4) + f((n - 2) % 4)\n"
        ),
    ],
)
def test_bounded_lru_cache_modulo_with_proven_integer_operand(parser, body):
    rel, _ = _bounded_lru_relation(parser, "@lru_cache(maxsize=4)", body)

    assert rel.has_memoization is True
    assert rel.cache_eviction_risk is False


@pytest.mark.parametrize(
    "prefix",
    [
        # A source class named int shadows the built-in: the annotation
        # names a custom type whose __mod__ need not yield residues.
        "class int:\n    pass\n\n",
        # An assignment rebinding int withdraws the annotation proof.
        "int = float\n\n",
        # Importing int from elsewhere is not the built-in.
        "from elsewhere import int\n\n",
        # A wildcard import may rebind int.
        "from elsewhere import *\n\n",
    ],
)
def test_bounded_lru_cache_shadowed_int_annotation_is_not_proof(parser, prefix):
    """An ``int`` annotation is trusted only when the name is proven to
    resolve to the built-in type, not by spelling alone."""
    body = (
        "def f(n: int):\n"
        "    if n < 2:\n"
        "        return n\n"
        "    return f((n - 1) % 4) + f((n - 2) % 4)\n"
    )
    code = (
        "from functools import lru_cache\n\n"
        + prefix
        + "@lru_cache(maxsize=4)\n"
        + body
    )
    tree, err = parser.parse_code(code)
    assert err is None
    rel = RecursionAnalyzer().analyze(tree)[0]

    assert rel.has_memoization is False
    # The wildcard case also unproves the decorator origin, so no
    # bounded-cache eviction risk is recorded there.
    if "*" not in prefix:
        assert rel.cache_eviction_risk is True


@pytest.mark.parametrize(
    "prefix,annotation",
    [
        ("from builtins import int\n\n", "int"),
        ("from builtins import int as Integer\n\n", "Integer"),
        ("import builtins\n\n", "builtins.int"),
    ],
)
def test_bounded_lru_cache_builtins_int_annotation_is_proof(
    parser, prefix, annotation
):
    """An annotation proven to resolve to ``builtins.int`` -- directly,
    aliased, or qualified -- keeps the finite working-set proof."""
    body = (
        f"def f(n: {annotation}):\n"
        "    if n < 2:\n"
        "        return n\n"
        "    return f((n - 1) % 4) + f((n - 2) % 4)\n"
    )
    code = (
        "from functools import lru_cache\n\n"
        + prefix
        + "@lru_cache(maxsize=4)\n"
        + body
    )
    tree, err = parser.parse_code(code)
    assert err is None
    rel = RecursionAnalyzer().analyze(tree)[0]

    assert rel.has_memoization is True
    assert rel.cache_eviction_risk is False
