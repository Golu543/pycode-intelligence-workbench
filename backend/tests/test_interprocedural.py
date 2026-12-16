import ast
import pytest
from app.analyzers.ast_parser import SafeASTParser
from app.analyzers.call_graph import CallGraph
from app.analyzers.complexity_analyzer import ComplexityAnalyzer
from app.analyzers.function_index import FunctionIndex


@pytest.fixture
def analyzer():
    return ComplexityAnalyzer()


@pytest.fixture
def parser():
    return SafeASTParser()


# ==============================================================================
# TEST GROUP A: INTERPROCEDURAL CALLS
# ==============================================================================

def test_helper_called_once_linear(analyzer, parser):
    """1. O(n) helper called once sequentially in caller yields O(n)."""
    code = """
def helper(arr):
    total = 0
    for x in arr:
        total += x
    return total

def main_func(arr):
    result = helper(arr)
    return result
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n)"
    assert res.analysis_scope == "function"
    assert res.analysis_target == "main_func"


def test_helper_called_n_times_quadratic(analyzer, parser):
    """2. O(n) helper called inside an O(n) loop multiplies to O(n²)."""
    code = """
def helper(arr):
    total = 0
    for x in arr:
        total += x
    return total

def main_func(arr):
    result = 0
    for i in range(len(arr)):
        result += helper(arr)
    return result
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    # The composed loop/helper cost is proven; len(arr) on an unannotated
    # parameter is not (issue #125), so the quadratic bound is the known cost.
    assert res.known_time_complexity == "O(n²)"
    assert res.time_complexity.startswith("Unknown")
    assert res.analysis_status == "PARTIAL"
    assert "Two nested loops" in res.complexity_reasoning or "multiplies iteration cost" in res.complexity_reasoning or "scaling" in res.complexity_reasoning


def test_linearithmic_helper_called_n_times(analyzer, parser):
    """3. O(n log n) sorting helper called n times scales to O(n² log n)."""
    code = """
def sort_helper(arr):
    return sorted(arr)

def process_all(matrix):
    n = len(matrix)
    for i in range(n):
        sort_helper(matrix[i])
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    # len(matrix) on an unannotated parameter leaves the total unresolved
    # (issue #125); the composed sorting cost remains the known bound.
    known = res.known_time_complexity
    assert "log" in known and ("n²" in known or "n^2" in known)
    assert res.time_complexity.startswith("Unknown")
    assert res.analysis_status == "PARTIAL"


def test_two_sequential_helpers(analyzer, parser):
    """4. Two sequential O(n) function calls yield O(max(n, n)) = O(n)."""
    code = """
def step_one(arr):
    for x in arr:
        pass

def step_two(arr):
    for x in arr:
        pass

def run(arr):
    step_one(arr)
    step_two(arr)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n)"


def test_multiple_callers_of_shared_helper(analyzer, parser):
    """5. Multiple callers invoke a shared helper function."""
    code = """
def shared_helper(arr):
    for x in arr:
        pass

def caller_a(arr):
    shared_helper(arr)

def caller_b(arr):
    for i in range(len(arr)):
        shared_helper(arr)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.analysis_scope == "function_collection"
    # Both callers analyzed in function_analyses
    analyses = {f["name"]: f for f in res.function_analyses}
    assert analyses["caller_a"]["time_complexity"] == "O(n)"
    # caller_b reaches the shared helper through range(len(arr)); the receiver
    # of that len() is an unannotated parameter, so its quadratic composition
    # is reported as the known bound and the total stays unresolved (#125).
    assert analyses["caller_b"]["known_time_complexity"] == "O(n²)"
    assert analyses["caller_b"]["time_complexity"].startswith("Unknown")
    assert analyses["caller_b"]["analysis_status"] == "PARTIAL"


def test_unreachable_helper_not_executed(analyzer, parser):
    """6. An uncalled helper function does not inflate top-level module execution cost."""
    code = """
def dead_exponential_helper(n):
    if n <= 1:
        return 1
    return dead_exponential_helper(n - 1) + dead_exponential_helper(n - 1)

total = 0
for i in range(n):
    total += i
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.analysis_scope == "module"
    assert res.time_complexity == "O(n)"


def test_nested_helper_invocation(analyzer, parser):
    """7. Caller invokes helper_a, which in turn invokes helper_b."""
    code = """
def helper_b(arr):
    for x in arr:
        pass

def helper_a(arr):
    for y in arr:
        helper_b(arr)

def top_func(arr):
    helper_a(arr)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n²)"
    assert res.analysis_target == "top_func"


def test_shadowed_function_name(analyzer, parser):
    """8. A local variable shadows a function name; caller executes as O(1) without resolving helper."""
    code = """
def helper(x):
    for i in range(x):
        pass

def caller(n):
    helper = 123
    return helper
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    analyses = {f["name"]: f for f in res.function_analyses}
    assert analyses["caller"]["time_complexity"] == "O(1)"


def test_unresolved_external_call(analyzer, parser):
    """9. Unresolved external call lowers confidence and documents limitation."""
    code = """
def process(data):
    result = external_unresolved_service(data)
    return result
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.confidence in ("MEDIUM", "LOW")
    assert len(res.unresolved_calls) > 0
    assert res.analysis_complete is False


def test_multiple_independent_function_targets(analyzer, parser):
    """10. Multiple independent functions without callers are identified as collection."""
    code = """
def func_linear(arr):
    for x in arr:
        pass

def func_quadratic(arr):
    for i in range(len(arr)):
        for j in range(len(arr)):
            pass
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.analysis_scope == "function_collection"
    assert "func_linear" in res.analysis_target and "func_quadratic" in res.analysis_target
    # func_quadratic's loop bounds come from range(len(arr)) on an unannotated
    # parameter, so its quadratic nest is the known bound and the total stays
    # unresolved (issue #125).
    analyses = {f["name"]: f for f in res.function_analyses}
    assert analyses["func_linear"]["time_complexity"] == "O(n)"
    assert analyses["func_quadratic"]["known_time_complexity"] == "O(n²)"
    assert analyses["func_quadratic"]["time_complexity"].startswith("Unknown")


# ==============================================================================
# TEST GROUP B: MIXED RECURSION AND ITERATION
# ==============================================================================

def test_recursion_plus_nested_loop_no_preemption(analyzer, parser):
    """1. Recursive function plus independent nested loop maintains O(n²), fixing preemption defect."""
    code = """
def recursive_step(n):
    if n <= 1:
        return 1
    return recursive_step(n - 1)

def loop_and_recurse(n):
    for i in range(n):
        for j in range(n):
            pass
    return recursive_step(n)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    # Must be O(n²), NOT O(n)!
    assert res.time_complexity == "O(n²)"


def test_recursive_function_called_in_linear_loop(analyzer, parser):
    """2. O(n) recursive function called inside an O(n) loop multiplies to O(n²)."""
    code = """
def recursive_step(n):
    if n <= 1:
        return 1
    return recursive_step(n - 1)

def caller(n):
    total = 0
    for i in range(n):
        total += recursive_step(n)
    return total
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n²)"


def test_recursive_function_called_in_nested_loop(analyzer, parser):
    """3. O(n) recursive function called inside nested loops multiplies to O(n³)."""
    code = """
def rec_linear(n):
    if n <= 1:
        return 1
    return rec_linear(n - 1)

def outer(n):
    for i in range(n):
        for j in range(n):
            rec_linear(n)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n³)"


def test_sequential_recursive_and_iterative(analyzer, parser):
    """4. Sequential O(n) loop and O(n) recursion sum to O(n)."""
    code = """
def rec(n):
    if n <= 1:
        return 1
    return rec(n - 1)

def both(n):
    for i in range(n):
        pass
    rec(n)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n)"


def test_multiple_independent_recursions(analyzer, parser):
    """5. Multiple independent recursive functions are both analyzed; dominant determines headline."""
    code = """
def linear_rec(n):
    if n <= 1:
        return 1
    return linear_rec(n - 1)

def exp_rec(n):
    if n <= 1:
        return 1
    return exp_rec(n - 1) + exp_rec(n - 1)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.analysis_scope == "function_collection"
    assert res.time_complexity == "O(2^n)"
    analyses = {f["name"]: f for f in res.function_analyses}
    assert analyses["linear_rec"]["time_complexity"] == "O(n)"
    assert analyses["exp_rec"]["time_complexity"] == "O(2^n)"


def test_mutual_recursion_cycle_detection(analyzer, parser):
    """8. Detects mutual recursion cycle across functions using Tarjan's SCC."""
    code = """
def is_even(n):
    if n == 0:
        return True
    return is_odd(n - 1)

def is_odd(n):
    if n == 0:
        return False
    return is_even(n - 1)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n)"
    assert len(res.call_graph.get("recursion_components", [])) > 0
    rec_comp = res.call_graph["recursion_components"][0]
    assert rec_comp["is_mutual"] is True


def test_unreachable_recursive_function(analyzer, parser):
    """9. Unreachable recursive function does not affect reachable module execution."""
    code = """
def unused_exp(n):
    if n <= 1:
        return 1
    return unused_exp(n - 1) + unused_exp(n - 1)

def main_loop(n):
    for i in range(n):
        pass

main_loop(100)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.analysis_scope == "module"
    assert res.time_complexity != "O(2^n)"


def test_memoized_fibonacci_linear(analyzer, parser):
    """10. Memoized recursive function achieves linear time."""
    code = """
def fib_memo(n, memo={}):
    if n in memo:
        return memo[n]
    if n <= 1:
        return n
    memo[n] = fib_memo(n - 1, memo) + fib_memo(n - 2, memo)
    return memo[n]
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n)"


# ==============================================================================
# TEST GROUP C: ANALYSIS TARGET SEMANTICS
# ==============================================================================

def test_single_function_no_invocation(analyzer, parser):
    """1. Single function without module calls is inferred as target."""
    code = """
def binary_search(arr, target):
    low = 0
    high = len(arr) - 1
    while low <= high:
        mid = (low + high) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.analysis_scope == "function"
    assert res.analysis_target == "binary_search"
    # len(arr) on an unannotated parameter is an unproven receiver (issue
    # #125); the halving loop remains the known logarithmic bound.
    assert res.known_time_complexity == "O(log n)"
    assert res.time_complexity.startswith("Unknown")
    assert res.analysis_status == "PARTIAL"


def test_top_level_executable_calling_function(analyzer, parser):
    """4. Executable top-level code calling a function has module scope."""
    code = """
def compute(n):
    for i in range(n):
        pass

compute(100)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.analysis_scope == "module"
    assert res.analysis_target == "<module>"


def test_main_guard_entrypoint(analyzer, parser):
    """5. if __name__ == '__main__': entrypoint is evaluated under module scope."""
    code = """
def main_task(n):
    for i in range(n):
        for j in range(n):
            pass

if __name__ == '__main__':
    main_task(10)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.analysis_scope == "module"
    assert res.analysis_target == "<module>"


def test_linear_and_exp_rec_semantic_verification(analyzer, parser):
    """7. Verifies Section 16 Group C exact requirement:
    - Module execution: O(1)
    - linear_rec: O(n)
    - exp_rec: O(2ⁿ)
    - Function collection: correctly labelled, not falsely presented as module execution.
    """
    code = """
def linear_rec(n):
    if n <= 1:
        return 1
    return linear_rec(n - 1)

def exp_rec(n):
    if n <= 1:
        return 1
    return exp_rec(n - 1) + exp_rec(n - 1)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)

    # 1. Function collection correctly labelled
    assert res.analysis_scope == "function_collection"
    assert "linear_rec" in res.analysis_target
    assert "exp_rec" in res.analysis_target

    # 2. Per-function analyses verified
    analyses = {f["name"]: f for f in res.function_analyses}
    assert analyses["linear_rec"]["time_complexity"] == "O(n)"
    assert analyses["exp_rec"]["time_complexity"] == "O(2^n)"

    # 3. Explicit disclosure that module level execution without calls is O(1)
    assert "Module-level execution without invocations is O(1)" in res.complexity_reasoning


# ==============================================================================
# TEST GROUP D: OPERATION DIAGNOSTICS & TYPE AWARENESS
# ==============================================================================

def test_integer_accumulation_no_warning(analyzer, parser):
    """1. Integer addition += in loop must NOT trigger string concatenation warning."""
    code = """
def sum_numbers(n):
    total = 0
    for i in range(n):
        total += i
    return total
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    # Zero string concatenation warnings
    assert not any("string" in hint.lower() and "concat" in hint.lower() for hint in res.optimization_suggestions)


def test_annotated_int_accumulation_no_warning(analyzer, parser):
    """2. Explicitly annotated int accumulation does NOT trigger warning."""
    code = """
def sum_values(values):
    result: int = 0
    for x in values:
        result += x
    return result
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert not any("string" in hint.lower() and "concat" in hint.lower() for hint in res.optimization_suggestions)


def test_float_accumulation_no_warning(analyzer, parser):
    """3. Float accumulation does NOT trigger warning."""
    code = """
def sum_floats(arr):
    val = 0.0
    for x in arr:
        val += x
    return val
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert not any("string" in hint.lower() and "concat" in hint.lower() for hint in res.optimization_suggestions)


def test_string_accumulation_triggers_diagnostic(analyzer, parser):
    """4. String concatenation += in loop DOES trigger optimization diagnostic."""
    code = """
def build_string(parts):
    text = ""
    for part in parts:
        text += part
    return text
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert any("string concatenation" in hint.lower() for hint in res.optimization_suggestions)
    assert any("join" in hint.lower() for hint in res.optimization_suggestions)


def test_annotated_string_accumulation_triggers_diagnostic(analyzer, parser):
    """5. Explicitly annotated str accumulation DOES trigger optimization diagnostic."""
    code = """
def build_annotated(parts):
    text: str = ""
    for part in parts:
        text += part
    return text
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert any("string concatenation" in hint.lower() for hint in res.optimization_suggestions)


def test_unknown_type_accumulation_no_false_claim(analyzer, parser):
    """6. Unknown dynamic value does NOT assert string concatenation."""
    code = """
def process_dynamic(values):
    result = fetch_unknown_data()
    for x in values:
        result += x
    return result
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert not any("string concatenation" in hint.lower() for hint in res.optimization_suggestions)


# ======================================================================
# TEST GROUP: ISSUE #42 - ALL PYTHON PARAMETER KINDS
# ======================================================================
# FunctionIndex._index_scope() used to build function parameters from
# stmt.args.args only, so positional-only (posonlyargs), keyword-only
# (kwonlyargs), *args (vararg) and **kwargs (kwarg) were dropped and then
# misclassified as non-parameter aliases by the call graph, corrupting
# input-size propagation. These tests fail before the fix and pass after.


def _build_index_and_graph(code):
    """Parse code and return the (FunctionIndex, CallGraph) pair for it."""
    index = FunctionIndex.from_ast(ast.parse(code))
    return index, CallGraph(index)


def _function_info(index, name):
    """Return the single FunctionInfo with the given name, or fail."""
    matches = [info for info in index.functions.values() if info.name == name]
    assert len(matches) == 1, f"expected exactly one function named {name!r}"
    return matches[0]


def _call_site_categories(graph, caller_name, callee_name):
    """Map call-site argument detail -> category for one caller/callee pair."""
    caller_id = next(
        fid for fid, info in graph.index.functions.items() if info.name == caller_name
    )
    callee_id = next(
        fid for fid, info in graph.index.functions.items() if info.name == callee_name
    )
    categories = {}
    for site in graph.call_sites:
        if site.caller_id == caller_id and site.callee_id == callee_id:
            for classification in site.arg_classifications:
                categories[classification["detail"]] = classification["category"]
    return categories


def test_issue_42_all_parameter_kinds_are_indexed_with_category():
    """Repro (issue #42): every parameter kind is indexed, with its kind."""
    code = """
def process(x, y, /, z, *args, k, **kwargs):
    return x
"""
    index, _graph = _build_index_and_graph(code)
    info = _function_info(index, "process")
    # Declaration order, with all five categories preserved (not flattened).
    assert info.parameters == ["x", "y", "z", "args", "k", "kwargs"]
    assert info.parameter_kinds == {
        "x": "positional_only",
        "y": "positional_only",
        "z": "positional_or_keyword",
        "args": "var_positional",
        "k": "keyword_only",
        "kwargs": "var_keyword",
    }
    # Positional index mapping: posonlyargs + args, in order.
    assert info.positional_parameters == ["x", "y", "z"]
    assert {"x", "y", "z", "args", "k", "kwargs"} <= info.local_variables
    assert info.param_annotations == {}
    assert info.parameter_defaults == {name: None for name in info.parameters}
    serialized = info.to_dict()
    assert serialized["parameter_kinds"] == info.parameter_kinds
    assert serialized["positional_parameters"] == ["x", "y", "z"]
    assert serialized["parameter_defaults"] == info.parameter_defaults


def test_issue_42_all_parameter_kinds_propagate_input_size():
    """Repro (issue #42): each parameter kind propagates input size to callees."""
    code = """
def helper(v):
    return v

def process(x, y, /, z, *args, k, **kwargs):
    helper(x)
    helper(y)
    helper(z)
    helper(k)
    helper(*args)
    helper(**kwargs)
    helper(1)
"""
    index, graph = _build_index_and_graph(code)
    assert _function_info(index, "process").parameters == [
        "x", "y", "z", "args", "k", "kwargs",
    ]
    # No parameter may be misclassified as a non-parameter alias (or unknown).
    assert _call_site_categories(graph, "process", "helper") == {
        "x": "SAME_INPUT_SIZE",
        "y": "SAME_INPUT_SIZE",
        "z": "SAME_INPUT_SIZE",
        "k": "SAME_INPUT_SIZE",
        "args": "SAME_INPUT_SIZE",
        "kwargs": "SAME_INPUT_SIZE",
        "1": "CONSTANT",
    }


def test_issue_42_parameter_kind_markers_are_cost_neutral(analyzer, parser):
    """Metamorphic: '/' and '*' markers must not change edges or costs."""
    plain = """
def helper(arr):
    total = 0
    for item in arr:
        total += item
    return total

def fn(a, b, c):
    helper(a)
    helper(b)
    helper(c)
"""
    marked = plain.replace("def fn(a, b, c):", "def fn(a, /, b, *, c):")
    plain_index, plain_graph = _build_index_and_graph(plain)
    marked_index, marked_graph = _build_index_and_graph(marked)
    plain_fn = _function_info(plain_index, "fn")
    marked_fn = _function_info(marked_index, "fn")
    assert plain_fn.parameters == marked_fn.parameters == ["a", "b", "c"]
    # 'c' stops being positional once it is keyword-only; that is the point
    # of the marker, so only the edge classifications and costs must match.
    assert plain_fn.positional_parameters == ["a", "b", "c"]
    assert marked_fn.positional_parameters == ["a", "b"]
    # ... while the category of each name still differs, i.e. kinds are kept.
    assert plain_fn.parameter_kinds["a"] != marked_fn.parameter_kinds["a"]
    assert plain_fn.parameter_kinds["c"] != marked_fn.parameter_kinds["c"]

    def _edges(graph):
        return sorted(
            (
                site.caller_id,
                site.callee_id,
                tuple(c["category"] for c in site.arg_classifications),
            )
            for site in graph.call_sites
        )

    assert _edges(plain_graph) == _edges(marked_graph)
    plain_tree, plain_err = parser.parse_code(plain)
    assert plain_err is None
    plain_res = analyzer.analyze(plain_tree)
    marked_tree, marked_err = parser.parse_code(marked)
    assert marked_err is None
    marked_res = analyzer.analyze(marked_tree)
    assert plain_res.time_complexity == marked_res.time_complexity == "O(n)"


def test_issue_42_parameter_kind_edge_cases():
    """Edge cases: bare '*', self/cls as positional-only, async def, defaults."""
    bare_star = """
def fn(a, *, b):
    return a
"""
    index, _graph = _build_index_and_graph(bare_star)
    info = _function_info(index, "fn")
    assert info.parameters == ["a", "b"]
    assert info.parameter_kinds == {
        "a": "positional_or_keyword",
        "b": "keyword_only",
    }
    assert info.positional_parameters == ["a"]

    methods = """
class Worker:
    def method(self, /, x):
        return x

    @classmethod
    def create(cls, /, name):
        return cls(name)
"""
    index, _graph = _build_index_and_graph(methods)
    method = _function_info(index, "method")
    assert method.parameters == ["self", "x"]
    assert method.parameter_kinds == {
        "self": "positional_only",
        "x": "positional_or_keyword",
    }
    assert method.func_type == "method"
    create = _function_info(index, "create")
    assert create.parameters == ["cls", "name"]
    assert create.parameter_kinds["cls"] == "positional_only"

    async_and_defaults = """
async def fetch(url, *args, timeout=5, **kwargs):
    return url

def with_defaults(a, b=1, /, c=2, *args, d=3, e, **kwargs):
    return a
"""
    index, _graph = _build_index_and_graph(async_and_defaults)
    fetch = _function_info(index, "fetch")
    assert fetch.is_async is True
    assert fetch.parameters == ["url", "args", "timeout", "kwargs"]
    assert fetch.parameter_kinds == {
        "url": "positional_or_keyword",
        "args": "var_positional",
        "timeout": "keyword_only",
        "kwargs": "var_keyword",
    }
    assert fetch.parameter_defaults == {
        "url": None,
        "args": None,
        "timeout": "5",
        "kwargs": None,
    }
    # defaults align to the tail of posonlyargs + args; kw_defaults align
    # one-to-one with kwonlyargs, with None where a keyword-only arg has
    # no default (e has none, even though it follows defaulted d).
    with_defaults = _function_info(index, "with_defaults")
    assert with_defaults.parameters == ["a", "b", "c", "args", "d", "e", "kwargs"]
    assert with_defaults.parameter_defaults == {
        "a": None,
        "b": "1",
        "c": "2",
        "args": None,
        "d": "3",
        "e": None,
        "kwargs": None,
    }

    annotated = """
def fn(x: int, /, *args: str, k: float, **kwargs: bool) -> None:
    return None
"""
    index, _graph = _build_index_and_graph(annotated)
    info = _function_info(index, "fn")
    assert info.parameters == ["x", "args", "k", "kwargs"]
    assert info.param_annotations == {
        "x": "int",
        "args": "str",
        "k": "float",
        "kwargs": "bool",
    }


# ==============================================================================
# TEST GROUP: ISSUE #93 - CANONICAL super().method(...) RESOLUTION
# ==============================================================================


def _func_by_qualname(index: FunctionIndex, qualname: str):
    matches = [info for info in index.functions.values() if info.qualified_name == qualname]
    assert len(matches) == 1, f"expected one function with qualified_name {qualname!r}, got {matches}"
    return matches[0]


def test_issue_93_single_inheritance_super_call_resolved_and_composed(analyzer, parser):
    """Single-inheritance Child.work -> Base.work resolves edge and composes cost."""
    code = """
class Base:
    def work(self, arr):
        total = 0
        for x in arr:
            total += x
        return total

class Child(Base):
    def work(self, arr):
        return super().work(arr)

    def repeated(self, arr: list):
        total = 0
        for _ in range(len(arr)):
            total += super().work(arr)
        return total
"""
    tree, err = parser.parse_code(code)
    assert err is None
    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)

    base_work = _func_by_qualname(index, "Base.work")
    child_work = _func_by_qualname(index, "Child.work")
    child_repeated = _func_by_qualname(index, "Child.repeated")

    assert base_work.func_id in graph.adj_list[child_work.func_id]
    assert base_work.func_id in graph.adj_list[child_repeated.func_id]
    assert graph.unresolved_calls == []
    assert not any(site.callee_name == "super" for site in graph.call_sites)

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is True
    assert res.analysis_complete is True
    assert res.analysis_status == "COMPLETE"
    by_id = {f["func_id"]: f for f in res.function_analyses}
    assert by_id[base_work.func_id]["time_complexity"] == "O(n)"
    assert by_id[child_work.func_id]["time_complexity"] == "O(n)"
    assert by_id[child_repeated.func_id]["time_complexity"] == "O(n²)"


def test_issue_93_single_inheritance_classmethod_super_resolved(analyzer, parser):
    """Canonical super().method(...) inside a @classmethod resolves to base classmethod."""
    code = """
class Base:
    @classmethod
    def build(cls, items):
        out = []
        for x in items:
            out.append(x)
        return out

class Child(Base):
    @classmethod
    def build(cls, items):
        return super().build(items)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)

    base_build = _func_by_qualname(index, "Base.build")
    child_build = _func_by_qualname(index, "Child.build")
    assert base_build.func_id in graph.adj_list[child_build.func_id]
    assert graph.unresolved_calls == []

    res = analyzer.analyze(tree)
    assert res.analysis_status == "COMPLETE"
    by_id = {f["func_id"]: f for f in res.function_analyses}
    assert by_id[child_build.func_id]["time_complexity"] == "O(n)"


def test_issue_93_multilevel_inheritance_skips_non_overriding_parent(analyzer, parser):
    """Multi-level inheritance resolves to the first ancestor defining the method."""
    code = """
class GrandParent:
    def process(self, arr):
        for x in arr:
            pass

class Parent(GrandParent):
    def other(self):
        return 1

class Child(Parent):
    def process(self, arr):
        return super().process(arr)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)

    gp_process = _func_by_qualname(index, "GrandParent.process")
    child_process = _func_by_qualname(index, "Child.process")
    assert gp_process.func_id in graph.adj_list[child_process.func_id]
    assert graph.unresolved_calls == []

    res = analyzer.analyze(tree)
    assert res.analysis_status == "COMPLETE"
    by_id = {f["func_id"]: f for f in res.function_analyses}
    assert by_id[child_process.func_id]["time_complexity"] == "O(n)"


def test_issue_93_multilevel_chained_super_calls_compose_cost(analyzer, parser):
    """Chained super() calls across 3 single-inheritance levels compose costs bottom-up."""
    code = """
class GrandParent:
    def compute(self, arr):
        total = 0
        for x in arr:
            total += x
        return total

class Parent(GrandParent):
    def compute(self, arr):
        return super().compute(arr)

class Child(Parent):
    def compute(self, arr: list):
        total = 0
        for _ in range(len(arr)):
            total += super().compute(arr)
        return total
"""
    tree, err = parser.parse_code(code)
    assert err is None
    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)

    gp = _func_by_qualname(index, "GrandParent.compute")
    parent = _func_by_qualname(index, "Parent.compute")
    child = _func_by_qualname(index, "Child.compute")

    assert parent.func_id in graph.adj_list[child.func_id]
    assert gp.func_id in graph.adj_list[parent.func_id]
    assert graph.unresolved_calls == []

    res = analyzer.analyze(tree)
    assert res.analysis_status == "COMPLETE"
    by_id = {f["func_id"]: f for f in res.function_analyses}
    assert by_id[gp.func_id]["time_complexity"] == "O(n)"
    assert by_id[parent.func_id]["time_complexity"] == "O(n)"
    assert by_id[child.func_id]["time_complexity"] == "O(n²)"


@pytest.mark.parametrize("code,expected_attr", [
    # Direct multiple inheritance
    (
        """
class A:
    def run(self):
        return 1

class B:
    def run(self):
        return 2

class Child(A, B):
    def run(self):
        return super().run()
""",
        "run",
    ),
    # Cooperative super() in a base whose subclass uses multiple inheritance
    (
        """
class Base:
    def run(self):
        return 1

class Left(Base):
    def run(self):
        return super().run()

class Right(Base):
    def run(self):
        return 2

class Child(Left, Right):
    pass
""",
        "run",
    ),
    # External / built-in base class (even when method name matches container method)
    (
        """
class CustomDict(dict):
    def get(self, key):
        return super().get(key)
""",
        "get",
    ),
    # Imported external base class
    (
        """
from external_lib import RemoteBase

class LocalChild(RemoteBase):
    def execute(self, data):
        return super().execute(data)
""",
        "execute",
    ),
    # Implicit object base / missing method
    (
        """
class Base:
    pass

class Child(Base):
    def execute(self):
        return super().missing()
""",
        "missing",
    ),
    # Dynamic base expression
    (
        """
def pick_base():
    return object

class Child(pick_base()):
    def execute(self):
        return super().execute()
""",
        "execute",
    ),
    # Conditional base class definition
    (
        """
if True:
    class Base:
        def execute(self):
            return 1

class Child(Base):
    def execute(self):
        return super().execute()
""",
        "execute",
    ),
    # Static method cannot rely on implicit zero-arg super()
    (
        """
class Base:
    @staticmethod
    def execute():
        return 1

class Child(Base):
    @staticmethod
    def execute():
        return super().execute()
""",
        "execute",
    ),
])
def test_issue_93_ambiguous_or_unprovable_super_calls_stay_unresolved(analyzer, parser, code, expected_attr):
    """Ambiguous, multiple-inheritance, external, dynamic, or missing canonical super() targets remain unresolved."""
    tree, err = parser.parse_code(code)
    assert err is None
    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)

    matching = [s for s in graph.call_sites if s.callee_name == expected_attr]
    assert len(matching) == 1
    site = matching[0]
    assert site.is_resolved is False
    assert site.unresolved_reason == f"dynamic_dispatch:{expected_attr}"
    assert site in graph.unresolved_calls
    assert not any(s.callee_name == "super" and s.unresolved_reason == "unresolved_external:super" for s in graph.call_sites)

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is False
    assert res.analysis_complete is False
    assert res.analysis_status == "PARTIAL"


def test_issue_93_shadowed_and_non_canonical_super_remain_unresolved(analyzer, parser):
    """Shadowed `super` and two-argument `super(Child, self)` never resolve as canonical super()."""
    shadowed_param_code = """
class Base:
    def execute(self):
        return 1

class Child(Base):
    def execute(self, super):
        return super().execute()
"""
    tree1, err1 = parser.parse_code(shadowed_param_code)
    assert err1 is None
    graph1 = CallGraph(FunctionIndex.from_ast(tree1))
    exec_sites1 = [s for s in graph1.call_sites if s.callee_name == "execute"]
    assert len(exec_sites1) == 1
    assert exec_sites1[0].is_resolved is False
    assert exec_sites1[0].unresolved_reason == "dynamic_dispatch:execute"

    shadowed_func_code = """
def super():
    return object()

class Base:
    def execute(self):
        return 1

class Child(Base):
    def execute(self):
        return super().execute()
"""
    tree2, err2 = parser.parse_code(shadowed_func_code)
    assert err2 is None
    index2 = FunctionIndex.from_ast(tree2)
    graph2 = CallGraph(index2)
    exec_sites2 = [s for s in graph2.call_sites if s.callee_name == "execute"]
    assert len(exec_sites2) == 1
    assert exec_sites2[0].is_resolved is False
    assert exec_sites2[0].unresolved_reason == "dynamic_dispatch:execute"
    user_super = _func_by_qualname(index2, "super")
    child_exec = _func_by_qualname(index2, "Child.execute")
    assert user_super.func_id in graph2.adj_list[child_exec.func_id]

    two_arg_code = """
class Base:
    def execute(self):
        return 1

class Child(Base):
    def execute(self):
        return super(Child, self).execute()
"""
    tree3, err3 = parser.parse_code(two_arg_code)
    assert err3 is None
    graph3 = CallGraph(FunctionIndex.from_ast(tree3))
    matching = [s for s in graph3.call_sites if s.callee_name == "execute"]
    assert len(matching) == 1
    assert matching[0].is_resolved is False
    assert matching[0].unresolved_reason == "dynamic_dispatch:execute"

    res = analyzer.analyze(tree3)
    assert res.call_graph_complete is False
    assert res.analysis_complete is False
    assert res.analysis_status == "PARTIAL"


def test_issue_93_super_call_same_method_name_not_false_recursion(analyzer, parser):
    """Child.work calling super().work must not trigger false recursion; base recursion is still tracked."""
    non_recursive_code = """
class Base:
    def work(self, arr):
        for x in arr:
            pass

class Child(Base):
    def work(self, arr):
        return super().work(arr)
"""
    tree, err = parser.parse_code(non_recursive_code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.call_graph["recursion_components"] == []
    assert all(not f["is_recursive"] for f in res.function_analyses)

    base_recursive_code = """
class Base:
    def countdown(self, n):
        if n <= 0:
            return 0
        return self.countdown(n - 1)

class Child(Base):
    def countdown(self, n):
        return super().countdown(n)
"""
    tree2, err2 = parser.parse_code(base_recursive_code)
    assert err2 is None
    index2 = FunctionIndex.from_ast(tree2)
    graph2 = CallGraph(index2)
    base_cd = _func_by_qualname(index2, "Base.countdown")
    child_cd = _func_by_qualname(index2, "Child.countdown")

    assert base_cd.func_id in graph2.adj_list[child_cd.func_id]
    assert base_cd.func_id in graph2.adj_list[base_cd.func_id]
    assert base_cd.is_recursive is True
    assert child_cd.is_recursive is False
    assert len(graph2.recursion_components) == 1
    assert graph2.recursion_components[0].functions == [base_cd.func_id]


def test_issue_93_zero_execution_and_ast_immutability(analyzer, parser):
    """Analyzing super() inheritance code must never execute code or mutate the AST."""
    code = """
class Base:
    def run(self, arr):
        raise RuntimeError("must never execute during static analysis")
        for x in arr:
            pass

class Child(Base):
    def run(self, arr):
        return super().run(arr)

Child().run([1, 2, 3])
"""
    tree, err = parser.parse_code(code)
    assert err is None
    before_dump = ast.dump(tree, include_attributes=True)

    res = analyzer.analyze(tree)
    assert res.success is True
    assert ast.dump(tree, include_attributes=True) == before_dump


def test_issue_93_custom_metaclass_on_base_or_child_stays_unresolved(analyzer, parser):
    """Custom metaclasses on either Base or Child prevent static super() resolution."""
    base_meta_code = """
class CustomMeta(type):
    pass

class Base(metaclass=CustomMeta):
    def work(self):
        return 10

class Child(Base):
    def work(self):
        return super().work()
"""
    tree1, err1 = parser.parse_code(base_meta_code)
    assert err1 is None
    graph1 = CallGraph(FunctionIndex.from_ast(tree1))
    sites1 = [s for s in graph1.call_sites if s.callee_name == "work"]
    assert len(sites1) == 1
    assert sites1[0].is_resolved is False
    assert sites1[0].unresolved_reason == "dynamic_dispatch:work"
    res1 = analyzer.analyze(tree1)
    assert res1.call_graph_complete is False
    assert res1.analysis_status == "PARTIAL"

    child_meta_code = """
class CustomMeta(type):
    pass

class Base:
    def work(self):
        return 10

class Child(Base, metaclass=CustomMeta):
    def work(self):
        return super().work()
"""
    tree2, err2 = parser.parse_code(child_meta_code)
    assert err2 is None
    graph2 = CallGraph(FunctionIndex.from_ast(tree2))
    sites2 = [s for s in graph2.call_sites if s.callee_name == "work"]
    assert len(sites2) == 1
    assert sites2[0].is_resolved is False
    assert sites2[0].unresolved_reason == "dynamic_dispatch:work"
    res2 = analyzer.analyze(tree2)
    assert res2.call_graph_complete is False
    assert res2.analysis_status == "PARTIAL"

    abc_meta_code = """
from abc import ABCMeta

class Base(metaclass=ABCMeta):
    def work(self, arr):
        for x in arr:
            pass

class Child(Base):
    def work(self, arr):
        return super().work(arr)
"""
    tree3, err3 = parser.parse_code(abc_meta_code)
    assert err3 is None
    idx3 = FunctionIndex.from_ast(tree3)
    graph3 = CallGraph(idx3)
    assert _func_by_qualname(idx3, "Base.work").func_id in graph3.adj_list[_func_by_qualname(idx3, "Child.work").func_id]
    assert graph3.unresolved_calls == []
    res3 = analyzer.analyze(tree3)
    assert res3.analysis_status == "COMPLETE"


def test_issue_93_lexical_scope_mi_does_not_taint_unrelated_same_name_class(analyzer, parser):
    """Function-local MI on same-named Helper must not block module-level Helper inheritance."""
    code = """
def factory():
    class Helper:
        pass

    class Mixin:
        pass

    class A(Helper, Mixin):
        pass

class Helper:
    def work(self, arr):
        for x in arr:
            pass

class Sub(Helper):
    def work(self, arr):
        return super().work(arr)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)

    helper_work = _func_by_qualname(index, "Helper.work")
    sub_work = _func_by_qualname(index, "Sub.work")
    assert helper_work.func_id in graph.adj_list[sub_work.func_id]
    assert graph.unresolved_calls == []

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is True
    assert res.analysis_status == "COMPLETE"
    by_id = {f["func_id"]: f for f in res.function_analyses}
    assert by_id[sub_work.func_id]["time_complexity"] == "O(n)"


@pytest.mark.parametrize("code", [
    # Reassigned module-level base class name
    """
class Base:
    def work(self):
        return 1

Base = object

class Child(Base):
    def work(self):
        return super().work()
""",
    # Tuple-unpacking rebinding of module-level base class name
    """
class Base:
    def work(self):
        return 1

Base, Extra = object, 1

class Child(Base):
    def work(self):
        return super().work()
""",
    # Deleted module-level base class name
    """
class Base:
    def work(self):
        return 1

del Base

class Child(Base):
    def work(self):
        return super().work()
""",
    # Forward-referenced module-level base class
    """
class Child(Base):
    def work(self):
        return super().work()

class Base:
    def work(self):
        return 1
""",
    # Reassigned method inside base class
    """
def replacement(self):
    return 2

class Base:
    def work(self):
        return 1
    work = replacement

class Child(Base):
    def work(self):
        return super().work()
""",
    # Nested function inside a method calling super().work()
    """
class Base:
    def work(self):
        return 1

class Child(Base):
    def work(self):
        def inner():
            return super().work()
        return inner()
""",
])
def test_issue_93_rebinding_forward_ref_and_nested_scope_super_stay_unresolved(analyzer, parser, code):
    """Rebound/deleted/forward-referenced bases, rebound methods, and nested-function super() stay unresolved."""
    tree, err = parser.parse_code(code)
    assert err is None
    graph = CallGraph(FunctionIndex.from_ast(tree))

    work_sites = [s for s in graph.call_sites if s.callee_name == "work"]
    assert len(work_sites) == 1
    assert work_sites[0].is_resolved is False
    assert work_sites[0].unresolved_reason == "dynamic_dispatch:work"
    assert work_sites[0] in graph.unresolved_calls
    assert not any(s.callee_name == "super" and s.unresolved_reason == "unresolved_external:super" for s in graph.call_sites)

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is False
    assert res.analysis_status == "PARTIAL"


def test_issue_93_nested_call_in_super_arguments_is_analyzed(analyzer, parser):
    """Nested helper calls passed as arguments to super().method(...) are resolved and composed."""
    code = """
def helper(arr):
    total = 0
    for x in arr:
        total += x
    return total

class Base:
    def work(self, val):
        return val

class Child(Base):
    def work(self, arr):
        return super().work(helper(arr))
"""
    tree, err = parser.parse_code(code)
    assert err is None
    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)

    child_work = _func_by_qualname(index, "Child.work")
    base_work = _func_by_qualname(index, "Base.work")
    helper_fn = _func_by_qualname(index, "helper")

    assert base_work.func_id in graph.adj_list[child_work.func_id]
    assert helper_fn.func_id in graph.adj_list[child_work.func_id]
    assert graph.unresolved_calls == []

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is True
    assert res.analysis_status == "COMPLETE"
    by_id = {f["func_id"]: f for f in res.function_analyses}
    assert by_id[child_work.func_id]["time_complexity"] == "O(n)"


def test_issue_93_function_local_inheritance_hierarchy_resolved(analyzer, parser):
    """Single inheritance inside a function scope resolves super().method(...) and composes cost."""
    code = """
def factory():
    class Base:
        def work(self, arr):
            for x in arr:
                pass

    class Child(Base):
        def work(self, arr):
            return super().work(arr)

    return Child
"""
    tree, err = parser.parse_code(code)
    assert err is None
    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)

    base_work = _func_by_qualname(index, "factory.Base.work")
    child_work = _func_by_qualname(index, "factory.Child.work")
    assert base_work.func_id in graph.adj_list[child_work.func_id]
    assert graph.unresolved_calls == []

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is True
    assert res.analysis_status == "COMPLETE"
    by_id = {f["func_id"]: f for f in res.function_analyses}
    assert by_id[child_work.func_id]["time_complexity"] == "O(n)"


def test_issue_93_super_property_access_does_not_emit_unresolved_super(parser):
    """Non-call `super().prop` must not emit a spurious `unresolved_external:super` call site."""
    code = """
class Base:
    @property
    def prop(self):
        return 1

class Child(Base):
    def read(self):
        return super().prop
"""
    tree, err = parser.parse_code(code)
    assert err is None
    graph = CallGraph(FunctionIndex.from_ast(tree))
    assert not any(
        s.callee_name == "super" and s.unresolved_reason == "unresolved_external:super"
        for s in graph.call_sites
    )


@pytest.mark.parametrize("method_name", ["sum", "sorted", "len", "min", "max"])
def test_issue_93_unresolved_super_matching_builtin_name_gets_no_builtin_cost(analyzer, parser, method_name):
    """Unresolved super().sum/sorted/len/min/max must stay unresolved and not receive built-in costs."""
    code = f"""
class Base:
    pass

class Child(Base):
    def run(self, values):
        return super().{method_name}(values)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    graph = CallGraph(FunctionIndex.from_ast(tree))

    matching = [s for s in graph.call_sites if s.callee_name == method_name]
    assert len(matching) == 1
    assert matching[0].is_resolved is False
    assert matching[0].unresolved_reason == f"dynamic_dispatch:{method_name}"
    assert matching[0].is_builtin is False

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is False
    assert res.cost_model_complete is False
    assert res.tight_bound == "Unknown"
    assert res.time_complexity.startswith("Unknown")
    assert res.analysis_status == "PARTIAL"
    assert len(res.function_analyses) == 1
    func_res = res.function_analyses[0]
    assert func_res["analysis_status"] == "PARTIAL"
    assert func_res["tight_bound"] == "Unknown"
    assert func_res["time_complexity"].startswith("Unknown")
    assert len(func_res["unresolved_calls"]) == 1


@pytest.mark.parametrize("builtin_name,expected_complexity", [
    ("sum", "O(n)"),
    ("sorted", "O(n log n)"),
    ("len", "O(1)"),
])
def test_issue_93_ordinary_builtin_calls_keep_normal_costs(analyzer, parser, builtin_name, expected_complexity):
    """Ordinary sum/sorted/len calls continue to receive their normal built-in cost estimates."""
    # ``values`` is annotated so len() has an established built-in receiver
    # (issue #125); the subject here is that super() resolution leaves ordinary
    # built-in calls alone, not what an unproven receiver costs.
    code = f"""
def run(values: list):
    return {builtin_name}(values)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.analysis_status == "COMPLETE"
    assert res.cost_model_complete is True
    assert res.call_graph_complete is True
    assert res.time_complexity == expected_complexity


def test_issue_93_grandparent_metaclass_and_class_kwargs_stay_unresolved(analyzer, parser):
    """Custom metaclass on GrandParent and **kwargs in class keywords keep super() unresolved."""
    grandparent_meta_code = """
class CustomMeta(type):
    pass

class GrandParent(metaclass=CustomMeta):
    pass

class Parent(GrandParent):
    def work(self):
        return 1

class Child(Parent):
    def work(self):
        return super().work()
"""
    tree1, err1 = parser.parse_code(grandparent_meta_code)
    assert err1 is None
    res1 = analyzer.analyze(tree1)
    assert res1.call_graph_complete is False
    assert res1.analysis_status == "PARTIAL"

    kwargs_class_code = """
extra_kw = {}

class Base:
    def work(self):
        return 1

class Child(Base, **extra_kw):
    def work(self):
        return super().work()
"""
    tree2, err2 = parser.parse_code(kwargs_class_code)
    assert err2 is None
    res2 = analyzer.analyze(tree2)
    assert res2.call_graph_complete is False
    assert res2.analysis_status == "PARTIAL"


def test_issue_93_transitive_mi_ancestor_stays_unresolved(analyzer, parser):
    """Transitive ancestor of a multiple-inheritance subclass keeps super() unresolved."""
    code = """
class GrandBase:
    def work(self):
        return 1

class Base(GrandBase):
    def work(self):
        return super().work()

class Left(Base):
    pass

class Right(GrandBase):
    def work(self):
        return 2

class Child(Left, Right):
    pass
"""
    tree, err = parser.parse_code(code)
    assert err is None
    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)
    base_work = _func_by_qualname(index, "Base.work")
    sites = [s for s in graph.call_sites if s.caller_id == base_work.func_id and s.callee_name == "work"]
    assert len(sites) == 1
    assert sites[0].is_resolved is False
    assert sites[0].unresolved_reason == "dynamic_dispatch:work"
    res = analyzer.analyze(tree)
    assert res.call_graph_complete is False
    assert res.analysis_status == "PARTIAL"


def test_issue_93_chained_super_property_call_analyzes_argument_calls(analyzer, parser):
    """Chained `super().prop.helper(work(arr))` resolves `work(arr)` without emitting `unresolved_external:super`."""
    code = """
def work(arr):
    for x in arr:
        pass

class Base:
    @property
    def prop(self):
        return object()

class Child(Base):
    def run(self, arr):
        return super().prop.helper(work(arr))
"""
    tree, err = parser.parse_code(code)
    assert err is None
    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)

    child_run = _func_by_qualname(index, "Child.run")
    work_fn = _func_by_qualname(index, "work")
    assert work_fn.func_id in graph.adj_list[child_run.func_id]
    assert not any(
        s.callee_name == "super" and s.unresolved_reason == "unresolved_external:super"
        for s in graph.call_sites
    )
    helper_sites = [s for s in graph.call_sites if s.callee_name == "helper"]
    assert len(helper_sites) == 1
    assert helper_sites[0].is_resolved is False
    assert helper_sites[0].unresolved_reason == "dynamic_dispatch:helper"

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is False
    assert res.analysis_status == "PARTIAL"
    assert res.known_time_complexity == "O(n)"


@pytest.mark.parametrize("binding_code", [
    # A with-target shadows the built-in super throughout the function.
    """
class Base:
    def work(self):
        return 1

class Child(Base):
    def work(self):
        with manager() as super:
            pass
        return super().work()
""",
    # An exception target also binds a function-local name.
    """
class Base:
    def work(self):
        return 1

class Child(Base):
    def work(self):
        try:
            pass
        except Exception as super:
            pass
        return super().work()
""",
])
def test_issue_93_with_and_except_bindings_shadow_super(parser, binding_code):
    tree, err = parser.parse_code(binding_code)
    assert err is None

    graph = CallGraph(FunctionIndex.from_ast(tree))
    work_sites = [s for s in graph.call_sites if s.callee_name == "work"]

    assert len(work_sites) == 1
    assert work_sites[0].is_resolved is False
    assert work_sites[0].unresolved_reason == "dynamic_dispatch:work"


@pytest.mark.parametrize("binding_code", [
    # A match capture rebinds the module-level Base name.
    """
class Base:
    def work(self):
        return 1

match value:
    case Base:
        pass

class Child(Base):
    def work(self):
        return super().work()
""",
    # A walrus assignment rebinds the module-level Base name.
    """
class Base:
    def work(self):
        return 1

(Base := object)

class Child(Base):
    def work(self):
        return super().work()
""",
])
def test_issue_93_match_and_walrus_base_rebindings_stay_unresolved(parser, binding_code):
    tree, err = parser.parse_code(binding_code)
    assert err is None

    graph = CallGraph(FunctionIndex.from_ast(tree))
    work_sites = [s for s in graph.call_sites if s.callee_name == "work"]

    assert len(work_sites) == 1
    assert work_sites[0].is_resolved is False
    assert work_sites[0].unresolved_reason == "dynamic_dispatch:work"


@pytest.mark.parametrize("binding_code", [
    # MatchStar inside sequence pattern rebinds Base
    """
class Base:
    def work(self):
        return 1

match values:
    case [first, *Base]:
        pass

class Child(Base):
    def work(self):
        return super().work()
""",
    # MatchMapping.rest rebinds Base
    """
class Base:
    def work(self):
        return 1

match mapping:
    case {"a": x, **Base}:
        pass

class Child(Base):
    def work(self):
        return super().work()
""",
    # Nested MatchClass and MatchOr captures rebind Base
    """
class Box:
    pass

class Base:
    def work(self):
        return 1

match item:
    case Box(value=Other) | [Box(Base)]:
        pass

class Child(Base):
    def work(self):
        return super().work()
""",
    # Async with and class-body walrus rebind method/super
    """
class Base:
    def work(self):
        return 1
    if cond:
        (work := replacement)

class Child(Base):
    async def work(self):
        async with mgr() as super:
            return super().work()
""",
    # Module-level ExceptHandler cleanup clobbers/deletes prior Base
    """
class Base:
    def work(self):
        return 1

try:
    risky()
except Exception as Base:
    pass

class Child(Base):
    def work(self):
        return super().work()
""",
])
def test_issue_93_nested_patterns_async_with_and_except_cleanup_stay_unresolved(parser, binding_code):
    tree, err = parser.parse_code(binding_code)
    assert err is None

    graph = CallGraph(FunctionIndex.from_ast(tree))
    work_sites = [s for s in graph.call_sites if s.callee_name == "work"]

    assert len(work_sites) == 1
    assert work_sites[0].is_resolved is False
    assert work_sites[0].unresolved_reason == "dynamic_dispatch:work"


def test_issue_93_match_value_and_comprehension_target_do_not_rebind_super_or_base(analyzer, parser):
    """MatchValue dotted attribute and comprehension loop variables must not falsely block super()."""
    code = """
class Holder:
    Base = 42

class Base:
    def work(self, arr):
        for x in arr:
            pass

match value:
    case Holder.Base:
        pass

def unrelated(items):
    return [super for super in items]

class Child(Base):
    def work(self, arr):
        return super().work(arr)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)

    base_work = _func_by_qualname(index, "Base.work")
    child_work = _func_by_qualname(index, "Child.work")
    assert base_work.func_id in graph.adj_list[child_work.func_id]
    assert graph.unresolved_calls == []

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is True
    assert res.analysis_status == "COMPLETE"


@pytest.mark.parametrize("code", [
    # Arbitrary decorator on child/owner class
    """
def cls_dec(cls):
    return cls

class Base:
    def work(self):
        return 1

@cls_dec
class Child(Base):
    def work(self):
        return super().work()
""",
    # Arbitrary decorator on base/target class
    """
def cls_dec(cls):
    return cls

@cls_dec
class Base:
    def work(self):
        return 1

class Child(Base):
    def work(self):
        return super().work()
""",
    # Arbitrary decorator on grandparent ancestor class
    """
def cls_dec(cls):
    return cls

@cls_dec
class GrandParent:
    pass

class Parent(GrandParent):
    def work(self):
        return 1

class Child(Parent):
    def work(self):
        return super().work()
""",
    # Local/unimported @dataclass is untrusted as a class decorator
    """
def dataclass(cls):
    return cls

@dataclass
class Base:
    def work(self):
        return 1

class Child(Base):
    def work(self):
        return super().work()
""",
    # Arbitrary decorator on the target method in Base
    """
def method_dec(fn):
    return fn

class Base:
    @method_dec
    def work(self):
        return 1

class Child(Base):
    def work(self):
        return super().work()
""",
])
def test_issue_93_arbitrary_class_or_target_method_decorators_stay_unresolved(analyzer, parser, code):
    """Arbitrary decorators on owner class, ancestor classes, or target methods prevent speculative super() edges."""
    tree, err = parser.parse_code(code)
    assert err is None

    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)
    work_sites = [s for s in graph.call_sites if s.callee_name == "work"]
    assert len(work_sites) == 1
    assert work_sites[0].is_resolved is False
    assert work_sites[0].unresolved_reason == "dynamic_dispatch:work"
    assert work_sites[0] in graph.unresolved_calls

    base_work = _func_by_qualname(index, "Base.work") if "class Base:" in code else _func_by_qualname(index, "Parent.work")
    child_work = _func_by_qualname(index, "Child.work")
    assert base_work.func_id not in graph.adj_list.get(child_work.func_id, set())

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is False
    assert res.analysis_status == "PARTIAL"


@pytest.mark.parametrize("code", [
    # Trusted standard-library class decorator on Base and Child
    """
from dataclasses import dataclass

@dataclass
class Base:
    def work(self, arr):
        for x in arr:
            pass

@dataclass
class Child(Base):
    def work(self, arr):
        return super().work(arr)
""",
    # Trusted method decorator (@functools.lru_cache) on target method
    """
from functools import lru_cache

class Base:
    @lru_cache(maxsize=16)
    def work(self, arr):
        for x in arr:
            pass

class Child(Base):
    def work(self, arr):
        return super().work(arr)
""",
    # Trusted @staticmethod on target method invoked from normal method
    """
class Base:
    @staticmethod
    def work(arr):
        for x in arr:
            pass

class Child(Base):
    def work(self, arr):
        return super().work(arr)
""",
])
def test_issue_93_trusted_class_and_target_method_decorators_resolve_super(analyzer, parser, code):
    """Verified standard-library class and target-method decorators remain compatible with super() resolution."""
    tree, err = parser.parse_code(code)
    assert err is None

    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)
    base_work = _func_by_qualname(index, "Base.work")
    child_work = _func_by_qualname(index, "Child.work")

    assert base_work.func_id in graph.adj_list[child_work.func_id]
    assert graph.unresolved_calls == []

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is True
    assert res.analysis_status == "COMPLETE"


@pytest.mark.parametrize("code", [
    # 1. Class-level `import another_module as work` overwrites previously defined method
    """
class Base:
    def work(self):
        return 1

    import another_module as work

class Child(Base):
    def work(self):
        return super().work()
""",
    # Class-level `import work.submodule` binds `work` in the class namespace
    """
class Base:
    def work(self):
        return 1

    import work.submodule

class Child(Base):
    def work(self):
        return super().work()
""",
    # 2. Class-level `from another_module import work` overwrites previously defined method
    """
class Base:
    def work(self):
        return 1

    from another_module import work

class Child(Base):
    def work(self):
        return super().work()
""",
    # Class-level `from another_module import helper as work` overwrites previously defined method
    """
class Base:
    def work(self):
        return 1

    from another_module import helper as work

class Child(Base):
    def work(self):
        return super().work()
""",
])
def test_issue_93_class_level_imports_overwrite_method_and_stay_unresolved(analyzer, parser, code):
    """Class-namespace import and from-import bindings overwrite earlier methods for super() resolution."""
    tree, err = parser.parse_code(code)
    assert err is None

    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)
    work_sites = [s for s in graph.call_sites if s.callee_name == "work"]
    assert len(work_sites) == 1
    assert work_sites[0].is_resolved is False
    assert work_sites[0].unresolved_reason == "dynamic_dispatch:work"
    assert work_sites[0] in graph.unresolved_calls

    base_work = _func_by_qualname(index, "Base.work")
    child_work = _func_by_qualname(index, "Child.work")
    assert base_work.func_id not in graph.adj_list.get(child_work.func_id, set())

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is False
    assert res.analysis_status == "PARTIAL"


@pytest.mark.parametrize("code", [
    # 3. Explicit module-level import alias shadows base-class name
    """
class Base:
    def work(self):
        return 1

import another_module as Base

class Child(Base):
    def work(self):
        return super().work()
""",
    # Module-level from-import alias shadows base-class name
    """
class Base:
    def work(self):
        return 1

from another_module import OtherBase as Base

class Child(Base):
    def work(self):
        return super().work()
""",
    # Module-level relative from-import shadows base-class name
    """
class Base:
    def work(self):
        return 1

from . import Base

class Child(Base):
    def work(self):
        return super().work()
""",
    # Module-level import alias shadows built-in super
    """
import another_module as super

class Base:
    def work(self):
        return 1

class Child(Base):
    def work(self):
        return super().work()
""",
    # Module-level relative from-import shadows built-in super
    """
from . import super

class Base:
    def work(self):
        return 1

class Child(Base):
    def work(self):
        return super().work()
""",
])
def test_issue_93_module_level_import_aliases_shadow_base_or_super(analyzer, parser, code):
    """Explicit module-level imports and aliases can shadow Base or super and keep super() unresolved."""
    tree, err = parser.parse_code(code)
    assert err is None

    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)
    work_sites = [s for s in graph.call_sites if s.callee_name == "work"]
    assert len(work_sites) == 1
    assert work_sites[0].is_resolved is False
    assert work_sites[0].unresolved_reason == "dynamic_dispatch:work"
    assert work_sites[0] in graph.unresolved_calls

    base_work = _func_by_qualname(index, "Base.work")
    child_work = _func_by_qualname(index, "Child.work")
    assert base_work.func_id not in graph.adj_list.get(child_work.func_id, set())

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is False
    assert res.analysis_status == "PARTIAL"


@pytest.mark.parametrize("code", [
    # 4. Wildcard import conservatively prevents unsafe canonical super() resolution (even for function-local classes)
    """
from custom_module import *

def factory():
    class Base:
        def work(self):
            return 1

    class Child(Base):
        def work(self):
            return super().work()

    return Child
""",
    # 5. Wildcard import conservatively prevents unsafe module-level base-class and super() resolution
    """
from custom_module import *

class Base:
    def work(self):
        return 1

class Child(Base):
    def work(self):
        return super().work()
""",
    # Conditional wildcard import at module level also creates uncertainty
    """
if FLAG:
    from custom_module import *

class Base:
    def work(self):
        return 1

class Child(Base):
    def work(self):
        return super().work()
""",
    # Module-level wildcard import inside try/except conservatively prevents unsafe resolution
    """
try:
    from custom_module import *
except ImportError:
    pass

class Base:
    def work(self):
        return 1

class Child(Base):
    def work(self):
        return super().work()
""",
    # Module-level wildcard import prevents trusting module-level decorators, Base, and super()
    """
from dataclasses import dataclass
from custom_module import *

@dataclass
class Base:
    def work(self):
        return 1

class Child(Base):
    def work(self):
        return super().work()
""",
])
def test_issue_93_wildcard_imports_conservatively_block_super_and_base_resolution(analyzer, parser, code):
    """Wildcard imports introduce namespace uncertainty so canonical super() and base resolution stay unresolved."""
    tree, err = parser.parse_code(code)
    assert err is None

    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)
    work_sites = [s for s in graph.call_sites if s.callee_name == "work"]
    assert len(work_sites) == 1
    assert work_sites[0].is_resolved is False
    assert work_sites[0].unresolved_reason == "dynamic_dispatch:work"
    assert work_sites[0] in graph.unresolved_calls

    base_work = next(f for f in index.functions.values() if f.qualified_name.endswith("Base.work"))
    child_work = next(f for f in index.functions.values() if f.qualified_name.endswith("Child.work"))
    assert base_work.func_id not in graph.adj_list.get(child_work.func_id, set())

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is False
    assert res.analysis_status == "PARTIAL"


def test_issue_93_nested_function_imports_and_unrelated_imports_do_not_block_super(analyzer, parser):
    """Imports inside nested functions or unrelated class imports must not falsely block canonical super().work()."""
    code = """
import package.module

def unrelated():
    import another_module as Base
    from another_module import super
    return Base, super

class Base:
    import another_module

    def work(self, arr):
        for x in arr:
            pass

    def helper(self):
        import another_module as work
        return work

class Child(Base):
    def work(self, arr):
        return super().work(arr)
"""
    tree, err = parser.parse_code(code)
    assert err is None

    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)
    base_work = _func_by_qualname(index, "Base.work")
    child_work = _func_by_qualname(index, "Child.work")

    assert base_work.func_id in graph.adj_list[child_work.func_id]
    assert graph.unresolved_calls == []

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is True
    assert res.analysis_status == "COMPLETE"
    by_id = {f["func_id"]: f for f in res.function_analyses}
    assert by_id[child_work.func_id]["time_complexity"] == "O(n)"


def test_issue_93_wildcard_import_does_not_bind_star_or_block_unrelated_direct_calls(analyzer, parser):
    """Wildcard imports must not bind '*' as a name or break unrelated local function call resolution."""
    code = """
from custom_module import *

def helper(arr):
    for x in arr:
        pass

def main(arr):
    return helper(arr)
"""
    tree, err = parser.parse_code(code)
    assert err is None

    index = FunctionIndex.from_ast(tree)
    assert "*" not in index.name_origins
    assert "*" not in index._module_rebound_names

    graph = CallGraph(index)
    helper_fn = _func_by_qualname(index, "helper")
    main_fn = _func_by_qualname(index, "main")
    assert helper_fn.func_id in graph.adj_list[main_fn.func_id]
    assert graph.unresolved_calls == []

    res = analyzer.analyze(tree)
    assert res.call_graph_complete is True
    assert res.analysis_status == "COMPLETE"


@pytest.mark.parametrize(("expression", "consumption", "expected"), [
    ("enumerate(values(n))", "deferred", "O(1)"),
    ("zip(values(n), range(n))", "deferred", "O(1)"),
    ("iter(values(n))", "deferred", "O(1)"),
    ("next(values(n))", "one", "O(1)"),
    ("next(iter(values(n)))", "one", "O(1)"),
    ("list(enumerate(values(n)))", "full", "O(n)"),
    ("(x for x in values(n))", "deferred", "O(1)"),
    ("[x for x in values(n)]", "full", "O(n)"),
    ("any(x for x in values(n))", "full", "O(n)"),
    ("sorted(values(n))", "full", "O(n log n)"),
] + [(f"{name}(values(n))", "full", "O(n)") for name in (
    "list", "set", "tuple", "sum", "min", "max", "all", "any"
)])
def test_generator_consumer_cost(analyzer, expression, consumption, expected):
    tree = ast.parse(f"""
def values(n):
    for i in range(n):
        yield i

def run(n):
    return {expression}
""")
    result = analyzer.analyze(tree)
    run = next(item for item in result.function_analyses if item["name"] == "run")
    assert run["time_complexity"] == expected
    site = next(site for site in result.call_graph["call_sites"] if site["callee_name"] == "values")
    assert site["generator_consumption"] == consumption
    assert site["is_consumed_generator"] == (consumption in ("one", "full"))


def test_next_with_unproven_cost_before_first_yield_is_partial(analyzer):
    result = analyzer.analyze(ast.parse("""
def values(n):
    for i in range(n):
        if i == n - 1:
            yield i

def run(n):
    return next(values(n))
"""))
    run = next(item for item in result.function_analyses if item["name"] == "run")
    assert run["time_complexity"].startswith("Unknown")
    assert run["analysis_status"] == "PARTIAL"
    assert any("before the first yield" in item["reason"] for item in run["unresolved_costs"])


def test_shadowed_consumer_is_not_assumed_to_drain_generator(analyzer):
    result = analyzer.analyze(ast.parse("""
def values(n):
    for i in range(n):
        yield i

def run(n, list):
    return list(values(n))
"""))
    site = next(site for site in result.call_graph["call_sites"] if site["callee_name"] == "values")
    assert site["generator_consumption"] == "unknown"
    assert site["is_consumed_generator"] is False


def test_lazy_generator_expression_defers_element_calls(analyzer):
    result = analyzer.analyze(ast.parse("""
def expensive(n):
    for i in range(n):
        pass
    return n

def run(n):
    return (expensive(n) for _ in range(n))
"""))
    run = next(item for item in result.function_analyses if item["name"] == "run")
    assert run["time_complexity"] == "O(1)"
