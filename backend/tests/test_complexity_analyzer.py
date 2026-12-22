from pathlib import Path
import re
import pytest
from app.analyzers.ast_parser import SafeASTParser
from app.analyzers.complexity_analyzer import ComplexityAnalyzer


@pytest.fixture
def analyzer():
    return ComplexityAnalyzer()


@pytest.fixture
def parser():
    return SafeASTParser()


def test_constant_time(analyzer, parser):
    code = """
def add(a, b):
    result = a + b
    return result
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(1)"
    assert res.space_complexity == "O(1)"
    assert res.confidence == "HIGH"


def test_single_loop_linear(analyzer, parser):
    code = """
def sum_array(arr):
    total = 0
    for x in arr:
        total += x
    return total
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n)"
    assert res.space_complexity == "O(1)"
    assert res.confidence == "HIGH"


def test_nested_loops_quadratic(analyzer, parser):
    code = """
def find_pairs(arr: list[int]):
    n = len(arr)
    for i in range(n):
        for j in range(i + 1, n):
            print(arr[i], arr[j])
    return True
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    # ``arr`` is annotated, so len() has an established built-in receiver and
    # the quadratic nest is reported as a complete result (issue #125). On an
    # unannotated parameter the receiver would be unproven and the same bound
    # would be reported as ``known_time_complexity`` with the total open.
    assert res.time_complexity == "O(n²)"
    assert res.known_time_complexity == "O(n²)"
    assert res.confidence == "HIGH"
    assert res.analysis_status == "COMPLETE"


def test_triple_nested_loops_cubic(analyzer, parser):
    code = """
def matrix_mult(n):
    for i in range(n):
        for j in range(n):
            for k in range(n):
                c = i + j + k
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n³)"


def test_sequential_independent_loops(analyzer, parser):
    code = """
def process_data(n):
    for i in range(n):
        print(i)
    for j in range(n):
        print(j)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    # Sequential loops sum to max: O(n) + O(n) = O(n), NOT O(n²)
    assert res.time_complexity == "O(n)"


def test_halving_while_loop_logarithmic(analyzer, parser):
    code = """
def halve(n):
    count = 0
    while n > 1:
        n = n // 2
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(log n)"


def test_binary_search(analyzer, parser):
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
    # The halving loop is proven; len(arr) on an unannotated parameter is not
    # (issue #125), so the logarithmic bound is reported as the known cost.
    assert res.known_time_complexity == "O(log n)"
    assert res.time_complexity.startswith("Unknown")
    assert res.analysis_status == "PARTIAL"
    assert res.space_complexity == "O(1)"


def test_linear_recursion(analyzer, parser):
    code = """
def factorial(n):
    if n <= 1:
        return 1
    return n * factorial(n - 1)
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n)"
    assert res.space_complexity == "O(n)"
    assert res.statistics.recursion_detected is True


def test_exponential_recursion(analyzer, parser):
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
    assert res.space_complexity == "O(n)"


def test_linear_space_allocation(analyzer, parser):
    code = """
def create_buffer(n):
    arr = [0] * n
    return arr
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.space_complexity == "O(n)"


def test_matrix_space_allocation(analyzer, parser):
    code = """
def create_grid(n):
    matrix = [[0] * n for _ in range(n)]
    return matrix
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.space_complexity == "O(n²)"


def test_polynomial_square_range(analyzer, parser):
    """range(n * n) -> O(n²)"""
    code = """
def run(n):
    count = 0
    for _ in range(n * n):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n²)"
    assert res.confidence == "HIGH"


def test_multivariate_product_range(analyzer, parser):
    """range(n * m) -> O(n*m)"""
    code = """
def run(n, m):
    count = 0
    for _ in range(n * m):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n*m)"
    assert res.confidence == "HIGH"


def test_polynomial_cube_range(analyzer, parser):
    """range(n ** 3) -> O(n³)"""
    code = """
def run(n):
    count = 0
    for _ in range(n ** 3):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n³)"
    assert res.confidence == "HIGH"


def test_zero_exponent_range_guard(analyzer, parser):
    """range(n ** 0) -> O(1) (n^0 = 1, constant bound)"""
    code = """
def run(n):
    count = 0
    for _ in range(n ** 0):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(1)"


def test_multi_variable_sum_range_guard(analyzer, parser):
    """range(n + m) -> O(n+m) (existing supported behavior)"""
    code = """
def run(n, m):
    count = 0
    for _ in range(n + m):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n+m)"


def test_constant_range_guard(analyzer, parser):
    """range(5) -> O(1) (existing supported behavior)"""
    code = """
def run():
    count = 0
    for _ in range(5):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(1)"


def test_unsupported_variable_exponent_same_var(analyzer, parser):
    """range(n ** n) -> Unknown (variable exponent, not classifiable)"""
    code = """
def run(n):
    count = 0
    for _ in range(n ** n):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_unsupported_variable_exponent_two_vars(analyzer, parser):
    """range(n ** m) -> Unknown (variable exponent, not classifiable)"""
    code = """
def run(n, m):
    count = 0
    for _ in range(n ** m):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_unsupported_exponential_range(analyzer, parser):
    """range(2 ** n) -> Unknown (exponential range)"""
    code = """
def run(n):
    count = 0
    for _ in range(2 ** n):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_unsupported_division_range(analyzer, parser):
    """range(n / n) -> Unknown (division range)"""
    code = """
def run(n):
    count = 0
    for _ in range(n / n):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_nested_polynomial_subtraction_range(analyzer, parser):
    """range(n * n - n) -> O(n²) (nested polynomial subtraction keeps quadratic growth)"""
    code = """
def run(n):
    count = 0
    for _ in range(n * n - n):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n²)"
    assert res.confidence == "HIGH"


def test_nested_polynomial_sum_range(analyzer, parser):
    """range(n * n + n) -> O(n²) (multiplication's growth must be preserved)"""
    code = """
def run(n):
    count = 0
    for _ in range(n * n + n):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n²)"
    assert res.confidence == "HIGH"


def test_unsupported_subtraction_two_symbols_range(analyzer, parser):
    """range(n - m) -> Unknown (subtraction of two symbols is not classifiable)"""
    code = """
def run(n, m):
    count = 0
    for _ in range(n - m):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_unsupported_modulo_range(analyzer, parser):
    """range(n % m) -> Unknown (modulo is unsupported)"""
    code = """
def run(n, m):
    count = 0
    for _ in range(n % m):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_unsupported_bitshift_range(analyzer, parser):
    """range(n << 1) -> Unknown (bit-shift is unsupported)"""
    code = """
def run(n):
    count = 0
    for _ in range(n << 1):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_linear_subtraction_constant_guard(analyzer, parser):
    """range(n - 1) -> O(n) (constant subtraction stays linear)"""
    code = """
def run(n):
    count = 0
    for _ in range(n - 1):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n)"


def test_linear_len_call_arithmetic_guard(analyzer, parser):
    """range(len(a) + 1) -> O(n) (len() call inside arithmetic stays linear)"""
    code = """
def run(a):
    count = 0
    for _ in range(len(a) + 1):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    # The arithmetic guard still derives a linear bound from range(len(a) + 1);
    # len(a) on an unannotated parameter has an unproven receiver (issue #125),
    # so that bound is reported as the known cost and the total stays open.
    assert res.known_time_complexity == "O(n)"
    assert res.time_complexity.startswith("Unknown")
    assert res.analysis_status == "PARTIAL"


def test_constant_multiplier_guard(analyzer, parser):
    """range(2 * n) -> O(n) (constant multiplier stays linear)"""
    code = """
def run(n):
    count = 0
    for _ in range(2 * n):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n)"


def test_polynomial_cancellation_leaves_linear_range(analyzer, parser):
    """range(n * n + n - n * n) -> O(n) (quadratic terms cancel, remainder is linear)"""
    code = """
def run(n):
    count = 0
    for _ in range(n * n + n - n * n):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(n)"


def test_polynomial_exact_cancellation_constant_range(analyzer, parser):
    """range(n * n - n * n) -> O(1) (exact cancellation leaves a constant bound)"""
    code = """
def run(n):
    count = 0
    for _ in range(n * n - n * n):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity == "O(1)"


def test_unsupported_defined_call_in_range_arithmetic(analyzer, parser):
    """range(foo(n) + 1) -> Unknown (call growth is not proven linear)"""
    code = """
def foo(n):
    return n

def run(n):
    count = 0
    for _ in range(foo(n) + 1):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_unsupported_defined_call_multiplier_range(analyzer, parser):
    """range(foo(n) * 2) -> Unknown (call growth is not proven linear)"""
    code = """
def foo(n):
    return n

def run(n):
    count = 0
    for _ in range(foo(n) * 2):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_unsupported_float_multiplier_range(analyzer, parser):
    """range(n * 2.0) -> Unknown (float bound is rejected by range())"""
    code = """
def run(n):
    count = 0
    for _ in range(n * 2.0):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_unsupported_float_exponent_range(analyzer, parser):
    """range(n ** 2.0) -> Unknown (float exponent is rejected by range())"""
    code = """
def run(n):
    count = 0
    for _ in range(n ** 2.0):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_unsupported_float_constant_term_range(analyzer, parser):
    """range(n + 1.5) -> Unknown (float constant term is rejected by range())"""
    code = """
def run(n):
    count = 0
    for _ in range(n + 1.5):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_unsupported_module_shadowed_len_range(analyzer, parser):
    """range(len(a) + 1) with a module-level def len -> Unknown (not the builtin)"""
    code = """
def len(a):
    return 999

def run(a):
    count = 0
    for _ in range(len(a) + 1):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_unsupported_parameter_shadowed_len_range(analyzer, parser):
    """range(len(a) + 1) with len as a parameter -> Unknown (not the builtin)"""
    code = """
def run(len, a):
    count = 0
    for _ in range(len(a) + 1):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_unsupported_assigned_len_range(analyzer, parser):
    """range(len(a) + 1) with len rebound locally -> Unknown (not the builtin)"""
    code = """
def run(a):
    len = lambda x: 0
    count = 0
    for _ in range(len(a) + 1):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_unsupported_nested_shadowed_len_range(analyzer, parser):
    """range(len(a) + 1) with a nested def len -> Unknown (not the builtin)"""
    code = """
def run(a):
    def len(x):
        return 0
    count = 0
    for _ in range(len(a) + 1):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_unsupported_shadowed_len_bare_bound_range(analyzer, parser):
    """range(len(a)) with a module-level def len -> Unknown (not the builtin)"""
    code = """
def len(a):
    return 999

def run(a):
    count = 0
    for _ in range(len(a)):
        count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_unsupported_closure_shadowed_len_range(parser):
    """range(len(a) + 1) with len rebound in the enclosing scope -> Unknown bound"""
    from app.analyzers.loop_analyzer import LoopAnalyzer

    code = """
def outer():
    len = lambda a: 0
    def inner(a):
        count = 0
        for _ in range(len(a) + 1):
            count += 1
        return count
    return inner
"""
    tree, err = parser.parse_code(code)
    assert err is None
    loops = LoopAnalyzer().analyze(tree)
    assert loops
    assert loops[0].bound_symbol == "unknown"
    assert loops[0].complexity_class == "Unknown"


def test_nested_float_dependent_bound_unknown_range(analyzer, parser):
    """Outer linear loop with an inner float bound -> Unknown overall"""
    code = """
def run(n):
    count = 0
    for i in range(n):
        for _ in range(i * 2.0):
            count += 1
    return count
"""
    tree, err = parser.parse_code(code)
    assert err is None
    res = analyzer.analyze(tree)
    assert res.time_complexity.startswith("Unknown")


def test_syntax_error_handling(parser):
    invalid_code = "def broken_func(:\n    return 42"
    tree, err = parser.parse_code(invalid_code)
    assert tree is None
    assert err is not None
    assert err.line == 1
    assert "syntax" in err.message.lower() or "expected" in err.message.lower()


def test_preparse_bracket_nesting_threshold_boundaries(parser, monkeypatch):
    from app.core.config import settings

    limit = settings.MAX_BRACKET_NESTING

    # limit - 1 and exactly limit should parse successfully
    for depth in (limit - 1, limit):
        # Keep AST depth within MAX_AST_DEPTH using shallow tuple/call mix? Note: 128 nested
        # parens around a literal is only AST depth ~130 (< 200 MAX_AST_DEPTH).
        code = "x = " + ("(" * depth) + "1" + (")" * depth)
        tree, err = parser.parse_code(code)
        assert err is None, f"Expected depth {depth} to succeed, got {err}"
        assert tree is not None

    # limit + 1 must be rejected BEFORE ast.parse() is ever called
    called = False

    def fail_if_called(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("ast.parse should not be called when pre-parse nesting fails")

    import ast as _ast
    monkeypatch.setattr(_ast, "parse", fail_if_called)

    over_code = "x = " + ("(" * (limit + 1)) + "1" + (")" * (limit + 1))
    tree, err = parser.parse_code(over_code)
    assert tree is None
    assert err is not None
    assert called is False
    assert "bracket nesting depth" in err.message.lower()


def test_preparse_nesting_ignores_strings_and_comments(parser):
    from app.core.config import settings

    excess = settings.MAX_BRACKET_NESTING + 40
    brackets = "(" * excess + ")" * excess
    code = (
        f"s1 = '{brackets}'\n"
        f's2 = "{brackets}"\n'
        f's3 = """\n{brackets}\n"""\n'
        f"# comment with many brackets: {brackets}\n"
        "def ok(x):\n"
        "    return [\n"
        "        x + 1,\n"
        "        (x * 2),\n"
        "    ]\n"
    )
    tree, err = parser.parse_code(code)
    assert err is None
    assert tree is not None


def test_preparse_nesting_unmatched_and_malformed_inputs(parser):
    from app.core.config import settings

    for bad_code in [
        "x = (\n    1 + 2\n",
        's = """unclosed string\n' + "(" * (settings.MAX_BRACKET_NESTING + 5),
        "x = ([)]\n",
    ]:
        tree, err = parser.parse_code(bad_code)
        assert tree is None
        assert err is not None


def test_preparse_nesting_detects_excessive_fstring_expression_nesting(parser, monkeypatch):
    from app.core.config import settings
    import ast as _ast

    limit = settings.MAX_BRACKET_NESTING

    # Literal braces inside an f-string ({{...}}) and plain strings must remain allowed
    safe_fstring = 'msg = f"{{' + ("(" * (limit + 20)) + (")" * (limit + 20)) + '}}"'
    tree, err = parser.parse_code(safe_fstring)
    assert err is None
    assert tree is not None

    # Excessive nesting inside an f-string replacement expression must be rejected before ast.parse()
    called = False

    def fail_if_called(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("ast.parse should not be called for over-nested f-string expression")

    monkeypatch.setattr(_ast, "parse", fail_if_called)

    over_fstring = 'msg = f"{' + ("(" * limit) + "1" + (")" * limit) + '}"'
    tree, err = parser.parse_code(over_fstring)
    assert tree is None
    assert err is not None
    assert called is False
    assert "bracket nesting depth" in err.message.lower()


def test_preparse_nesting_ignores_fstring_format_spec_brackets(parser):
    from app.core.config import settings

    limit = settings.MAX_BRACKET_NESTING
    # Format specifications after top-level ':' are literal text, not Python expressions
    fmt_fstring = (
        "value = 42\n"
        'msg = f"{value:' + ("(" * (limit + 20)) + (")" * (limit + 20)) + '}"\n'
        'conv = f"{(value + 1)!r:' + ("(" * (limit + 20)) + (")" * (limit + 20)) + '}"\n'
    )
    tree, err = parser.parse_code(fmt_fstring)
    assert err is None
    assert tree is not None

    # Dynamic nested replacement expression inside a format spec must still be checked
    nested_over = 'value = 42\nmsg = f"{value:{' + ("(" * limit) + "1" + (")" * limit) + '}}"'
    tree, err = parser.parse_code(nested_over)
    assert tree is None
    assert err is not None
    assert "bracket nesting depth" in err.message.lower()

@pytest.mark.parametrize(
    ("complexity", "expected"),
    [
        ("O(1)", "O(1)"),
        ("O(log n)", "O(log n)"),
        ("O(n)", "O(n)"),
        ("O(n log n)", "O(n log n)"),
        ("O(n^2)", "O(n²)"),
        ("O(n^3)", "O(n³)"),
        ("O(2^n)", "O(2^n)"),
        ("O(3^n)", "O(3^n)"),
        ("O(n!)", "O(n!)"),
        ("O(n^4)", "UNAVAILABLE"),
        ("O(5^n)", "UNAVAILABLE"),
        ("O(n*m)", "UNAVAILABLE"),
        ("O(n²*m)", "UNAVAILABLE"),
        ("Unknown", "UNAVAILABLE"),
        ("Unsupported / Cannot Determine", "UNAVAILABLE"),
    ],
)
def test_graph_active_complexity_classification(analyzer, complexity, expected):
    graph = analyzer._generate_graph_data(complexity)
    assert graph.active_complexity == expected
    assert len(graph.growth_points) == 7

def test_growth_point_keys_match_frontend_curve_configs(analyzer):
    repo_root = Path(__file__).resolve().parents[2]
    frontend_path = repo_root / "frontend" / "components" / "ComplexityChart.tsx"
    frontend_source = frontend_path.read_text(encoding="utf-8")

    match = re.search(
        r"const curveConfigs\s*:.*?=\s*\{(.*?)\n\s*\};",
        frontend_source,
        re.DOTALL,
    )
    assert match is not None, "Could not locate frontend curveConfigs"

    frontend_keys = set(
        re.findall(r'^\s*"([^"]+)"\s*:', match.group(1), re.MULTILINE)
    )

    graph = analyzer._generate_graph_data("O(n^2)")
    backend_keys = set(graph.growth_points[0]) - {"n"}

    assert backend_keys == frontend_keys
    assert graph.active_complexity == "O(n²)"
    assert graph.active_complexity in frontend_keys
