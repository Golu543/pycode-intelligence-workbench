"""Regression tests: operation scans respect deferred function bodies (issue #37).

OperationAnalyzer used whole-subtree ``ast.walk()`` traversals, so sorting,
allocation, copy and loop diagnostics inside a nested function body were
charged to the enclosing function (and, for the module, every function body
in the file was charged to ``<module>``). A nested body only runs when the
function is called, so its cost must reach the caller only through the
resolved call graph.
"""

import ast
import sys
import textwrap

import pytest

from app.analyzers.complexity_analyzer import ComplexityAnalyzer
from app.analyzers.call_graph import CallGraph
from app.analyzers.function_index import FunctionIndex, annotations_evaluated_eagerly, iter_execution_nodes
from app.analyzers.operation_analyzer import OperationAnalyzer


# Annotation tests that go through the full analyzer use the running
# interpreter's semantics; Python 3.14+ evaluates annotations lazily (PEP 649).
eager_host = pytest.mark.skipif(
    sys.version_info >= (3, 14), reason="annotations are lazy on Python 3.14+ (PEP 649)"
)


def _tree(source: str) -> ast.Module:
    return ast.parse(textwrap.dedent(source))


def _func(tree: ast.AST, name: str):
    return next(n for n in ast.walk(tree)
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)


def _analyses(source: str):
    result = ComplexityAnalyzer().analyze(_tree(source))
    return result, {fa["name"]: fa for fa in result.function_analyses}


def _op_names(report):
    return [op["name"] for op in report.operations]


# ------------------------------------------------------------------------------
# The issue's reproduction
# ------------------------------------------------------------------------------

UNUSED = """
def outer(values):
    def unused_helper():
        return sorted(values)
    return len(values)

outer([3, 1, 2])
"""

CALLED = """
def outer(values):
    def helper():
        return sorted(values)
    return helper()

outer([3, 1, 2])
"""


def test_unused_nested_helper_does_not_charge_outer_or_module():
    result, fa = _analyses(UNUSED)
    # ``outer`` does no work of its own beyond ``len(values)``, whose receiver
    # is an unannotated parameter and therefore unproven (issue #125): the
    # known contribution stays constant and the total is left unresolved.
    assert fa["outer"]["known_time_complexity"] == "O(1)"
    assert fa["outer"]["time_complexity"].startswith("Unknown")
    assert not any("Sorting" in p for p in fa["outer"]["patterns"])
    assert result.analysis_scope == "module"
    assert result.known_time_complexity == "O(1)"
    assert result.time_complexity.startswith("Unknown")
    assert not any("Sorting" in p for p in result.detected_patterns)
    # The helper is still analysed as its own, fully resolved scope.
    assert fa["unused_helper"]["analysis_status"] == "COMPLETE"
    # The helper itself is still analysed as its own scope.
    assert fa["unused_helper"]["time_complexity"] == "O(n log n)"


def test_called_nested_helper_is_composed_through_the_call_graph():
    result, fa = _analyses(CALLED)
    assert fa["outer"]["time_complexity"] == "O(n log n)"
    assert "Sequential call to 'helper' (O(n log n))" in fa["outer"]["patterns"]
    # outer's own body does no sorting: the cost arrives via the call only.
    assert "Sorting operation (O(n log n))" not in fa["outer"]["patterns"]
    assert result.time_complexity == "O(n log n)"
    assert result.detected_patterns == ["Sequential call to 'outer' (O(n log n))"]


def test_issue_reproduction_via_analyze_endpoint():
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as client:
        unused = client.post("/api/analyze", json={"title": "Issue 37 unused", "code": UNUSED}).json()
        called = client.post("/api/analyze", json={"title": "Issue 37 called", "code": CALLED}).json()
    assert unused["success"] is True and called["success"] is True
    # ``unused`` reports a constant known contribution with an unresolved total
    # because of ``len(values)`` on an unannotated parameter (issue #125).
    assert unused["known_time_complexity"] == "O(1)"
    assert unused["time_complexity"].startswith("Unknown")
    assert called["time_complexity"] == "O(n log n)"
    outer_unused = next(fa for fa in unused["function_analyses"] if fa["name"] == "outer")
    assert outer_unused["known_time_complexity"] == "O(1)"


# ------------------------------------------------------------------------------
# OperationAnalyzer.analyze(): one lexical execution scope
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("nested_body, flag", [
    ("return sorted(values)", "has_sorting"),
    ("values.sort()", "has_sorting"),
    ("return list(values)", "has_list_copy"),
    ("values.insert(0, 1)", "has_quadratic_insert"),
])
def test_nested_function_operations_are_not_charged_to_enclosing(nested_body, flag):
    tree = _tree(f"""
        def outer(values):
            def helper():
                {nested_body}
            return len(values)
    """)
    analyzer = OperationAnalyzer()
    assert getattr(analyzer.analyze(_func(tree, "outer")), flag) is False
    assert getattr(analyzer.analyze(_func(tree, "helper")), flag) is True


@pytest.mark.parametrize("allocation, expected", [
    ("[[0] * n for _ in range(n)]", "O(n²)"),
    ("[0] * n", "O(n)"),
    ("[v for v in range(n)]", "O(n)"),
])
def test_nested_allocations_are_not_charged_to_enclosing(allocation, expected):
    tree = _tree(f"""
        def outer(n):
            def build():
                return {allocation}
            return n
    """)
    analyzer = OperationAnalyzer()
    outer_report = analyzer.analyze(_func(tree, "outer"))
    assert outer_report.space_complexity_from_allocations == "O(1)"
    assert outer_report.detected_allocations == []
    assert analyzer.analyze(_func(tree, "build")).space_complexity_from_allocations == expected


def test_nested_allocation_is_charged_once_called():
    _, fa = _analyses("""
        def outer(n):
            def build():
                return [[0] * n for _ in range(n)]
            return build()
    """)
    assert fa["build"]["time_complexity"] == "O(n²)"
    assert fa["outer"]["time_complexity"] == "O(n²)"
    assert "Sequential call to 'build' (O(n²))" in fa["outer"]["patterns"]
    assert not any(p.startswith("Array allocation") for p in fa["outer"]["patterns"])


def test_nested_comprehension_is_not_counted_in_enclosing_patterns():
    _, fa = _analyses("""
        def outer(values):
            def doubled():
                return [v * 2 for v in values]
            return len(values)
    """)
    assert not any("comprehension" in p for p in fa["outer"]["patterns"])
    assert any("comprehension" in p for p in fa["doubled"]["patterns"])


def test_nested_class_method_bodies_are_not_charged_to_enclosing():
    tree = _tree("""
        def outer(values):
            class Sorter:
                def run(self):
                    return sorted(values)
                def grid(self, n):
                    return [[0] * n for _ in range(n)]
            return len(values)
    """)
    report = OperationAnalyzer().analyze(_func(tree, "outer"))
    assert report.has_sorting is False
    assert report.space_complexity_from_allocations == "O(1)"
    _, fa = _analyses(ast.unparse(tree))
    # ``len(values)`` on an unannotated parameter keeps the total unresolved
    # (issue #125); the class bodies still contribute nothing to ``outer``.
    assert fa["outer"]["known_time_complexity"] == "O(1)"
    assert fa["outer"]["time_complexity"].startswith("Unknown")
    # The method bodies remain fully resolved scopes of their own.
    assert fa["run"]["time_complexity"] == "O(n log n)"
    assert fa["grid"]["time_complexity"] == "O(n²)"


@pytest.mark.parametrize("wrapper", [
    "if flag:\n        {defn}",
    "for _ in values:\n        {defn}",
    "try:\n        {defn}\n    except ValueError:\n        pass",
    "with ctx:\n        {defn}",
])
def test_nested_function_inside_compound_statement_is_not_charged(wrapper):
    defn = "def helper():\n            return sorted(values)"
    source = "def outer(values, flag, ctx):\n    " + wrapper.format(defn=defn) + "\n    return 0\n"
    tree = ast.parse(source)
    report = OperationAnalyzer().analyze(_func(tree, "outer"))
    assert report.has_sorting is False
    assert "sorted" not in _op_names(report)


def test_loop_flags_do_not_leak_into_nested_body():
    """A def inside a loop does not make the helper's work 'in loop' for outer."""
    tree = _tree("""
        def outer(rows, lookup):
            for row in rows:
                def check(x):
                    return x in lookup
            return 0
    """)
    report = OperationAnalyzer().analyze(_func(tree, "outer"))
    assert report.has_linear_search_in_loop is False
    assert report.optimization_hints == []


def test_async_nested_function_is_deferred_too():
    tree = _tree("""
        async def outer(values):
            async def helper():
                return sorted(values)
            return len(values)
    """)
    assert OperationAnalyzer().analyze(_func(tree, "outer")).has_sorting is False


def test_module_scope_excludes_function_bodies():
    tree = _tree("""
        def ranked(values):
            return sorted(values)

        data = [3, 1, 2]
    """)
    report = OperationAnalyzer().analyze(tree)
    assert report.has_sorting is False
    assert report.operations == []


def test_module_scope_still_sees_its_own_operations():
    tree = _tree("""
        def ranked(values):
            return values

        data = sorted([3, 1, 2])
    """)
    assert OperationAnalyzer().analyze(tree).has_sorting is True


def test_enclosing_own_operations_are_still_detected():
    tree = _tree("""
        def outer(values):
            def helper():
                return 1
            ordered = sorted(values)
            for v in values:
                if v in ordered:
                    pass
            return [[0] * len(values) for _ in values]
    """)
    report = OperationAnalyzer().analyze(_func(tree, "outer"))
    assert report.has_sorting is True
    assert report.has_linear_search_in_loop is True
    assert report.space_complexity_from_allocations == "O(n²)"


# ------------------------------------------------------------------------------
# Definition-time expressions run in the enclosing scope
# ------------------------------------------------------------------------------

def test_default_argument_runs_in_enclosing_scope():
    tree = _tree("""
        def outer(values):
            def helper(order=sorted(values)):
                return order
            return 0
    """)
    assert OperationAnalyzer().analyze(_func(tree, "outer")).has_sorting is True
    assert OperationAnalyzer().analyze(_func(tree, "helper")).has_sorting is False


def test_decorator_and_class_base_run_in_enclosing_scope():
    tree = _tree("""
        def outer(values, register, make_base):
            @register(sorted(values))
            def helper():
                return 1

            class Local(make_base(list(values))):
                pass
            return 0
    """)
    report = OperationAnalyzer().analyze(_func(tree, "outer"))
    assert report.has_sorting is True
    assert report.has_list_copy is True


def test_iter_execution_nodes_matches_ast_walk_without_nested_scopes():
    tree = _tree("""
        x = [i * 2 for i in range(10)]
        for i in x:
            if i in x:
                y = sorted(x)[1:]
    """)
    assert [type(n) for n in iter_execution_nodes(tree.body)] == \
        [type(n) for n in ast.walk(tree)][1:]


# ------------------------------------------------------------------------------
# File-wide suggestions still cover every scope, once
# ------------------------------------------------------------------------------

def test_file_suggestions_still_include_nested_function_hints_once():
    result, _ = _analyses("""
        def outer(rows, enabled):
            if enabled:
                def helper(items):
                    for item in items:
                        items.sort()
                    return items
                return helper(rows)
            return rows
    """)
    sort_hints = [s for s in result.optimization_suggestions if "Repeated sorting" in s]
    # Previously reported twice: once for helper and once more through outer.
    assert len(sort_hints) == 1


def test_analyze_all_scopes_merges_every_scope():
    tree = _tree("""
        def a(v):
            for x in v:
                v.sort()

        class C:
            def b(self, v):
                return [[0] * len(v) for _ in v]

        data = list([1])
    """)
    merged = OperationAnalyzer().analyze_all_scopes(tree)
    assert merged.has_sorting and merged.has_repeated_sort_in_loop
    assert merged.space_complexity_from_allocations == "O(n²)"
    assert merged.has_list_copy
    assert len([h for h in merged.optimization_hints if "Repeated sorting" in h]) == 1


# ------------------------------------------------------------------------------
# Review: definition-time annotations follow Python's annotation semantics
# ------------------------------------------------------------------------------

ANNOTATED = """
def outer(values):
    def helper(a: sorted(values), /, b: list(values) = 1, *args: min(values),
               k: max(values) = 2, **kw: sum(values)) -> tuple(values):
        return a
    return 0
"""


def test_function_annotations_run_at_definition_time():
    tree = _tree(ANNOTATED)
    report = OperationAnalyzer().analyze(_func(tree, "outer"), eager_annotations=True)
    names = set(_op_names(report))
    # positional-only, regular, *args, keyword-only, **kwargs and return annotations
    assert {"sorted", "list_copy", "min", "max", "sum"} <= names
    assert report.has_sorting is True
    # The helper's own body does not evaluate its annotations.
    assert OperationAnalyzer().analyze(_func(tree, "helper"), eager_annotations=True).operations == []


@eager_host
def test_function_annotations_are_composed_into_enclosing_cost():
    _, fa = _analyses(ANNOTATED)
    assert fa["outer"]["time_complexity"] == "O(n log n)"
    assert "Sequential call to 'sorted' (O(n log n))" in fa["outer"]["patterns"]


def test_future_annotations_are_not_evaluated():
    source = "from __future__ import annotations\n" + textwrap.dedent(ANNOTATED)
    tree = ast.parse(source)
    assert annotations_evaluated_eagerly(tree) is False
    assert FunctionIndex.from_ast(tree).eager_annotations is False
    assert OperationAnalyzer().analyze(_func(tree, "outer"), eager_annotations=False).operations == []
    _, fa = _analyses(source)
    assert fa["outer"]["time_complexity"] == "O(1)"
    assert fa["outer"]["patterns"] == []


def test_annotation_mode_follows_python_version():
    tree = _tree(ANNOTATED)
    assert annotations_evaluated_eagerly(tree, (3, 11)) is True
    assert annotations_evaluated_eagerly(tree, (3, 13)) is True
    assert annotations_evaluated_eagerly(tree, (3, 14)) is False  # PEP 649 lazy annotations


def test_local_variable_annotations_never_run():
    tree = _tree("""
        def outer(values):
            total: sorted(values) = 0
            return total
    """)
    assert OperationAnalyzer().analyze(_func(tree, "outer"), eager_annotations=True).has_sorting is False
    _, fa = _analyses(ast.unparse(tree))
    assert fa["outer"]["time_complexity"] == "O(1)"


def test_module_and_class_variable_annotations_run_unless_postponed():
    source = textwrap.dedent("""
        data = [3, 1, 2]
        first: sorted(data) = 1

        class Config:
            size: list(data) = 2
    """)
    eager = OperationAnalyzer().analyze(ast.parse(source), eager_annotations=True)
    assert eager.has_sorting is True and eager.has_list_copy is True
    postponed = ast.parse("from __future__ import annotations\n" + source)
    lazy = OperationAnalyzer().analyze(postponed)
    assert lazy.has_sorting is False and lazy.has_list_copy is False


# ------------------------------------------------------------------------------
# Review: lambda bodies are deferred unless invoked in a recognised way
# ------------------------------------------------------------------------------

NEVER_CALLED_LAMBDA = """
def outer(values):
    callback = lambda: sorted(values)
    return len(values)
"""


def test_uncalled_lambda_body_is_not_charged():
    tree = _tree(NEVER_CALLED_LAMBDA)
    report = OperationAnalyzer().analyze(_func(tree, "outer"))
    assert report.has_sorting is False
    assert "sorted" not in _op_names(report)
    [callback] = report.deferred_callbacks
    assert {k: v for k, v in callback.items() if k != "node"} == {
        "line": 3, "operations": ["sorted"], "calls": ["sorted"],
    }
    assert callback["node"] is next(
        n for n in ast.walk(tree) if isinstance(n, ast.Lambda)
    )

    cg = CallGraph(FunctionIndex.from_ast(tree))
    assert not [site for site in cg.call_sites if site.callee_name == "sorted"]


def test_uncalled_lambda_is_reported_conservatively():
    _, fa = _analyses(NEVER_CALLED_LAMBDA)
    outer = fa["outer"]
    assert not any("sorted" in p or "Sorting" in p for p in outer["patterns"])
    assert outer["analysis_status"] == "PARTIAL"
    assert outer["cost_model_complete"] is False
    # ``return len(values)`` adds its own unresolved entry for the unproven
    # receiver (issue #125), so select the deferred-callback entry explicitly.
    [entry] = [u for u in outer["unresolved_costs"] if u["context"] == "deferred_callback"]
    assert entry["line"] == 3
    assert "lambda on line 3 (sorted) is not invoked in a recognised way" in entry["reason"]


def test_lambda_with_constant_work_is_not_reported():
    _, fa = _analyses("""
        def outer(rows: list):
            size = lambda: len(rows) + 1
            return rows
    """)
    assert fa["outer"]["analysis_status"] == "COMPLETE"
    assert fa["outer"]["unresolved_costs"] == []


def test_lambda_length_over_an_unproven_receiver_is_reported():
    """len() in a deferred body is judged by its receiver, not by the cost model."""
    _, fa = _analyses("""
        def outer(rows):
            size = lambda r: len(r) + 1
            return rows
    """)
    assert fa["outer"]["analysis_status"] == "PARTIAL"
    [entry] = [u for u in fa["outer"]["unresolved_costs"] if u["context"] == "deferred_callback"]
    assert "len(r)" in entry["reason"]
    assert "parameter of the lambda on line 3" in entry["reason"]


def test_lambda_calling_a_helper_is_reported_not_assumed():
    tree = _tree("""
        def heavy(values):
            return sorted(values)

        def outer(values):
            later = lambda: heavy(values)
            return len(values)
    """)
    cg = CallGraph(FunctionIndex.from_ast(tree))
    outer_id = next(f for f, info in cg.index.functions.items() if info.name == "outer")
    heavy_id = next(f for f, info in cg.index.functions.items() if info.name == "heavy")
    assert heavy_id not in cg.adj_list[outer_id]
    _, fa = _analyses(ast.unparse(tree))
    assert fa["outer"]["analysis_status"] == "PARTIAL"
    assert "(heavy)" in fa["outer"]["unresolved_costs"][0]["reason"]


@pytest.mark.parametrize("call", [
    "sorted(rows, key=lambda r: sorted(r))",
    "min(rows, key=lambda r: sorted(r))",
    "max(rows, key=lambda r: sorted(r))",
    "rows.sort(key=lambda r: sorted(r))",
    "(lambda: sorted(rows))()",
])
def test_recognised_immediate_lambdas_are_charged(call):
    tree = _tree(f"""
        def outer(rows):
            return {call}
    """)
    report = OperationAnalyzer().analyze(_func(tree, "outer"))
    assert report.has_sorting is True
    assert report.deferred_callbacks == []
    cg = CallGraph(FunctionIndex.from_ast(tree))
    assert [site for site in cg.call_sites if site.callee_name == "sorted"]


def test_key_lambda_of_unknown_function_is_deferred():
    tree = _tree("""
        def outer(rows, group):
            return group(rows, key=lambda r: sorted(r))
    """)
    report = OperationAnalyzer().analyze(_func(tree, "outer"))
    assert report.has_sorting is False
    assert report.deferred_callbacks[0]["operations"] == ["sorted"]


def test_map_lambda_is_deferred_and_reported():
    """map() is lazy and its consumption is not modelled, so nothing is assumed."""
    tree = _tree("""
        def outer(rows):
            return list(map(lambda r: sorted(r), rows))
    """)
    report = OperationAnalyzer().analyze(_func(tree, "outer"))
    assert report.has_sorting is False
    assert len(report.deferred_callbacks) == 1


def test_lambda_defaults_run_at_creation():
    tree = _tree("""
        def outer(values):
            callback = lambda order=sorted(values): order
            return 0
    """)
    report = OperationAnalyzer().analyze(_func(tree, "outer"))
    assert report.has_sorting is True
    assert report.deferred_callbacks == []


# ------------------------------------------------------------------------------
# Review: class bodies execute with the class statement; methods stay deferred
# ------------------------------------------------------------------------------

def test_nested_class_body_allocation_is_charged_to_enclosing():
    tree = _tree("""
        def outer(n):
            class Grid:
                cells = [[0] * n for _ in range(n)]
                def method(self):
                    return [0] * n
            return Grid
    """)
    report = OperationAnalyzer().analyze(_func(tree, "outer"))
    assert report.space_complexity_from_allocations == "O(n²)"
    assert [a["type"] for a in report.detected_allocations] == ["2D Matrix / Grid"]
    _, fa = _analyses(ast.unparse(tree))
    assert fa["outer"]["space_complexity"] == "O(n²)"


def test_nested_class_body_operations_are_charged_but_methods_are_not():
    tree = _tree("""
        def outer(values):
            class Ranked:
                order = sorted(values)
                def again(self):
                    return list(values)
            return Ranked
    """)
    report = OperationAnalyzer().analyze(_func(tree, "outer"))
    assert report.has_sorting is True
    assert report.has_list_copy is False


def test_class_nested_in_class_and_compound_statement():
    tree = _tree("""
        def outer(n, enabled):
            if enabled:
                class Outer:
                    class Inner:
                        table = [0] * n
                        def build(self):
                            return [[0] * n for _ in range(n)]
                return Outer
            return None
    """)
    report = OperationAnalyzer().analyze(_func(tree, "outer"))
    assert report.space_complexity_from_allocations == "O(n)"
    assert [a["type"] for a in report.detected_allocations] == ["Linear Array Allocation"]


def test_module_level_class_body_allocation_is_visible_in_module_scan():
    tree = _tree("""
        n = 10
        class Grid:
            cells = [[0] * n for _ in range(n)]
            def method(self):
                return sorted(self.cells)
    """)
    report = OperationAnalyzer().analyze(tree)
    assert report.space_complexity_from_allocations == "O(n²)"
    assert report.has_sorting is False


# ------------------------------------------------------------------------------
# Review 2: key= callbacks run once per element (invocation frequency)
# ------------------------------------------------------------------------------

def _outer(source):
    result, fa = _analyses(source)
    return result, fa["outer"]


def _contexts(analysis):
    return [u["context"] for u in analysis["unresolved_costs"]]


@pytest.mark.parametrize("body", [
    "return sorted(rows, key=lambda row: sorted(row))",
    "rows.sort(key=lambda row: sorted(row))\n    return rows",
    "return min(rows, key=lambda row: sorted(row))",
    "return max(rows, key=lambda row: [x for x in row])",
])
def test_expensive_key_callback_is_not_reported_complete(body):
    result, outer = _outer(f"def outer(rows):\n    {body}\n")
    assert outer["analysis_status"] == "PARTIAL"
    assert outer["cost_model_complete"] is False
    assert outer["time_complexity"] != "O(n log n)"
    assert "callback_repetition" in _contexts(outer)
    entry = next(u for u in outer["unresolved_costs"] if u["context"] == "callback_repetition")
    assert entry["line"] == 2
    assert "runs once per element" in entry["reason"]
    assert result.analysis_status == "PARTIAL"


def test_expensive_sorted_key_preserves_known_cost_and_explains():
    result, outer = _outer("""
        def outer(rows):
            return sorted(rows, key=lambda row: sorted(row))
    """)
    # The known part (the outer sort) is kept as a lower bound...
    assert outer["known_time_complexity"] == "O(n log n)"
    assert result.known_time_complexity == "O(n log n)"
    # ...but the result is not presented as a complete O(n log n) bound.
    assert result.time_complexity != "O(n log n)"
    entry = next(u for u in outer["unresolved_costs"] if u["context"] == "callback_repetition")
    assert entry["reason"] == (
        "callback_repetition: key callback on line 3 (sorted) runs once per element in 'sorted'; "
        "its repeated cost is not modelled, so the known complexity is a lower bound"
    )


def test_expensive_sort_method_key_is_flagged():
    _, outer = _outer("""
        def outer(rows):
            rows.sort(key=lambda row: sorted(row))
            return rows
    """)
    entry = next(u for u in outer["unresolved_costs"] if u["context"] == "callback_repetition")
    assert "in 'sort'" in entry["reason"]
    assert outer["analysis_status"] == "PARTIAL"


@pytest.mark.parametrize("call, status", [
    ("sorted(rows, key=lambda row: row[0])", "COMPLETE"),
    # len() in the callback receives the lambda's own parameter, whose type is
    # not established, so the length operation is unresolved (issue #125). The
    # callback repetition is still not what makes the result partial.
    ("sorted(rows, key=lambda row: len(row))", "PARTIAL"),
    ("min(rows, key=lambda row: abs(row))", "COMPLETE"),
    ("max(rows, key=lambda row: -row)", "COMPLETE"),
])
def test_constant_key_callback_keeps_complete_result(call, status):
    """n invocations of O(1) work are O(n), dominated by the call itself."""
    _, outer = _outer(f"def outer(rows):\n    return {call}\n")
    assert outer["analysis_status"] == status
    assert "callback_repetition" not in _contexts(outer)


def test_constant_key_callback_on_sort_method_is_not_flagged():
    _, outer = _outer("""
        def outer(rows):
            rows.sort(key=lambda row: row[0])
            return rows
    """)
    assert "callback_repetition" not in _contexts(outer)


def test_key_callback_to_constant_helper_is_complete():
    result, fa = _analyses("""
        def first(row):
            return row[0]

        def outer(rows):
            return sorted(rows, key=lambda row: first(row))
    """)
    assert fa["first"]["time_complexity"] == "O(1)"
    assert fa["outer"]["analysis_status"] == "COMPLETE"
    assert fa["outer"]["time_complexity"] == "O(n log n)"


def test_key_callback_to_linear_helper_is_partial():
    _, fa = _analyses("""
        def total(row):
            s = 0
            for x in row:
                s += x
            return s

        def outer(rows):
            return sorted(rows, key=lambda row: total(row))
    """)
    assert fa["total"]["time_complexity"] == "O(n)"
    outer = fa["outer"]
    assert outer["analysis_status"] == "PARTIAL"
    assert "(total)" in next(u["reason"] for u in outer["unresolved_costs"] if u["context"] == "callback_repetition")


def test_repeated_callbacks_are_recorded_by_operation_analyzer():
    tree = _tree("""
        def outer(rows):
            rows.sort(key=lambda row: sorted(row))
            return (lambda: sorted(rows))()
    """)
    report = OperationAnalyzer().analyze(_func(tree, "outer"))
    [callback] = report.repeated_callbacks
    assert {k: v for k, v in callback.items() if k != "node"} == {
        "line": 3, "invoked_by": "sort", "operations": ["sorted"], "calls": ["sorted"],
    }
    assert isinstance(callback["node"], ast.Lambda) and callback["node"].lineno == 3
    assert report.deferred_callbacks == []  # the IIFE runs once and is charged normally


def test_expensive_key_callback_via_analyze_endpoint():
    from fastapi.testclient import TestClient
    from app.main import app

    code = "def outer(rows):\n    return sorted(rows, key=lambda row: sorted(row))\n"
    with TestClient(app) as client:
        data = client.post("/api/analyze", json={"title": "key callback", "code": code}).json()
    assert data["success"] is True
    assert data["analysis_status"] == "PARTIAL"
    assert data["known_time_complexity"] == "O(n log n)"
    assert data["time_complexity"] != "O(n log n)"
    assert any(u["context"] == "callback_repetition" for u in data["unresolved_costs"])


# ------------------------------------------------------------------------------
# Review 2: eager annotations of top-level functions run at module level
# ------------------------------------------------------------------------------

TOP_LEVEL_ANNOTATION = """
values = [3, 1, 2]

def prepare():
    return sorted(values)

def endpoint(data: prepare()):
    pass
"""


def _module_edges(source):
    cg = CallGraph(FunctionIndex.from_ast(ast.parse(textwrap.dedent(source))))
    return {cg.index.functions[c].name for c in cg.adj_list["<module>"]}


@eager_host
def test_top_level_annotation_call_is_composed_into_module():
    assert annotations_evaluated_eagerly(ast.parse(TOP_LEVEL_ANNOTATION), (3, 13)) is True
    assert "prepare" in _module_edges(TOP_LEVEL_ANNOTATION)
    result, _ = _analyses(TOP_LEVEL_ANNOTATION)
    assert result.analysis_scope == "module"
    assert result.time_complexity == "O(n log n)"
    assert result.analysis_status == "COMPLETE"
    assert "Sequential call to 'prepare' (O(n log n))" in result.detected_patterns


@eager_host
def test_top_level_return_and_async_annotations_are_composed():
    source = """
        def prepare():
            return sorted([3, 1, 2])

        async def fetch() -> prepare():
            pass
    """
    assert "prepare" in _module_edges(source)
    result, _ = _analyses(source)
    assert result.analysis_scope == "module"
    assert result.time_complexity == "O(n log n)"


def test_top_level_annotation_with_future_import_is_not_executed():
    source = "from __future__ import annotations\n" + TOP_LEVEL_ANNOTATION
    index = FunctionIndex.from_ast(ast.parse(source))
    assert index.eager_annotations is False
    assert "prepare" not in _module_edges(source)
    assert not any(isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                   for s in index.module_statements)
    result, _ = _analyses(source)
    assert "Sequential call to 'prepare' (O(n log n))" not in result.detected_patterns


def test_annotation_without_calls_does_not_make_module_executable():
    index = FunctionIndex.from_ast(_tree("""
        def endpoint(data: list) -> int:
            return 0
    """))
    assert index.has_executable_module_code is False
    assert index.module_statements == []


@eager_host
def test_nested_function_annotation_behavior_is_preserved():
    """Top-level handling does not change nested annotations (covered above too)."""
    _, fa = _analyses(ANNOTATED)
    assert "Sequential call to 'sorted' (O(n log n))" in fa["outer"]["patterns"]
    assert fa["outer"]["analysis_status"] == "COMPLETE"


# ------------------------------------------------------------------------------
# Loop post-state type inference (possibly-zero-iteration paths)
# ------------------------------------------------------------------------------


def test_unknown_for_loop_preserves_pre_loop_membership_type():
    tree = _tree("""
        def contains(items, reset_events, needle):
            target = list(items)
            for event in reset_events:
                target = set()
            return needle in target
    """)
    report = OperationAnalyzer().analyze(_func(tree, "contains"))
    membership = [op for op in report.operations if op["name"] == "membership"]
    assert membership and membership[-1]["cost"] == "O(n)"


def test_constant_empty_for_loop_preserves_pre_loop_type():
    tree = _tree("""
        def check(items, needle):
            target = set(items)
            for event in []:
                target = list()
            return needle in target
    """)
    report = OperationAnalyzer().analyze(_func(tree, "check"))
    membership = [op for op in report.operations if op["name"] == "membership"]
    assert membership and membership[-1]["cost"] == "O(1)"


def test_loop_list_to_set_reassignment_becomes_unknown():
    tree = _tree("""
        def check(items, needle):
            target = list(items)
            for event in items:
                target = set()
            return needle in target
    """)
    report = OperationAnalyzer().analyze(_func(tree, "check"))
    membership = [op for op in report.operations if op["name"] == "membership"]
    assert membership and membership[-1]["cost"] == "O(n)"


def test_constant_positive_loop_with_break_merges_break_and_body_paths():
    tree = _tree("""
        def check(items, needle):
            target = set(items)
            for event in [1]:
                target = list()
                break
            return needle in target
    """)
    report = OperationAnalyzer().analyze(_func(tree, "check"))
    membership = [op for op in report.operations if op["name"] == "membership"]
    assert membership and membership[-1]["cost"] == "O(n)"


# ------------------------------------------------------------------------------
# Loop continue and literal-iteration soundness regressions
# ------------------------------------------------------------------------------


def test_conditional_continue_and_break_merges_continue_type():
    tree = _tree("""
        def contains(items, needle, condition):
            target = set(items)
            for event in items:
                if condition:
                    target = list(items)
                    continue
                else:
                    break
            return needle in target
    """)
    report = OperationAnalyzer().analyze(_func(tree, "contains"))
    membership = [op for op in report.operations if op["name"] == "membership"]
    assert membership and membership[-1]["cost"] == "O(n)"


def test_dict_unpacking_empty_iterable_preserves_pre_loop_type():
    tree = _tree("""
        def contains(items, needle):
            target = list(items)
            for event in {**{}}:
                target = set(items)
            return needle in target
    """)
    report = OperationAnalyzer().analyze(_func(tree, "contains"))
    membership = [op for op in report.operations if op["name"] == "membership"]
    assert membership and membership[-1]["cost"] == "O(n)"


def test_starred_empty_list_preserves_pre_loop_type():
    tree = _tree("""
        def contains(items, needle):
            target = list(items)
            for event in [*[]]:
                target = set(items)
            return needle in target
    """)
    report = OperationAnalyzer().analyze(_func(tree, "contains"))
    membership = [op for op in report.operations if op["name"] == "membership"]
    assert membership and membership[-1]["cost"] == "O(n)"


def test_shadowed_range_parameter_preserves_pre_loop_type():
    tree = _tree("""
        def contains(items, needle, range):
            target = list(items)
            for event in range(1):
                target = set(items)
            return needle in target
    """)
    report = OperationAnalyzer().analyze(_func(tree, "contains"))
    membership = [op for op in report.operations if op["name"] == "membership"]
    assert membership and membership[-1]["cost"] == "O(n)"


# ------------------------------------------------------------------------------
# Module-level range rebinding: post-loop type inference
# ------------------------------------------------------------------------------


def test_module_range_rebinding_preserves_post_loop_list_membership():
    tree = _tree("""
        def empty_range(*args):
            return []

        range = empty_range

        def contains(items, needle):
            target = list(items)
            for _ in range(1):
                target = set(items)
            return needle in target
    """)

    contains = _func(tree, "contains")
    report = OperationAnalyzer().analyze(contains, eager_annotations=True, module_tree=tree)
    membership = [op for op in report.operations if op["name"] == "membership"]
    assert membership
    assert membership[-1]["cost"] == "O(n)"

    result, fa = _analyses(ast.unparse(tree))
    assert fa["contains"]["time_complexity"] in ("O(n)", "O(n*m)", "Unknown (contains unresolved operations)")


# Issue #206: built-in list.sort() key callback cost and receiver proof.

def test_list_sort_without_key_is_linearithmic():
    _, outer = _outer("""
        def outer(rows: list):
            rows.sort()
            return rows
    """)
    assert outer["time_complexity"] == "O(n log n)"
    assert outer["analysis_status"] == "COMPLETE"


def test_list_sort_with_none_key_is_linearithmic():
    _, outer = _outer("""
        def outer(rows: list):
            rows.sort(key=None)
            return rows
    """)
    assert outer["time_complexity"] == "O(n log n)"
    assert outer["analysis_status"] == "COMPLETE"


def test_list_sort_with_builtin_len_key_is_linearithmic():
    _, outer = _outer("""
        def outer(rows: list):
            rows.sort(key=len)
            return rows
    """)
    assert outer["time_complexity"] == "O(n log n)"
    assert outer["analysis_status"] == "COMPLETE"


def test_list_sort_with_builtin_sum_key_is_partial_when_row_size_is_unknown():
    _, outer = _outer("""
        def outer(rows: list):
            rows.sort(key=sum)
            return rows
    """)
    assert outer["analysis_status"] == "PARTIAL"
    assert outer["time_complexity"] != "O(n log n)"


def test_shadowed_list_annotation_does_not_prove_builtin_list_receiver():
    _, outer = _outer("""
        class list:
            def sort(self):
                pass

        def outer(rows: list):
            rows.sort()
            return rows
    """)
    assert outer["analysis_status"] == "PARTIAL"
    assert outer["time_complexity"] != "O(n log n)"


def test_typing_list_annotation_proves_builtin_list_receiver():
    _, outer = _outer("""
        from typing import List

        def outer(rows: List[int]):
            rows.sort()
            return rows
    """)
    assert outer["time_complexity"] == "O(n log n)"
    assert outer["analysis_status"] == "COMPLETE"


def test_shadowed_typing_list_annotation_does_not_prove_builtin_list_receiver():
    _, outer = _outer("""
        class List:
            def __class_getitem__(cls, item):
                return cls

            def sort(self):
                pass

        def outer(rows: List[int]):
            rows.sort()
            return rows
    """)
    assert outer["analysis_status"] == "PARTIAL"
    assert outer["time_complexity"] != "O(n log n)"


def test_list_sort_with_constant_helper_key_is_linearithmic():
    _, fa = _analyses("""
        def first(row):
            return row[0]

        def outer(rows: list):
            rows.sort(key=first)
            return rows
    """)
    assert fa["outer"]["time_complexity"] == "O(n log n)"
    assert fa["outer"]["analysis_status"] == "COMPLETE"


def test_list_sort_with_linear_helper_key_is_quadratic():
    _, fa = _analyses("""
        def total(row):
            result = 0
            for value in row:
                result += value
            return result

        def outer(rows: list):
            rows.sort(key=total)
            return rows
    """)
    assert fa["total"]["time_complexity"] == "O(n)"
    assert fa["outer"]["time_complexity"] == ("O(n" + chr(178) + ")")
    assert fa["outer"]["analysis_status"] == "COMPLETE"


def test_custom_sort_receiver_is_not_assumed_to_be_builtin_list():
    _, outer = _outer("""
        class Custom:
            def sort(self):
                pass

        def outer(rows: Custom):
            rows.sort()
            return rows
    """)
    assert outer["analysis_status"] == "PARTIAL"
    assert outer["time_complexity"] != "O(n log n)"


def test_shadowed_list_constructor_does_not_prove_builtin_list():
    _, outer = _outer("""
        class Custom:
            def sort(self):
                pass

        def outer():
            list = Custom
            rows = list()
            rows.sort()
            return rows
    """)
    assert outer["analysis_status"] == "PARTIAL"
    assert outer["time_complexity"] != "O(n log n)"


def test_list_sort_with_reassigned_dynamic_key_is_unresolved():
    _, fa = _analyses("""
        def first(row):
            return row[0]

        def outer(rows: list, callback):
            key_fn = first
            key_fn = callback
            rows.sort(key=key_fn)
            return rows
    """)
    assert fa["outer"]["analysis_status"] == "PARTIAL"
    assert fa["outer"]["time_complexity"] != "O(n log n)"
