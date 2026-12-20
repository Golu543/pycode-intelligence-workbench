"""Real analyzer regressions for receiver-aware built-in str bounds (#205)."""

import ast
import textwrap

import pytest

from app.analyzers.complexity_analyzer import ComplexityAnalyzer


def analyze(source):
    result = ComplexityAnalyzer().analyze(ast.parse(textwrap.dedent(source)))
    scope = next(item for item in result.function_analyses if item["name"] == "measure")
    return result, scope


def string_patterns(scope):
    return [p for p in scope["patterns"] if p.startswith("Built-in str.")]


@pytest.mark.parametrize("expr", [
    '"hello".find("l")',
    '"a,b".split(",")',
    '"a,b".rpartition(",")',
    '"b".replace("b", "c")',
    '",".join(("a", "b"))',
])
def test_literal_operations_have_constant_bounds(expr):
    _, scope = analyze(f"def measure(): return {expr}")
    assert scope["analysis_complete"]
    assert scope["time_complexity"] == scope["space_complexity"] == "O(1)"
    assert len(string_patterns(scope)) == 1


@pytest.mark.parametrize("method", ("find", "rfind"))
def test_search_tracks_needle_length_and_returns_scalar(method):
    result, scope = analyze(f"def measure(text: str, needle: str): return text.{method}(needle)")
    assert scope["time_complexity"] == "O(s*p)"
    assert result.space_breakdown.auxiliary == "O(p)"
    assert result.space_breakdown.output == "O(1)"
    assert "annotations are conditional" in string_patterns(scope)[0]


@pytest.mark.parametrize("call", ["text.split()", "text.rsplit(sep=None, maxsplit=3)", 'text.partition(":")'])
def test_allocating_calls_separate_returned_storage(call):
    result, scope = analyze(f"def measure(text: str): return {call}")
    assert scope["time_complexity"] == "O(s)"
    assert result.space_breakdown.auxiliary == "O(1)"
    assert result.space_breakdown.output == "O(s)"


def test_nonreturning_allocation_is_visible_in_peak_heap():
    result, scope = analyze("def measure(text: str): text.split()")
    assert scope["time_complexity"] == "O(s)"
    assert result.space_breakdown.peak_live_heap == "O(s)"
    assert result.space_breakdown.output == "O(1)"


def test_replace_keeps_search_and_replacement_lengths_separate():
    result, scope = analyze("""
        def measure(text: str, old: str, new: str):
            return text.replace(old, new)
    """)
    assert scope["time_complexity"] == "O(s*p + s*r)"
    assert scope["tight_bound"] == "Unknown"
    assert result.space_breakdown.output == "O(s*r)"
    assert result.space_breakdown.auxiliary == "O(s*r + p)"


def test_replace_scales_both_terms_in_nested_loops():
    _, scope = analyze("""
        def measure(text: str, old: str, new: str, n):
            for i in range(n):
                for j in range(n):
                    text.replace(old, new)
    """)
    assert scope["time_complexity"] == "O(n²*s*p + n²*s*r)"
    assert scope["tight_bound"] == "Unknown"
    assert len(string_patterns(scope)) == 1


def test_fixed_iteration_count_does_not_invent_a_linear_loop():
    _, scope = analyze("""
        def measure(text: str, needle: str):
            for _ in range(3):
                text.find(needle)
    """)
    assert scope["time_complexity"] == "O(s*p)"


def test_a_loop_variable_is_not_conflated_with_a_string_size_symbol():
    _, scope = analyze("""
        def measure(text: str, needle: str, s):
            for _ in range(s * s):
                text.find(needle)
    """)
    assert scope["analysis_status"] == "PARTIAL"
    assert any("independent string-size" in issue["reason"] for issue in scope["unresolved_costs"])


def test_join_separates_item_count_separator_and_total_text_lengths():
    result, scope = analyze("""
        def measure(parts: list[str], separator: str):
            return separator.join(parts)
    """)
    assert scope["time_complexity"] == "O(k*s + t)"
    assert result.space_breakdown.output == "O(k*s + t)"
    assert result.space_breakdown.auxiliary == "O(1)"


def test_join_on_string_iterable_models_materialized_characters():
    result, scope = analyze("""
        def measure(text: str):
            return "-".join(text)
    """)
    assert scope["time_complexity"] == "O(k)"
    assert result.space_breakdown.output == "O(k)"
    assert result.space_breakdown.auxiliary == "O(k)"


def test_use_static_binding_from_literals_and_simple_aliases():
    _, scope = analyze("""
        def measure():
            text = "hello"
            alias = text
            return alias.find("l")
    """)
    assert scope["analysis_complete"]
    assert string_patterns(scope)


@pytest.mark.parametrize("source, method", [
    ("""
        def measure(value):
            return value.find("x")
    """, "find"),
    ("""
        def measure(value: str, other):
            value = other
            return value.split()
    """, "split"),
    ("""
        class str:
            pass
        def measure(value: str):
            return value.partition(":")
    """, "partition"),
    ("""
        Base = str
        class Alternate(Base):
            def find(self, pattern):
                return 2
        def measure(value: str):
            return value.find(":")
    """, "find"),
    ("""
        def measure(value: str, callback):
            return value.find("x", callback)
    """, "find"),
    ("""
        def measure(items):
            return ".".join(items)
    """, "join"),
    ("""
        def measure(value):
            text = str(value)
            return text.split()
    """, "split"),
    ("""
        def measure(items, text: str):
            return [text.find("x") for text in items]
    """, "find"),
    ("""
        def measure(items):
            return ".".join(["fixed", *items])
    """, "join"),
    ("""
        def measure(pattern, text: str):
            match pattern:
                case {**text}:
                    return text.find("x")
    """, "find"),
    ("""
        def measure(text: str, other):
            def nested(arg=(text := other)):
                pass
            return text.find("x")
    """, "find"),
])
def test_unproven_calls_are_not_accepted_by_spelling(source, method):
    _, scope = analyze(source)
    assert not string_patterns(scope)
    assert any(issue["operation"] == method for issue in scope["unresolved_costs"])


def test_user_defined_method_does_not_receive_string_cost():
    _, scope = analyze("""
        class Custom:
            def split(self, n):
                for i in range(n):
                    for j in range(n):
                        pass
        def measure(n):
            receiver = Custom()
            return receiver.split(n)
    """)
    assert not string_patterns(scope)
    assert scope["time_complexity"] == "O(n²)" or any(
        issue["operation"] == "split" for issue in scope["unresolved_costs"]
    )
