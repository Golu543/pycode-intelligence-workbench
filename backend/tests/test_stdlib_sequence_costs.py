import textwrap

import pytest

from app.analyzers.ast_parser import SafeASTParser
from app.analyzers.complexity_analyzer import ComplexityAnalyzer


def analyze(source):
    tree, error = SafeASTParser().parse_code(textwrap.dedent(source))
    assert error is None
    result = ComplexityAnalyzer().analyze(tree)
    return next(row for row in result.function_analyses if row["name"] == "run")


@pytest.mark.parametrize(
    ("module", "name", "args", "bound", "effect"),
    [
        ("heapq", "heappush", "items, 1", "O(log n)", "adds one item"),
        ("heapq", "heappop", "items", "O(log n)", "removes one item"),
        ("heapq", "heapify", "items", "O(n)", "reorders the heap"),
        ("heapq", "heappushpop", "items, 1", "O(log n)", "without growing it"),
        ("heapq", "heapreplace", "items, 1", "O(log n)", "replaces one item"),
        ("bisect", "bisect", "items, 1", "O(log n)", "reads the sequence"),
        ("bisect", "bisect_left", "items, 1", "O(log n)", "reads the sequence"),
        ("bisect", "bisect_right", "items, 1", "O(log n)", "reads the sequence"),
        ("bisect", "insort", "items, 1", "O(n)", "inserts one item"),
        ("bisect", "insort_left", "items, 1", "O(n)", "inserts one item"),
        ("bisect", "insort_right", "items, 1", "O(n)", "inserts one item"),
    ],
)
def test_supported_operations(module, name, args, bound, effect):
    row = analyze(f"""
        import {module} as alg
        def run(items: list[int]):
            return alg.{name}({args})
    """)
    assert row["time_complexity"] == bound
    assert row["known_space_complexity"] == "O(1)"
    assert row["unresolved_costs"] == []
    assert any(f"{module}.{name}: {bound}" in p and effect in p for p in row["patterns"])


def test_from_import_alias_and_keyword_sequence():
    row = analyze("""
        def run(items: tuple[int, ...]):
            from bisect import bisect_right as search
            return search(x=1, a=items, key=None)
    """)
    assert row["time_complexity"] == "O(log n)"
    assert row["unresolved_costs"] == []


def test_fixed_window_search_does_not_make_insort_constant():
    search = analyze("""
        from bisect import bisect_left
        def run(items: list[int]):
            return bisect_left(items, 1, hi=4)
    """)
    insert = analyze("""
        from bisect import insort_left
        def run(items: list[int]):
            insort_left(items, 1, hi=4)
    """)
    assert search["time_complexity"] == "O(1)"
    assert insert["time_complexity"] == "O(n)"


@pytest.mark.parametrize(
    ("operation", "loop", "expected"),
    [
        ("bisect_left", "items", "O(n² log n)"),
        ("bisect_left", "range(limit)", "O(n²*log m)"),
        ("insort_left", "range(limit)", "O(n²*m)"),
    ],
)
def test_nested_work_composes_with_sequence_size(operation, loop, expected):
    row = analyze(f"""
        from bisect import {operation} as method
        def run(items: list[int], limit):
            for i in {loop}:
                for j in {loop}:
                    method(items, 1)
    """)
    assert row["time_complexity"] == expected
    assert row["tight_bound"] == "Unknown"


def test_fixed_literal_and_eager_argument_work():
    fixed = analyze("""
        import heapq
        def run():
            return heapq.heappop([1, 2])
    """)
    materialized = analyze("""
        import heapq
        def run(items: list[int]):
            return heapq.heappop([item for item in items])
    """)
    assert fixed["time_complexity"] == "O(1)"
    assert materialized["time_complexity"] == "O(n)"
    assert materialized["known_space_complexity"] == "O(n)"


def test_heap_build_by_repeated_push_keeps_the_growing_slots():
    row = analyze("""
        import heapq
        def run(items: list[int]):
            heap = []
            for item in items:
                heapq.heappush(heap, item)
            return heap
    """)
    assert row["time_complexity"] == "O(n log n)"
    assert row["known_space_complexity"] == "O(n)"
    assert any("retain O(n) extra list slots" in p for p in row["patterns"])


@pytest.mark.parametrize("source", [
    """
    import heapq as h
    def run(items: list[int], h):
        return h.heappop(items)
    """,
    """
    from heapq import heappop as pop_item
    pop_item = custom
    def run(items: list[int]):
        return pop_item(items)
    """,
    """
    def unused():
        import heapq as h
    def run(items: list[int]):
        return h.heappop(items)
    """,
    """
    def run(items: list[int], flag):
        if flag:
            from heapq import heappop
        return heappop(items)
    """,
    """
    import heapq as h
    h.heappop = custom
    def run(items: list[int]):
        return h.heappop(items)
    """,
    """
    import heapq as h
    alias = h
    alias.heappop = custom
    def run(items: list[int]):
        return h.heappop(items)
    """,
    """
    import heapq
    def run(items: list[int]):
        return heapq.nlargest(3, items)
    """,
    """
    import bisect as b
    def run(items):
        return b.bisect_left(items, 1)
    """,
    """
    import bisect as b
    def run(items: list[int], transform):
        return b.bisect_left(items, 1, key=transform)
    """,
    """
    import bisect as b
    def run(items: list[int]):
        for item in items:
            b.insort(items, item)
    """,
])
def test_unsupported_or_shadowed_calls_are_unresolved(source):
    row = analyze(source)
    assert row["analysis_status"] == "PARTIAL"
    assert row["unresolved_costs"]
    assert not any("Standard-library" in p for p in row["patterns"])


def test_user_defined_same_name_uses_its_body():
    row = analyze("""
        def heapify(items):
            pass
        def run(items: list[int]):
            heapify(items)
    """)
    assert row["time_complexity"] == "O(1)"
    assert not any("Standard-library" in p for p in row["patterns"])
