"""Regression tests: fixed-size comprehensions are O(1) auxiliary space (#179).

OperationAnalyzer._inspect_allocations() used the constant-sized-iterable
predicate to demote matrix comprehensions, but the generic non-matrix
list/set/dict comprehension branch always recorded O(n) space. A
comprehension whose every generator iterates a provably fixed-size source
(``[x * 2 for x in range(4)]``) therefore reported input-sized memory even
though its allocation is constant with respect to the input size.
"""

import ast
import gc
import textwrap
import weakref

import pytest

from app.analyzers.complexity_analyzer import ComplexityAnalyzer
from app.analyzers.operation_analyzer import OperationAnalyzer


def _report(source: str):
    func = ast.parse(textwrap.dedent(source)).body[0]
    return OperationAnalyzer().analyze(func)


def _allocations(source: str):
    report = _report(source)
    return report.space_complexity_from_allocations, [
        (a["type"], a["complexity"]) for a in report.detected_allocations
    ]


def _space(source: str) -> str:
    return ComplexityAnalyzer().analyze(ast.parse(textwrap.dedent(source))).space_complexity


@pytest.mark.parametrize(
    "source,expected_allocations",
    [
        # Fixed range: the reproduction case from the issue.
        (
            """
            def fixed_list():
                return [x * 2 for x in range(4)]
            """,
            [("1D List Comprehension", "O(1)")],
        ),
        # Literal tuple source has a fixed element count.
        (
            """
            def literal_tuple():
                return [x * 2 for x in (1, 2, 3)]
            """,
            [("1D List Comprehension", "O(1)")],
        ),
        # Fixed nested element: a constant number of constant rows.
        (
            """
            def fixed_nested():
                return [[1, 2] for _ in range(3)]
            """,
            [("1D List Comprehension", "O(1)")],
        ),
        # Nested fixed comprehension: both levels are constant-sized.
        (
            """
            def fixed_nested_comp():
                return [[y for y in range(2)] for _ in range(3)]
            """,
            [("1D List Comprehension", "O(1)"), ("1D List Comprehension", "O(1)")],
        ),
        # Every generator fixed, across multiple generators.
        (
            """
            def fixed_multi_generator():
                return [x + y for x in range(3) for y in (10, 20)]
            """,
            [("1D List Comprehension", "O(1)")],
        ),
        # Set and dict comprehensions follow the same rule.
        (
            """
            def fixed_set():
                return {x * 2 for x in range(4)}
            """,
            [("1D Set Comprehension", "O(1)")],
        ),
        (
            """
            def fixed_dict():
                return {x: x * 2 for x in range(4)}
            """,
            [("1D Dict Comprehension", "O(1)")],
        ),
    ],
)
def test_fixed_size_comprehension_is_constant_space(source, expected_allocations):
    space, allocations = _allocations(source)
    assert space == "O(1)"
    assert allocations == expected_allocations
    assert _space(source) == "O(1)"


def test_fixed_size_comprehension_reasoning_explains_constant_bound():
    report = _report(
        """
        def fixed_list():
            return [x * 2 for x in range(4)]
        """
    )
    assert any("fixed-size" in reason and "O(1)" in reason for reason in report.space_reasoning)


@pytest.mark.parametrize(
    "source",
    [
        # Input-sized generator stays linear.
        """
        def input_sized(n):
            return [x * 2 for x in range(n)]
        """,
        # One fixed and one input-sized generator: the product grows with n.
        """
        def mixed_generators(n):
            return [x + y for x in range(3) for y in range(n)]
        """,
        # Unprovable source cardinality stays conservative.
        """
        def unprovable(items):
            return [x * 2 for x in items]
        """,
        # A shadowed ``range`` is not the built-in, so its size is unproven.
        """
        def shadowed_range(range):
            return [x * 2 for x in range(4)]
        """,
    ],
)
def test_input_sized_or_unprovable_comprehension_stays_linear(source):
    space, allocations = _allocations(source)
    assert space == "O(n)"
    assert allocations == [("1D List Comprehension", "O(n)")]
    assert _space(source) == "O(n)"


@pytest.mark.parametrize(
    "source",
    [
        # An unproven call may return an input-sized collection, so a
        # fixed number of such elements stays conservative.
        """
        def fixed_unknown_call(transform):
            return [transform(x) for x in range(4)]
        """,
        """
        def fixed_copy(data):
            return [data.copy() for _ in range(3)]
        """,
        # A shadowed constructor is an unknown callable, not the built-in.
        """
        def fixed_shadowed_constructor(funcs, n):
            return [[list(range(n)) for _ in range(10)] for list in funcs]
        """,
    ],
)
def test_fixed_size_with_unproven_element_stays_conservative(source):
    space, allocations = _allocations(source)
    assert space == "O(n)"
    assert all(complexity == "O(n)" for _, complexity in allocations)


def test_matrix_detection_is_not_weakened():
    # Genuine matrix: input-sized outer iteration, input-sized rows.
    source = """
    def make_matrix(n):
        return [[0] * n for _ in range(n)]
    """
    space, allocations = _allocations(source)
    assert space == "O(n²)"
    assert allocations == [("2D Matrix / Grid", "O(n²)")]
    assert _space(source) == "O(n²)"


def test_fixed_outer_with_dynamic_inner_stays_linear():
    # A fixed number of input-sized rows is O(n), not O(1): the element
    # allocation still grows with the input on every iteration.
    source = """
    def fixed_rows(n):
        return [[0] * n for _ in range(10)]
    """
    space, allocations = _allocations(source)
    assert space == "O(n)"
    assert ("1D List Comprehension", "O(n)") in allocations
    assert _space(source) == "O(n)"


def test_nested_input_dependent_comprehension_keeps_quadratic_bound():
    source = """
    def nested_comp(n):
        return [[0 for _ in range(n)] for _ in range(n)]
    """
    space, allocations = _allocations(source)
    assert space == "O(n²)"
    assert ("2D Matrix / Grid", "O(n²)") in allocations
    assert _space(source) == "O(n²)"


def test_shadow_cache_entry_from_another_tree_is_not_reused():
    """Cache entries are keyed by id(owner) but verified by identity.

    A freed tree's id can be reused by an unrelated tree in a later
    analysis on the same analyzer (seen on Python 3.11 CI, where a stale
    shadow set turned a shadowed ``list(...)`` back into the built-in
    constructor). Planting an entry under a new tree's id with a different
    owner must not leak the old tree's shadows into the new analysis.
    """
    analyzer = OperationAnalyzer()
    other_tree = ast.parse("def other():\n    list = custom_fn\n")
    func = ast.parse("def f(n):\n    return [x * 2 for x in range(n)]\n").body[0]
    analyzer._scope_shadow_cache[id(func)] = (weakref.ref(other_tree), {"list"})
    assert "list" not in analyzer.get_shadowed_names(func.body, tree=func)


def test_repeated_analyses_on_one_analyzer_keep_shadowing_straight():
    analyzer = ComplexityAnalyzer()
    shadowed = "def f(funcs, n):\n    return [list(range(n)) for list in funcs]\n"
    matrix = "def f(n):\n    return [[0] * n for _ in range(n)]\n"
    for _ in range(25):
        assert analyzer.analyze(ast.parse(shadowed)).space_complexity == "O(n)"
        assert analyzer.analyze(ast.parse(matrix)).space_complexity == "O(n²)"


@pytest.mark.parametrize(
    "source",
    [
        # Indexed access is an implicit __getitem__ call: a custom
        # receiver may return an input-sized list per index, so a fixed
        # iteration count does not prove O(1) element space.
        """
        def build(view):
            return [view[index] for index in range(4)]
        """,
        # A constant-bounded slice of an unproven receiver is still a
        # custom __getitem__ call and may ignore the bounds.
        """
        def build(view):
            return [view[:2] for _ in range(4)]
        """,
        # Attribute access may invoke a property/descriptor returning an
        # input-sized allocation.
        """
        def build(obj):
            return [obj.payload for _ in range(4)]
        """,
        # An unproven access nested inside a literal does not become
        # proven by being subscripted back out of it.
        """
        def build(view):
            return [[view[0], 2][0] for _ in range(4)]
        """,
        # Dict-comprehension values follow the same rule.
        """
        def build(obj):
            return {index: obj.payload for index in range(4)}
        """,
    ],
)
def test_fixed_size_with_unproven_indexed_or_attribute_element_stays_conservative(source):
    space, allocations = _allocations(source)
    assert space == "O(n)"
    assert all(complexity == "O(n)" for _, complexity in allocations)
    assert _space(source) == "O(n)"


def test_custom_getitem_and_property_examples_stay_conservative():
    # The review examples end to end: the class definitions make the
    # implicit calls concrete, and neither may be claimed O(1).
    getitem_source = """
    class View:
        def __init__(self, size):
            self.size = size

        def __getitem__(self, index):
            return [0] * self.size

    def build(view):
        return [view[index] for index in range(4)]
    """
    property_source = """
    class Holder:
        def __init__(self, size):
            self.size = size

        @property
        def payload(self):
            return [0] * self.size

    def build(holder):
        return [holder.payload for _ in range(4)]
    """
    assert _space(getitem_source) == "O(n)"
    # Operation-level for the property case: analyze the build function
    # from the module that defines the property.
    build = ast.parse(textwrap.dedent(property_source)).body[-1]
    report = OperationAnalyzer().analyze(build)
    assert report.space_complexity_from_allocations == "O(n)"


@pytest.mark.parametrize(
    "source",
    [
        # Subscripting a statically established receiver stays proven.
        """
        def build():
            return [[1, 2, 3][0] for _ in range(4)]
        """,
        """
        def build():
            return [(1, 2)[index] for index in range(2)]
        """,
        """
        def build():
            return [list(range(10))[0] for _ in range(4)]
        """,
    ],
)
def test_fixed_size_with_established_subscript_receiver_stays_constant(source):
    space, allocations = _allocations(source)
    assert space == "O(1)"
    assert allocations == [("1D List Comprehension", "O(1)")]


def test_shadow_caches_do_not_retain_analyzed_trees():
    """The analyzer outlives individual analyses, so its caches must not
    keep analyzed ASTs alive: entries are weak-owner keyed and evicted
    when the tree dies (coordinated with PR #232's cache design)."""
    analyzer = OperationAnalyzer()
    tree = ast.parse(
        "def outer():\n"
        "    list = 1\n"
        "    def inner():\n"
        "        return [x for x in range(4)]\n"
        "    return inner\n"
    )
    tree_ref = weakref.ref(tree)
    inner = tree.body[0].body[1]
    analyzer.get_shadowed_names(inner.body, tree=inner, module_tree=tree)
    analyzer.get_comprehension_shadows(inner.body, tree=inner)
    del tree, inner
    gc.collect()
    assert tree_ref() is None
    assert analyzer._module_shadow_cache == {}
    assert analyzer._scope_shadow_cache == {}
    assert analyzer._module_enclosing_cache == {}
    assert analyzer._comp_shadow_cache == {}
