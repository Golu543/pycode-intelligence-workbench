"""Regression tests: slice cost requires receiver evidence (issue #181).

``OperationAnalyzer`` treated every ``ast.Subscript`` with an ``ast.Slice``
as a built-in container slice: it recorded the O(k) copy model and, inside
a loop, set ``has_slice_in_loop``, which the loop composer raises to
O(n²). Nothing established that the receiver was a built-in
list/str/tuple/bytes rather than a custom object whose ``__getitem__``
has a different, or unresolved, cost.

Only a receiver established as a built-in list/str/tuple/bytes -- by an
annotation, a literal, an unrebound built-in constructor, or a local
binding of one of those -- now receives the O(k) model and the loop flag.
A custom receiver whose class and ``__getitem__`` are statically
resolved is charged that method's composed cost, scaled by enclosing
loops. A custom receiver that cannot be resolved, and an unknown
receiver, are reported through the existing unresolved-cost convention:
the proven contribution stays in ``known_time_complexity``, the total
is Unknown, and the scope is PARTIAL. The loop multiplier composes only
the proven per-iteration work.

No test here executes, imports or instantiates the analysed source.
"""

import ast
import gc
import textwrap
import weakref

import pytest

from app.analyzers.complexity_analyzer import ComplexityAnalyzer
from app.analyzers.operation_analyzer import OperationAnalyzer


def _analyze(source: str):
    return ComplexityAnalyzer().analyze(ast.parse(textwrap.dedent(source)))


def _scope(result, name: str = "process"):
    matches = [fa for fa in result.function_analyses if fa["name"] == name]
    assert len(matches) == 1, f"expected exactly one scope named {name!r}"
    return matches[0]


def _slice_costs(scope):
    return [u for u in scope["unresolved_costs"] if u["operation"] == "slice"]


def _assert_unresolved_slice(scope, *, known: str, context: str = "loop"):
    entries = _slice_costs(scope)
    assert len(entries) == 1, scope["unresolved_costs"]
    assert entries[0]["context"] == context
    assert "no established built-in" in entries[0]["reason"]
    assert scope["time_complexity"].startswith("Unknown")
    assert scope["known_time_complexity"] == known
    assert scope["analysis_status"] == "PARTIAL"
    assert scope["cost_model_complete"] is False
    assert scope["confidence"] == "LOW"
    return entries[0]


def _operation_report(source: str, name: str = "process"):
    tree = ast.parse(textwrap.dedent(source))
    func = next(
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    )
    return OperationAnalyzer().analyze(func, module_tree=tree)


# ------------------------------------------------------------------------------
# The issue's reproduction
# ------------------------------------------------------------------------------


def test_issue_reproduction_builtin_receiver_keeps_quadratic_loop_cost():
    scope = _scope(
        _analyze(
            """
            def process(items: list, n):
                for _ in range(n):
                    part = items[:]
            """
        )
    )
    assert _slice_costs(scope) == []
    assert scope["time_complexity"] == "O(n²)"
    assert scope["analysis_status"] == "COMPLETE"


def test_issue_reproduction_custom_receiver_is_not_a_list_slice():
    scope = _scope(
        _analyze(
            """
            class View:
                def __getitem__(self, key):
                    return 1

            def process(view: View, n):
                for _ in range(n):
                    part = view[:]
            """
        )
    )
    # The custom __getitem__ is statically resolved and known O(1), so
    # the slice composes with the loop to O(n) -- not the built-in
    # O(n²) slicing pattern, and not unresolved.
    assert _slice_costs(scope) == []
    assert scope["time_complexity"] == "O(n)"
    assert scope["known_time_complexity"] == "O(n)"
    assert scope["analysis_status"] == "COMPLETE"
    assert "View.__getitem__" in scope["reasoning"]


# ------------------------------------------------------------------------------
# Proven built-in receivers keep the existing model exactly
# ------------------------------------------------------------------------------


@pytest.mark.parametrize("annotation", ["list", "str", "tuple", "bytes", "list[int]", "tuple[int, ...]"])
def test_annotated_builtin_receiver_in_loop_is_quadratic(annotation):
    scope = _scope(
        _analyze(
            f"""
            def process(values: {annotation}, n):
                for _ in range(n):
                    part = values[:]
            """
        )
    )
    assert _slice_costs(scope) == []
    assert scope["time_complexity"] == "O(n²)"
    assert scope["analysis_status"] == "COMPLETE"


@pytest.mark.parametrize(
    "assignment",
    [
        "values = [1, 2, 3]",
        "values = 'abc'",
        "values = (1, 2, 3)",
        "values = b'abc'",
        "values = list(data)",
        "values = tuple(data)",
        "values = [0] * n",
    ],
)
def test_locally_bound_builtin_receiver_in_loop_is_quadratic(assignment):
    scope = _scope(
        _analyze(
            f"""
            def process(data, n):
                {assignment}
                for _ in range(n):
                    part = values[:]
            """
        )
    )
    assert _slice_costs(scope) == []
    assert scope["time_complexity"] == "O(n²)"
    assert scope["analysis_status"] == "COMPLETE"


@pytest.mark.parametrize(
    "receiver",
    ["[1, 2, 3]", "'abc'", "(1, 2, 3)", "b'abc'", "list(data)", "tuple(data)", "sorted(data)"],
)
def test_literal_and_constructor_receivers_are_proven(receiver):
    report = _operation_report(
        f"""
        def process(data, n):
            for _ in range(n):
                part = {receiver}[:]
        """
    )
    assert report.has_slice_in_loop is True
    assert report.unresolved_slices == []
    slices = [op for op in report.operations if op["name"] == "slice"]
    assert len(slices) == 1
    assert slices[0]["cost"] == "O(k)"
    assert slices[0]["in_loop"] is True


def test_alias_and_self_slice_keep_builtin_evidence():
    scope = _scope(
        _analyze(
            """
            def process(items: list, n):
                alias = items
                for _ in range(n):
                    part = alias[:]
                    items = items[1:]
            """
        )
    )
    assert _slice_costs(scope) == []
    assert scope["time_complexity"] == "O(n²)"
    assert scope["analysis_status"] == "COMPLETE"


def test_varargs_receiver_is_a_proven_tuple():
    scope = _scope(
        _analyze(
            """
            def process(n, *args):
                for _ in range(n):
                    part = args[:]
            """
        )
    )
    assert _slice_costs(scope) == []
    assert scope["time_complexity"] == "O(n²)"
    assert scope["analysis_status"] == "COMPLETE"


def test_builtin_slice_outside_loop_stays_complete():
    scope = _scope(
        _analyze(
            """
            def process(items: list):
                return items[:]
            """
        )
    )
    assert _slice_costs(scope) == []
    assert scope["analysis_status"] == "COMPLETE"


# ------------------------------------------------------------------------------
# Custom and unknown receivers are unresolved, never O(k) / O(n²) by default
# ------------------------------------------------------------------------------


def test_unknown_receiver_in_loop_is_unresolved():
    scope = _scope(
        _analyze(
            """
            def process(values, n):
                for _ in range(n):
                    part = values[:]
            """
        )
    )
    _assert_unresolved_slice(scope, known="O(n)")


def test_unknown_receiver_outside_loop_is_unresolved():
    scope = _scope(
        _analyze(
            """
            def process(values):
                return values[:]
            """
        )
    )
    _assert_unresolved_slice(scope, known="O(1)", context="sequential")


def test_constructed_custom_receiver_slice_is_resolved():
    scope = _scope(
        _analyze(
            """
            class View:
                def __getitem__(self, key):
                    return 1

            def process(n):
                view = View()
                for _ in range(n):
                    part = view[:]
            """
        )
    )
    # The slice itself resolves to the known O(1) __getitem__; the scope
    # stays PARTIAL only because the View() constructor call is a
    # separate unresolved call site.
    assert _slice_costs(scope) == []
    assert scope["known_time_complexity"] == "O(n)"
    assert scope["analysis_status"] == "PARTIAL"
    assert [u["operation"] for u in scope["unresolved_costs"]] == ["View"]


def test_attribute_receiver_has_no_local_evidence():
    scope = _scope(
        _analyze(
            """
            def process(self, n):
                for _ in range(n):
                    part = self.items[:]
            """
        )
    )
    _assert_unresolved_slice(scope, known="O(n)")


def test_operation_report_records_unknown_slice_without_loop_flag():
    report = _operation_report(
        """
        def process(values, n):
            for _ in range(n):
                part = values[:]
        """
    )
    assert report.has_slice_in_loop is False
    assert len(report.unresolved_slices) == 1
    assert report.unresolved_slices[0]["in_loop"] is True
    slices = [op for op in report.operations if op["name"] == "slice"]
    assert len(slices) == 1
    assert slices[0]["cost"] == "Unknown"
    assert slices[0]["in_loop"] is True


# ------------------------------------------------------------------------------
# Nested loops compose only the proven per-iteration cost
# ------------------------------------------------------------------------------


def test_builtin_slice_in_nested_loops_stays_complete():
    scope = _scope(
        _analyze(
            """
            def process(items: list, n):
                for _ in range(n):
                    for _ in range(n):
                        part = items[:]
            """
        )
    )
    assert _slice_costs(scope) == []
    assert scope["time_complexity"] == "O(n²)"
    assert scope["analysis_status"] == "COMPLETE"


def test_unknown_slice_in_nested_loops_keeps_only_proven_loop_cost():
    scope = _scope(
        _analyze(
            """
            def process(values, n):
                for _ in range(n):
                    for _ in range(n):
                        part = values[:]
            """
        )
    )
    # The nested loops themselves are proven O(n²); the unproven slice
    # adds no fabricated factor on top of them.
    _assert_unresolved_slice(scope, known="O(n²)")


# ------------------------------------------------------------------------------
# Evidence is withdrawn when the binding stops establishing a built-in
# ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        # Rebound to an unproven value before the loop
        """
        def process(items: list, values, n):
            items = values
            for _ in range(n):
                part = items[:]
        """,
        # One unproven branch is enough to lose the evidence
        """
        def process(data, flag, n):
            items = [1, 2, 3]
            if flag:
                items = data
            for _ in range(n):
                part = items[:]
        """,
        # Tuple unpacking does not inherit the whole value's type
        """
        def process(pair, n):
            items, other = pair
            for _ in range(n):
                part = items[:]
        """,
        # A rebound constructor does not prove a built-in result
        """
        def process(data, make_custom, n):
            list = make_custom
            items = list(data)
            for _ in range(n):
                part = items[:]
        """,
        # A comprehension target shadows the outer binding of the same name
        """
        def process(items: list, rows):
            return [items[:] for items in rows]
        """,
    ],
)
def test_unproven_binding_is_not_a_builtin_slice(source):
    scope = _scope(_analyze(source))
    assert _slice_costs(scope), scope["unresolved_costs"]
    assert scope["time_complexity"].startswith("Unknown")
    assert scope["analysis_status"] == "PARTIAL"


# ------------------------------------------------------------------------------
# Statically resolved custom __getitem__ costs compose (issue #181)
# ------------------------------------------------------------------------------


def test_linear_getitem_in_loop_composes_to_quadratic():
    scope = _scope(
        _analyze(
            """
            class View:
                def __getitem__(self, n):
                    total = 0
                    for i in range(n):
                        total += i
                    return total

            def process(view: View, n):
                for _ in range(n):
                    part = view[:]
            """
        )
    )
    assert _slice_costs(scope) == []
    assert scope["time_complexity"] == "O(n²)"
    assert scope["analysis_status"] == "COMPLETE"


def test_linear_getitem_outside_loop_charges_method_cost():
    scope = _scope(
        _analyze(
            """
            class View:
                def __getitem__(self, n):
                    total = 0
                    for i in range(n):
                        total += i
                    return total

            def process(view: View):
                return view[:]
            """
        )
    )
    assert _slice_costs(scope) == []
    assert scope["time_complexity"] == "O(n)"
    assert scope["analysis_status"] == "COMPLETE"


def test_inherited_getitem_is_resolved():
    scope = _scope(
        _analyze(
            """
            class Base:
                def __getitem__(self, key):
                    return 1

            class View(Base):
                pass

            def process(view: View, n):
                for _ in range(n):
                    part = view[:]
            """
        )
    )
    assert _slice_costs(scope) == []
    assert scope["time_complexity"] == "O(n)"
    assert scope["analysis_status"] == "COMPLETE"


@pytest.mark.parametrize(
    "source",
    [
        # Annotation names no class defined in this source.
        """
        def process(view: View, n):
            for _ in range(n):
                part = view[:]
        """,
        # A subclass binding its own __getitem__ makes annotation-based
        # dispatch ambiguous.
        """
        class View:
            def __getitem__(self, key):
                return 1

        class Sub(View):
            def __getitem__(self, key):
                return 2

        def process(view: View, n):
            for _ in range(n):
                part = view[:]
        """,
        # The resolved method's own cost is unresolved.
        """
        class View:
            def __getitem__(self, key):
                return mystery(key)

        def process(view: View, n):
            for _ in range(n):
                part = view[:]
        """,
        # __getitem__ rebound outside the class body.
        """
        class View:
            def __getitem__(self, key):
                return 1

        View.__getitem__ = lambda self, key: 2

        def process(view: View, n):
            for _ in range(n):
                part = view[:]
        """,
    ],
)
def test_unresolvable_custom_receiver_stays_unresolved(source):
    scope = _scope(_analyze(source))
    entries = _slice_costs(scope)
    assert len(entries) == 1, scope["unresolved_costs"]
    assert scope["time_complexity"].startswith("Unknown")
    assert scope["known_time_complexity"] == "O(n)"
    assert scope["analysis_status"] == "PARTIAL"


def test_shadow_caches_do_not_retain_analyzed_trees():
    """The analyzer outlives individual analyses, so its shadow caches
    must not keep analyzed ASTs alive: entries are weak-owner keyed and
    evicted when the tree dies (coordinated with PR #231's cache design,
    replacing the strong owner references this PR originally added)."""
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


@pytest.mark.parametrize(
    "source",
    [
        # A custom __new__ returning another type: View(...) is not a
        # View, so View.__getitem__ is not the dispatch target.
        """
        class View:
            def __new__(cls):
                return []

            def __getitem__(self, key):
                return 1

        def process(n):
            for _ in range(n):
                part = View()[:]
        """,
        # Same through a local binding of the constructed value.
        """
        class View:
            def __new__(cls):
                return "text"

            def __getitem__(self, key):
                return 1

        def process(n):
            view = View()
            for _ in range(n):
                part = view[:]
        """,
        # An inherited __new__ decides what instantiation returns too.
        """
        class Base:
            def __new__(cls):
                return []

        class View(Base):
            def __getitem__(self, key):
                return 1

        def process(n):
            for _ in range(n):
                part = View()[:]
        """,
        # A list subclass with a custom __new__ is not proven to
        # produce a list (or a MyList) either.
        """
        class MyList(list):
            def __new__(cls):
                return "text"

            def __getitem__(self, key):
                return 1

        def process(n):
            for _ in range(n):
                part = MyList()[:]
        """,
        # Nor is a str subclass whose __new__ returns another object.
        """
        class MyStr(str):
            def __new__(cls):
                return []

            def __getitem__(self, key):
                return 1

        def process(n):
            for _ in range(n):
                part = MyStr()[:]
        """,
    ],
)
def test_constructed_receiver_with_custom_new_stays_unresolved(source):
    scope = _scope(_analyze(source))
    entries = _slice_costs(scope)
    assert len(entries) == 1, scope["unresolved_costs"]
    assert "__new__" in entries[0]["reason"]
    assert scope["time_complexity"].startswith("Unknown")
    assert scope["known_time_complexity"] == "O(n)"
    assert scope["analysis_status"] == "PARTIAL"


def test_constructed_receiver_with_identity_new_still_resolves():
    scope = _scope(
        _analyze(
            """
            class View:
                def __new__(cls):
                    return super().__new__(cls)

                def __getitem__(self, key):
                    return 1

            def process(n):
                view = View()
                for _ in range(n):
                    part = view[:]
            """
        )
    )
    # The slice resolves; the scope stays PARTIAL only because the
    # View() constructor call is a separate unresolved call site.
    assert _slice_costs(scope) == []
    assert scope["known_time_complexity"] == "O(n)"
    assert scope["analysis_status"] == "PARTIAL"
    assert [u["operation"] for u in scope["unresolved_costs"]] == ["View"]


@pytest.mark.parametrize(
    "source",
    [
        # Imported external base: it may carry a __new__ returning
        # another type, so View() is not proven to be a View and
        # View.__getitem__ must not be charged.
        """
        from external_lib import ExternalBase

        class View(ExternalBase):
            def __getitem__(self, key):
                return 1

        def process(n):
            for _ in range(n):
                part = View()[:]
        """,
        # Same through a local binding of the constructed value.
        """
        from external_lib import ExternalBase

        class View(ExternalBase):
            def __getitem__(self, key):
                return 1

        def process(n):
            view = View()
            for _ in range(n):
                part = view[:]
        """,
        # Attribute base (module.Base) is equally unresolvable here.
        """
        import external_lib

        class View(external_lib.ExternalBase):
            def __getitem__(self, key):
                return 1

        def process(n):
            for _ in range(n):
                part = View()[:]
        """,
        # The unresolved base hides behind a source-defined base.
        """
        from external_lib import ExternalBase

        class Middle(ExternalBase):
            pass

        class View(Middle):
            def __getitem__(self, key):
                return 1

        def process(n):
            for _ in range(n):
                part = View()[:]
        """,
    ],
)
def test_constructed_receiver_with_unresolved_external_base_stays_unresolved(source):
    scope = _scope(_analyze(source))
    entries = _slice_costs(scope)
    assert len(entries) == 1, scope["unresolved_costs"]
    assert "__new__" in entries[0]["reason"]
    assert scope["time_complexity"].startswith("Unknown")
    assert scope["known_time_complexity"] == "O(n)"
    assert scope["analysis_status"] == "PARTIAL"


def test_constructed_receiver_with_builtin_base_still_resolves():
    # A built-in base (list) has an identity-preserving allocator for
    # subclasses, so construction stays established and the custom
    # __getitem__ cost is charged.
    scope = _scope(
        _analyze(
            """
            class View(list):
                def __getitem__(self, key):
                    return 1

            def process(n):
                view = View()
                for _ in range(n):
                    part = view[:]
            """
        )
    )
    assert _slice_costs(scope) == []
    assert scope["known_time_complexity"] == "O(n)"
