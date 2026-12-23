"""Regression tests: clear() on a built-in container is linear (issue #126).

The container method resolver and BUILTIN_METHOD_COST_MODEL both modelled
``clear()`` as O(1). Clearing a list, dict or set releases every retained
entry, so it is O(n) in the number of entries. That model applies only
when an annotation or the receiver's bindings establish it as a built-in
list, dict or set. A fixed-size literal stays O(1), and an unannotated,
custom-typed or otherwise unproven receiver stays unresolved instead of
receiving built-in semantics from the method name alone.
"""

import ast
import textwrap

import pytest

from app.analyzers.complexity_analyzer import ComplexityAnalyzer
from app.analyzers.complexity_classes import ComplexityClass
from app.analyzers.cost_composer import BUILTIN_METHOD_COST_MODEL


def _process(source: str):
    result = ComplexityAnalyzer().analyze(ast.parse(textwrap.dedent(source)))
    return {fa["name"]: fa for fa in result.function_analyses}["process"]


@pytest.mark.parametrize(
    "source",
    [
        """
        def process(items: list):
            items.clear()
        """,
        """
        from typing import List

        def process(items: List[int]):
            items.clear()
        """,
        """
        def process(mapping: dict):
            mapping.clear()
        """,
        """
        def process(values: set):
            values.clear()
        """,
        """
        def process(n):
            buf = [0] * n
            buf.clear()
        """,
        """
        def process(n):
            buf = [1]
            for i in range(n):
                buf.append(i)
            buf.clear()
        """,
        """
        def process(data):
            seen = set(data)
            seen.clear()
        """,
        """
        def process(data):
            index = {x: i for i, x in enumerate(data)}
            index.clear()
        """,
    ],
)
def test_clear_on_builtin_container_is_linear(source):
    analysis = _process(source)
    assert analysis["time_complexity"] == "O(n)"
    assert analysis["analysis_status"] == "COMPLETE"


def test_clear_inside_input_loop_scales_with_the_loop():
    analysis = _process(
        """
        def process(items: list, n):
            for _ in range(n):
                items.clear()
        """
    )
    assert analysis["time_complexity"] == "O(n²)"


@pytest.mark.parametrize(
    "source",
    [
        """
        def process(n):
            buf = [1, 2, 3]
            buf.clear()
        """,
        """
        def process(n):
            lookup = {"a": 1, "b": 2}
            if len(lookup) > 1:
                lookup.clear()
        """,
        """
        def process(n):
            [1, 2].clear()
        """,
    ],
)
def test_clear_on_fixed_size_literal_is_constant(source):
    analysis = _process(source)
    assert analysis["time_complexity"] == "O(1)"


@pytest.mark.parametrize(
    "body",
    [
        # Rebound to a new list built from the input
        "buf = []\n    buf = list(data)",
        # Grown by the input with an augmented assignment
        "buf = []\n    buf += data",
        # Grown through an alias
        "buf = []\n    alias = buf\n    alias += data",
    ],
)
def test_literal_that_can_grow_is_not_treated_as_fixed(body):
    analysis = _process(f"def process(data):\n    {body}\n    buf.clear()\n")
    assert analysis["time_complexity"] == "O(n)"


@pytest.mark.parametrize(
    "source",
    [
        """
        def process(queue: "Queue"):
            queue.clear()
        """,
        """
        def process(items: Optional[list]):
            items.clear()
        """,
    ],
)
def test_clear_on_custom_typed_receiver_stays_unresolved(source):
    analysis = _process(source)
    assert analysis["time_complexity"].startswith("Unknown")
    assert analysis["analysis_status"] == "PARTIAL"
    assert analysis["confidence"] == "LOW"


@pytest.mark.parametrize(
    "source",
    [
        # Annotation does not prove a value from an untyped source.
        """
        def process(data):
            buf: list = data
            buf.clear()
        """,
        # Unannotated parameter: could be any object with a clear() method
        """
        def process(items):
            items.clear()
        """,
        """
        def process(items, n):
            for _ in range(n):
                items.clear()
        """,
        # Bound to an unproven value
        """
        def process(data):
            buf = data
            buf.clear()
        """,
        """
        def process(factory):
            buf = factory()
            buf.clear()
        """,
        # Attribute receivers carry no local type evidence
        """
        def process(self):
            self.cache.clear()
        """,
        # A shadowed constructor does not prove a built-in type
        """
        def process(data):
            list = make_custom
            buf = list(data)
            buf.clear()
        """,
        # One unproven binding is enough to lose the evidence
        """
        def process(data, flag):
            buf = []
            if flag:
                buf = data
            buf.clear()
        """,
        """
        def process(data):
            for buf in data:
                buf.clear()
        """,
    ],
)
def test_clear_on_unproven_receiver_stays_unresolved(source):
    analysis = _process(source)
    assert analysis["time_complexity"].startswith("Unknown")
    assert analysis["analysis_status"] == "PARTIAL"
    assert analysis["confidence"] == "LOW"
    assert any("clear" in str(cost) for cost in analysis["unresolved_costs"])


def test_fallback_cost_model_agrees_with_resolver():
    assert BUILTIN_METHOD_COST_MODEL["clear"] == ComplexityClass.linear()


@pytest.mark.parametrize(
    "rebind",
    [
        "match data:\n        case buf:\n            pass",
        "match data:\n        case [*buf]:\n            pass",
        "match data:\n        case {**buf}:\n            pass",
        "match data:\n        case list() as buf:\n            pass",
        "try:\n        pass\n    except Exception as buf:\n        pass",
        "from somewhere import buf",
        "def buf():\n        pass",
        "f = lambda buf: buf.append(1)",
    ],
)
def test_rebinding_outside_plain_assignment_is_not_treated_as_fixed(rebind):
    # Each form rebinds (or shadows) `buf`, so the fixed-size proof must not hold
    analysis = _process(f"def process(data):\n    buf = [1, 2]\n    {rebind}\n    buf.clear()\n")
    assert analysis["time_complexity"] != "O(1)"


def test_match_capture_rebinding_before_clear_is_unresolved():
    analysis = _process(
        """
        def process(data):
            buf = [1, 2]
            match data:
                case buf:
                    pass
            buf.clear()
        """
    )
    # The capture may bind any object, so neither the fixed-size proof nor
    # the built-in type evidence holds
    assert analysis["time_complexity"].startswith("Unknown")
    assert analysis["analysis_status"] == "PARTIAL"


def test_match_on_other_names_keeps_the_literal_fixed():
    analysis = _process(
        """
        def process(data):
            buf = [1, 2]
            match data:
                case [first, *rest]:
                    pass
            buf.clear()
        """
    )
    assert analysis["time_complexity"] == "O(1)"
