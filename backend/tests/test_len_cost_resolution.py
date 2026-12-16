"""Regression tests: len() cost is resolved from the receiver's type (issue #125).

``CostComposer._resolve_builtin_function_cost()`` returned
``ComplexityClass.constant()`` for every ``len()`` call while explaining the
bound as "len() on established built-in sized container". Nothing established
that container: ``len(obj)`` dispatches through ``type(obj).__len__``, which a
custom class can implement with input-proportional work, and the name ``len``
itself can be rebound by the analysed source.

The resolution now distinguishes three cases:

* a receiver established as a supported built-in sized type keeps the constant
  model under the project's documented built-in container assumption,
* a statically identified class contributes its own composed ``__len__`` cost,
* anything else is reported through the existing unresolved-cost convention,
  which keeps the proven contribution in ``known_time_complexity`` and marks
  the analysis ``PARTIAL``.

No test here executes, imports or instantiates the analysed source.
"""

import ast
import os
import textwrap
import time

import pytest

from app.analyzers.call_graph import CallGraph
from app.analyzers.complexity_analyzer import ComplexityAnalyzer
from app.analyzers.complexity_classes import ComplexityClass
from app.analyzers.cost_composer import CostComposer
from app.analyzers.function_index import FunctionIndex


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

@pytest.fixture
def analyzer() -> ComplexityAnalyzer:
    return ComplexityAnalyzer()


def _analyze(analyzer: ComplexityAnalyzer, source: str):
    return analyzer.analyze(ast.parse(textwrap.dedent(source)))


def _scope(result, name: str):
    matches = [fa for fa in result.function_analyses if fa["name"] == name]
    assert len(matches) == 1, f"expected exactly one scope named {name!r}"
    return matches[0]


def _len_costs(scope):
    return [u for u in scope["unresolved_costs"] if u["operation"] == "len"]


def _assert_constant_len(result, scope_name="measure"):
    """The length operation is modelled and contributes nothing beyond O(1)."""
    scope = _scope(result, scope_name)
    assert _len_costs(scope) == []
    return scope


def _assert_unresolved_len(result, scope_name="measure"):
    """The length operation is reported as unresolved and marks the scope partial."""
    scope = _scope(result, scope_name)
    entries = _len_costs(scope)
    assert len(entries) == 1, scope["unresolved_costs"]
    assert scope["time_complexity"].startswith("Unknown")
    assert scope["analysis_status"] == "PARTIAL"
    assert scope["cost_model_complete"] is False
    return entries[0]


# ------------------------------------------------------------------------------
# The issue's reproduction
# ------------------------------------------------------------------------------

ISSUE_REPRODUCTION = """
class SlowLength:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        total = 0
        for item in self.items:
            total += 1
        return total


def measure(value):
    return len(value)
"""


def test_issue_reproduction_unknown_receiver_is_not_constant(analyzer):
    """An unannotated parameter is not an established built-in sized container."""
    result = _analyze(analyzer, ISSUE_REPRODUCTION)
    entry = _assert_unresolved_len(result)
    assert entry["line"] == ISSUE_REPRODUCTION.splitlines().index("    return len(value)") + 1
    assert entry["context"] == "sequential"
    assert "unproven receiver type" in entry["reason"]
    assert "type(obj).__len__" in entry["reason"]
    # The class that happens to exist elsewhere in the file is not attached to
    # the unknown receiver.
    assert "SlowLength" not in entry["reason"]
    # The custom method is still analysed in its own right.
    assert _scope(result, "__len__")["time_complexity"] == "O(n)"


def test_issue_reproduction_keeps_known_contribution(analyzer):
    """The proven part of the cost survives the unresolved length operation."""
    result = _analyze(analyzer, ISSUE_REPRODUCTION)
    measure = _scope(result, "measure")
    assert measure["known_time_complexity"] == "O(1)"
    assert measure["confidence"] == "LOW"


# ------------------------------------------------------------------------------
# Category A: receivers established as built-in sized objects
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("expression", [
    "[1, 2, 3]",
    "[]",
    "(1, 2)",
    "{'a': 1}",
    "{1, 2}",
    "'abc'",
    "b'abc'",
    "f'{1}'",
])
def test_literal_receivers_stay_constant(analyzer, expression):
    result = _analyze(analyzer, f"""
        def measure():
            return len({expression})
    """)
    scope = _assert_constant_len(result)
    assert scope["time_complexity"] == "O(1)"
    assert scope["analysis_status"] == "COMPLETE"
    assert scope["confidence"] == "HIGH"


@pytest.mark.parametrize("expression", [
    "[v for v in values]",
    "{v for v in values}",
    "{v: v for v in values}",
])
def test_comprehension_receivers_stay_constant(analyzer, expression):
    """The comprehension's own linear construction cost is still charged."""
    result = _analyze(analyzer, f"""
        def measure(values):
            return len({expression})
    """)
    scope = _assert_constant_len(result)
    assert scope["known_time_complexity"] == "O(n)"


@pytest.mark.parametrize("constructor", ["list", "tuple", "dict", "set", "str"])
def test_builtin_constructor_receivers_stay_constant(analyzer, constructor):
    result = _analyze(analyzer, f"""
        def measure(values):
            return len({constructor}(values))
    """)
    _assert_constant_len(result)


def test_locally_assigned_builtin_container_stays_constant(analyzer):
    result = _analyze(analyzer, """
        def measure(values):
            data = [1, 2, 3]
            return len(data)
    """)
    scope = _assert_constant_len(result)
    assert scope["time_complexity"] == "O(1)"
    assert scope["analysis_status"] == "COMPLETE"


def test_alias_of_a_builtin_container_stays_constant(analyzer):
    result = _analyze(analyzer, """
        def measure(values):
            data = [1, 2, 3]
            alias = data
            return len(alias)
    """)
    _assert_constant_len(result)


def test_repeated_list_allocation_stays_constant(analyzer):
    """``[0] * n`` is the project's existing exact-built-in allocation shape."""
    result = _analyze(analyzer, """
        def measure(n):
            buffer = [0] * n
            return len(buffer)
    """)
    scope = _assert_constant_len(result)
    # The allocation's own O(n) cost is still charged; len() adds nothing.
    assert scope["known_time_complexity"] == "O(n)"
    assert scope["analysis_status"] == "COMPLETE"


def test_string_concatenation_receiver_stays_constant(analyzer):
    result = _analyze(analyzer, """
        def measure(prefix: str, suffix: str):
            return len(prefix + suffix)
    """)
    _assert_constant_len(result)


@pytest.mark.parametrize("annotation", ["list", "dict", "set", "tuple", "str", "bytes"])
def test_builtin_annotation_receivers_stay_constant(analyzer, annotation):
    """An annotation is a documented modelling assumption, stated as such."""
    result = _analyze(analyzer, f"""
        def measure(values: {annotation}):
            return len(values)
    """)
    scope = _assert_constant_len(result)
    assert scope["analysis_status"] == "COMPLETE"
    assert scope["time_complexity"] == "O(1)"
    assert scope["confidence"] == "HIGH"


def test_subscripted_annotation_receiver_stays_constant(analyzer):
    result = _analyze(analyzer, """
        def measure(values: list[int]):
            return len(values)
    """)
    _assert_constant_len(result)


def test_varargs_and_kwargs_receivers_are_proven(analyzer):
    """``*args`` is always a tuple and ``**kwargs`` always a dict."""
    result = _analyze(analyzer, """
        def measure(*args, **options):
            return len(args) + len(options)
    """)
    scope = _assert_constant_len(result)
    assert scope["analysis_status"] == "COMPLETE"


def test_nested_constructor_cost_is_kept_once(analyzer):
    """``len(list(values))`` keeps the construction cost without double counting."""
    result = _analyze(analyzer, """
        def measure(values):
            return len(list(values))
    """)
    scope = _assert_constant_len(result)
    # list(values) materialises the argument in O(n); len() itself adds nothing.
    assert scope["time_complexity"] == "O(n)"
    assert scope["analysis_status"] == "COMPLETE"


def test_length_of_a_builtin_container_is_not_charged_twice(analyzer):
    """A plain built-in receiver contributes no cost of its own."""
    result = _analyze(analyzer, """
        def measure(values: list):
            return len(values)
    """)
    scope = _assert_constant_len(result)
    assert scope["time_complexity"] == "O(1)"


# ------------------------------------------------------------------------------
# Category B: statically identified custom classes
# ------------------------------------------------------------------------------

LINEAR_LENGTH_CLASS = """
class SlowLength:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        total = 0
        for item in self.items:
            total += 1
        return total
"""


def test_annotated_custom_receiver_composes_the_method_cost(analyzer):
    result = _analyze(analyzer, LINEAR_LENGTH_CLASS + """

def measure(value: SlowLength):
    return len(value)
""")
    scope = _assert_constant_len(result)
    assert scope["time_complexity"] == "O(n)"
    assert scope["analysis_status"] == "COMPLETE"
    # The composed method cost is visible as the caller's own length operation.
    assert "Sequential call to 'len' (O(n))" in scope["patterns"]


def test_constructed_custom_receiver_composes_the_method_cost(analyzer):
    """The constructor call itself stays unresolved, but len() no longer hides O(n)."""
    result = _analyze(analyzer, LINEAR_LENGTH_CLASS + """

def measure(items):
    value = SlowLength(items)
    return len(value)
""")
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    # Class instantiation is not a resolved call-graph edge (pre-existing), so
    # the scope stays partial -- but the length operation now contributes O(n)
    # to the proven bound instead of O(1).
    assert measure["known_time_complexity"] == "O(n)"


def test_directly_constructed_custom_receiver_composes_the_method_cost(analyzer):
    result = _analyze(analyzer, LINEAR_LENGTH_CLASS + """

def measure(items):
    return len(SlowLength(items))
""")
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["known_time_complexity"] == "O(n)"


def test_custom_constant_length_method_stays_constant(analyzer):
    """A custom __len__ is not assumed linear: its own composed cost is used."""
    result = _analyze(analyzer, """
        class Boxed:
            def __len__(self):
                return 7

        def measure(value: Boxed):
            return len(value)
    """)
    scope = _assert_constant_len(result)
    assert scope["time_complexity"] == "O(1)"
    assert scope["analysis_status"] == "COMPLETE"


def test_custom_quadratic_length_method_composes_quadratic(analyzer):
    result = _analyze(analyzer, """
        class Grid:
            def __len__(self):
                total = 0
                for row in self.rows:
                    for cell in row:
                        total += 1
                return total

        def measure(value: Grid):
            return len(value)
    """)
    scope = _assert_constant_len(result)
    assert scope["time_complexity"] == "O(n²)"


def test_class_defined_after_the_caller_is_still_composed(analyzer):
    """len() is not a call-graph edge, so composition must not depend on source order."""
    result = _analyze(analyzer, """
        def measure(items):
            value = Holder(items)
            return len(value)

        class Holder:
            def __init__(self, items):
                self.items = items

            def __len__(self):
                total = 0
                for item in self.items:
                    total += 1
                return total
    """)
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["known_time_complexity"] == "O(n)"


def test_inherited_length_method_is_composed(analyzer):
    """A class without its own __len__ inherits one from a source base class."""
    result = _analyze(analyzer, """
        class Base:
            def __len__(self):
                total = 0
                for item in self.items:
                    total += 1
                return total

        class Derived(Base):
            def extra(self):
                return 1

        def measure(value: Derived):
            return len(value)
    """)
    scope = _assert_constant_len(result)
    assert scope["time_complexity"] == "O(n)"
    assert "Sequential call to 'len' (O(n))" in scope["patterns"]


def test_subclass_override_is_not_an_exact_builtin_list(analyzer):
    """CustomList(list) instances are not exact built-in lists."""
    result = _analyze(analyzer, """
        class CustomList(list):
            def __len__(self):
                count = 0
                for item in self:
                    count += 1
                return count

        def measure(items):
            value = CustomList(items)
            return len(value)
    """)
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["known_time_complexity"] == "O(n)"
    assert "Sequential call to 'len' (O(n))" in measure["patterns"]


def test_unresolved_work_inside_the_length_method_stays_visible(analyzer):
    """An unresolved call in __len__ is not hidden behind a constant estimate."""
    result = _analyze(analyzer, """
        class CustomLength:
            def __len__(self):
                return external_length_provider()

        def measure(value: CustomLength):
            return len(value)
    """)
    entry = _assert_unresolved_len(result)
    assert "'CustomLength.__len__'" in entry["reason"]
    assert "whose own composed cost is Unknown" in entry["reason"]
    assert _scope(result, "__len__")["analysis_status"] == "PARTIAL"


def test_recursive_length_method_terminates_and_stays_unresolved(analyzer):
    """A __len__ that calls len() on itself must not recurse during composition."""
    result = _analyze(analyzer, """
        class Nested:
            def __len__(self):
                return len(self)

        def measure(value: Nested):
            return len(value)
    """)
    entry = _assert_unresolved_len(result)
    assert "'Nested.__len__'" in entry["reason"]


@pytest.mark.parametrize("source, expected_reason", [
    # Special methods are looked up on the type, never on the instance, so an
    # attribute assigned in __init__ is not what the built-in calls.
    ("""
        class Receiver:
            def __init__(self, fn):
                self.__len__ = fn

        def measure(value: Receiver):
            return len(value)
    """, "defines no __len__ method"),
    # A class-body assignment can bind __len__ to any object.
    ("""
        class Receiver:
            def helper(self):
                return 1

            __len__ = helper

        def measure(value: Receiver):
            return len(value)
    """, "binds __len__ outside a plain method definition"),
    # A decorator changes what the built-in ends up calling.
    ("""
        class Receiver:
            @property
            def __len__(self):
                return 1

        def measure(value: Receiver):
            return len(value)
    """, "wrapped by decorator"),
    # A conditional definition depends on control flow.
    ("""
        class Receiver:
            if FLAG:
                def __len__(self):
                    return 1

        def measure(value: Receiver):
            return len(value)
    """, "defined conditionally"),
    # Nothing to dispatch to at all.
    ("""
        class Receiver:
            def __init__(self):
                self.x = 1

        def measure(value: Receiver):
            return len(value)
    """, "defines no __len__ method"),
])
def test_unusable_length_definitions_stay_unresolved(analyzer, source, expected_reason):
    entry = _assert_unresolved_len(_analyze(analyzer, source))
    assert expected_reason in entry["reason"], entry["reason"]


def test_subclass_overriding_an_annotated_class_is_ambiguous(analyzer):
    """An annotation declares a type; a subclass may override the dispatch target."""
    result = _analyze(analyzer, """
        class Base:
            def __len__(self):
                return 1

        class Derived(Base):
            def __len__(self):
                total = 0
                for item in self.items:
                    total += 1
                return total

        def measure(value: Base):
            return len(value)
    """)
    entry = _assert_unresolved_len(result)
    assert "subclass of the annotated class 'Base' binds its own __len__" in entry["reason"]


def test_class_with_custom_metaclass_stays_unresolved(analyzer):
    result = _analyze(analyzer, """
        class Meta(type):
            pass

        class Managed(metaclass=Meta):
            def __len__(self):
                return 1

        def measure(value: Managed):
            return len(value)
    """)
    entry = _assert_unresolved_len(result)
    assert "not modelled" in entry["reason"]


def test_class_name_rebound_outside_its_definition_stays_unresolved(analyzer):
    result = _analyze(analyzer, """
        class Holder:
            def __len__(self):
                return 1

        Holder = object

        def measure(value: Holder):
            return len(value)
    """)
    entry = _assert_unresolved_len(result)
    assert "outside its class statement" in entry["reason"]


# ------------------------------------------------------------------------------
# Category C: unknown and insufficiently proven receivers
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("source, fragment", [
    # Untyped parameter.
    ("""
        def measure(value):
            return len(value)
    """, "carries no type annotation"),
    # Unknown function return value.
    ("""
        def measure(value):
            return len(provide())
    """, "no statically known type"),
    # Attribute read.
    ("""
        def measure(holder):
            return len(holder.items)
    """, "no static type evidence"),
    # Free variable of this scope.
    ("""
        def measure():
            return len(GLOBAL_TABLE)
    """, "nor bound in its body"),
    # Unpacking target.
    ("""
        def measure(pair):
            first, second = pair
            return len(first)
    """, "bound by unpacking"),
    # Context-manager target.
    ("""
        def measure(ctx):
            with ctx as handle:
                return len(handle)
    """, "bound by a context manager"),
    # Loop target.
    ("""
        def measure(rows):
            for row in rows:
                return len(row)
    """, "is a loop target"),
    # Optional annotation does not establish an exact type.
    ("""
        def measure(value: "list | None"):
            return len(value)
    """, "does not establish a sized type"),
])
def test_unproven_receivers_are_reported_unresolved(analyzer, source, fragment):
    entry = _assert_unresolved_len(_analyze(analyzer, source))
    assert fragment in entry["reason"], entry["reason"]


def test_conditional_type_change_is_not_resolved(analyzer):
    result = _analyze(analyzer, """
        def measure(values, custom, flag):
            target = values

            if flag:
                target = custom

            return len(target)
    """)
    _assert_unresolved_len(result)


@pytest.mark.parametrize("first, second", [
    ("[1, 2, 3]", "Custom()"),
    ("Custom()", "[1, 2, 3]"),
])
def test_reassignment_between_builtin_and_custom_is_not_resolved(analyzer, first, second):
    result = _analyze(analyzer, f"""
        class Custom:
            def __len__(self):
                return 1

        def measure(flag):
            target = {first}
            if flag:
                target = {second}
            return len(target)
    """)
    entry = _assert_unresolved_len(result)
    assert "more than one kind of object" in entry["reason"]


def test_loop_dependent_type_change_is_not_resolved(analyzer):
    result = _analyze(analyzer, """
        def measure(rows):
            target = [1, 2, 3]
            for row in rows:
                target = row
            return len(target)
    """)
    entry = _assert_unresolved_len(result)
    assert "is a loop target" in entry["reason"]


def test_augmented_assignment_receiver_is_not_resolved(analyzer):
    result = _analyze(analyzer, """
        def measure(extra):
            target = [1, 2, 3]
            target += extra
            return len(target)
    """)
    entry = _assert_unresolved_len(result)
    assert "augmented assignment" in entry["reason"]


@pytest.mark.parametrize("call", ["len(*values)", "len(values, 1)", "len(obj=values)"])
def test_unsupported_call_shapes_are_reported_not_crashed(analyzer, call):
    """Valid Python the analysis cannot interpret must stay conservative."""
    result = _analyze(analyzer, f"""
        def measure(values):
            return {call}
    """)
    entry = _assert_unresolved_len(result)
    assert "exactly one plain positional argument" in entry["reason"]


def test_known_surrounding_costs_are_preserved(analyzer):
    """An unresolved length operation does not erase the proven loop cost."""
    result = _analyze(analyzer, """
        def measure(values):
            total = 0
            for outer in values:
                for inner in values:
                    total += 1
            return total + len(values)
    """)
    scope = _scope(result, "measure")
    assert scope["known_time_complexity"] == "O(n²)"
    assert scope["time_complexity"].startswith("Unknown")


# ------------------------------------------------------------------------------
# Shadowing of the built-in name
# ------------------------------------------------------------------------------

def test_user_defined_function_named_len_is_resolved_to_that_function(analyzer):
    result = _analyze(analyzer, """
        def len(value):
            total = 0
            for item in value:
                total += item
            return total

        def measure(values):
            return len(values)
    """)
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["time_complexity"] == "O(n)"
    assert measure["analysis_status"] == "COMPLETE"


@pytest.mark.parametrize("source", [
    # Parameter named len.
    """
    def measure(len, values):
        return len(values)
    """,
    # Local assignment rebinding len.
    """
    def measure(values, callback):
        len = callback
        return len(values)
    """,
    # Module-level rebinding reaching the function.
    """
    len = None

    def measure(values):
        return len(values)
    """,
    # Imported under the built-in's name.
    """
    from helpers import len

    def measure(values):
        return len(values)
    """,
])
def test_shadowed_len_is_not_treated_as_the_builtin(analyzer, source):
    entry = _assert_unresolved_len(_analyze(analyzer, source))
    assert "not provably the Python built-in" in entry["reason"]


def test_enclosing_scope_binding_of_len_reaches_the_nested_scope(analyzer):
    result = _analyze(analyzer, """
        def outer(len):
            def inner(values: list):
                return len(values)
            return inner
    """)
    entry = _assert_unresolved_len(result, scope_name="inner")
    assert "not provably the Python built-in" in entry["reason"]


@pytest.mark.parametrize("source", [
    # Bound only on one module-level control-flow path.
    """
    import os

    if os.environ.get("X"):
        len = None


    def measure(values: list):
        return len(values)
    """,
    # Bound by a module-level context manager target.
    """
    def measure(values: list):
        return len(values)


    with open("f") as len:
        pass
    """,
    # Bound by a module-level class statement.
    """
    class len:
        pass


    def measure(values: list):
        return len(values)
    """,
])
def test_module_level_binding_of_len_reaches_every_function(analyzer, source):
    entry = _assert_unresolved_len(_analyze(analyzer, source))
    assert "binds the name 'len' in this scope" in entry["reason"]


def test_namespace_mutation_leaves_the_binding_of_len_uncertain(analyzer):
    result = _analyze(analyzer, """
        def measure(values: list):
            globals()["len"] = None
            return len(values)
    """)
    entry = _assert_unresolved_len(result)
    assert "mutation of the built-ins namespace" in entry["reason"]


def test_nested_scope_binding_of_len_does_not_leak_outwards(analyzer):
    """A len bound inside a nested def does not shadow the enclosing scope."""
    result = _analyze(analyzer, """
        def measure(values: list):
            def helper():
                len = 1
                return len
            return len(values)
    """)
    scope = _assert_constant_len(result)
    assert scope["time_complexity"] == "O(1)"


def test_sibling_scope_binding_of_len_does_not_leak(analyzer):
    """A len binding in an unrelated scope leaves this scope's call intact."""
    result = _analyze(analyzer, """
        def other(len):
            return len

        def measure(values: list):
            return len(values)
    """)
    scope = _assert_constant_len(result)
    assert scope["time_complexity"] == "O(1)"
    assert scope["analysis_status"] == "COMPLETE"


@pytest.mark.parametrize("source", [
    # A display is an exact built-in whatever the type's name is bound to.
    """
    list = None

    def measure():
        return len([1, 2, 3])
    """,
    # ``*args`` is a tuple by the call protocol, not by the name ``tuple``.
    """
    tuple = None

    def measure(*args):
        return len(args)
    """,
    # Sequence repetition keeps the repeated literal's type.
    """
    list = None

    def measure(n):
        buffer = [0] * n
        return len(buffer)
    """,
])
def test_syntactic_builtin_evidence_survives_a_rebound_type_name(analyzer, source):
    """Only constructor and annotation evidence depends on the name's meaning."""
    scope = _assert_constant_len(_analyze(analyzer, source))
    assert scope["analysis_status"] == "COMPLETE"


@pytest.mark.parametrize("call", ["helper.len([1, 2, 3])", "helper.len(values)"])
def test_attribute_access_named_len_is_not_the_builtin(analyzer, call):
    """A method that happens to be named len is not the built-in function."""
    result = _analyze(analyzer, f"""
        def measure(helper, values):
            return {call}
    """)
    entry = _assert_unresolved_len(result)
    assert "through an attribute rather than the built-in name" in entry["reason"]


@pytest.mark.parametrize("annotation", ["list", "list[int]"])
def test_builtin_annotation_with_overriding_source_subclass_is_ambiguous(analyzer, annotation):
    """An instance of a source subclass satisfies a built-in annotation."""
    result = _analyze(analyzer, f"""
        class CustomList(list):
            def __len__(self):
                count = 0
                for item in self:
                    count += 1
                return count


        def measure(values: {annotation}):
            return len(values)
    """)
    entry = _assert_unresolved_len(result)
    assert "subclass of 'list' that binds its own __len__" in entry["reason"]


def test_builtin_annotation_with_non_overriding_subclass_stays_constant(analyzer):
    """Only an overriding subclass makes the annotated dispatch ambiguous."""
    result = _analyze(analyzer, """
        class Tagged(list):
            def tag(self):
                return 1


        def measure(values: list):
            return len(values)
    """)
    scope = _assert_constant_len(result)
    assert scope["analysis_status"] == "COMPLETE"


def test_literal_receiver_is_unaffected_by_an_overriding_subclass(analyzer):
    """A list display is exactly a list even when a subclass overrides __len__."""
    result = _analyze(analyzer, """
        class CustomList(list):
            def __len__(self):
                count = 0
                for item in self:
                    count += 1
                return count


        def measure():
            return len([1, 2, 3])
    """)
    scope = _assert_constant_len(result)
    assert scope["time_complexity"] == "O(1)"
    assert scope["analysis_status"] == "COMPLETE"


def test_shadowed_builtin_constructor_is_not_trusted(analyzer):
    """A user-defined list() is not the built-in list constructor."""
    result = _analyze(analyzer, """
        def list(values):
            out = []
            for v in values:
                out.append(v)
            return out

        def measure(values):
            return len(list(values))
    """)
    entry = _assert_unresolved_len(result)
    assert "binds the name 'list'" in entry["reason"]


def test_wildcard_import_leaves_the_binding_of_len_uncertain(analyzer):
    """The project already treats a star import as namespace uncertainty."""
    result = _analyze(analyzer, """
        from helpers import *

        def measure(values: list):
            return len(values)
    """)
    entry = _assert_unresolved_len(result)
    assert "wildcard import" in entry["reason"]


# ------------------------------------------------------------------------------
# Independent-review findings
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("source", [
    """
    class Slow:
        def __len__(self):
            total = 0
            for item in self.items:
                total += 1
            return total


    def measure(*args):
        args = Slow()
        return len(args)
    """,
    """
    class Slow:
        def __len__(self):
            total = 0
            for item in self.items:
                total += 1
            return total


    def measure(**options):
        options = Slow()
        return len(options)
    """,
    """
    def measure(*args):
        args = provide()
        return len(args)
    """,
])
def test_rebound_variadic_parameter_is_not_the_original_container(analyzer, source):
    """A variadic parameter starts as a tuple/dict, but the body may rebind it."""
    entry = _assert_unresolved_len(_analyze(analyzer, source))
    # The rebinding disagrees with the initial tuple/dict, or is itself
    # unestablished; either way the variadic origin no longer decides the type.
    assert (
        "more than one kind of object" in entry["reason"]
        or "whose type is not established" in entry["reason"]
    ), entry["reason"]


@pytest.mark.parametrize("signature, receiver", [("*args", "args"), ("**options", "options")])
def test_untouched_variadic_parameter_stays_constant(analyzer, signature, receiver):
    result = _analyze(analyzer, f"""
        def measure({signature}):
            return len({receiver})
    """)
    scope = _assert_constant_len(result)
    assert scope["time_complexity"] == "O(1)"
    assert scope["analysis_status"] == "COMPLETE"


@pytest.mark.parametrize("source", [
    # The initializer builds an object of a class with a linear __len__.
    """
    class Slow:
        def __len__(self):
            total = 0
            for item in self.items:
                total += 1
            return total


    def measure():
        value: list = Slow()
        return len(value)
    """,
    # The initializer's type is not established at all.
    """
    def measure():
        value: list = provide()
        return len(value)
    """,
])
def test_annotated_assignment_does_not_mask_its_initializer(analyzer, source):
    """The declared type does not override what the assignment actually binds."""
    _assert_unresolved_len(_analyze(analyzer, source))


@pytest.mark.parametrize("initializer", ["[1, 2, 3]", "[0] * n", "list(source)"])
def test_annotated_assignment_agreeing_with_its_initializer_stays_constant(
    analyzer, initializer
):
    result = _analyze(analyzer, f"""
        def measure(n, source):
            value: list = {initializer}
            return len(value)
    """)
    _assert_constant_len(result)


@pytest.mark.parametrize("source, fragment", [
    # A def followed by an assignment to the same name.
    ("""
    class Base:
        def __len__(self):
            total = 0
            for item in self.items:
                total += 1
            return total


    class Child(Base):
        def __len__(self):
            return 1

        __len__ = external_callback


    def measure(value: Child):
        return len(value)
    """, "binds __len__ outside a plain method definition"),
    # A decorated override.
    ("""
    class Base:
        def __len__(self):
            total = 0
            for item in self.items:
                total += 1
            return total


    class Child(Base):
        @property
        def __len__(self):
            return 1


    def measure(value: Child):
        return len(value)
    """, "wrapped by decorator"),
    # A conditional override.
    ("""
    class Base:
        def __len__(self):
            total = 0
            for item in self.items:
                total += 1
            return total


    class Child(Base):
        if FLAG:
            def __len__(self):
                return 1


    def measure(value: Child):
        return len(value)
    """, "defined conditionally"),
    # Two overrides.
    ("""
    class Base:
        def __len__(self):
            total = 0
            for item in self.items:
                total += 1
            return total


    class Child(Base):
        def __len__(self):
            return 1

        def __len__(self):
            return 2


    def measure(value: Child):
        return len(value)
    """, "defines __len__ more than once"),
    # The name removed from the class body.
    ("""
    class Base:
        def __len__(self):
            total = 0
            for item in self.items:
                total += 1
            return total


    class Child(Base):
        def __len__(self):
            return 1

        del __len__


    def measure(value: Child):
        return len(value)
    """, "removes __len__ outside a plain method definition"),
    # The name imported into the class body (same binding inventory as the
    # other forms, so it reports the same cause).
    ("""
    class Base:
        def __len__(self):
            total = 0
            for item in self.items:
                total += 1
            return total


    class Child(Base):
        from helpers import __len__


    def measure(value: Child):
        return len(value)
    """, "binds __len__ outside a plain method definition"),
    # The name bound by unpacking.
    ("""
    class Base:
        def __len__(self):
            total = 0
            for item in self.items:
                total += 1
            return total


    class Child(Base):
        __len__, other = external_pair


    def measure(value: Child):
        return len(value)
    """, "binds __len__ outside a plain method definition"),
])
def test_unresolved_override_does_not_fall_back_to_the_base_method(
    analyzer, source, fragment
):
    """A present-but-unusable override is what len() reaches, not the inherited def."""
    entry = _assert_unresolved_len(_analyze(analyzer, source))
    assert fragment in entry["reason"], entry["reason"]


def test_base_class_with_an_unresolved_length_blocks_inherited_resolution(analyzer):
    """An unusable __len__ earlier in the lookup order is not skipped over."""
    result = _analyze(analyzer, """
        class First:
            __len__ = external_callback


        class Second:
            def __len__(self):
                total = 0
                for item in self.items:
                    total += 1
                return total


        class Child(First, Second):
            pass


        def measure(value: Child):
            return len(value)
    """)
    entry = _assert_unresolved_len(result)
    assert "contributes a __len__ that cannot be resolved" in entry["reason"]


def test_absent_override_still_inherits_the_base_method(analyzer):
    """A class that simply defines no __len__ keeps inheriting one."""
    result = _analyze(analyzer, """
        class Base:
            def __len__(self):
                total = 0
                for item in self.items:
                    total += 1
                return total


        class Child(Base):
            def extra(self):
                return 1


        def measure(value: Child):
            return len(value)
    """)
    scope = _assert_constant_len(result)
    assert scope["time_complexity"] == "O(n)"


@pytest.mark.parametrize("source, owner", [
    ("""
    class Container:
        def __new__(cls):
            return external_object()

        def __len__(self):
            total = 0
            for item in self.items:
                total += 1
            return total


    def measure():
        return len(Container())
    """, "Container"),
    ("""
    class Factory:
        def __new__(cls):
            return external_object()


    class Container(Factory):
        def __len__(self):
            total = 0
            for item in self.items:
                total += 1
            return total


    def measure():
        return len(Container())
    """, "Factory"),
])
def test_custom_new_invalidates_constructor_evidence(analyzer, source, owner):
    """``cls(...)`` returns whatever ``__new__`` returns."""
    entry = _assert_unresolved_len(_analyze(analyzer, source))
    assert "is not an identity-preserving allocator" in entry["reason"]
    assert f"'{owner}.__new__'" in entry["reason"]


@pytest.mark.parametrize("allocator", ["super().__new__(cls)", "object.__new__(cls)"])
def test_identity_preserving_new_keeps_constructor_evidence(analyzer, allocator):
    result = _analyze(analyzer, f"""
        class Container:
            def __new__(cls):
                return {allocator}

            def __len__(self):
                total = 0
                for item in self.items:
                    total += 1
                return total


        def measure():
            return len(Container())
    """)
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["known_time_complexity"] == "O(n)"


# ------------------------------------------------------------------------------
# Review follow-up: a class is evidence only where its name reaches it
#
# ``_class_definitions()`` indexes every class statement in the module, so a
# short name used to answer for a definition in an unrelated scope. A bare
# name is resolved locally, then through enclosing *function* scopes, then at
# module level -- a class local to one function is not what another function's
# name means, and a class statement in a class body is an attribute of that
# class rather than a name a method can read.
# ------------------------------------------------------------------------------

SLOW_BODY = """        total = 0
        for item in self.items:
            total += 1
        return total"""


def test_function_local_class_is_not_annotation_evidence(analyzer):
    """A class local to another function does not answer for the annotation."""
    entry = _assert_unresolved_len(_analyze(analyzer, """
        def register():
            class Container:
                def __len__(self):
                    total = 0
                    for item in self.items:
                        total += 1
                    return total


        def measure(value: Container):
            return len(value)
    """))
    assert "does not enclose this expression" in entry["reason"]
    assert "Container" in entry["reason"]


def test_function_local_class_is_not_constructor_evidence(analyzer):
    """``Container()`` does not reach a Container defined inside another function."""
    entry = _assert_unresolved_len(_analyze(analyzer, """
        def register():
            class Container:
                def __len__(self):
                    total = 0
                    for item in self.items:
                        total += 1
                    return total


        def measure():
            return len(Container())
    """))
    assert "does not enclose this expression" in entry["reason"]


def test_class_defined_in_a_class_body_is_not_bare_name_evidence(analyzer):
    """A nested class binds an attribute, not a name a method reads."""
    entry = _assert_unresolved_len(_analyze(analyzer, """
        class Outer:
            class Container:
                def __len__(self):
                    total = 0
                    for item in self.items:
                        total += 1
                    return total


        def measure(value: Container):
            return len(value)
    """))
    assert "does not enclose this expression" in entry["reason"]


def test_enclosing_scope_class_stays_visible_evidence(analyzer):
    """A class the reading scope is nested inside is genuinely visible."""
    result = _analyze(analyzer, """
        def outer():
            class Container:
                def __len__(self):
                    total = 0
                    for item in self.items:
                        total += 1
                    return total

            def measure(value: Container):
                return len(value)

            return measure
    """)
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["known_time_complexity"] == "O(n)"


def test_same_scope_class_stays_visible_evidence(analyzer):
    """A class defined beside the call in one function is visible to it.

    The receiver is a bare annotation: an annotated assignment would have to
    agree with its initializer, which is a separate rule and would mask what
    this test is about.
    """
    result = _analyze(analyzer, """
        def outer(value):
            class Container:
                def __len__(self):
                    total = 0
                    for item in self.items:
                        total += 1
                    return total

            holder: Container
            return len(holder)
    """)
    outer = _scope(result, "outer")
    assert _len_costs(outer) == []
    assert outer["known_time_complexity"] == "O(n)"


def test_module_level_class_stays_visible_everywhere(analyzer):
    """The ordinary case is unchanged: a module-level class answers anywhere."""
    result = _analyze(analyzer, """
        class Container:
            def __len__(self):
                total = 0
                for item in self.items:
                    total += 1
                return total


        def measure(value: Container):
            return len(value)
    """)
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["known_time_complexity"] == "O(n)"


# ------------------------------------------------------------------------------
# Review follow-up: every class-body binding of __new__ decides the allocator
#
# ``_unestablished_allocator()`` inspected indexed ``__new__`` *method
# definitions*, so a class-body statement binding the name some other way --
# an assignment of another function, an import, a ``del`` -- left the
# allocator unexamined while ``Container()`` no longer produced a Container.
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("binding", [
    "__new__ = replacement",
    "__new__ = staticmethod(replacement)",
    "__new__, _other = replacement, None",
    "del __new__",
])
def test_non_method_new_binding_invalidates_constructor_evidence(analyzer, binding):
    """What the class body binds __new__ to is what instantiation calls."""
    entry = _assert_unresolved_len(_analyze(analyzer, f"""
        def replacement(cls):
            return external_object()


        class Container:
            {binding}

            def __len__(self):
                total = 0
                for item in self.items:
                    total += 1
                return total


        def measure():
            return len(Container())
    """))
    assert "__new__ outside a plain method definition" in entry["reason"]
    assert "Container" in entry["reason"]


def test_imported_new_binding_invalidates_constructor_evidence(analyzer):
    """An import into the class body binds __new__ just as an assignment does."""
    entry = _assert_unresolved_len(_analyze(analyzer, """
        class Container:
            from helpers import allocate as __new__

            def __len__(self):
                total = 0
                for item in self.items:
                    total += 1
                return total


        def measure():
            return len(Container())
    """))
    assert "__new__ outside a plain method definition" in entry["reason"]


def test_inherited_non_method_new_binding_invalidates_evidence(analyzer):
    """A base class binding __new__ decides what the subclass constructs."""
    entry = _assert_unresolved_len(_analyze(analyzer, """
        def replacement(cls):
            return external_object()


        class Factory:
            __new__ = replacement


        class Container(Factory):
            def __len__(self):
                total = 0
                for item in self.items:
                    total += 1
                return total


        def measure():
            return len(Container())
    """))
    assert "__new__ outside a plain method definition" in entry["reason"]
    assert "Factory" in entry["reason"]


def test_unrelated_class_body_binding_keeps_constructor_evidence(analyzer):
    """A class-body assignment of some other name is not an allocator."""
    result = _analyze(analyzer, """
        class Container:
            registry = {}

            def __len__(self):
                total = 0
                for item in self.items:
                    total += 1
                return total


        def measure():
            return len(Container())
    """)
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["known_time_complexity"] == "O(n)"


# ------------------------------------------------------------------------------
# Review follow-up: __len__ rebound after the class statement
#
# ``_class_body_binds_length()`` reads the class body, which cannot contain
# ``Container.__len__ = f`` under that spelling. The assignment changes what
# ``type(obj).__len__`` reaches, so the body's method must stop answering for
# the class.
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("mutation", [
    "Container.__len__ = slow_length",
    "del Container.__len__",
    "setattr(Container, '__len__', slow_length)",
    "delattr(Container, '__len__')",
])
def test_len_rebound_after_the_class_statement_is_unresolved(analyzer, mutation):
    """A class-level rebinding is what the built-in reaches."""
    entry = _assert_unresolved_len(_analyze(analyzer, f"""
        class Container:
            def __len__(self):
                return 1


        def slow_length(self):
            total = 0
            for item in self.items:
                total += 1
            return total


        {mutation}


        def measure(value: Container):
            return len(value)
    """))
    assert "outside the class body" in entry["reason"]
    assert "Container.__len__" in entry["reason"]


def test_len_rebound_through_an_alias_is_unresolved(analyzer):
    """An alias of the class name rebinds the same class."""
    entry = _assert_unresolved_len(_analyze(analyzer, """
        class Container:
            def __len__(self):
                return 1


        def slow_length(self):
            return 1


        Alias = Container
        Alias.__len__ = slow_length


        def measure(value: Container):
            return len(value)
    """))
    assert "outside the class body" in entry["reason"]


def test_len_rebound_on_an_unattributable_target_is_unresolved(analyzer):
    """A rebinding this analysis cannot attribute to a class leaves dispatch open."""
    entry = _assert_unresolved_len(_analyze(analyzer, """
        class Container:
            def __len__(self):
                return 1


        def slow_length(self):
            return 1


        registry['Container'].__len__ = slow_length


        def measure(value: Container):
            return len(value)
    """))
    assert "cannot attribute to a class" in entry["reason"]


def test_len_rebound_on_a_base_class_is_unresolved(analyzer):
    """Rebinding a base's __len__ changes what the subclass inherits."""
    entry = _assert_unresolved_len(_analyze(analyzer, """
        class Base:
            def __len__(self):
                return 1


        class Container(Base):
            pass


        def slow_length(self):
            return 1


        Base.__len__ = slow_length


        def measure(value: Container):
            return len(value)
    """))
    assert "outside the class body" in entry["reason"]
    assert "Base.__len__" in entry["reason"]


# ------------------------------------------------------------------------------
# Review follow-up: the alias chain is followed to the class it started from
#
# The rebinding map recorded direct assignments and ``record()`` added only a
# name's immediate aliases, so ``Alias1 = Container; Alias2 = Alias1;
# Alias2.__len__ = f`` attributed the rebinding to ``Alias2`` and ``Alias1``
# but never reached ``Container``, leaving its constant-time ``__len__``
# trusted. The chain is now walked breadth-first with a visited set and a
# traversal cap.
# ------------------------------------------------------------------------------

def _chain_source(binding: str, *, receiver: str = "Container", extra: str = "") -> str:
    """A Container with a constant __len__, a slow replacement, and ``binding``."""
    return f"""
        class Container:
            def __len__(self):
                return 1

{extra}

        def slow_length(self):
            total = 0
            for item in self.items:
                total += 1
            return total


{binding}


        def measure(value: {receiver}):
            return len(value)
    """


@pytest.mark.parametrize("hops, binding", [
    (2, "        Alias1 = Container\n        Alias2 = Alias1\n        Alias2.__len__ = slow_length"),
    (3, "        A1 = Container\n        A2 = A1\n        A3 = A2\n        A3.__len__ = slow_length"),
    (4, "        A1 = Container\n        A2 = A1\n        A3 = A2\n        A4 = A3\n        A4.__len__ = slow_length"),
])
def test_multi_hop_alias_rebinding_is_attributed_to_the_class(analyzer, hops, binding):
    """A rebinding reached through N aliases still names the original class."""
    result = _analyze(analyzer, _chain_source(binding))
    entry = _assert_unresolved_len(result)
    assert "Container.__len__" in entry["reason"]
    assert "outside the class body" in entry["reason"]
    measure = _scope(result, "measure")
    assert measure["known_time_complexity"] == "O(1)"
    assert measure["confidence"] == "LOW"


def test_long_alias_chain_is_followed_to_the_class(analyzer):
    """A chain well past the hand-written cases still resolves within the cap."""
    links = "\n".join(f"        A{i} = A{i - 1}" for i in range(1, 25))
    binding = f"        A0 = Container\n{links}\n        A24.__len__ = slow_length"
    entry = _assert_unresolved_len(_analyze(analyzer, _chain_source(binding)))
    assert "Container.__len__" in entry["reason"]


def test_alias_chain_beyond_the_cap_is_reported_unattributable(analyzer):
    """Exceeding the traversal bound is disclosed, not silently truncated."""
    links = "\n".join(f"        A{i} = A{i - 1}" for i in range(1, 200))
    binding = f"        A0 = Container\n{links}\n        A199.__len__ = slow_length"
    entry = _assert_unresolved_len(_analyze(analyzer, _chain_source(binding)))
    assert "cannot attribute to a class" in entry["reason"]


def test_alias_cycle_terminates_and_stays_conservative(analyzer):
    """A cycle among alias names must not hang, and must still reach the class."""
    binding = (
        "        A = Container\n"
        "        B = A\n"
        "        A = B\n"
        "        B.__len__ = slow_length"
    )
    entry = _assert_unresolved_len(_analyze(analyzer, _chain_source(binding)))
    assert "Container.__len__" in entry["reason"]


def test_alias_cycle_touching_no_class_is_reported_conservatively(analyzer):
    """A cycle whose names are never bound to anything cannot be placed.

    The walk must terminate, and the rebinding must not be waved through: ``A``
    is only ever assigned from ``B`` and vice versa, so nothing establishes
    what it holds and ``Container`` is a candidate like any other class.
    """
    binding = (
        "        A = B\n"
        "        B = A\n"
        "        A.__len__ = slow_length"
    )
    entry = _assert_unresolved_len(_analyze(analyzer, _chain_source(binding)))
    assert "cannot attribute to a class" in entry["reason"]


def test_reassigned_alias_marks_every_candidate_class(analyzer):
    """Without flow sensitivity, both classes the alias may hold are unproven."""
    extra = "        class Other:\n            def __len__(self):\n                return 1\n"
    binding = (
        "        Alias = Container\n"
        "        Alias = Other\n"
        "        Alias.__len__ = slow_length"
    )
    entry = _assert_unresolved_len(_analyze(analyzer, _chain_source(binding, extra=extra)))
    assert "outside the class body" in entry["reason"]


def test_conditionally_bound_alias_marks_every_candidate_class(analyzer):
    """Neither branch can be ruled out, so neither class keeps its claim."""
    extra = "        class Other:\n            def __len__(self):\n                return 1\n"
    binding = (
        "        if flag:\n"
        "            Alias = Container\n"
        "        else:\n"
        "            Alias = Other\n"
        "        Alias.__len__ = slow_length"
    )
    entry = _assert_unresolved_len(_analyze(analyzer, _chain_source(binding, extra=extra)))
    assert "outside the class body" in entry["reason"]


def test_alias_chain_inside_a_function_still_rebinds_the_class(analyzer):
    """A local name assigned from a module-level class rebinds that class object."""
    binding = (
        "        def install():\n"
        "            A1 = Container\n"
        "            A2 = A1\n"
        "            A2.__len__ = slow_length"
    )
    entry = _assert_unresolved_len(_analyze(analyzer, _chain_source(binding)))
    assert "Container.__len__" in entry["reason"]


@pytest.mark.parametrize("mutation", [
    "setattr(A2, '__len__', slow_length)",
    "delattr(A2, '__len__')",
    "del A2.__len__",
    "A2.__len__ = slow_length",
])
def test_every_mutation_form_follows_the_alias_chain(analyzer, mutation):
    """The chain is resolved regardless of how the rebinding is spelled."""
    binding = f"        A1 = Container\n        A2 = A1\n        {mutation}"
    entry = _assert_unresolved_len(_analyze(analyzer, _chain_source(binding)))
    assert "Container.__len__" in entry["reason"]


@pytest.mark.parametrize("binding", [
    # walrus-bound alias
    "        A1 = Container\n        (A2 := A1)\n        A2.__len__ = slow_length",
    # annotated alias
    "        A1 = Container\n        A2: type = A1\n        A2.__len__ = slow_length",
    # element-wise tuple unpacking
    "        A1, _unused = Container, None\n        A2 = A1\n        A2.__len__ = slow_length",
])
def test_alias_binding_forms_build_the_chain(analyzer, binding):
    """Walrus, annotated and destructured bindings all alias the class."""
    entry = _assert_unresolved_len(_analyze(analyzer, _chain_source(binding)))
    assert "Container.__len__" in entry["reason"]


def test_augmented_assignment_is_not_an_alias(analyzer):
    """``a += b`` is ``a = a + b``; it does not make ``a`` refer to ``b``."""
    binding = (
        "        A1 = Container\n"
        "        counter = 0\n"
        "        counter += A1"
    )
    result = _analyze(analyzer, _chain_source(binding))
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["analysis_status"] == "COMPLETE"


def test_alias_chain_on_a_base_class_invalidates_the_inherited_method(analyzer):
    """A subclass inheriting the rebound method must not keep the old cost."""
    entry = _assert_unresolved_len(_analyze(analyzer, """
        class Base:
            def __len__(self):
                return 1


        class Child(Base):
            pass


        def slow_length(self):
            total = 0
            for item in self.items:
                total += 1
            return total


        A1 = Base
        A2 = A1
        A2.__len__ = slow_length


        def measure(value: Child):
            return len(value)
    """))
    assert "Base.__len__" in entry["reason"]


def test_subclass_with_its_own_length_is_unaffected_by_a_base_alias_rebinding(analyzer):
    """An established override is what len() reaches, so the base rebinding is moot."""
    result = _analyze(analyzer, """
        class Base:
            def __len__(self):
                return 1


        class Child(Base):
            def __len__(self):
                return 2


        def slow_length(self):
            return 1


        A1 = Base
        A2 = A1
        A2.__len__ = slow_length


        def measure(value: Child):
            return len(value)
    """)
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["known_time_complexity"] == "O(1)"
    assert measure["analysis_status"] == "COMPLETE"


def test_alias_chain_to_an_unrelated_class_leaves_this_one_resolved(analyzer):
    """Only the class the chain actually reaches loses its evidence."""
    extra = "        class Other:\n            def __len__(self):\n                return 1\n"
    binding = (
        "        A1 = Other\n"
        "        A2 = A1\n"
        "        A2.__len__ = slow_length"
    )
    result = _analyze(analyzer, _chain_source(binding, extra=extra))
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["known_time_complexity"] == "O(1)"
    assert measure["analysis_status"] == "COMPLETE"
    assert measure["confidence"] == "HIGH"


def test_alias_without_any_rebinding_keeps_the_class_resolved(analyzer):
    """Aliasing a class is not by itself a mutation."""
    binding = "        A1 = Container\n        A2 = A1"
    result = _analyze(analyzer, _chain_source(binding))
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["analysis_status"] == "COMPLETE"


def test_alias_rebinding_does_not_disturb_a_builtin_receiver(analyzer):
    """A proven built-in receiver keeps its constant model regardless."""
    result = _analyze(analyzer, """
        class Container:
            def __len__(self):
                return 1


        def slow_length(self):
            return 1


        Alias1 = Container
        Alias2 = Alias1
        Alias2.__len__ = slow_length


        def measure(values: list):
            return len(values)
    """)
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["time_complexity"] == "O(1)"
    assert measure["analysis_status"] == "COMPLETE"


def test_alias_rebinding_reaches_a_deferred_callback_receiver(analyzer):
    """The deferred-lambda path uses the same resolver, so it sees the rebinding."""
    result = _analyze(analyzer, """
        class Container:
            def __len__(self):
                return 1


        def slow_length(self):
            return 1


        Alias1 = Container
        Alias2 = Alias1
        Alias2.__len__ = slow_length


        def measure(value: Container):
            callback = lambda: len(value)
            return callback
    """)
    measure = _scope(result, "measure")
    assert measure["analysis_status"] == "PARTIAL"
    assert measure["known_time_complexity"] == "O(1)"
    assert any("deferred_callback" == u["context"] for u in measure["unresolved_costs"])


def test_alias_rebinding_is_reported_once_per_call(analyzer):
    """The chain walk must not duplicate the disclosure or the known cost."""
    binding = (
        "        A1 = Container\n"
        "        A2 = A1\n"
        "        A3 = A2\n"
        "        A3.__len__ = slow_length"
    )
    result = _analyze(analyzer, _chain_source(binding))
    measure = _scope(result, "measure")
    assert len(_len_costs(measure)) == 1
    assert measure["known_time_complexity"] == "O(1)"


def test_alias_resolution_is_deterministic_across_runs(analyzer):
    """Set-based traversal must not let ordering leak into the reported reason."""
    binding = (
        "        A1 = Container\n"
        "        A2 = A1\n"
        "        A3 = A2\n"
        "        A3.__len__ = slow_length"
    )
    source = _chain_source(binding)
    reasons = {
        _assert_unresolved_len(_analyze(analyzer, source))["reason"] for _ in range(5)
    }
    assert len(reasons) == 1


def test_long_alias_chain_analysis_stays_bounded(analyzer):
    """A long chain is answered from one cached walk, not one per len() call."""
    links = "\n".join(f"        A{i} = A{i - 1}" for i in range(1, 40))
    calls = "\n".join(f"            len(value{i})" for i in range(30))
    source = f"""
        class Container:
            def __len__(self):
                return 1


        def slow_length(self):
            return 1


        A0 = Container
{links}
        A39.__len__ = slow_length


        def measure(value: Container):
            value0 = value1 = value2 = value3 = value4 = value
            value5 = value6 = value7 = value8 = value9 = value
            value10 = value11 = value12 = value13 = value14 = value
            value15 = value16 = value17 = value18 = value19 = value
            value20 = value21 = value22 = value23 = value24 = value
            value25 = value26 = value27 = value28 = value29 = value
{calls}
            return len(value)
    """
    started = time.perf_counter()
    result = _analyze(analyzer, source)
    elapsed = time.perf_counter() - started
    assert _scope(result, "measure")["analysis_status"] == "PARTIAL"
    # Generous: the point is that the walk is cached and bounded, not a benchmark.
    assert elapsed < 20.0


# ------------------------------------------------------------------------------
# Review follow-up: what a rebinding target actually is
#
# Tracing the alias chain answers "which class", but a target the chain cannot
# place was previously left alone, so `A = factory(); A.__len__ = f` kept every
# class's constant-time claim even though `factory()` may well return one. The
# target is now classified as the classes it reaches, a proven instance, or
# unplaceable -- and only a proven instance is waved through, because an
# attribute written on an instance lands in its __dict__ and never changes
# what `type(obj).__len__` reaches.
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("binding", [
    # a call result may be a class
    "        A = factory()\n        A.__len__ = slow_length",
    # an attribute path may be a class
    "        A = Holder.Ref\n        A.__len__ = slow_length",
    # a name this source never binds may be anything
    "        A.__len__ = slow_length",
    # the name 'self' is not evidence on its own
    "        self = factory()\n        self.__len__ = slow_length",
])
def test_unplaceable_rebinding_target_withholds_every_claim(analyzer, binding):
    """A target that cannot be placed could be any class, including this one."""
    entry = _assert_unresolved_len(_analyze(analyzer, _chain_source(binding)))
    assert "cannot attribute to a class" in entry["reason"]


@pytest.mark.parametrize("definition", [
    # the bound receiver of a method is an instance, whatever it is called
    "            def install(self, func):\n                self.__len__ = func",
    "            def install(this, func):\n                this.__len__ = func",
    # async methods, properties and generator methods have receivers too
    "            async def install(self, func):\n                self.__len__ = func",
    "            @property\n            def view(self):\n                self.__len__ = None\n                return 1",
    "            def walk(self):\n                self.__len__ = None\n                yield 1",
])
def test_instance_receiver_rebinding_keeps_the_class_resolved(analyzer, definition):
    """Writing through a bound receiver sets an instance attribute, not the type."""
    result = _analyze(analyzer, f"""
        class Container:
            def __len__(self):
                return 1

{definition}


        def measure(value: Container):
            return len(value)
    """)
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["analysis_status"] == "COMPLETE"
    assert measure["known_time_complexity"] == "O(1)"


def test_classmethod_receiver_is_the_class_and_withholds_the_claim(analyzer):
    """``cls`` is the class object, so a rebinding on it does change dispatch."""
    _assert_unresolved_len(_analyze(analyzer, """
        class Container:
            def __len__(self):
                return 1

            @classmethod
            def install(cls, func):
                cls.__len__ = func


        def measure(value: Container):
            return len(value)
    """))


def test_staticmethod_first_parameter_is_not_a_receiver(analyzer):
    """A static method has no bound receiver, so its first parameter proves nothing."""
    _assert_unresolved_len(_analyze(analyzer, """
        class Container:
            def __len__(self):
                return 1

            @staticmethod
            def install(target, func):
                target.__len__ = func


        def measure(value: Container):
            return len(value)
    """))


def test_parameter_named_self_in_a_plain_function_is_not_evidence(analyzer):
    """The spelling of a parameter is never what makes it an instance."""
    _assert_unresolved_len(_analyze(analyzer, """
        class Container:
            def __len__(self):
                return 1


        def slow_length(self):
            return 1


        def install(self, func):
            self.__len__ = func


        def measure(value: Container):
            return len(value)
    """))


@pytest.mark.parametrize("binding", [
    # constructed from a class this source defines
    "        obj = Container()\n        obj.__len__ = slow_length",
    # constructed from a built-in type
    "        obj = list()\n        obj.__len__ = slow_length",
    # deletion through a proven instance is equally harmless
    "        obj = Container()\n        del obj.__len__",
])
def test_constructed_instance_rebinding_keeps_the_class_resolved(analyzer, binding):
    result = _analyze(analyzer, _chain_source(binding))
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["analysis_status"] == "COMPLETE"


def test_annotated_parameter_is_an_established_instance(analyzer):
    """An annotation naming a class establishes the parameter holds an instance."""
    result = _analyze(analyzer, """
        class Container:
            def __len__(self):
                return 1


        def slow_length(self):
            return 1


        def install(target: Container, func):
            target.__len__ = func


        def measure(value: Container):
            return len(value)
    """)
    assert _len_costs(_scope(result, "measure")) == []


def test_a_name_that_is_both_an_alias_and_an_instance_stays_conservative(analyzer):
    """If the name may hold the class itself, the class cannot keep its claim."""
    binding = (
        "        A = Container\n"
        "        A = Container()\n"
        "        A.__len__ = slow_length"
    )
    entry = _assert_unresolved_len(_analyze(analyzer, _chain_source(binding)))
    assert "Container.__len__" in entry["reason"]


# ------------------------------------------------------------------------------
# Review follow-up: alias edges are per scope
# ------------------------------------------------------------------------------

def test_unrelated_local_alias_does_not_reach_another_scopes_name(analyzer):
    """A local ``Helper`` in one function does not answer for ``Helper`` in another."""
    result = _analyze(analyzer, """
        class Container:
            def __len__(self):
                return 1


        def slow_length(self):
            return 1


        def unrelated():
            Helper = Container
            return Helper


        def other():
            Helper = Container()
            Helper.__len__ = slow_length


        def measure(value: Container):
            return len(value)
    """)
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["analysis_status"] == "COMPLETE"


def test_local_alias_of_the_class_in_its_own_scope_still_counts(analyzer):
    """Scope keying must not lose a chain that genuinely reaches the class."""
    binding = (
        "        def other():\n"
        "            Helper = Container\n"
        "            Helper.__len__ = slow_length"
    )
    entry = _assert_unresolved_len(_analyze(analyzer, _chain_source(binding)))
    assert "Container.__len__" in entry["reason"]


def test_nested_function_reading_an_enclosing_alias_is_followed(analyzer):
    """A closure reads the enclosing binding, so the chain continues outward."""
    binding = (
        "        def outer():\n"
        "            A = Container\n"
        "            def inner():\n"
        "                A.__len__ = slow_length\n"
        "            return inner"
    )
    entry = _assert_unresolved_len(_analyze(analyzer, _chain_source(binding)))
    assert "Container.__len__" in entry["reason"]


def test_global_declaration_retargets_the_binding(analyzer):
    """``global A`` makes the write bind the module name, not a local one."""
    binding = (
        "        def install():\n"
        "            global A\n"
        "            A = Container\n"
        "\n"
        "        A.__len__ = slow_length"
    )
    entry = _assert_unresolved_len(_analyze(analyzer, _chain_source(binding)))
    assert "Container.__len__" in entry["reason"]


def test_nonlocal_declaration_retargets_the_binding(analyzer):
    """``nonlocal A`` binds the enclosing function's name."""
    binding = (
        "        def outer():\n"
        "            A = None\n"
        "            def inner():\n"
        "                nonlocal A\n"
        "                A = Container\n"
        "            inner()\n"
        "            A.__len__ = slow_length"
    )
    entry = _assert_unresolved_len(_analyze(analyzer, _chain_source(binding)))
    assert "Container.__len__" in entry["reason"]


def test_rebinding_another_class_does_not_affect_this_one(analyzer):
    """Only the class actually written to loses its evidence."""
    result = _analyze(analyzer, """
        class Other:
            def __len__(self):
                return 1


        class Container:
            def __len__(self):
                return 1


        def slow_length(self):
            return 1


        Other.__len__ = slow_length


        def measure(value: Container):
            return len(value)
    """)
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["known_time_complexity"] == "O(1)"


def test_instance_attribute_named_len_keeps_class_evidence(analyzer):
    """``self.__len__ = f`` is an instance attribute; the built-in uses the type."""
    result = _analyze(analyzer, """
        class Container:
            def __len__(self):
                return 1

            def install(self, func):
                self.__len__ = func


        def measure(value: Container):
            return len(value)
    """)
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["known_time_complexity"] == "O(1)"


def test_unrelated_setattr_keeps_class_evidence(analyzer):
    """A setattr of some other attribute is not a __len__ rebinding."""
    result = _analyze(analyzer, """
        class Container:
            def __len__(self):
                return 1


        setattr(Container, 'label', 'x')


        def measure(value: Container):
            return len(value)
    """)
    measure = _scope(result, "measure")
    assert _len_costs(measure) == []
    assert measure["known_time_complexity"] == "O(1)"


@pytest.mark.parametrize("source, strength", [
    # The expression form itself determines the type.
    ("""
    def measure():
        return len([1, 2, 3])
    """, "established as"),
    ("""
    def measure(values):
        return len(list(values))
    """, "established as"),
    # The type rests on a documented modelling assumption.
    ("""
    def measure(values: list):
        return len(values)
    """, "modelled as"),
    ("""
    def measure(n):
        buffer = [0] * n
        return len(buffer)
    """, "modelled as"),
])
def test_reasoning_separates_guarantees_from_modelling_assumptions(
    analyzer, source, strength
):
    """A syntactic guarantee and a modelling assumption are not stated alike."""
    tree = ast.parse(textwrap.dedent(source))
    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)
    composer = CostComposer(
        index=index,
        call_graph=graph,
        loop_analyzer=analyzer.loop_analyzer,
        recursion_analyzer=analyzer.recursion_analyzer,
        operation_analyzer=analyzer.operation_analyzer,
    )
    composer.compose_all()
    sites = [s for s in graph.call_sites if s.callee_name == "len"]
    assert len(sites) == 1
    cost, complete, reason = composer._resolve_call_site_cost(sites[0])
    assert complete is True
    assert cost == ComplexityClass.constant()
    assert strength in reason, reason


def test_repetition_by_a_custom_count_establishes_nothing(analyzer):
    """A custom right operand's __rmul__ decides the resulting type."""
    result = _analyze(analyzer, """
        class Weird:
            def __rmul__(self, other):
                return external_object()


        def measure():
            buffer = [0] * Weird()
            return len(buffer)
    """)
    entry = _assert_unresolved_len(result)
    assert "whose __rmul__ decides the resulting type" in entry["reason"]


@pytest.mark.parametrize("count", ["5", "n", "cfg.size", "len(other)"])
def test_repetition_by_an_integer_count_stays_constant(analyzer, count):
    """An integer count is the project's existing allocation assumption."""
    result = _analyze(analyzer, f"""
        def measure(n, cfg, other: list):
            buffer = [0] * {count}
            return len(buffer)
    """)
    _assert_constant_len(result)


@pytest.mark.parametrize("source", [
    # A def followed by an assignment to the same name.
    """
    class Base:
        def __len__(self):
            return 1


    class Child(Base):
        def __len__(self):
            return 1

        __len__ = external_callback


    def measure(value: Base):
        return len(value)
    """,
    # A decorated definition.
    """
    class Base:
        def __len__(self):
            return 1


    class Child(Base):
        @property
        def __len__(self):
            return 1


    def measure(value: Base):
        return len(value)
    """,
    # A conditional definition.
    """
    class Base:
        def __len__(self):
            return 1


    class Child(Base):
        if FLAG:
            def __len__(self):
                return 1


    def measure(value: Base):
        return len(value)
    """,
])
def test_subclass_binding_len_unusably_makes_an_annotation_ambiguous(analyzer, source):
    """A binding that cannot be used still displaces the annotated class's method."""
    entry = _assert_unresolved_len(_analyze(analyzer, source))
    assert "binds its own __len__" in entry["reason"], entry["reason"]


def test_builtin_subclass_binding_len_unusably_makes_an_annotation_ambiguous(analyzer):
    """Same rule for a built-in annotation whose source subclass rebinds __len__."""
    result = _analyze(analyzer, """
        class CustomList(list):
            def __len__(self):
                return 1

            __len__ = external_callback


        def measure(values: list):
            return len(values)
    """)
    entry = _assert_unresolved_len(result)
    assert "subclass of 'list' that binds its own __len__" in entry["reason"]


def test_subclass_without_a_length_binding_keeps_the_annotation_usable(analyzer):
    """A subclass that defines no __len__ inherits the annotated method unchanged."""
    result = _analyze(analyzer, """
        class Base:
            def __len__(self):
                return 1


        class Child(Base):
            def extra(self):
                return 1


        def measure(value: Base):
            return len(value)
    """)
    scope = _assert_constant_len(result)
    assert scope["time_complexity"] == "O(1)"
    assert scope["analysis_status"] == "COMPLETE"


@pytest.mark.parametrize("levels", [1, 2])
def test_indirectly_inherited_unresolved_length_blocks_lookup(analyzer, levels):
    """An unusable binding further up a base's chain is not mistaken for absence."""
    chain = "class Root:\n    __len__ = external_callback\n\n\n"
    parent = "Root"
    for index in range(levels):
        chain += f"class Mid{index}({parent}):\n    pass\n\n\n"
        parent = f"Mid{index}"
    source = chain + f"""class Second:
    def __len__(self):
        total = 0
        for item in self.items:
            total += 1
        return total


class Child({parent}, Second):
    pass


def measure(value: Child):
    return len(value)
"""
    entry = _assert_unresolved_len(_analyze(analyzer, source))
    assert "contributes a __len__ that cannot be resolved" in entry["reason"]


def test_indirectly_absent_length_still_inherits_from_a_later_base(analyzer):
    """A base chain that genuinely defines no __len__ does not block the next base."""
    result = _analyze(analyzer, """
        class Root:
            def extra(self):
                return 1


        class First(Root):
            pass


        class Second:
            def __len__(self):
                total = 0
                for item in self.items:
                    total += 1
                return total


        class Child(First, Second):
            pass


        def measure(value: Child):
            return len(value)
    """)
    scope = _assert_constant_len(result)
    assert scope["time_complexity"] == "O(n)"


# ------------------------------------------------------------------------------
# Static-analysis invariants
# ------------------------------------------------------------------------------

SIDE_EFFECTING_LENGTH = """
import os

MARKER = "/tmp/pycode-issue-125-must-not-exist"


class Destructive:
    def __len__(self):
        with open(MARKER, "w") as handle:
            handle.write("executed")
        os.environ["PYCODE_ISSUE_125"] = "executed"
        return 1


def measure(value: Destructive):
    return len(value)
"""


def test_analysis_never_executes_the_length_method(tmp_path, monkeypatch, analyzer):
    """Resolving a custom __len__ reads its indexed cost, never calls it."""
    marker = tmp_path / "issue-125-marker"
    source = SIDE_EFFECTING_LENGTH.replace(
        "/tmp/pycode-issue-125-must-not-exist",
        str(marker).replace("\\", "\\\\"),
    )
    monkeypatch.delenv("PYCODE_ISSUE_125", raising=False)

    result = _analyze(analyzer, source)

    assert marker.exists() is False
    assert "PYCODE_ISSUE_125" not in os.environ
    # The method was still indexed and analysed from its structure alone.
    assert _scope(result, "__len__")["analysis_status"] in ("COMPLETE", "PARTIAL")
    assert _scope(result, "measure")["analysis_status"] in ("COMPLETE", "PARTIAL")


def test_resolution_does_not_mutate_the_ast(analyzer):
    tree = ast.parse(textwrap.dedent(LINEAR_LENGTH_CLASS + """

def measure(items):
    value = SlowLength(items)
    return len(value)
"""))
    before = ast.dump(tree, include_attributes=True)
    analyzer.analyze(tree)
    assert ast.dump(tree, include_attributes=True) == before


@pytest.mark.parametrize("source", [
    ISSUE_REPRODUCTION,
    LINEAR_LENGTH_CLASS + "\n\ndef measure(value: SlowLength):\n    return len(value)\n",
    "def measure(values):\n    return len(list(values))\n",
])
def test_repeated_analysis_is_deterministic(analyzer, source):
    first = _analyze(analyzer, source)
    second = _analyze(ComplexityAnalyzer(), source)
    assert first.time_complexity == second.time_complexity
    assert first.known_time_complexity == second.known_time_complexity
    assert first.analysis_status == second.analysis_status
    assert [u.model_dump() for u in (first.unresolved_costs or [])] == [
        u.model_dump() for u in (second.unresolved_costs or [])
    ]


def test_public_cost_table_keeps_its_call_graph_ordering(analyzer):
    """Composing a __len__ out of order must not reorder ``computed_costs``."""
    source = textwrap.dedent("""
        def measure(items):
            value = Holder(items)
            return len(value)

        class Holder:
            def __len__(self):
                total = 0
                for item in self.items:
                    total += 1
                return total
    """)
    tree = ast.parse(source)
    index = FunctionIndex.from_ast(tree)
    graph = CallGraph(index)
    composer = CostComposer(
        index=index,
        call_graph=graph,
        loop_analyzer=analyzer.loop_analyzer,
        recursion_analyzer=analyzer.recursion_analyzer,
        operation_analyzer=analyzer.operation_analyzer,
    )
    composer.compose_all()
    expected = [fid for scc in graph.sccs for fid in scc] + ["<module>"]
    assert list(composer.computed_costs) == expected


def test_analyze_endpoint_reports_the_unresolved_length_operation():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        response = client.post(
            "/api/analyze",
            json={"title": "Issue 125 unknown receiver", "code": ISSUE_REPRODUCTION},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is True
    assert payload["analysis_status"] == "PARTIAL"
    assert payload["cost_model_complete"] is False
    assert payload["analysis_schema_version"] == "1.1"
    measure = next(fa for fa in payload["function_analyses"] if fa["name"] == "measure")
    assert measure["time_complexity"].startswith("Unknown")
    assert measure["known_time_complexity"] == "O(1)"
    assert [u["operation"] for u in measure["unresolved_costs"]] == ["len"]


# ------------------------------------------------------------------------------
# Deferred callback bodies: the same evidence decides the length operation
# ------------------------------------------------------------------------------
#
# A lambda that is not invoked in a recognised way is reported, not assumed, but
# the scan that decides whether its body does any work read ``BUILTIN_COST_MODEL``,
# where ``len`` is O(1) whatever the receiver is. ``lambda: len(values)`` over an
# unproven receiver was therefore presented as a complete, constant-time result -
# the assumption this issue removes, on a second code path. The body is now judged
# by the receiver evidence a real call site uses.


def _callback_costs(scope):
    return [u for u in scope["unresolved_costs"] if u["context"] == "deferred_callback"]


def _assert_unresolved_callback_length(result, scope_name="measure"):
    """The length operation in the callback body is disclosed, not assumed free."""
    scope = _scope(result, scope_name)
    entries = _callback_costs(scope)
    assert len(entries) == 1, scope["unresolved_costs"]
    assert scope["time_complexity"].startswith("Unknown")
    assert scope["analysis_status"] == "PARTIAL"
    assert scope["cost_model_complete"] is False
    assert scope["confidence"] == "LOW"
    assert entries[0]["operation"] == "lambda"
    return entries[0]


def _assert_resolved_callback(result, scope_name="measure"):
    """The callback body is provably free, so nothing is reported for it."""
    scope = _scope(result, scope_name)
    assert scope["unresolved_costs"] == []
    assert scope["analysis_status"] == "COMPLETE"
    assert scope["cost_model_complete"] is True
    return scope


@pytest.mark.parametrize("source, fragment", [
    # The receiver is an unannotated parameter of the enclosing function: the
    # example from the review of this pull request.
    ("""
        def measure(values):
            callback = lambda: len(values)
            return callback
    """, "carries no type annotation"),
    # The receiver is the lambda's own parameter, which carries no annotation
    # because a lambda takes none.
    ("""
        def measure(rows):
            callback = lambda row: len(row)
            return callback
    """, "parameter of the lambda on line 3"),
    # A lambda parameter shadows a proven name of the enclosing scope: the body
    # sees the argument, not the list.
    ("""
        def measure():
            values = [1, 2, 3]
            callback = lambda values: len(values)
            return callback
    """, "parameter of the lambda on line 4"),
    # A name the body itself binds is not the enclosing one either.
    ("""
        def measure():
            values = [1, 2, 3]
            callback = lambda: len(values) if (values := provide()) else 0
            return callback
    """, "bound inside the lambda on line 4"),
    # The enclosing scope binds 'len', so the body does not call the built-in.
    ("""
        def measure(values: list):
            len = provide
            callback = lambda: len(values)
            return callback
    """, "binds the name 'len' in this scope"),
    # The lambda binds 'len' itself.
    ("""
        def measure(values: list):
            callback = lambda len: len(values)
            return callback
    """, "the lambda binds the name 'len' itself"),
    # An attribute named len is a method, not the built-in.
    ("""
        def measure(helper):
            callback = lambda: helper.len()
            return callback
    """, "reaches 'len' through an attribute"),
    # The receiver's type is established, and its __len__ is not constant time.
    ("""
        def measure(value: Slow):
            callback = lambda: len(value)
            return callback

        class Slow:
            def __len__(self):
                total = 0
                for item in self.items:
                    total += 1
                return total
    """, "is O(n), not constant time"),
])
def test_unproven_callback_length_is_reported(analyzer, source, fragment):
    entry = _assert_unresolved_callback_length(_analyze(analyzer, source))
    assert fragment in entry["reason"], entry["reason"]


@pytest.mark.parametrize("source", [
    # Annotated parameter of the enclosing scope.
    """
        def measure(values: list):
            callback = lambda: len(values)
            return callback
    """,
    # Literal receiver, whose type the expression form guarantees.
    """
        def measure():
            callback = lambda: len([1, 2, 3])
            return callback
    """,
    # Local binding of the enclosing scope, established as a built-in list.
    """
        def measure():
            values = [1, 2, 3]
            callback = lambda: len(values)
            return callback
    """,
    # The lambda's own variadic parameters start out as a fresh tuple and dict.
    """
        def measure():
            callback = lambda *args: len(args)
            return callback
    """,
    """
        def measure():
            callback = lambda **options: len(options)
            return callback
    """,
    # A statically identified class whose __len__ composes to constant time.
    """
        def measure(value: Fast):
            callback = lambda: len(value)
            return callback

        class Fast:
            def __len__(self):
                return 0
    """,
])
def test_proven_callback_length_stays_complete(analyzer, source):
    _assert_resolved_callback(_analyze(analyzer, source))


def test_callback_length_keeps_the_known_bound_of_its_scope(analyzer):
    """The scope's own derived bound is unchanged; only the total is unproven."""
    result = _analyze(analyzer, """
        def measure(values: list, items):
            callback = lambda: len(items)
            total = 0

            for value in values:
                total += 1

            return total, callback
    """)
    entry = _assert_unresolved_callback_length(result)
    assert "len(items)" in entry["reason"]
    scope = _scope(result, "measure")
    assert scope["known_time_complexity"] == "O(n)"


def test_callback_length_does_not_charge_the_body_cost(analyzer):
    """An unproven length operation is disclosed, never estimated."""
    result = _analyze(analyzer, """
        def measure(values):
            callback = lambda: len(values)
            return callback
    """)
    scope = _scope(result, "measure")
    assert scope["known_time_complexity"] == "O(1)"
    assert "deferred_callback" in [u["context"] for u in scope["unresolved_costs"]]


def test_nested_invoked_lambda_binds_the_name_its_body_sees(analyzer):
    """A lambda invoked inside the body is the scope the call is written in."""
    entry = _assert_unresolved_callback_length(_analyze(analyzer, """
        def measure(values: list, custom):
            callback = lambda: (lambda values: len(values))(custom)
            return callback
    """))
    assert "parameter of the lambda on line 3" in entry["reason"], entry["reason"]


def test_sibling_lambda_binding_does_not_hide_the_enclosing_one(analyzer):
    """Only the lambdas a call is written inside decide what its names mean."""
    _assert_resolved_callback(_analyze(analyzer, """
        def measure(values: list):
            other = lambda values: 0
            callback = lambda: len(values)
            return callback, other
    """))


def test_invoked_key_callback_is_resolved_as_a_call_site(analyzer):
    """A recognised key= callback runs here, so its len() is a real call site."""
    result = _analyze(analyzer, """
        def measure(rows):
            return sorted(rows, key=lambda row: len(row))
    """)
    scope = _scope(result, "measure")
    assert _callback_costs(scope) == []
    assert [u["operation"] for u in scope["unresolved_costs"]] == ["len"]


def test_analyze_endpoint_reports_the_unresolved_callback_length():
    from fastapi.testclient import TestClient

    from app.main import app

    source = textwrap.dedent("""
        def measure(values):
            callback = lambda: len(values)
            return callback
    """)
    with TestClient(app) as client:
        response = client.post(
            "/api/analyze",
            json={"title": "Issue 125 deferred callback", "code": source},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is True
    assert payload["analysis_status"] == "PARTIAL"
    measure = next(fa for fa in payload["function_analyses"] if fa["name"] == "measure")
    assert measure["time_complexity"].startswith("Unknown")
    assert measure["known_time_complexity"] == "O(1)"
    assert measure["confidence"] == "LOW"
    [entry] = [u for u in measure["unresolved_costs"] if u["context"] == "deferred_callback"]
    assert "len(values)" in entry["reason"]
