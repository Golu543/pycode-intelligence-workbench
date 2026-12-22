"""Receiver-aware property getter resolution (issue #118).

A non-call attribute read ``obj.value`` runs a property getter only when
``obj`` is an instance of a class whose lookup order reaches a built-in
``@property`` named ``value``. Matching the attribute *name* against every
indexed property connected unrelated classes' getters to one read and leaked
their cost into the caller. These tests pin the receiver-aware contract:

* a getter edge exists only when the receiver and the member are proven;
* an unproven receiver (or an unprovable member) is kept as one *unresolved*
  property site, never guessed and never fanned out to every same-named getter;
* writes, deletions and class-level access do not fabricate a getter call.

Nothing here executes the analysed source.
"""
import textwrap
from typing import List, Optional, Tuple

import pytest

from app.analyzers.ast_parser import SafeASTParser
from app.analyzers.call_graph import CallGraph
from app.analyzers.complexity_analyzer import ComplexityAnalyzer
from app.analyzers.function_index import FunctionIndex

UNRESOLVED = "unresolved_property:"

TWO_CLASSES = """
class Expensive:
    @property
    def value(self):
        total = 0
        for item in self.items:
            total += item
        return total

class Cheap:
    @property
    def value(self):
        return 1
"""


# ---------------------------------------------------------------- helpers
def _tree(code: str):
    tree, err = SafeASTParser().parse_code(textwrap.dedent(code))
    assert err is None
    return tree


def build(code: str) -> Tuple[FunctionIndex, CallGraph]:
    index = FunctionIndex.from_ast(_tree(code))
    return index, CallGraph(index)


def analyze(code: str):
    return ComplexityAnalyzer().analyze(_tree(code))


def func_id(index: FunctionIndex, qualified_name: str) -> str:
    matches = [f.func_id for f in index.functions.values() if f.qualified_name == qualified_name]
    assert len(matches) == 1, f"{qualified_name!r} matched {matches}"
    return matches[0]


def property_sites(graph: CallGraph, index: FunctionIndex, caller: str):
    """The sites a non-call attribute read produced in ``caller`` (they carry no call node)."""
    cid = func_id(index, caller)
    return [s for s in graph.call_sites if s.caller_id == cid and s.call_node is None]


def outcome(code: str, caller: str = "probe") -> List[str]:
    """One entry per property site: the resolved getter's qualified name, or the unresolved reason."""
    index, graph = build(code)
    result = []
    for site in property_sites(graph, index, caller):
        if site.is_resolved:
            result.append(index.functions[site.callee_id].qualified_name)
        else:
            assert site.unresolved_reason.startswith(UNRESOLVED), site.unresolved_reason
            result.append(site.unresolved_reason)
    return sorted(result)


def assert_resolves(code: str, expected: str, caller: str = "probe"):
    assert outcome(code, caller) == [expected]


def assert_unresolved(code: str, reason: Optional[str] = None, caller: str = "probe"):
    got = outcome(code, caller)
    assert len(got) == 1 and got[0].startswith(UNRESOLVED), got
    if reason is not None:
        assert got[0].endswith(f":{reason}"), got


def assert_no_site(code: str, caller: str = "probe"):
    assert outcome(code, caller) == []


def assert_graph_consistent(graph: CallGraph):
    """Forward/reverse adjacency and resolved call sites describe the same edges."""
    for caller, callees in graph.adj_list.items():
        for callee in callees:
            assert caller in graph.reverse_adj_list[callee]
    for callee, callers in graph.reverse_adj_list.items():
        for caller in callers:
            assert callee in graph.adj_list[caller]
    resolved = {(s.caller_id, s.callee_id) for s in graph.call_sites if s.is_resolved}
    assert resolved == {(a, b) for a, bs in graph.adj_list.items() for b in bs}


def costs(code: str):
    return {f["name"]: f for f in analyze(code).function_analyses}


# ---------------------------------------------------- Group A: original defect
def test_original_defect_cheap_receiver_resolves_only_cheap_getter():
    code = TWO_CLASSES + "\ndef read_cheap(obj: Cheap):\n    return obj.value\n"
    index, graph = build(code)
    cheap, expensive = func_id(index, "Cheap.value"), func_id(index, "Expensive.value")
    caller = func_id(index, "read_cheap")

    assert graph.adj_list[caller] == {cheap}
    assert graph.reverse_adj_list[cheap] == {caller}
    assert graph.reverse_adj_list[expensive] == set()
    assert graph.get_reachable_from(caller) == {caller, cheap}
    assert [s.callee_id for s in property_sites(graph, index, "read_cheap")] == [cheap]
    assert_graph_consistent(graph)


def test_original_defect_cheap_getter_cost_is_not_contaminated():
    fa = costs(TWO_CLASSES + "\ndef read_cheap(obj: Cheap):\n    return obj.value\n")
    assert fa["read_cheap"]["time_complexity"] == "O(1)"
    assert fa["read_cheap"]["analysis_status"] == "COMPLETE"


def test_opposite_receiver_positive_control():
    code = TWO_CLASSES + "\ndef read_expensive(obj: Expensive):\n    return obj.value\n"
    index, graph = build(code)
    caller = func_id(index, "read_expensive")
    assert graph.adj_list[caller] == {func_id(index, "Expensive.value")}
    assert graph.reverse_adj_list[func_id(index, "Cheap.value")] == set()
    assert costs(code)["read_expensive"]["time_complexity"] == "O(n)"


def test_two_receivers_in_one_function_each_get_their_own_getter():
    code = TWO_CLASSES + """
def probe(a: Cheap, b: Expensive):
    return a.value + b.value
"""
    assert outcome(code) == ["Cheap.value", "Expensive.value"]


# ------------------------------------------------------ Group B: receiver forms
RECEIVER_FORMS = {
    "annotated-parameter": "def probe(obj: Cheap):\n    return obj.value",
    "string-annotation": "def probe(obj: 'Cheap'):\n    return obj.value",
    "keyword-only-annotation": "def probe(*, obj: Cheap):\n    return obj.value",
    "local-annotated-assignment": "def probe(make):\n    obj: Cheap = make()\n    return obj.value",
    "constructor-assignment": "def probe():\n    obj = Cheap()\n    return obj.value",
    "instance-alias": "def probe():\n    a = Cheap()\n    b = a\n    return b.value",
    "same-class-rebinding": "def probe():\n    obj = Cheap()\n    obj = Cheap()\n    return obj.value",
    "constructor-expression": "def probe():\n    return Cheap().value",
    "annotation-and-constructor-agree": "def probe(obj: Cheap):\n    obj = Cheap()\n    return obj.value",
}


@pytest.mark.parametrize("body", RECEIVER_FORMS.values(), ids=RECEIVER_FORMS.keys())
def test_supported_receiver_evidence_selects_the_receivers_getter(body):
    assert_resolves(TWO_CLASSES + "\n" + body + "\n", "Cheap.value")


def test_self_receiver_resolves_enclosing_class_getter():
    code = TWO_CLASSES + """
class Reader:
    @property
    def value(self):
        return 2

    def probe(self):
        return self.value
"""
    assert_resolves(code, "Reader.value", caller="Reader.probe")


def test_inherited_instance_method_resolves_through_receivers_hierarchy():
    code = """
class Base:
    @property
    def value(self):
        return 1

    def probe(self):
        return self.value

class Child(Base):
    pass

class Other:
    @property
    def value(self):
        return 9
"""
    assert_resolves(code, "Base.value", caller="Base.probe")


def test_canonical_super_property_resolves_to_the_next_class():
    code = TWO_CLASSES + """
class Base:
    @property
    def value(self):
        return 5

class Child(Base):
    def probe(self):
        return super().value
"""
    assert_resolves(code, "Base.value", caller="Child.probe")


def test_super_with_unresolvable_base_stays_unresolved():
    code = """
from lib import Base

class Child(Base):
    @property
    def value(self):
        return 1

    def probe(self):
        return super().value
"""
    assert_unresolved(code, caller="Child.probe")


UNKNOWN_RECEIVERS = {
    "untyped-parameter": "def probe(obj):\n    return obj.value",
    "attribute-receiver": "def probe(holder):\n    return holder.child.value",
    "call-result": "def probe(make):\n    return make().value",
    "subscript": "def probe(items):\n    return items[0].value",
    "unproven-factory-binding": "def probe(make):\n    obj = make()\n    return obj.value",
    "non-class-annotation": "def probe(obj: int):\n    return obj.value",
    "optional-annotation": "def probe(obj: 'Cheap | None'):\n    return obj.value",
    "star-args-annotation": "def probe(*objs: Cheap):\n    return objs.value",
}


@pytest.mark.parametrize("body", UNKNOWN_RECEIVERS.values(), ids=UNKNOWN_RECEIVERS.keys())
def test_unproven_receiver_is_one_unresolved_site_not_a_guess(body):
    code = TWO_CLASSES + "\n" + body + "\n"
    index, graph = build(code)
    assert len(property_sites(graph, index, "probe")) == 1
    assert_unresolved(code)
    probe = func_id(index, "probe")
    assert graph.adj_list[probe] == set()


def test_single_same_named_property_does_not_prove_an_untyped_receiver():
    code = """
class Known:
    @property
    def value(self):
        return 1

def probe(obj):
    return obj.value
"""
    assert_unresolved(code)


def test_attribute_without_any_property_creates_no_site():
    assert_no_site(TWO_CLASSES + "\ndef probe(obj):\n    return obj.other\n")


# ------------------------------------------------------------ Group C: hierarchy
HIERARCHY = """
class Base:
    @property
    def value(self):
        return 100

class Child(Base):
    pass

class Override(Base):
    @property
    def value(self):
        return 200
"""


def test_inherited_getter_resolves_to_the_base_class():
    assert_resolves(HIERARCHY + "\ndef probe(obj: Child):\n    return obj.value\n", "Base.value")


def test_subclass_override_wins_over_base_getter():
    assert_resolves(HIERARCHY + "\ndef probe():\n    return Override().value\n", "Override.value")


def test_annotation_naming_a_base_with_an_overriding_subclass_is_ambiguous():
    # An annotation is a declared type: the object may be an ``Override``.
    assert_unresolved(HIERARCHY + "\ndef probe(obj: Base):\n    return obj.value\n", "possible_override")


def test_exact_constructor_receiver_ignores_unrelated_subclass_override():
    assert_resolves(HIERARCHY + "\ndef probe():\n    return Base().value\n", "Base.value")


@pytest.mark.parametrize(
    "masking_member",
    [
        "value = 5",
        "def value(self):\n        return 5",
        "@staticmethod\n    def value():\n        return 5",
    ],
    ids=["class-attribute", "method", "staticmethod"],
)
def test_subclass_member_masks_inherited_property(masking_member):
    code = f"""
class Base:
    @property
    def value(self):
        return 100

class Child(Base):
    {masking_member}

def probe():
    return Child().value
"""
    assert_no_site(code)


def test_multiple_inheritance_follows_c3_order():
    code = """
class A:
    @property
    def value(self):
        return 1

class B:
    @property
    def value(self):
        return 2

class C(A, B):
    pass

class D(B, A):
    pass

def probe_c():
    return C().value

def probe_d():
    return D().value
"""
    assert_resolves(code, "A.value", caller="probe_c")
    assert_resolves(code, "B.value", caller="probe_d")


def test_diamond_hierarchy_uses_the_linearized_order():
    code = """
class Top:
    @property
    def value(self):
        return 0

class Left(Top):
    pass

class Right(Top):
    @property
    def value(self):
        return 1

class Bottom(Left, Right):
    pass

def probe():
    return Bottom().value
"""
    assert_resolves(code, "Right.value")


def test_inconsistent_multiple_inheritance_is_unresolved():
    code = """
class A:
    @property
    def value(self):
        return 1

class B(A):
    pass

class C(A, B):
    pass
"""
    # ``C(A, B)`` is not a valid MRO; the class statement would raise.
    assert_unresolved(code + "\ndef probe(obj: C):\n    return obj.value\n", "incomplete_hierarchy")


@pytest.mark.parametrize(
    "header,base,inherited_reason",
    [
        ("from lib import Imported", "Imported", "incomplete_hierarchy"),
        ("import lib", "lib.Base", "incomplete_hierarchy"),
        ("import lib", "lib.make()", "incomplete_hierarchy"),
        ("from typing import Generic, TypeVar\nT = TypeVar('T')", "Generic[T]", "incomplete_hierarchy"),
    ],
    ids=["imported-base", "attribute-base", "external-call-base", "generic-base"],
)
def test_unknown_base_only_blocks_what_it_could_provide(header, base, inherited_reason):
    code = f"""
{header}

class Child({base}):
    @property
    def value(self):
        return 1

class Plain({base}):
    pass

def probe_own(obj: Child):
    return obj.value

def probe_inherited(obj: Plain):
    return obj.value
"""
    # A member found on the receiver's own class precedes every base in the
    # lookup order; a member that could only come from the unknown base cannot
    # be ruled in or out.
    assert_resolves(code, "Child.value", caller="probe_own")
    assert_unresolved(code, inherited_reason, caller="probe_inherited")


def test_source_computed_base_may_be_the_annotated_class():
    code = """
def make_base():
    return Plain

class Plain:
    pass

class Child(make_base()):
    @property
    def value(self):
        return 1

def probe(obj: Plain):
    return obj.value
"""
    # ``make_base()`` is source code that returns ``Plain``: ``Child`` may be a
    # subclass of the annotated class that overrides the member.
    assert_unresolved(code, "possible_override")


def test_unknown_base_makes_an_inherited_lookup_unresolved():
    code = """
from lib import Imported

class Base:
    @property
    def value(self):
        return 1

class Child(Imported, Base):
    pass

def probe(obj: Child):
    return obj.value
"""
    assert_unresolved(code, "incomplete_hierarchy")


def test_unknown_base_blocks_constructor_evidence_even_with_an_own_getter():
    code = """
from lib import Imported

class Child(Imported):
    @property
    def value(self):
        return 1

def probe():
    return Child().value
"""
    # ``Child`` has a dynamic-looking base but also an own getter; a constructor
    # receiver is only proven when the whole hierarchy is known (``__new__``).
    assert_unresolved(code)


def test_nested_classes_with_the_same_name_resolve_lexically():
    code = """
def first():
    class Box:
        @property
        def value(self):
            return 1
    return Box().value

def second():
    class Box:
        @property
        def value(self):
            for i in range(10):
                pass
            return 2
    return Box().value
"""
    index, graph = build(code)
    first = [s.callee_id for s in property_sites(graph, index, "first")]
    second = [s.callee_id for s in property_sites(graph, index, "second")]
    assert len(first) == len(second) == 1 and first != second
    assert index.functions[first[0]].lineno < index.functions[second[0]].lineno


def test_module_class_shadowed_by_a_local_name_is_not_resolved():
    code = TWO_CLASSES + """
def probe(make):
    Cheap = make()
    obj = Cheap()
    return obj.value
"""
    assert_unresolved(code)


@pytest.mark.parametrize(
    "extra",
    [
        "Cheap = make_other()",
        "if flag:\n    class Cheap:\n        pass",
        "class Cheap:\n    @property\n    def value(self):\n        return 3",
    ],
    ids=["rebound-name", "conditional-redefinition", "duplicate-class-statement"],
)
def test_ambiguous_class_name_is_not_resolved(extra):
    code = TWO_CLASSES + "\n" + extra + "\n\ndef probe(obj: Cheap):\n    return obj.value\n"
    assert_unresolved(code)


def test_annotation_class_name_defined_in_a_class_body_is_not_a_visible_name():
    code = """
class Holder:
    class Cheap:
        @property
        def value(self):
            return 1

class Cheap:
    @property
    def value(self):
        for i in range(9):
            pass
        return 2

def probe(obj: Cheap):
    return obj.value
"""
    index, graph = build(code)
    sites = property_sites(graph, index, "probe")
    assert [index.functions[s.callee_id].qualified_name for s in sites] == ["Cheap.value"]


# ------------------------------------------------------- Group D: access kinds
def test_attribute_write_is_not_a_getter_call():
    assert_no_site(TWO_CLASSES + "\ndef probe(obj: Cheap):\n    obj.value = 3\n")


def test_attribute_deletion_is_not_a_getter_call():
    assert_no_site(TWO_CLASSES + "\ndef probe(obj: Cheap):\n    del obj.value\n")


def test_annotated_attribute_write_is_not_a_getter_call():
    assert_no_site(TWO_CLASSES + "\ndef probe(obj: Cheap):\n    obj.value: int = 3\n")


def test_augmented_assignment_reads_the_getter_once():
    assert_resolves(TWO_CLASSES + "\ndef probe(obj: Cheap):\n    obj.value += 1\n", "Cheap.value")


def test_write_receiver_expression_is_still_evaluated():
    code = TWO_CLASSES + """
class Holder:
    @property
    def inner(self):
        return Cheap()

def probe(holder: Holder):
    holder.inner.value = 1
"""
    assert_resolves(code, "Holder.inner")


SETTER_CLASS = """
class Box:
    @property
    def value(self):
        return 1

    @value.setter
    def value(self, new):
        for i in range(new):
            pass

    @value.deleter
    def value(self):
        pass
"""


def test_setter_and_deleter_definitions_are_not_extra_getters():
    code = SETTER_CLASS + "\ndef probe(obj: Box):\n    return obj.value\n"
    assert_resolves(code, "Box.value")
    index, graph = build(code)
    assert graph.adj_list[func_id(index, "probe")] == {
        next(f.func_id for f in index.functions.values() if f.func_type == "property")
    }


def test_setter_and_deleter_use_does_not_fabricate_a_getter():
    code = SETTER_CLASS + "\ndef probe(obj: Box):\n    obj.value = 2\n    del obj.value\n"
    assert_no_site(code)


def test_replacing_the_getter_with_a_getter_decorator_is_unresolved():
    code = """
class Box:
    @property
    def value(self):
        return 1

    @value.getter
    def value(self):
        return 2

def probe(obj: Box):
    return obj.value
"""
    assert_unresolved(code, "redefined_member")


def test_class_level_access_does_not_invoke_the_instance_getter():
    assert_no_site(TWO_CLASSES + "\ndef probe():\n    return Cheap.value\n")


def test_classmethod_cls_access_is_class_level():
    code = """
class Box:
    @property
    def value(self):
        return 1

    @classmethod
    def probe(cls):
        return cls.value
"""
    assert_no_site(code, caller="Box.probe")


def test_ordinary_attribute_and_method_reads_create_no_getter_site():
    code = """
class Box:
    def __init__(self):
        self.plain = 1

    def method(self):
        return 1

    @property
    def other(self):
        return 2

def probe(obj: Box):
    return obj.plain + obj.method()
"""
    assert_no_site(code)


def test_nested_attribute_chain_resolves_each_proven_link_only():
    code = TWO_CLASSES + """
class Holder:
    @property
    def inner(self):
        return Cheap()

def probe(holder: Holder):
    return holder.inner.value
"""
    # ``holder.inner`` is proven; the property's result type is not annotated.
    out = outcome(code)
    assert "Holder.inner" in out
    assert sum(1 for o in out if o.startswith(UNRESOLVED)) == 1
    assert "Cheap.value" not in out and "Expensive.value" not in out


def test_property_returning_a_callable_keeps_call_behaviour():
    code = """
class Box:
    @property
    def action(self):
        return len

def probe(obj: Box):
    return obj.action()
"""
    index, graph = build(code)
    # The call form is analysed as a call, never as an extra property site.
    assert property_sites(graph, index, "probe") == []
    probe_sites = [s for s in graph.call_sites if s.caller_id == func_id(index, "probe")]
    assert [s.unresolved_reason for s in probe_sites] == ["dynamic_dispatch:action"]


# ----------------------------------------------- Group E: shadowing and mutation
def test_user_defined_property_decorator_is_not_the_builtin():
    code = """
def property(f):
    return f

class Box:
    @property
    def value(self):
        return 1

def probe(obj: Box):
    return obj.value
"""
    assert_unresolved(code, "custom_descriptor")


def test_aliased_decorator_is_not_assumed_to_be_property():
    code = """
prop = property

class Box:
    @prop
    def value(self):
        return 1

class Plain:
    @property
    def value(self):
        return 1

def probe(obj: Box):
    return obj.value
"""
    # ``prop`` is never matched by name; ``Box.value`` is an unproven descriptor.
    assert_unresolved(code, "custom_descriptor")


def test_builtins_module_property_is_the_builtin():
    code = """
import builtins

class Box:
    @builtins.property
    def value(self):
        return 1

def probe(obj: Box):
    return obj.value
"""
    assert_resolves(code, "Box.value")


def test_unknown_second_decorator_makes_the_getter_unprovable():
    code = """
def audited(f):
    return f

class Box:
    @property
    @audited
    def value(self):
        return 1

def probe(obj: Box):
    return obj.value
"""
    assert_unresolved(code, "custom_descriptor")


REBINDINGS = {
    "reassigned-other-class": "obj = Expensive()",
    "reassigned-unknown": "obj = make()",
    "destructuring": "obj, other = make()",
    "starred-destructuring": "*obj, other = make()",
    "for-target": "for obj in make():\n        pass",
    "with-target": "with make() as obj:\n        pass",
    "except-name": "try:\n        pass\n    except Exception as obj:\n        pass",
    "import": "import obj",
    "import-from": "from lib import obj",
    "augmented": "obj += make()",
    "walrus": "(obj := make())",
    "delete": "del obj",
    "match-capture": "match make():\n        case obj:\n            pass",
}


@pytest.mark.parametrize("rebinding", REBINDINGS.values(), ids=REBINDINGS.keys())
def test_any_other_binding_of_the_receiver_name_removes_the_evidence(rebinding):
    code = TWO_CLASSES + f"""
def probe(obj: Cheap, make=None):
    {rebinding}
    return obj.value
"""
    assert_unresolved(code)


def test_conditional_receiver_bindings_of_different_classes_are_ambiguous():
    code = TWO_CLASSES + """
def probe(flag):
    if flag:
        obj = Cheap()
    else:
        obj = Expensive()
    return obj.value
"""
    index, graph = build(code)
    assert_unresolved(code, "ambiguous_receiver")
    probe = func_id(index, "probe")
    assert graph.adj_list[probe] == set()


def test_conditional_bindings_of_the_same_class_still_resolve():
    code = TWO_CLASSES + """
def probe(flag):
    if flag:
        obj = Cheap()
    else:
        obj = Cheap()
    return obj.value
"""
    assert_resolves(code, "Cheap.value")


def test_stale_loop_variable_does_not_keep_the_old_receiver():
    code = TWO_CLASSES + """
def probe(objects):
    obj = Cheap()
    for obj in objects:
        pass
    return obj.value
"""
    assert_unresolved(code)


def test_comprehension_variable_shadows_an_annotated_parameter():
    code = TWO_CLASSES + """
def probe(obj: Cheap, items):
    return [obj.value for obj in items]
"""
    assert_unresolved(code)


def test_comprehension_iterable_still_sees_the_enclosing_receiver():
    code = TWO_CLASSES + """
def probe(obj: Cheap):
    return [i for i in obj.value]
"""
    assert_resolves(code, "Cheap.value")


def test_immediately_invoked_lambda_parameter_shadows_the_receiver():
    code = TWO_CLASSES + """
def probe(obj: Cheap):
    return (lambda obj: obj.value)(obj)
"""
    assert_unresolved(code)


def test_free_variable_of_a_nested_function_is_not_proven():
    code = TWO_CLASSES + """
def probe(obj: Cheap):
    def inner():
        return obj.value
    return inner
"""
    assert_unresolved(code, caller="probe.inner")


def test_module_level_receiver_rebound_through_global_in_a_function_is_unproven():
    code = TWO_CLASSES + """
obj = Cheap()

def swap():
    global obj
    obj = Expensive()

result = obj.value
"""
    index, graph = build(code)
    sites = [s for s in graph.call_sites if s.caller_id == "<module>" and s.call_node is None]
    assert len(sites) == 1 and not sites[0].is_resolved


def test_module_level_constructor_receiver_resolves():
    code = TWO_CLASSES + "\nobj = Cheap()\nresult = obj.value\n"
    index, graph = build(code)
    sites = [s for s in graph.call_sites if s.caller_id == "<module>" and s.call_node is None]
    assert [index.functions[s.callee_id].qualified_name for s in sites] == ["Cheap.value"]


@pytest.mark.parametrize(
    "mutation",
    [
        "Cheap.value = property(lambda self: 2)",
        "setattr(Cheap, 'value', property(lambda self: 2))",
        "setattr(Cheap, name, 5)",
        "delattr(Cheap, 'value')",
        "del Cheap.value",
    ],
    ids=["assign", "setattr", "dynamic-setattr", "delattr", "del"],
)
def test_class_member_replaced_after_definition_is_unresolved(mutation):
    code = TWO_CLASSES + f"\n{mutation}\n\ndef probe(obj: Cheap, name=None):\n    return obj.value\n"
    assert_unresolved(code, "class_patched")


def test_unrelated_setattr_does_not_disable_resolution():
    code = TWO_CLASSES + "\nsetattr(Cheap, 'other', 1)\n\ndef probe(obj: Cheap):\n    return obj.value\n"
    assert_resolves(code, "Cheap.value")


@pytest.mark.parametrize(
    "member",
    [
        "value = property(lambda self: 1)",
        "value = Descriptor()",
        "value = compute()",
    ],
    ids=["property-call", "custom-descriptor", "computed"],
)
def test_class_body_assignment_is_not_assumed_to_be_a_getter(member):
    code = f"""
class Other:
    @property
    def value(self):
        return 1

class Box:
    {member}

def probe(obj: Box):
    return obj.value
"""
    assert_unresolved(code, "dynamic_member")


def test_cached_property_style_descriptor_is_unresolved():
    code = """
from functools import cached_property

class Other:
    @property
    def value(self):
        return 1

class Box:
    @cached_property
    def value(self):
        return 2

def probe(obj: Box):
    return obj.value
"""
    assert_unresolved(code, "custom_descriptor")


def test_custom_getattribute_makes_attribute_reads_unresolved():
    code = """
class Box:
    def __getattribute__(self, name):
        return 1

    @property
    def value(self):
        return 1

def probe(obj: Box):
    return obj.value
"""
    assert_unresolved(code, "dynamic_attribute")


def test_inherited_custom_getattribute_makes_attribute_reads_unresolved():
    code = """
class Magic:
    def __getattribute__(self, name):
        return 1

class Box(Magic):
    @property
    def value(self):
        return 1

def probe(obj: Box):
    return obj.value
"""
    assert_unresolved(code, "dynamic_attribute")


@pytest.mark.parametrize(
    "header",
    [
        "class Box(metaclass=Meta):",
        "@register\nclass Box:",
    ],
    ids=["metaclass", "unknown-class-decorator"],
)
def test_dynamic_class_creation_blocks_constructor_evidence(header):
    code = f"""
{header}
    @property
    def value(self):
        return 1

def probe():
    return Box().value
"""
    assert_unresolved(code)


def test_custom_new_blocks_constructor_evidence_but_not_annotation():
    code = """
class Box:
    def __new__(cls):
        return object.__new__(cls)

    @property
    def value(self):
        return 1

def by_constructor():
    return Box().value

def by_annotation(obj: Box):
    return obj.value
"""
    assert_unresolved(code, caller="by_constructor")
    assert_resolves(code, "Box.value", caller="by_annotation")


def test_property_defined_conditionally_is_unresolved():
    code = """
FLAG = True

class Box:
    if FLAG:
        @property
        def value(self):
            return 1
    else:
        @property
        def value(self):
            return 2

def probe(obj: Box):
    return obj.value
"""
    assert_unresolved(code)


# -------------------------------------------------- Group F: complexity composition
LINEAR_GETTER = """
class Box:
    @property
    def total(self):
        s = 0
        for x in self.items:
            s += x
        return s

    @property
    def flag(self):
        return True

    @property
    def grid(self):
        s = 0
        for x in self.items:
            for y in self.items:
                s += 1
        return s
"""


@pytest.mark.parametrize(
    "body,expected",
    [
        ("return obj.flag", "O(1)"),
        ("return obj.total", "O(n)"),
        ("return obj.grid", "O(n²)"),
        ("return obj.total + obj.flag", "O(n)"),
        ("return obj.total + obj.grid", "O(n²)"),
        ("s = 0\n    for i in range(n):\n        s += obj.flag\n    return s", "O(n)"),
        ("s = 0\n    for i in range(n):\n        s += obj.total\n    return s", "O(n²)"),
        ("s = obj.total\n    for i in range(n):\n        s += i\n    return s", "O(n)"),
    ],
    ids=["constant", "linear", "nested-loop", "independent", "independent-dominant",
         "constant-in-loop", "linear-in-loop", "outside-loop-then-loop"],
)
def test_getter_cost_is_composed_into_the_caller(body, expected):
    fa = costs(LINEAR_GETTER + f"\ndef probe(obj: Box, n):\n    {body}\n")
    assert fa["probe"]["time_complexity"] == expected
    assert fa["probe"]["analysis_status"] == "COMPLETE"


def test_unresolved_property_read_keeps_known_partial_work():
    code = TWO_CLASSES + """
def probe(obj, n):
    s = 0
    for i in range(n):
        s += i
    return s + obj.value
"""
    fa = costs(code)["probe"]
    assert fa["known_time_complexity"] == "O(n)"
    assert fa["analysis_status"] == "PARTIAL"
    assert fa["confidence"] != "HIGH"
    assert any("value" in (u.get("operation") or "") for u in fa["unresolved_costs"])


def test_unresolved_property_read_inside_a_loop_is_reported():
    code = TWO_CLASSES + """
def probe(objs, n):
    s = 0
    for i in range(n):
        s += objs[i].value
    return s
"""
    fa = costs(code)["probe"]
    assert fa["analysis_status"] == "PARTIAL"
    assert fa["known_time_complexity"] == "O(n)"
    assert fa["unresolved_costs"]


def test_getter_with_unresolved_work_is_not_reported_as_a_known_cost():
    """A property getter is composed exactly like an ordinary helper call."""
    getter = """
class Box:
    @property
    def value(self):
        total = 0
        for item in self.items:
            total += item
        return total + external(total)

def probe(obj: Box):
    return obj.value
"""
    helper = """
def helper(items):
    total = 0
    for item in items:
        total += item
    return total + external(total)

def probe(items):
    return helper(items)
"""
    via_property = costs(getter)["probe"]
    via_call = costs(helper)["probe"]
    assert costs(getter)["value"]["analysis_status"] == "PARTIAL"
    assert costs(getter)["value"]["known_time_complexity"] == "O(n)"
    assert via_property["time_complexity"] == via_call["time_complexity"]
    assert "Unknown" in via_property["time_complexity"]


def test_unproven_property_read_does_not_borrow_an_expensive_same_named_getter():
    fa = costs(TWO_CLASSES + "\ndef probe(obj):\n    return obj.value\n")["probe"]
    assert fa["analysis_status"] == "PARTIAL"
    assert fa["known_time_complexity"] == "O(1)"


# -------------------------------------------------------- Group H: compatibility
def test_false_recursion_cycle_is_not_created_between_unrelated_getters():
    code = """
class Outer:
    @property
    def value(self):
        return Inner().value

class Inner:
    @property
    def value(self):
        return 1
"""
    index, graph = build(code)
    assert graph.recursion_components == []
    outer = func_id(index, "Outer.value")
    inner = func_id(index, "Inner.value")
    assert graph.adj_list[outer] == {inner}
    assert graph.adj_list[inner] == set()
    assert all(len(c) == 1 for c in graph.sccs)


def test_genuine_getter_self_recursion_is_still_a_cycle():
    code = """
class Box:
    @property
    def value(self):
        return self.value
"""
    index, graph = build(code)
    getter = func_id(index, "Box.value")
    assert graph.adj_list[getter] == {getter}
    assert graph.recursion_components


def test_genuine_mutual_getter_recursion_is_detected_with_proven_receivers():
    code = """
class Ping:
    @property
    def value(self):
        return Pong().value

class Pong:
    @property
    def value(self):
        return Ping().value
"""
    index, graph = build(code)
    assert any(c.is_mutual for c in graph.recursion_components)


def test_deferred_nested_function_body_is_not_charged_to_the_enclosing_scope():
    code = TWO_CLASSES + """
def probe(obj: Cheap):
    def later():
        return obj.value
    return later
"""
    index, graph = build(code)
    assert property_sites(graph, index, "probe") == []


def test_ordinary_method_call_resolution_is_unchanged():
    code = """
class Box:
    def helper(self):
        return 1

    def run(self):
        return self.helper()

    @property
    def value(self):
        return 1
"""
    index, graph = build(code)
    run = func_id(index, "Box.run")
    assert graph.adj_list[run] == {func_id(index, "Box.helper")}


def test_class_body_property_reads_are_resolved_against_the_class_scope():
    code = TWO_CLASSES + """
class Holder:
    snapshot = Cheap().value
"""
    index, graph = build(code)
    sites = [s for s in graph.call_sites if s.caller_id == "<module>" and s.call_node is None]
    assert [index.functions[s.callee_id].qualified_name for s in sites] == ["Cheap.value"]


def test_graph_invariants_hold_across_a_mixed_module():
    code = TWO_CLASSES + SETTER_CLASS + """
def a(x: Cheap, y: Box, z):
    x.value
    y.value = 1
    return z.value + y.value
"""
    index, graph = build(code)
    assert_graph_consistent(graph)
    assert len({(s.caller_id, s.lineno, s.col_offset, s.callee_id) for s in graph.call_sites}) == len(
        graph.call_sites
    )


def test_repeated_construction_is_deterministic():
    code = TWO_CLASSES + "\ndef probe(obj: Cheap, other):\n    return obj.value + other.value\n"
    runs = {tuple(outcome(code)) for _ in range(5)}
    assert len(runs) == 1


# --------------------------------------------------------------- Group G: API
def _analyze_api(client, code: str) -> dict:
    response = client.post("/api/analyze", json={"code": textwrap.dedent(code)})
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    return data


def _api_function(data: dict, name: str) -> dict:
    return next(f for f in data["function_analyses"] if f["name"] == name)


def test_api_original_reproduction_resolves_only_the_receivers_getter(client):
    data = _analyze_api(client, TWO_CLASSES + "\ndef read_cheap(obj: Cheap):\n    return obj.value\n")
    graph = data["call_graph"]
    ids = {f["qualified_name"]: f["func_id"] for f in graph["functions"]}
    caller = ids["read_cheap"]
    edges = [(s["caller_id"], s["callee_id"]) for s in graph["call_sites"] if s["is_resolved"]]
    assert edges == [(caller, ids["Cheap.value"])]
    fn = _api_function(data, "read_cheap")
    assert fn["time_complexity"] == "O(1)"
    assert fn["analysis_status"] == "COMPLETE"
    assert data["call_graph"]["unresolved_calls"] == []


def test_api_opposite_receiver_costs_the_expensive_getter(client):
    data = _analyze_api(client, TWO_CLASSES + "\ndef read_expensive(obj: Expensive):\n    return obj.value\n")
    assert _api_function(data, "read_expensive")["time_complexity"] == "O(n)"


def test_api_unknown_receiver_is_disclosed_as_partial_not_complete(client):
    data = _analyze_api(client, TWO_CLASSES + "\ndef read_any(obj):\n    return obj.value\n")
    fn = _api_function(data, "read_any")
    sites = [s for s in data["call_graph"]["call_sites"] if s["caller_id"] == fn["func_id"]]
    assert len(sites) == 1
    assert sites[0]["is_resolved"] is False and sites[0]["callee_id"] is None
    assert sites[0]["unresolved_reason"].startswith(UNRESOLVED)
    assert fn["analysis_status"] == "PARTIAL"
    assert fn["confidence"] != "HIGH"
    assert fn["unresolved_costs"] and any("value" in u["reason"] for u in fn["unresolved_costs"])
    assert fn["known_time_complexity"] == "O(1)"


def test_api_inherited_getter(client):
    data = _analyze_api(client, HIERARCHY + "\ndef read(obj: Child):\n    return obj.value\n")
    graph = data["call_graph"]
    ids = {f["qualified_name"]: f["func_id"] for f in graph["functions"]}
    edges = {(s["caller_id"], s["callee_id"]) for s in graph["call_sites"] if s["is_resolved"]}
    assert edges == {(ids["read"], ids["Base.value"])}


def test_api_write_does_not_report_a_getter_edge(client):
    data = _analyze_api(client, SETTER_CLASS + "\ndef write(obj: Box):\n    obj.value = 2\n")
    assert [s for s in data["call_graph"]["call_sites"] if s["is_resolved"]] == []


# --------------------------------------------------- self/cls inside class scopes
def test_self_receiver_with_overriding_subclass_is_ambiguous():
    code = """
class Base:
    @property
    def value(self):
        return 1

    def probe(self):
        return self.value

class Child(Base):
    @property
    def value(self):
        return 2
"""
    assert_unresolved(code, "possible_override", caller="Base.probe")


def test_self_receiver_without_overriding_subclass_resolves_to_the_nearest_definition():
    code = """
class Base:
    @property
    def value(self):
        return 1

class Child(Base):
    def probe(self):
        return self.value

class Unrelated:
    @property
    def value(self):
        return 2
"""
    assert_resolves(code, "Base.value", caller="Child.probe")


def test_staticmethod_first_parameter_is_not_self():
    code = TWO_CLASSES + """
class Box:
    @staticmethod
    def probe(self):
        return self.value
"""
    assert_unresolved(code, caller="Box.probe")


def test_rebound_self_loses_its_evidence():
    code = TWO_CLASSES + """
class Box:
    @property
    def value(self):
        return 1

    def probe(self, other):
        self = other
        return self.value
"""
    assert_unresolved(code, caller="Box.probe")


def test_protocol_annotation_does_not_prove_the_implementation():
    # Any structurally conforming class may be passed for a ``Protocol``.
    code = """
from typing import Protocol

class Shape(Protocol):
    @property
    def value(self) -> int: ...

def probe(obj: Shape):
    return obj.value
"""
    assert_unresolved(code, "incomplete_hierarchy")


def test_annotated_parameter_of_a_staticmethod_is_a_declared_receiver():
    code = """
class Box:
    @property
    def value(self):
        return 1

    @staticmethod
    def probe(box: 'Box', other):
        return box.value + other.value
"""
    index, graph = build(code)
    got = sorted(
        index.functions[s.callee_id].qualified_name if s.is_resolved else s.unresolved_reason
        for s in property_sites(graph, index, "Box.probe")
    )
    assert got == ["Box.value", unresolved_reason("value", "unproven_receiver")]


def unresolved_reason(attr: str, code: str) -> str:
    return f"{UNRESOLVED}{attr}:{code}"


def test_trusted_class_decorator_keeps_getters_provable():
    code = """
from dataclasses import dataclass

@dataclass
class Point:
    x: int

    @property
    def value(self):
        return self.x

def probe(point: Point):
    return point.value
"""
    assert_resolves(code, "Point.value")


def test_super_chain_getters_compose_without_a_cycle():
    code = """
class Base:
    @property
    def value(self):
        total = 0
        for item in self.items:
            total += item
        return total

class Child(Base):
    @property
    def value(self):
        return super().value + 1

def probe(obj: Child):
    return obj.value
"""
    index, graph = build(code)
    child, base = func_id(index, "Child.value"), func_id(index, "Base.value")
    assert graph.adj_list[func_id(index, "probe")] == {child}
    assert graph.adj_list[child] == {base}
    assert graph.recursion_components == []
    assert costs(code)["probe"]["time_complexity"] == "O(n)"


def test_deep_diamond_hierarchy_resolves_without_exponential_work():
    lines = ["class L0:\n    @property\n    def value(self):\n        return 0\n"]
    for level in range(1, 14):
        lines.append(f"class A{level}(L{level - 1}):\n    pass\n")
        lines.append(f"class B{level}(L{level - 1}):\n    pass\n")
        lines.append(f"class L{level}(A{level}, B{level}):\n    pass\n")
    code = "\n".join(lines) + "\ndef probe(obj: L0):\n    return obj.value\n"
    assert_resolves(code, "L0.value")


MIXIN_PAIR = """
class Base:
    @property
    def value(self):
        return 1

    def probe(self):
        return self.value

class Mixin:
    @property
    def value(self):
        return 2
"""


def test_sibling_base_listed_ahead_can_intercept_a_self_receiver():
    # ``Child().probe()`` runs ``Base.probe`` with ``self`` a ``Child``, whose
    # resolution order is Child, Mixin, Base: the read reaches ``Mixin.value``.
    code = MIXIN_PAIR + "\nclass Child(Mixin, Base):\n    pass\n"
    assert_unresolved(code, "possible_override", caller="Base.probe")


def test_sibling_base_listed_after_cannot_intercept():
    code = MIXIN_PAIR + "\nclass Child(Base, Mixin):\n    pass\n"
    assert_resolves(code, "Base.value", caller="Base.probe")


def test_external_base_listed_ahead_may_intercept():
    code = "from lib import Mixin as External\n" + MIXIN_PAIR.split("class Mixin")[0] + "\nclass Child(External, Base):\n    pass\n"
    assert_unresolved(code, "possible_override", caller="Base.probe")


def test_external_base_listed_after_cannot_intercept():
    code = "from lib import Mixin as External\n" + MIXIN_PAIR.split("class Mixin")[0] + "\nclass Child(Base, External):\n    pass\n"
    assert_resolves(code, "Base.value", caller="Base.probe")


def test_pathological_annotation_text_is_ignored():
    deep = "(" * 5000 + "Cheap" + ")" * 5000
    code = TWO_CLASSES + f"\ndef probe(obj: {deep!r}):\n    return obj.value\n"
    assert_unresolved(code, "unproven_receiver")
