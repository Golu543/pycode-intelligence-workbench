"""Issue #86: method names are not receiver evidence."""
import ast
import textwrap

import pytest

from app.analyzers.call_graph import CallGraph
from app.analyzers.complexity_analyzer import ComplexityAnalyzer
from app.analyzers.function_index import FunctionIndex


def analyze(source, method):
    tree = ast.parse(textwrap.dedent(source))
    original = ast.dump(tree, include_attributes=True)
    result = ComplexityAnalyzer().analyze(tree)
    graph = CallGraph(FunctionIndex.from_ast(tree))
    assert ast.dump(tree, include_attributes=True) == original
    caller = next(x for x in result.function_analyses if x["name"] == "use")
    site = next(s for s in graph.call_sites if s.caller_id == caller["func_id"]
                and s.callee_name == method)
    return caller, site


@pytest.mark.parametrize("kind,expression,method,bound", [
    ("list", "x.append(1)", "append", "O(1)"),
    ("list", "x.pop(0)", "pop", "O(n)"),
    ("list", "x.sort()", "sort", "O(n log n)"),
    ("list", "x.reverse()", "reverse", "O(n)"),
    ("dict", "x.pop(0)", "pop", "O(1)"),
    ("dict", "x.get(0)", "get", "O(1)"),
    ("set", "x.remove(0)", "remove", "O(1)"),
    ("set", "x.update(values)", "update", "O(n)"),
    ("deque", "x.appendleft(1)", "appendleft", "O(1)"),
    ("deque", "x.popleft()", "popleft", "O(1)"),
])
def test_compatible_proven_receiver(kind, expression, method, bound):
    imports = "from collections import deque\n" if kind == "deque" else ""
    result, site = analyze(f"{imports}def use(x: {kind}, values):\n    {expression}", method)
    assert site.is_builtin
    assert not site.is_resolved
    assert result["analysis_status"] == "COMPLETE"
    assert result["time_complexity"] == bound


@pytest.mark.parametrize("expression,method", [
    ("x.append(1)", "append"), ("x.pop(0)", "pop"), ("x.sort()", "sort"),
    ("x.copy()", "copy"), ("x.clear()", "clear"), ("x.get(0)", "get"),
    ("x.insert(0, 1)", "insert"), ("x.add(1)", "add"), ("x.update(values)", "update"),
])
def test_untyped_receiver_is_partial(expression, method):
    result, site = analyze(f"def use(x, values):\n    {expression}", method)
    assert not site.is_builtin and not site.is_resolved
    assert result["analysis_status"] == "PARTIAL"
    assert result["time_complexity"].startswith("Unknown")
    assert any(d["operation"] == method for d in result["unresolved_costs"])
    assert result["known_time_complexity"] == "O(1)"


@pytest.mark.parametrize("method", ["append", "pop", "sort", "copy", "clear", "get"])
def test_proven_direct_custom_method(method):
    source = f"""
    class Buffer:
        def {method}(self, values):
            for value in values:
                pass

    def use(buf: Buffer, values):
        buf.{method}(values)
    """
    result, site = analyze(source, method)
    assert site.is_resolved and not site.is_builtin
    assert site.callee_id.startswith(f"Buffer.{method}@")
    assert result["analysis_status"] == "COMPLETE"
    assert result["time_complexity"] == "O(n)"


@pytest.mark.parametrize("body", [
    "if flag:\n        x: list = Custom()",
    "if flag:\n        with manager as x:\n            pass",
    "with manager as x:\n        pass",
    "if flag:\n        x = unknown",
    "x: list = unknown",
    "for x in values:\n        pass",
    "def x():\n        pass",
    "try:\n        pass\n    except Exception as x:\n        pass",
    "del x",
    "match values:\n        case x:\n            pass",
])
def test_conflicting_binding_invalidates_receiver(body):
    source = f"""
class Custom:
    def append(self, value):
        pass
def use(flag, manager, unknown, values):
    x = []
    {body}
    x.append(1)
"""
    result, site = analyze(source, "append")
    assert not site.is_builtin and not site.is_resolved
    assert result["analysis_status"] == "PARTIAL"


@pytest.mark.parametrize("source", [
    "def use(x: set):\n    x.append(1)",
    "def use(x: list):\n    x.get(0)",
    "def use(x: dict):\n    x.sort()",
    "def use(x):\n    x = []\n    x.append(1)",
    "def use():\n    x.append(1)\n    x = []",
    "def use():\n    if flag:\n        x = []\n    x.append(1)",
    "def use(x: list):\n    x.append(1)\n    x = factory()",
    "def use(x: list):\n    def inner():\n        nonlocal x\n        x = factory()\n    inner()\n    x.append(1)",
    "def use(x: list):\n    [x.append(1) for x in values]",
    "def use(x: list):\n    (lambda x: x.append(1))(factory())",
    "from module import *\ndef use(x: list):\n    x.append(1)",
    "def use(list):\n    x = list()\n    x.append(1)",
    "class Special(list):\n    def append(self, v):\n        pass\ndef use(x: list):\n    x.append(1)",
    "class Custom:\n    def append(self, v):\n        pass\ndef use(x: Custom):\n    x.append = lambda v: v\n    x.append(1)",
])
def test_ambiguous_or_incompatible_receiver(source):
    method = "get" if ".get(" in source else "sort" if ".sort(" in source else "append"
    result, site = analyze(source, method)
    assert not site.is_builtin and not site.is_resolved
    assert result["analysis_status"] == "PARTIAL"


@pytest.mark.parametrize("source", [
    "def use():\n    x = []\n    alias = x\n    alias.append(1)",
    "def use(values):\n    x = list(values)\n    x.append(1)",
    "from typing import List as L\ndef use(x: L[int]):\n    x.append(1)",
    "def use(flag):\n    x = []\n    if flag:\n        x = [1]\n    x.append(1)",
    "def use(list):\n    [].append(1)",
])
def test_positive_binding_and_alias_evidence(source):
    result, site = analyze(source, "append")
    assert site.is_builtin and not site.is_resolved
    assert result["analysis_status"] == "COMPLETE"


def test_api_receiver_evidence(client):
    source = """class Buffer:
    def append(self, values):
        for value in values:
            pass

def use(buf: Buffer, values):
    buf.append(values)
"""
    response = client.post("/api/analyze", json={"title": "Receiver regression", "code": source})
    assert response.status_code == 200
    data = response.json()
    use = next(x for x in data["function_analyses"] if x["name"] == "use")
    assert use["time_complexity"] == "O(n)"
    assert use["analysis_status"] == "COMPLETE"
    evidence = next(x for x in data["cost_evidence"] if x["scope_name"] == "use"
                    and x["operation"] == "append")
    assert evidence["source_kind"] == "resolved_user_function"
    assert evidence["operation_bound"] == "O(n)"


def test_deque_constructor_and_end_operations():
    result, site = analyze("""
        from collections import deque as D
        def use():
            items = D()
            items.appendleft(1)
    """, "appendleft")
    assert site.is_builtin
    assert result["analysis_status"] == "COMPLETE"
    assert result["time_complexity"] == "O(1)"


def test_nested_async_context_manager_invalidates_annotation():
    result, site = analyze("""
        async def use(x: list, manager, flag):
            if flag:
                async with manager as x:
                    pass
            x.append(1)
    """, "append")
    assert not site.is_builtin and not site.is_resolved
    assert result["analysis_status"] == "PARTIAL"


def test_custom_clear_method_is_resolved():
    result, site = analyze("""
        class Box:
            def clear(self):
                pass
        def use(box: Box):
            box.clear()
    """, "clear")
    assert site.is_resolved and not site.is_builtin
    assert result["time_complexity"] == "O(1)"
    assert result["analysis_status"] == "COMPLETE"


def test_custom_sort_does_not_create_repeated_sort_hint():
    result = ComplexityAnalyzer().analyze(ast.parse("""
class Buffer:
    def sort(self):
        pass
def use(buf: Buffer, values):
    for _ in values:
        buf.sort()
"""))
    assert not any("Repeated sorting" in hint for hint in result.optimization_suggestions)
    use = next(f for f in result.function_analyses if f["name"] == "use")
    assert use["time_complexity"] == "O(n)"
