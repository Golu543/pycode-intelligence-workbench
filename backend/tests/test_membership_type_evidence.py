"""Regression tests for issue #178: membership cost must use type/binding
evidence, never identifier spelling, and must honour parameter annotations."""
import ast
import textwrap

import pytest

from app.analyzers.complexity_analyzer import ComplexityAnalyzer
from app.analyzers.operation_analyzer import LocalTypeInference, OperationAnalyzer
from app.analyzers.ast_parser import SafeASTParser
from app.schemas.analysis import AnalyzeResponse


def _tree(source: str) -> ast.Module:
    return ast.parse(textwrap.dedent(source))


def _func(tree: ast.AST, name: str):
    return next(
        n for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
    )


def _membership(source: str, name: str):
    tree = _tree(source)
    report = OperationAnalyzer().analyze(_func(tree, name), eager_annotations=True, module_tree=tree)
    return [op for op in report.operations if op["name"] == "membership"]


def _analyze(source: str) -> AnalyzeResponse:
    tree, error = SafeASTParser.parse_code(textwrap.dedent(source))
    if error is not None:
        raise ValueError(f"Parse error: {error.message}")
    return ComplexityAnalyzer().analyze(tree)


# ------------------------------------------------------------------------------
# Operation-level membership classification
# ------------------------------------------------------------------------------


def test_annotated_list_parameter_named_dataset_is_linear():
    ops = _membership("""
        def contains_in_list(value, dataset: list):
            return value in dataset
    """, "contains_in_list")
    assert [op["cost"] for op in ops] == ["O(n)"]
    assert "classified the container as 'list'" in ops[0]["basis"]


def test_annotated_set_parameter_is_constant():
    ops = _membership("""
        def contains_in_set(value, lookup: set):
            return value in lookup
    """, "contains_in_set")
    assert [op["cost"] for op in ops] == ["O(1)"]
    assert "classified the container as 'set'" in ops[0]["basis"]


@pytest.mark.parametrize("annotation", ["dict", "dict[str, int]", "Dict[str, int]", "set[int]", "Set[int]"])
def test_annotated_subscripted_hash_containers_are_constant(annotation):
    ops = _membership(f"""
        def contains(value, container: {annotation}):
            return value in container
    """, "contains")
    assert [op["cost"] for op in ops] == ["O(1)"]


@pytest.mark.parametrize("annotation", ["list[int]", "List[int]", "tuple[int, ...]"])
def test_annotated_subscripted_sequences_are_linear(annotation):
    ops = _membership(f"""
        def contains(value, container: {annotation}):
            return value in container
    """, "contains")
    assert [op["cost"] for op in ops] == ["O(n)"]


def test_misleading_names_on_annotated_lists_are_linear():
    ops = _membership("""
        def misleading_names(value, user_set: list, map_data: list):
            return (value in user_set) or (value in map_data)
    """, "misleading_names")
    assert [op["cost"] for op in ops] == ["O(n)", "O(n)"]
    assert all("heuristically" not in op["basis"] for op in ops)


@pytest.mark.parametrize("name", ["seen_set", "my_dict", "mapping", "lookup", "items"])
def test_unannotated_parameters_never_use_name_spelling(name):
    ops = _membership(f"""
        def contains(value, {name}):
            return value in {name}
    """, "contains")
    assert [op["cost"] for op in ops] == ["O(n)"]
    assert "classified the container as 'unknown'" in ops[0]["basis"]
    assert "heuristically" not in ops[0]["basis"]


def test_alias_of_annotated_list_parameter_is_linear():
    ops = _membership("""
        def contains(value, items: list):
            alias = items
            return value in alias
    """, "contains")
    assert [op["cost"] for op in ops] == ["O(n)"]


def test_alias_of_annotated_set_parameter_is_constant():
    ops = _membership("""
        def contains(value, lookup: set):
            alias = lookup
            return value in alias
    """, "contains")
    assert [op["cost"] for op in ops] == ["O(1)"]


def test_reassignment_overrides_parameter_annotation():
    ops = _membership("""
        def contains(value, lookup: set, items):
            lookup = list(items)
            return value in lookup
    """, "contains")
    assert [op["cost"] for op in ops] == ["O(n)"]


def test_reassignment_to_set_overrides_list_annotation():
    ops = _membership("""
        def contains(value, dataset: list):
            dataset = set(dataset)
            return value in dataset
    """, "contains")
    assert [op["cost"] for op in ops] == ["O(1)"]


def test_keyword_only_and_positional_only_annotations_are_seeded():
    ops = _membership("""
        def contains(value, lookup: set, /, *, cache: dict):
            return (value in lookup) or (value in cache)
    """, "contains")
    assert [op["cost"] for op in ops] == ["O(1)", "O(1)"]


def test_async_function_parameter_annotations_are_seeded():
    ops = _membership("""
        async def contains(value, lookup: set, dataset: list):
            return (value in lookup) or (value in dataset)
    """, "contains")
    assert [op["cost"] for op in ops] == ["O(1)", "O(n)"]


def test_shadowed_builtin_annotation_name_is_not_trusted():
    ops = _membership("""
        def contains(value, container: set, set):
            return value in container
    """, "contains")
    assert [op["cost"] for op in ops] == ["O(n)"]
    assert "classified the container as 'unknown'" in ops[0]["basis"]


def test_module_rebound_builtin_annotation_name_is_not_trusted():
    tree = _tree("""
        set = list

        def contains(value, container: set):
            return value in container
    """)
    report = OperationAnalyzer().analyze(_func(tree, "contains"), eager_annotations=True, module_tree=tree)
    ops = [op for op in report.operations if op["name"] == "membership"]
    assert [op["cost"] for op in ops] == ["O(n)"]


def test_infer_annotation_type_without_shadow_info_keeps_legacy_behavior():
    ann = ast.parse("set", mode="eval").body
    assert LocalTypeInference.infer_annotation_type(ann) == "set"
    assert LocalTypeInference.infer_annotation_type(ann, {"set"}) == "unknown"


# ------------------------------------------------------------------------------
# End-to-end complexity results
# ------------------------------------------------------------------------------


def test_unannotated_set_named_parameter_in_loop_is_quadratic():
    res = _analyze("""
        def check_set(unique_set, items):
            for item in items:
                if item in unique_set:
                    pass
    """)
    assert res.time_complexity == "O(n²)"


def test_annotated_set_parameter_in_loop_is_linear():
    res = _analyze("""
        def check_set(unique_set: set, items):
            for item in items:
                if item in unique_set:
                    pass
    """)
    assert res.time_complexity == "O(n)"


def test_annotated_list_parameter_in_loop_is_quadratic_despite_name():
    res = _analyze("""
        def check(dataset: list, items):
            for item in items:
                if item in dataset:
                    pass
    """)
    assert res.time_complexity == "O(n²)"


def test_misleading_annotated_list_names_in_loop_are_quadratic():
    res = _analyze("""
        def misleading_names(items, user_set: list, map_data: list):
            for item in items:
                if (item in user_set) or (item in map_data):
                    pass
    """)
    assert res.time_complexity == "O(n²)"
