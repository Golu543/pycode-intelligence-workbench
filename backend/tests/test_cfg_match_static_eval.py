import ast
from app.analyzers.cfg_builder import CFGBuilder


def _reachable_labels(cfg) -> set[str]:
    return {b.label for b in cfg.nodes.values() if not b.is_unreachable}


def test_literal_match_prunes_impossible_and_post_match_cases():
    code = """
def f():
    match 2:
        case 1:
            return "one"
        case 2:
            return "two"
        case _:
            return "other"
"""
    tree = ast.parse(code)
    before = ast.dump(tree)
    cfg = CFGBuilder.build_all(tree)["f@2"]
    assert ast.dump(tree) == before

    labels = _reachable_labels(cfg)
    assert "Match case 2 body" in labels
    assert "Match case 1 body" not in labels
    assert "Match case 3 body" not in labels
    assert cfg.unreachable_basic_blocks >= 2


def test_singleton_or_and_negative_literal_patterns():
    code = """
def g():
    match -1:
        case None:
            return 0
        case 1 | 2:
            return 1
        case -1 | -2:
            return 2
        case _:
            return 3
"""
    cfg = CFGBuilder.build_all(ast.parse(code))["g@2"]
    labels = _reachable_labels(cfg)
    assert "Match case 3 body" in labels
    assert "Match case 1 body" not in labels
    assert "Match case 2 body" not in labels
    assert "Match case 4 body" not in labels


def test_literal_guards_true_and_false_short_circuit():
    code = """
def h():
    match 5:
        case 5 if 1 > 2:
            return "never"
        case 5 if 2 < 3 and True:
            return "always"
        case _:
            return "fallback"
"""
    cfg = CFGBuilder.build_all(ast.parse(code))["h@2"]
    labels = _reachable_labels(cfg)
    assert "Match case 1 body" not in labels
    assert "Match case 2 body" in labels
    assert "Match case 3 body" not in labels


def test_dynamic_subject_and_class_pattern_stay_conservative():
    code = """
def dyn(x):
    match x:
        case Point(1, 2):
            return 1
        case _:
            return 2
"""
    cfg = CFGBuilder.build_all(ast.parse(code))["dyn@2"]
    labels = _reachable_labels(cfg)
    assert "Match case 1 body" in labels
    assert "Match case 2 body" in labels


def test_nested_match_with_literal_inner_subject():
    code = """
def nested(x):
    match x:
        case 1:
            match True:
                case False:
                    return 0
                case True:
                    return 1
        case _:
            return 2
"""
    cfg = CFGBuilder.build_all(ast.parse(code))["nested@2"]
    labels = _reachable_labels(cfg)
    assert "Match case 1 body" in labels
    assert "Match case 2 body" in labels


def test_incompatible_guard_comparison_does_not_crash():
    code = """
def cmp_err(value):
    match value:
        case 1 if "a" < 2:
            return "maybe"
        case _:
            return "fallback"
"""
    cfg = CFGBuilder.build_all(ast.parse(code))["cmp_err@2"]
    labels = _reachable_labels(cfg)
    assert "Match case 1 body" in labels
    assert "Match case 2 body" in labels


def test_statically_false_guard_prunes_case_body_even_when_subject_unknown():
    code = """
def false_guard(value):
    match value:
        case 1 if False:
            return "unreachable"
        case _:
            return "reachable"
"""
    cfg = CFGBuilder.build_all(ast.parse(code))["false_guard@2"]
    labels = _reachable_labels(cfg)
    assert "Match case 1 body" not in labels
    assert "Match case 2 body" in labels
