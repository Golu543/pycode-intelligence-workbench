import ast
from textwrap import dedent

import pytest

from app.analyzers.cfg_builder import CFGBuilder


def build(source):
    tree = ast.parse(dedent(source).strip())
    original = ast.dump(tree, include_attributes=True)
    cfg = next(cfg for cfg in CFGBuilder.build_all(tree).values() if cfg.name == "subject")
    assert ast.dump(tree, include_attributes=True) == original
    return cfg


def raises(cfg):
    return [
        block for block in cfg.nodes.values()
        if block.terminator_type == "raise" and not block.is_unreachable
    ]


def outgoing(cfg, block):
    return [
        (edge.edge_type, cfg.nodes[edge.target])
        for edge in cfg.edges if edge.source == block.block_id
    ]


def targets(cfg, block):
    return [(kind, target.label) for kind, target in outgoing(cfg, block)]


def reachable_handlers(cfg):
    return [
        block.label for block in cfg.nodes.values()
        if block.block_type == "except_handler" and not block.is_unreachable
    ]


def test_known_builtin_uses_first_compatible_tuple_and_recomputes_metrics():
    cfg = build("""
        def subject():
            try:
                raise ZeroDivisionError("zero")
            except ValueError:
                pass
            except (TypeError, ArithmeticError):
                pass
            except ZeroDivisionError:
                pass
            except:
                pass
    """)
    assert targets(cfg, raises(cfg)[0]) == [("except_dispatch", "except (TypeError, ArithmeticError)")]
    assert reachable_handlers(cfg) == ["except (TypeError, ArithmeticError)"]
    assert cfg.graph_cyclomatic == 1
    assert cfg.decision_points == {"except_handler": 1}


def test_local_and_enclosing_subclasses_resolve_without_execution():
    cfg = build("""
        class ParentError(ValueError):
            pass

        def enclosing():
            class ChildError(ParentError):
                pass

            def subject():
                try:
                    raise ChildError
                except ParentError:
                    pass
                except ChildError:
                    pass
    """)
    assert targets(cfg, raises(cfg)[0]) == [("except_dispatch", "except ParentError")]
    assert reachable_handlers(cfg) == ["except ParentError"]


@pytest.mark.parametrize("handler", ["BaseException", ""])
def test_catch_all_consumes_non_exception_builtin(handler):
    cfg = build(f"""
        def subject():
            try:
                raise KeyboardInterrupt()
            except Exception:
                pass
            except {handler}:
                pass
    """)
    assert len(reachable_handlers(cfg)) == 1
    assert targets(cfg, raises(cfg)[0]) == [("except_dispatch", reachable_handlers(cfg)[0])]


def test_unmatched_known_raise_exits_when_no_outer_handler_matches():
    cfg = build("""
        def subject():
            try:
                raise ValueError()
            except TypeError:
                pass
    """)
    assert targets(cfg, raises(cfg)[0]) == [("raise", "EXIT")]
    assert reachable_handlers(cfg) == []


@pytest.mark.parametrize("cleanup", ["", "\n                finally:\n                    pass"])
def test_unmatched_inner_raise_propagates_to_outer_compatible_handler(cleanup):
    cfg = build("""
        def subject():
            try:
                try:
                    raise ValueError()
                except TypeError:
                    pass""" + cleanup + """
            except ValueError:
                pass
            except Exception:
                pass
    """)
    block = raises(cfg)[0]
    [(kind, target)] = outgoing(cfg, block)
    if cleanup:
        assert kind == "finally_cleanup"
        assert targets(cfg, target) == [("except_dispatch", "except ValueError")]
    else:
        assert (kind, target.label) == ("except_dispatch", "except ValueError")
    assert reachable_handlers(cfg) == ["except ValueError"]


@pytest.mark.parametrize("clause", ["except TypeError:", "else:"])
def test_handler_and_else_exceptions_skip_sibling_handlers(clause):
    if clause.startswith("except"):
        source = """
            def subject():
                try:
                    try:
                        raise TypeError()
                    except TypeError:
                        raise ValueError()
                    except ValueError:
                        pass
                except ValueError:
                    pass
        """
    else:
        source = """
            def subject():
                try:
                    try:
                        pass
                    except ValueError:
                        pass
                    else:
                        raise ValueError()
                except ValueError:
                    pass
        """
    cfg = build(source)
    [(kind, handler)] = outgoing(cfg, raises(cfg)[-1])
    assert kind == "except_dispatch"
    assert handler.label == "except ValueError"
    assert handler.lineno > max(
        block.lineno for block in cfg.nodes.values()
        if block.label == "except ValueError" and block.is_unreachable
    )


def test_bare_reraise_keeps_outer_candidates_without_routing_to_siblings():
    cfg = build("""
        def subject():
            try:
                try:
                    raise TypeError()
                except TypeError:
                    raise
                except ValueError:
                    pass
            except TypeError:
                pass
    """)
    assert targets(cfg, raises(cfg)[-1]) == [
        ("except_dispatch", "except TypeError"),
        ("raise", "EXIT"),
    ]
    assert "except ValueError" not in reachable_handlers(cfg)
    assert cfg.cyclomatic_status == "PARTIAL"


@pytest.mark.parametrize(
    "source",
    [
        """
        def subject(ValueError):
            try:
                raise ValueError()
            except TypeError:
                pass
            except ValueError:
                pass
        """,
        """
        ValueError = factory
        def subject():
            try:
                raise ValueError()
            except TypeError:
                pass
            except ValueError:
                pass
        """,
        """
        def subject():
            try:
                raise factory()
            except TypeError:
                pass
            except ValueError:
                pass
        """,
    ],
)
def test_unknown_raises_preserve_all_candidates_and_the_unhandled_path(source):
    cfg = build(source)
    assert targets(cfg, raises(cfg)[0]) == [
        ("except_dispatch", "except TypeError"),
        ("except_dispatch", "except ValueError"),
        ("raise", "EXIT"),
    ]
    assert cfg.cyclomatic_status == "PARTIAL"
    assert any("could not be resolved statically" in reason for reason in cfg.limitations)


def test_unresolved_earlier_handler_prevents_claiming_a_definite_match():
    cfg = build("""
        def subject(dynamic):
            try:
                raise ValueError()
            except dynamic:
                pass
            except ValueError:
                pass
            except Exception:
                pass
    """)
    edges = [edge for edge in cfg.edges if edge.source == raises(cfg)[0].block_id]
    assert [cfg.nodes[edge.target].label for edge in edges] == ["except dynamic", "except ValueError"]
    assert all("candidate" in edge.label for edge in edges)
    assert cfg.cyclomatic_status == "PARTIAL"


def test_implicit_candidates_remain_reachable():
    cfg = build("""
        def subject():
            try:
                work()
                raise ValueError()
            except TypeError:
                pass
            except ValueError:
                pass
    """)
    assert targets(cfg, raises(cfg)[0]) == [("except_dispatch", "except ValueError")]
    assert reachable_handlers(cfg) == ["except TypeError", "except ValueError"]
    assert cfg.cyclomatic_status == "PARTIAL"


def test_finally_return_overrides_pending_exception():
    cfg = build("""
        def subject():
            try:
                try:
                    raise ValueError()
                finally:
                    return 1
            except ValueError:
                pass
    """)
    [(kind, cleanup)] = outgoing(cfg, raises(cfg)[0])
    assert kind == "finally_cleanup"
    assert targets(cfg, cleanup) == [("return", "EXIT")]
    assert reachable_handlers(cfg) == []


def group_residual_blocks(cfg):
    return [block for block in cfg.nodes.values() if block.block_type == "except_group_residual"]


def continuation_blocks(cfg):
    return [block for block in cfg.nodes.values() if block.block_type == "except_group_continuation"]


def assert_partial_invariants(cfg):
    assert cfg.cyclomatic_status == "PARTIAL"
    assert cfg.is_provisional is True
    assert cfg.risk_rank is None
    assert cfg.cyclomatic_complexity == cfg.decision_cyclomatic
    assert cfg.cyclomatic_discrepancy == cfg.decision_cyclomatic - cfg.graph_cyclomatic
    assert cfg.graph_cyclomatic == max(1, cfg.reachable_edges - cfg.reachable_nodes + 2)
    actual_unreachable = sum(
        1 for block in cfg.nodes.values()
        if block.is_unreachable and block.block_type not in ("entry", "exit")
    )
    assert cfg.unreachable_basic_blocks == actual_unreachable


def test_single_except_star_matches_only_compatible_handler_and_continues():
    cfg = build("""
        def subject():
            try:
                raise ValueError()
            except* ValueError:
                pass
            except* TypeError:
                pass
    """)
    raise_block = raises(cfg)[0]
    assert targets(cfg, raise_block) == [("except_group_match", "except* ValueError")]
    assert reachable_handlers(cfg) == ["except* ValueError"]
    assert not group_residual_blocks(cfg)
    [continuation] = continuation_blocks(cfg)
    assert not continuation.is_unreachable
    handler = next(block for block in cfg.nodes.values() if block.label == "except* ValueError")
    assert ("fallthrough", continuation) in outgoing(cfg, handler)
    join = next(block for block in cfg.nodes.values() if block.label == "Try Join")
    assert ("fallthrough", join) in outgoing(cfg, continuation)
    assert_partial_invariants(cfg)


def test_multiple_except_star_handlers_receive_disjoint_subgroups():
    cfg = build("""
        def subject():
            try:
                raise ExceptionGroup("g", [ValueError(), TypeError()])
            except* TypeError:
                pass
            except* ValueError:
                pass
    """)
    assert targets(cfg, raises(cfg)[0]) == [
        ("except_group_match", "except* TypeError"),
        ("except_group_match", "except* ValueError"),
    ]
    assert reachable_handlers(cfg) == ["except* TypeError", "except* ValueError"]
    assert not group_residual_blocks(cfg)
    assert cfg.unreachable_basic_blocks == 0
    [continuation] = continuation_blocks(cfg)
    assert not continuation.is_unreachable
    assert_partial_invariants(cfg)


def test_mixed_matched_and_unmatched_group_members_propagate_residual():
    cfg = build("""
        def subject():
            try:
                raise ExceptionGroup("g", [ValueError(), TypeError()])
            except* ValueError:
                pass
            except* KeyError:
                pass
    """)
    raise_block = raises(cfg)[0]
    assert targets(cfg, raise_block) == [
        ("except_group_match", "except* ValueError"),
        ("except_group_residual", "except* residual"),
    ]
    assert reachable_handlers(cfg) == ["except* ValueError"]
    [residual] = group_residual_blocks(cfg)
    assert not residual.is_unreachable
    assert targets(cfg, residual) == [("raise", "EXIT")]
    unreachable_handlers = [
        block for block in cfg.nodes.values()
        if block.block_type == "except_handler" and block.is_unreachable
    ]
    assert [block.label for block in unreachable_handlers] == ["except* KeyError"]
    assert cfg.unreachable_basic_blocks == 1
    assert_partial_invariants(cfg)


def test_nested_exception_groups_and_outer_except_star():
    cfg = build("""
        def subject():
            try:
                try:
                    raise ExceptionGroup("outer", [ExceptionGroup("inner", [ValueError()]), KeyError()])
                except* ValueError:
                    pass
            except* KeyError:
                pass
    """)
    inner_raise = raises(cfg)[0]
    assert targets(cfg, inner_raise) == [
        ("except_group_match", "except* ValueError"),
        ("except_group_residual", "except* residual"),
    ]
    assert sorted(reachable_handlers(cfg)) == ["except* KeyError", "except* ValueError"]
    inner_residual = next(
        block for block in group_residual_blocks(cfg) if block.label == "except* residual"
    )
    assert targets(cfg, inner_residual) == [("except_group_match", "except* KeyError")]
    assert cfg.unreachable_basic_blocks == 0
    assert_partial_invariants(cfg)


def test_nested_group_leaf_handler_matches_whole_subgroup():
    cfg = build("""
        def subject():
            try:
                raise ExceptionGroup("outer", [ExceptionGroup("inner", [ValueError()])])
            except* ValueError:
                pass
    """)
    assert targets(cfg, raises(cfg)[0]) == [
        ("except_group_match", "except* ValueError")
    ]
    assert reachable_handlers(cfg) == ["except* ValueError"]
    assert not group_residual_blocks(cfg)
    assert_partial_invariants(cfg)


def test_invalid_except_star_group_wrapper_handler_is_not_matched():
    cfg = build("""
        def subject():
            try:
                raise ExceptionGroup("outer", [ExceptionGroup("inner", [ValueError()])])
            except* BaseExceptionGroup:
                pass
            except* ValueError:
                pass
    """)
    assert reachable_handlers(cfg) == []
    assert targets(cfg, raises(cfg)[0]) == [
        ("except_group_residual", "except* residual (candidate)")
    ]
    invalid = next(
        block for block in cfg.nodes.values() if block.label == "except* BaseExceptionGroup"
    )
    assert invalid.is_unreachable
    assert any("invalid handler types" in reason for reason in cfg.limitations)
    assert_partial_invariants(cfg)


def test_valid_except_star_before_invalid_group_wrapper_stays_reachable():
    cfg = build("""
        def subject():
            try:
                raise ExceptionGroup("g", [ValueError()])
            except* ValueError:
                pass
            except* BaseExceptionGroup:
                pass
    """)
    assert reachable_handlers(cfg) == ["except* ValueError"]
    invalid = next(
        block for block in cfg.nodes.values() if block.label == "except* BaseExceptionGroup"
    )
    assert invalid.is_unreachable
    assert any("invalid handler types" in reason for reason in cfg.limitations)
    assert_partial_invariants(cfg)


def test_earlier_consuming_except_star_leaves_later_handler_unreachable():
    cfg = build("""
        def subject():
            try:
                raise ExceptionGroup("g", [ValueError()])
            except* Exception:
                pass
            except* ValueError:
                pass
    """)
    assert targets(cfg, raises(cfg)[0]) == [("except_group_match", "except* Exception")]
    assert reachable_handlers(cfg) == ["except* Exception"]
    assert cfg.unreachable_basic_blocks == 1
    assert_partial_invariants(cfg)


def test_unknown_raised_type_keeps_all_group_candidates_and_residual_path():
    cfg = build("""
        def subject(factory):
            try:
                raise factory()
            except* ValueError:
                pass
            except* TypeError:
                pass
    """)
    raise_block = raises(cfg)[0]
    assert targets(cfg, raise_block) == [
        ("except_group_match", "except* ValueError"),
        ("except_group_match", "except* TypeError"),
        ("except_group_residual", "except* residual (candidate)"),
    ]
    assert reachable_handlers(cfg) == ["except* ValueError", "except* TypeError"]
    [residual] = group_residual_blocks(cfg)
    assert targets(cfg, residual) == [("raise", "EXIT")]
    assert any("could not be resolved statically" in reason for reason in cfg.limitations)
    assert_partial_invariants(cfg)


def test_unknown_group_members_stay_conservative():
    cfg = build("""
        def subject(excs):
            try:
                raise ExceptionGroup("g", excs)
            except* ValueError:
                pass
            except* TypeError:
                pass
    """)
    assert targets(cfg, raises(cfg)[0]) == [
        ("except_group_match", "except* ValueError"),
        ("except_group_match", "except* TypeError"),
        ("except_group_residual", "except* residual (candidate)"),
    ]
    assert any("subgroup composition" in reason for reason in cfg.limitations)
    assert_partial_invariants(cfg)


def test_unknown_except_star_handler_type_stays_conservative():
    cfg = build("""
        def subject(dynamic):
            try:
                raise ValueError()
            except* dynamic:
                pass
    """)
    assert targets(cfg, raises(cfg)[0]) == [
        ("except_group_match", "except* dynamic"),
        ("except_group_residual", "except* residual (candidate)"),
    ]
    assert reachable_handlers(cfg) == ["except* dynamic"]
    assert any("handler matching could not be resolved statically" in reason for reason in cfg.limitations)
    assert_partial_invariants(cfg)


def test_residual_group_propagates_through_finally_cleanup():
    cfg = build("""
        def subject():
            try:
                raise ExceptionGroup("g", [ValueError(), KeyError()])
            except* ValueError:
                pass
            finally:
                cleanup()
    """)
    [residual] = group_residual_blocks(cfg)
    [(kind, cleanup)] = outgoing(cfg, residual)
    assert kind == "finally_cleanup"
    assert targets(cfg, cleanup) == [("raise", "EXIT")]
    assert_partial_invariants(cfg)


def test_except_star_handler_raise_is_retained_and_later_sibling_runs():
    cfg = build("""
        def subject():
            try:
                raise ExceptionGroup("g", [ValueError(), TypeError()])
            except* ValueError:
                raise RuntimeError("boom")
            except* TypeError:
                pass
    """)
    assert reachable_handlers(cfg) == ["except* ValueError", "except* TypeError"]
    [outcome] = group_residual_blocks(cfg)
    assert outcome.label == "except* handler outcome"
    assert not outcome.is_unreachable
    handler_raise = next(
        block for block in raises(cfg) if block.label == "except* ValueError"
    )
    assert targets(cfg, handler_raise) == [
        ("except_group_residual", "except* handler outcome")
    ]
    assert targets(cfg, outcome) == [("raise", "EXIT")]
    continuation = continuation_blocks(cfg)[0]
    assert not continuation.is_unreachable
    assert_partial_invariants(cfg)


def test_except_star_handler_raise_and_residual_reach_outer_handler():
    cfg = build("""
        def subject():
            try:
                try:
                    raise ExceptionGroup("g", [ValueError(), KeyError()])
                except* ValueError:
                    raise RuntimeError("boom")
                except* TypeError:
                    pass
            except Exception:
                pass
    """)
    assert sorted(reachable_handlers(cfg)) == ["except Exception", "except* ValueError"]
    [outcome] = group_residual_blocks(cfg)
    assert not outcome.is_unreachable
    assert ("except_dispatch", cfg.nodes[next(
        block.block_id for block in cfg.nodes.values() if block.label == "except Exception"
    )]) in outgoing(cfg, outcome)
    assert any("combine in an ExceptionGroup" in reason for reason in cfg.limitations)
    assert_partial_invariants(cfg)


def test_implicit_exceptions_in_except_star_try_keep_candidate_subgroups():
    cfg = build("""
        def subject():
            try:
                work()
            except* ValueError:
                pass
            except* TypeError:
                pass
    """)
    assert reachable_handlers(cfg) == ["except* ValueError", "except* TypeError"]
    [residual] = group_residual_blocks(cfg)
    assert residual.label == "except* residual (implicit candidate)"
    assert targets(cfg, residual) == [("raise", "EXIT")]
    assert any(
        "Implicit exceptions in exception-group try bodies" in reason
        for reason in cfg.limitations
    )
    assert_partial_invariants(cfg)

def test_suppress_inside_except_star_handler_cancels_deferred_handler_outcome():
    cfg = build("""
        from contextlib import suppress

        def subject():
            try:
                raise ExceptionGroup("g", [ValueError(), TypeError()])
            except* ValueError:
                with suppress(RuntimeError):
                    raise RuntimeError("handled")
            except* TypeError:
                pass
    """)
    assert sorted(reachable_handlers(cfg)) == ["except* TypeError", "except* ValueError"]
    assert not group_residual_blocks(cfg)
    assert not any(
        edge.edge_type == "raise" and edge.target == cfg.exit_id
        for edge in cfg.edges
    )
    [continuation] = continuation_blocks(cfg)
    assert not continuation.is_unreachable
    assert_partial_invariants(cfg)


def test_outer_suppress_cancels_deferred_except_star_outcome():
    cfg = build("""
        from contextlib import suppress

        def subject():
            with suppress(RuntimeError):
                try:
                    raise ExceptionGroup("g", [ValueError()])
                except* ValueError:
                    raise RuntimeError("boom")
            return 1
    """)
    assert reachable_handlers(cfg) == ["except* ValueError"]
    [outcome] = group_residual_blocks(cfg)
    assert outcome.label == "except* handler outcome"
    assert not outcome.is_unreachable
    assert not any(
        edge.edge_type == "raise" and edge.target == cfg.exit_id
        for edge in cfg.edges
    )
    assert any(
        block.terminator_type == "return" and not block.is_unreachable
        for block in cfg.nodes.values()
    )
    assert_partial_invariants(cfg)
