"""Build the bounded, versioned per-operation cost-evidence inventory.

The builder reads the same resolved cost structures the headline conclusion
uses (composed function costs, loop bounds, call-site resolution, operation
diagnostics and callbacks). It never executes analysed source and never copies
unbounded AST text: every evidence string is clipped and the record list is
capped.
"""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from app.analyzers.complexity_classes import ComplexityClass
from app.analyzers.loop_analyzer import LoopInfo
from app.analyzers.operation_analyzer import OperationReport
from app.schemas.analysis import CostEvidence

if TYPE_CHECKING:
    from app.analyzers.call_graph import CallSite
    from app.analyzers.cost_composer import CostComposer, FunctionCost


MAX_COST_EVIDENCE_RECORDS = 200
MAX_EVIDENCE_TEXT_LENGTH = 280
MAX_EVIDENCE_LIST_ITEMS = 8

_CALL_LIKE_OPERATION_NAMES = frozenset(
    {"sorted", "sort", "list_copy", "list", "copy", "min", "max", "sum"}
)


def _clip(value: Any, limit: int = MAX_EVIDENCE_TEXT_LENGTH) -> str:
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _clip_list(items: Any) -> List[str]:
    result: List[str] = []
    for item in items or []:
        if item is None:
            continue
        text = _clip(item)
        if text and text not in result:
            result.append(text)
        if len(result) >= MAX_EVIDENCE_LIST_ITEMS:
            break
    return result


def _class_to_multiplier(value: Optional[ComplexityClass]) -> Optional[str]:
    if value is None or value.category in ("unknown", "unsupported"):
        return None
    raw = value._raw_expression()
    if raw.startswith("Unknown") or raw.startswith("Unsupported"):
        return None
    for superscript, exponent in (
        ("²", "^2"),
        ("³", "^3"),
        ("⁴", "^4"),
        ("⁵", "^5"),
    ):
        raw = raw.replace(superscript, exponent)
    return raw


def _safe_subtree_bound(
    loop: LoopInfo, index: Optional[Dict[str, LoopInfo]] = None
) -> str:
    if index is not None:
        def combined(current: LoopInfo) -> Optional[ComplexityClass]:
            own = _cumulative_loop_class(current, index)
            if own is None:
                return None
            result = own
            for child in current.children:
                child_value = combined(child)
                if child_value is None:
                    return None
                result = ComplexityClass.dominant_of(result, child_value)
            return result

        result = combined(loop)
        return result.big_o if result is not None else "Unknown"
    try:
        return loop.compute_tree_complexity().big_o
    except Exception:
        return loop.complexity_class or "Unknown"


def _iter_loops(loops: List[LoopInfo]):
    for loop in loops:
        yield loop
        yield from _iter_loops(loop.children)


def _loop_index(cost: "FunctionCost") -> Dict[str, LoopInfo]:
    index: Dict[str, LoopInfo] = {}
    for loop in _iter_loops(cost.loops):
        index[loop.loop_id] = loop
        index.setdefault(f"loop@{loop.lineno}", loop)
    return index


def _loop_bound_class(loop: LoopInfo) -> Optional[ComplexityClass]:
    if loop.loop_type == "async_for" or loop.bound_symbol == "unknown":
        return None
    notation = loop.complexity_class or "Unknown"
    symbol = (loop.bound_symbol or "").strip()
    if (
        notation == "O(n)"
        and not loop.is_dependent_on_outer
        and symbol not in ("", "n", "constant", "unknown")
        and re.fullmatch(r"[a-zA-Z](?:\s*[+*]\s*[a-zA-Z])*", symbol)
    ):
        notation = f"O({symbol})"
    bound = ComplexityClass.from_big_o(notation)
    if bound.category in ("unknown", "unsupported"):
        return None
    return bound


def _cumulative_loop_class(
    loop: LoopInfo, index: Dict[str, LoopInfo]
) -> Optional[ComplexityClass]:
    """Product of the loop's own bound and every ancestor loop bound."""
    bounds: List[ComplexityClass] = []
    seen = set()
    current: Optional[LoopInfo] = loop
    while current is not None:
        if current.loop_id in seen:
            return None
        seen.add(current.loop_id)
        bound = _loop_bound_class(current)
        if bound is None:
            return None
        bounds.append(bound)
        if not current.parent_id:
            break
        current = index.get(current.parent_id)
        if current is None:
            return None
    combined = ComplexityClass.constant()
    for bound in reversed(bounds):
        combined = ComplexityClass.multiply(combined, bound)
    if combined.category in ("unknown", "unsupported"):
        return None
    return combined


def _loop_context_for_line(
    cost: "FunctionCost", line: Optional[int], depth: int
) -> Optional[ComplexityClass]:
    if depth <= 0 or line is None:
        return None
    index = _loop_index(cost)
    candidates = [
        loop
        for loop in _iter_loops(cost.loops)
        if loop.depth == depth and loop.lineno <= line
    ]
    if not candidates:
        return None
    loop = max(candidates, key=lambda item: (item.lineno, item.column or 0))
    return _cumulative_loop_class(loop, index)


def _call_loop_context(
    cost: "FunctionCost", site: "CallSite"
) -> Optional[ComplexityClass]:
    if not site.is_in_loop:
        return None
    index = _loop_index(cost)
    loop = index.get(site.enclosing_loop_id) if site.enclosing_loop_id else None
    if loop is not None:
        return _cumulative_loop_class(loop, index)
    return _loop_context_for_line(cost, site.lineno, max(1, site.loop_depth))


def _builtin_call_classification(
    composer: "CostComposer", site: "CallSite", description: str
) -> Tuple[str, str, List[str], List[str]]:
    """Classify a resolved built-in call and describe its receiver evidence."""
    call = site.call_node
    receiver_evidence: List[str] = []
    assumptions: List[str] = []
    method_name = getattr(call.func, "attr", None) if isinstance(call, ast.Call) else None

    if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
        receiver = site.container_receiver
        if receiver is not None:
            target = f"{receiver.kind}.{method_name}"
            receiver_evidence.append(f"Receiver {receiver.kind} from {receiver.basis}.")
            if not receiver.assumed:
                return "proven_builtin", target, receiver_evidence, assumptions
            assumptions.append(
                "Receiver type rests on an annotation or modeled form; an overriding subclass "
                "could change dispatch."
            )
            return "inferred", target, receiver_evidence, assumptions
        basis = getattr(receiver, "basis", "receiver type is not established")
        receiver_evidence.append(f"Receiver evidence: {basis}.")
        assumptions.append(
            "Built-in container method cost assumes the receiver is a standard built-in type."
        )
        return "inferred", f"<inferred>.{method_name}", receiver_evidence, assumptions

    if site.callee_name == "len":
        receiver_evidence.append(description)
        lower = description.lower()
        if "established as built-in" in lower:
            return "proven_builtin", "builtin.len", receiver_evidence, assumptions
        if "dispatches to" in lower or "modelled to dispatch" in lower:
            assumptions.append(
                "Length cost follows dispatch to the resolved user __len__ without executing it."
            )
            return (
                "resolved_user_function",
                "__len__",
                receiver_evidence,
                assumptions,
            )
        assumptions.append(
            "Length cost rests on a modeled built-in receiver rather than an exact runtime type."
        )
        return "inferred", "builtin.len", receiver_evidence, assumptions

    target = f"builtin.{site.callee_name}"
    receiver_evidence.append(description)
    if "assuming" in description.lower() or "assum" in description.lower():
        assumptions.append(
            "Built-in element comparison or operation cost assumes constant-cost primitive elements."
        )
    return "proven_builtin", target, receiver_evidence, assumptions


def _call_composition(
    cost: "FunctionCost",
    site: "CallSite",
    call_cost: ComplexityClass,
    complete: bool,
    bound: str,
    loop_depth: int,
    loop_multiplier_class: Optional[ComplexityClass] = None,
) -> str:
    if not complete:
        known = cost.known_time_complexity or cost.time_complexity.big_o
        return (
            f"Unresolved operation excluded from proven bounds; known contribution remains "
            f"{known} and the analysis is PARTIAL."
        )
    if site.is_in_async_loop:
        return (
            f"Inside async/dynamic iteration at depth {max(1, loop_depth)}; iteration "
            "cardinality is unresolved, so this contribution is not bounded."
        )
    if site.is_in_loop:
        depth = max(1, loop_depth)
        if loop_multiplier_class is None:
            return (
                f"Enclosed in loop depth {depth} whose iteration bound is unresolved; "
                f"per-iteration bound {bound} is not multiplied into a proven contribution."
            )
        multiplier = _class_to_multiplier(loop_multiplier_class) or "1"
        if call_cost > ComplexityClass.constant() and call_cost.category not in (
            "unknown",
            "unsupported",
        ):
            if (site.delegation is not None and loop_multiplier_class.category == "linear"
                    and call_cost.category == "linear"
                    and any(arg.get("category") == "INDEPENDENT_INPUT_SIZE" for arg in site.arg_classifications)):
                scaled = ComplexityClass.multi_variable("n*m")
            else:
                scaled = ComplexityClass.multiply(loop_multiplier_class, call_cost)
            return (
                f"Enclosed in loop depth {depth} (multiplier {multiplier}); scaled "
                f"contribution {scaled.big_o}; aggregate {cost.time_complexity.big_o}."
            )
        return (
            f"Enclosed in loop depth {depth} (multiplier {multiplier}); per-iteration "
            f"bound {bound} is absorbed by the enclosing loop."
        )
    return (
        f"Sequential contribution {bound}; combined by asymptotic max into "
        f"{cost.time_complexity.big_o}."
    )


def _call_evidence(
    composer: "CostComposer", cost: "FunctionCost", site: "CallSite"
) -> CostEvidence:
    call_cost, complete, description = composer._resolve_call_site_cost(site)
    depth = max(1, site.loop_depth) if site.is_in_loop else 0
    loop_multiplier_class = _call_loop_context(cost, site)
    bound = (
        "Unknown"
        if not complete or site.is_in_async_loop
        else call_cost.big_o
    )
    arguments = _clip_list(site.arg_descriptions)
    limitations: List[str] = []
    assumptions: List[str] = []
    receiver_evidence: List[str] = []

    if not complete:
        source_kind = "unresolved"
        target = site.callee_id or site.callee_name
        receiver_evidence = _clip_list([description])
        limitations = _clip_list([description or "Call cost is unresolved."])
    elif site.is_resolved and site.callee_id:
        source_kind = "resolved_user_function"
        target = site.callee_id
        receiver_evidence = _clip_list([description])
        callee_cost = composer.computed_costs.get(site.callee_id)
        if callee_cost is not None and callee_cost.analysis_status != "COMPLETE":
            limitations = _clip_list(
                [f"Callee '{site.callee_name}' is itself partial or unresolved."]
            )
        if call_cost.category in ("unknown", "unsupported"):
            limitations.append(
                f"Resolved callee cost is {call_cost.big_o}; contribution is not proven."
            )
    elif site.delegation is not None and site.delegation.kind in ("constant", "linear"):
        source_kind = "proven_builtin" if site.delegation.kind == "constant" else "inferred"
        target = "yield_from"
        receiver_evidence = _clip_list([description])
        if site.delegation.kind == "linear":
            assumptions = ["The range bound is a valid integer input size; delegated iteration is measured up to exhaustion."]
    elif site.is_builtin:
        source_kind, target, receiver_evidence, assumptions = _builtin_call_classification(
            composer, site, description
        )
        receiver_evidence = _clip_list(
            receiver_evidence or [description or "Built-in cost model applied."]
        )
        if source_kind == "resolved_user_function":
            target = site.callee_id or target
    else:
        # A call graph entry marked resolved without a concrete callee still
        # uses the composed model's resolution; treat it as unresolved so no
        # unproven source is presented as proven.
        source_kind = "unresolved" if not complete else "inferred"
        target = site.callee_name
        receiver_evidence = _clip_list([description])
        limitations = _clip_list(
            [] if complete else [description or "Call cost is unresolved."]
        )

    if source_kind == "unresolved":
        confidence = "LOW"
    elif site.is_in_async_loop:
        confidence = "LOW"
        limitations = _clip_list(
            limitations + ["Asynchronous iteration cardinality is unknown at this call site."]
        )
    elif source_kind == "inferred":
        confidence = "MEDIUM"
    else:
        callee_cost = (
            composer.computed_costs.get(site.callee_id)
            if site.callee_id
            else None
        )
        confidence = (
            "HIGH"
            if callee_cost is None or callee_cost.analysis_status == "COMPLETE"
            else "MEDIUM"
        )

    return CostEvidence(
        evidence_id="",
        scope_id=cost.func_id,
        scope_name=cost.name,
        operation=site.callee_name,
        operation_kind="builtin_operation" if site.delegation is not None and site.call_node is None else "call",
        source_kind=source_kind,
        line=site.lineno,
        column=site.col_offset + 1 if site.col_offset is not None else None,
        target=_clip(target) if target else None,
        receiver_evidence=receiver_evidence,
        arguments=arguments,
        operation_bound=bound,
        loop_depth=depth,
        loop_multiplier=_class_to_multiplier(loop_multiplier_class),
        enclosing_loop_id=site.enclosing_loop_id,
        composition=_clip(
            _call_composition(
                cost,
                site,
                call_cost,
                complete,
                bound,
                depth,
                loop_multiplier_class,
            )
        ),
        assumptions=_clip_list(assumptions),
        limitations=limitations,
        confidence=confidence,
    )


def _loop_evidence(cost: "FunctionCost", loop: LoopInfo) -> CostEvidence:
    loop_index = _loop_index(cost)
    own_bound = _loop_bound_class(loop)
    bound = own_bound.big_o if own_bound is not None else (loop.complexity_class or "Unknown")
    unknown_bound = own_bound is None or loop.loop_type == "async_for"
    multiplier = _class_to_multiplier(
        _cumulative_loop_class(loop, loop_index)
    )
    evidence = _clip_list(
        [
            f"iterable: {loop.iterable_str}" if loop.iterable_str else None,
            f"bound symbol: {loop.bound_symbol}" if loop.bound_symbol else None,
            loop.reasoning or None,
        ]
    )
    limitations = _clip_list([loop.reasoning] if unknown_bound else [])
    if multiplier is None:
        limitations = _clip_list(
            limitations
            + [
                "Enclosing loop bound is unresolved; no proven loop multiplier is reported."
            ]
        )
    if loop.loop_type == "async_for":
        limitations = _clip_list(
            limitations
            + ["Asynchronous iteration cardinality cannot be bounded statically."]
        )
    return CostEvidence(
        evidence_id="",
        scope_id=cost.func_id,
        scope_name=cost.name,
        operation=loop.loop_type,
        operation_kind="loop",
        source_kind="inferred",
        line=loop.lineno,
        column=loop.column or None,
        target=_clip(loop.iterable_str or loop.variable or loop.loop_type),
        receiver_evidence=evidence,
        arguments=[],
        operation_bound=bound,
        loop_depth=loop.depth,
        loop_multiplier=multiplier,
        enclosing_loop_id=loop.parent_id,
        composition=_clip(
            f"Loop depth {loop.depth} contributes multiplier "
            f"{multiplier or 'unresolved'}; subtree bound "
            f"{_safe_subtree_bound(loop, loop_index)}; aggregate {cost.time_complexity.big_o}."
        ),
        assumptions=[],
        limitations=limitations,
        confidence="LOW" if unknown_bound else "MEDIUM",
    )


def _operation_evidence(
    cost: "FunctionCost", op: Dict[str, Any]
) -> CostEvidence:
    name = str(op.get("name") or "operation")
    bound = str(op.get("cost") or "Unknown")
    depth = int(op.get("loop_depth") or (1 if op.get("in_loop") else 0))
    is_membership = name == "membership"
    basis = op.get("basis") or "Detected by the operation scan."
    assumptions = []
    if not is_membership:
        assumptions.append(
            "Operation scan models standard built-in sequence behavior; receiver dispatch "
            "is not proven."
        )
    else:
        assumptions.append(
            "Membership cost is inferred from local container type or binding evidence (literals, constructors, assignments, aliases and parameter annotations)."
        )
    multiplier = _class_to_multiplier(
        _loop_context_for_line(cost, op.get("line"), depth)
    )
    if depth > 0:
        composition = (
            f"Inside loop depth {depth} (multiplier {multiplier or 'unresolved'}); "
            f"operation cost {bound} contributes to repeated loop work; aggregate "
            f"{cost.time_complexity.big_o}."
        )
    else:
        composition = (
            f"Sequential operation contribution {bound}; aggregate takes "
            f"{cost.time_complexity.big_o} by asymptotic max."
        )
    return CostEvidence(
        evidence_id="",
        scope_id=cost.func_id,
        scope_name=cost.name,
        operation=name,
        operation_kind="builtin_operation",
        source_kind="inferred",
        line=op.get("line"),
        column=op.get("column"),
        target="container.membership" if is_membership else "sequence.slice",
        receiver_evidence=_clip_list([basis]),
        arguments=[],
        operation_bound=bound,
        loop_depth=depth,
        loop_multiplier=multiplier,
        enclosing_loop_id=None,
        composition=_clip(composition),
        assumptions=_clip_list(assumptions),
        limitations=[],
        confidence="MEDIUM",
    )


def _allocation_evidence(cost: "FunctionCost", allocation: Dict[str, Any]) -> CostEvidence:
    type_name = str(allocation.get("type") or "allocation")
    bound = str(allocation.get("complexity") or "Unknown")
    depth = int(allocation.get("loop_depth") or 0)
    multiplier = _class_to_multiplier(
        _loop_context_for_line(cost, allocation.get("line"), depth)
    )
    return CostEvidence(
        evidence_id="",
        scope_id=cost.func_id,
        scope_name=cost.name,
        operation="allocation",
        operation_kind="allocation",
        source_kind="inferred",
        line=allocation.get("line"),
        column=allocation.get("column"),
        target=_clip(type_name),
        receiver_evidence=_clip_list([allocation.get("snippet") or type_name]),
        arguments=[],
        operation_bound=bound,
        loop_depth=depth,
        loop_multiplier=multiplier,
        enclosing_loop_id=None,
        composition=_clip(
            f"Auxiliary space contribution {bound} from {type_name}; space is combined "
            f"separately from the headline time bound {cost.time_complexity.big_o}."
        ),
        assumptions=["Allocation size and shape are inferred from static syntax."],
        limitations=[],
        confidence="MEDIUM",
    )


def _callback_evidence(
    composer: "CostComposer",
    cost: "FunctionCost",
    callback: Dict[str, Any],
    *,
    repeated: bool,
) -> CostEvidence:
    node = callback.get("node")
    line = callback.get("line")
    column = getattr(node, "col_offset", 0) + 1 if node is not None else None
    invoked_by = callback.get("invoked_by") if repeated else None
    if repeated:
        work = composer._callback_costly_work(callback)
        length_notes: List[str] = []
    else:
        work = composer._callback_costly_work(callback)
        length_work, length_notes = composer._callback_length_work(
            cost.func_id, node if isinstance(node, ast.Lambda) else None
        )
        work = list(dict.fromkeys(list(work) + list(length_work)))

    work = _clip_list(work)
    body_evidence = _clip_list(
        [
            f"operations: {', '.join(callback.get('operations', []))}"
            if callback.get("operations")
            else None,
            f"calls: {', '.join(callback.get('calls', []))}" if callback.get("calls") else None,
        ]
    )
    if work:
        if repeated:
            reason = (
                f"callback_repetition: key callback on line {line} ({', '.join(work)}) "
                f"runs once per element in '{invoked_by}'; its repeated cost is not modelled, "
                "so the known complexity is a lower bound"
            )
            composition = (
                f"Callback repeated by '{invoked_by}' once per element; its non-constant "
                f"body work is not multiplied into the aggregate {cost.time_complexity.big_o}."
            )
        else:
            reason = (
                f"deferred_callback: lambda on line {line} ({', '.join(work)}) is not "
                "invoked in a recognised way; its body cost is not included"
            )
            if length_notes:
                reason += ". " + "; ".join(_clip_list(length_notes))
            composition = (
                "Deferred lambda is not invoked in a recognised way; body cost is excluded "
                f"from the aggregate {cost.time_complexity.big_o}."
            )
        source_kind = "unresolved"
        bound = "Unknown"
        confidence = "LOW"
        limitations = _clip_list([reason])
    else:
        bound = "O(1)"
        source_kind = "inferred"
        confidence = "MEDIUM"
        limitations = []
        composition = (
            "Callback body has only constant modeled work; its repetition is absorbed by "
            f"the enclosing operation ({cost.time_complexity.big_o})."
        )
        work = []

    return CostEvidence(
        evidence_id="",
        scope_id=cost.func_id,
        scope_name=cost.name,
        operation="lambda",
        operation_kind="callback",
        source_kind=source_kind,
        line=line,
        column=column,
        target=_clip(invoked_by or "lambda"),
        receiver_evidence=body_evidence,
        arguments=work,
        operation_bound=bound,
        loop_depth=0,
        loop_multiplier=None,
        enclosing_loop_id=None,
        composition=_clip(composition),
        assumptions=[],
        limitations=limitations,
        confidence=confidence,
    )


def _recurrence_evidence(
    composer: "CostComposer", cost: "FunctionCost"
) -> Optional[CostEvidence]:
    info = cost.recurrence_info
    if info is None or not info.present:
        return None
    func_info = composer.index.functions.get(cost.func_id)
    node = func_info.node if func_info is not None else None
    line = getattr(node, "lineno", None)
    column = getattr(node, "col_offset", 0) + 1 if node is not None else None
    unresolved = next(
        (
            entry
            for entry in cost.unresolved_costs
            if entry.get("context") == "recurrence"
        ),
        None,
    )
    evidence = _clip_list(
        [info.expression]
        + list(info.derivation_steps or [])[:3]
    )
    if unresolved is not None:
        source_kind = "unresolved"
        bound = "Unknown"
        confidence = "LOW"
        limitations = _clip_list([unresolved.get("reason") or "Recurrence is unresolved."])
    else:
        source_kind = "inferred"
        bound = cost.known_time_complexity or cost.time_complexity.big_o
        confidence = cost.confidence if cost.confidence in ("HIGH", "MEDIUM", "LOW") else "MEDIUM"
        limitations = []
    return CostEvidence(
        evidence_id="",
        scope_id=cost.func_id,
        scope_name=cost.name,
        operation="recursive loop branching",
        operation_kind="recurrence",
        source_kind=source_kind,
        line=line,
        column=column,
        target=_clip(cost.name),
        receiver_evidence=evidence,
        arguments=[],
        operation_bound=bound,
        loop_depth=1 if unresolved is not None else 0,
        loop_multiplier="n" if unresolved is not None else None,
        enclosing_loop_id=None,
        composition=_clip(
            f"Recurrence {info.expression or 'T(n)'} contributes {bound} through recursive "
            f"self-call composition; aggregate {cost.time_complexity.big_o}."
        ),
        assumptions=[],
        limitations=limitations,
        confidence=confidence,
    )


def _unresolved_cost_kind(context: Optional[str], operation: str) -> str:
    if context in ("deferred_callback", "callback_repetition"):
        return "callback"
    if context == "recurrence":
        return "recurrence"
    if context == "dynamic_class_definition":
        return "class_definition"
    if context in ("async_for", "async_loop", "async_comprehension") and operation in (
        "async_for",
        "async_comprehension",
    ):
        return "loop"
    return "call"


def _generic_unresolved_evidence(
    cost: "FunctionCost", entry: Dict[str, Any]
) -> CostEvidence:
    operation = str(entry.get("operation") or "unresolved")
    context = entry.get("context")
    reason = str(entry.get("reason") or "Operation cost is unresolved.")
    depth = int(entry.get("loop_depth") or 0)
    multiplier = _class_to_multiplier(
        _loop_context_for_line(cost, entry.get("line"), depth)
    )
    known = cost.known_time_complexity or cost.time_complexity.big_o
    return CostEvidence(
        evidence_id="",
        scope_id=cost.func_id,
        scope_name=cost.name,
        operation=operation,
        operation_kind=_unresolved_cost_kind(context, operation),
        source_kind="unresolved",
        line=entry.get("line"),
        column=None,
        target=_clip(operation),
        receiver_evidence=_clip_list([f"context: {context}" if context else None]),
        arguments=[],
        operation_bound="Unknown",
        loop_depth=depth,
        loop_multiplier=multiplier,
        enclosing_loop_id=None,
        composition=_clip(
            f"Unresolved operation excluded from proven bounds; known contribution remains "
            f"{known} and the analysis is PARTIAL."
        ),
        assumptions=[],
        limitations=_clip_list([reason]),
        confidence="LOW",
    )


def _scope_evidence(
    composer: "CostComposer", cost: "FunctionCost"
) -> List[CostEvidence]:
    records: List[CostEvidence] = []
    seen: set[tuple[Optional[int], str]] = set()

    def add(record: CostEvidence):
        records.append(record)
        seen.add((record.line, record.operation))

    for site in composer.call_graph.call_sites:
        if site.caller_id != cost.func_id:
            continue
        add(_call_evidence(composer, cost, site))

    for loop in _iter_loops(cost.loops):
        add(_loop_evidence(cost, loop))

    op_report: OperationReport = composer.operation_reports.get(
        cost.func_id, OperationReport()
    )
    for op in op_report.operations:
        if op.get("name") in _CALL_LIKE_OPERATION_NAMES:
            continue
        if op.get("name") not in ("slice", "membership"):
            continue
        add(_operation_evidence(cost, op))

    for allocation in op_report.detected_allocations:
        add(_allocation_evidence(cost, allocation))

    for callback in op_report.deferred_callbacks:
        add(_callback_evidence(composer, cost, callback, repeated=False))
    for callback in op_report.repeated_callbacks:
        add(_callback_evidence(composer, cost, callback, repeated=True))

    recurrence = _recurrence_evidence(composer, cost)
    if recurrence is not None:
        add(recurrence)

    for entry in cost.unresolved_costs:
        line = entry.get("line")
        operation = str(entry.get("operation") or "")
        if (line, operation) in seen:
            continue
        add(_generic_unresolved_evidence(cost, entry))

    records.sort(
        key=lambda record: (
            record.line if record.line is not None else 0,
            record.column if record.column is not None else 0,
            record.operation_kind,
            record.operation,
        )
    )
    return records


def build_cost_evidence(
    composer: "CostComposer",
    headline_scope_id: Optional[str] = None,
    *,
    max_records: int = MAX_COST_EVIDENCE_RECORDS,
) -> Tuple[List[CostEvidence], bool]:
    """Return ``(records, truncated)`` for all composed scopes.

    The headline scope is listed first, then the remaining scopes in stable
    identifier order. Records are capped at ``max_records`` and every stored
    string is clipped by the builders above.
    """
    scope_ids = list(composer.computed_costs.keys())
    if headline_scope_id in composer.computed_costs:
        scope_ids.sort(
            key=lambda scope_id: (0 if scope_id == headline_scope_id else 1, scope_id)
        )
    else:
        scope_ids.sort()

    all_records: List[CostEvidence] = []
    for scope_id in scope_ids:
        cost = composer.computed_costs.get(scope_id)
        if cost is None:
            continue
        all_records.extend(_scope_evidence(composer, cost))

    truncated = len(all_records) > max_records
    all_records = all_records[:max_records]
    for index, record in enumerate(all_records, start=1):
        record.evidence_id = f"ev_{index:04d}"
    return all_records, truncated
