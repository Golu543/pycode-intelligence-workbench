from typing import Dict, Any, List, Optional, Tuple, Callable, Set
from collections import Counter, defaultdict, deque
from datetime import datetime
import re

from app.models.models import AnalysisResult
from app.schemas.provenance import AnalysisProvenance, parse_stored_provenance
from app.schemas.project import (
    HistoryComparisonResponse,
    HeadlineDiff,
    MetricDiff,
    MetricGroupName,
    ProvenanceCompatibility,
    ScopeMetricDiff,
    UnresolvedInventoryDiff,
)

ALL_METRIC_GROUPS: Tuple[MetricGroupName, ...] = (
    "headline_complexity",
    "unresolved_inventory",
    "code_statistics",
    "scope_metrics",
    "project_metrics",
)
COST_DEPENDENT_GROUPS: Tuple[MetricGroupName, ...] = (
    "headline_complexity",
    "unresolved_inventory",
)
METRICS_SCHEMA_GROUPS: Tuple[MetricGroupName, ...] = (
    "scope_metrics",
    "project_metrics",
)


class ComparisonService:
    """Computes auditable, deterministic metric comparisons between two historical analysis runs.

    Preserves missing historical metrics, incompatible schema versions, and null/unsupported
    states without coercing them to zero or fabricating code changes.
    """

    @classmethod
    def compare_records(
        cls, base_record: AnalysisResult, target_record: AnalysisResult
    ) -> HistoryComparisonResponse:
        base_sub = base_record.submission
        target_sub = target_record.submission

        base_snap = base_record.comparison_snapshot or {}
        target_snap = target_record.comparison_snapshot or {}

        base_is_legacy = base_record.comparison_snapshot is None
        target_is_legacy = target_record.comparison_snapshot is None

        base_version = base_snap.get("schema_version")
        target_version = target_snap.get("schema_version")

        # Determine snapshot schema compatibility: both modern with matching major version or legacy flags
        snapshot_schema_compatible = True
        if base_version and target_version:
            base_major = base_version.split(".")[0]
            target_major = target_version.split(".")[0]
            if base_major != target_major:
                snapshot_schema_compatible = False

        (
            base_provenance,
            target_provenance,
            provenance_compatibility,
            schema_compatible,
        ) = cls._evaluate_provenance_compatibility(
            base_record=base_record,
            target_record=target_record,
            base_version=base_version,
            target_version=target_version,
            snapshot_schema_compatible=snapshot_schema_compatible,
        )

        unavailable_set = set(provenance_compatibility.unavailable_groups)
        headline_compatible = schema_compatible and ("headline_complexity" not in unavailable_set)
        unresolved_compatible = schema_compatible and ("unresolved_inventory" not in unavailable_set)
        stats_compatible = schema_compatible and ("code_statistics" not in unavailable_set)
        scopes_compatible = schema_compatible and ("scope_metrics" not in unavailable_set)
        project_compatible = schema_compatible and ("project_metrics" not in unavailable_set)

        # 1. Headline diff (including auxiliary space and recurrence)
        headline = cls._compare_headline(
            base_record, target_record, base_snap, target_snap, base_is_legacy, target_is_legacy, headline_compatible
        )

        # 2. Statistics diff
        statistics = cls._compare_statistics(
            base_record, target_record, base_snap, target_snap, stats_compatible
        )

        # 3. Pattern diffs
        patterns_added, patterns_removed, patterns_retained = cls._compare_patterns(
            base_record, target_record, base_snap, target_snap, headline_compatible
        )

        # 4. Unresolved costs diff
        unresolved_costs_diff = cls._compare_unresolved_inventory(
            base_snap,
            target_snap,
            inventory_key="unresolved_costs",
            item_key_fn=lambda u: f"{u.get('operation')}:{u.get('context')}:{u.get('line')}",
            schema_compatible=unresolved_compatible,
        )

        # 5. Unresolved calls diff
        unresolved_calls_diff = cls._compare_unresolved_inventory(
            base_snap,
            target_snap,
            inventory_key="unresolved_calls",
            item_key_fn=lambda c: f"{c.get('callee_name')}:{c.get('caller_id')}:{c.get('lineno')}",
            schema_compatible=unresolved_compatible,
        )

        # 6. Scope-level metrics diff (canonical scope_id matching and legacy safety)
        scope_diffs = cls._compare_scopes(base_snap, target_snap, scopes_compatible)

        # 7. Project metrics summary diff
        project_metrics = cls._compare_project_metrics(base_snap, target_snap, project_compatible)

        now = datetime.now()
        return HistoryComparisonResponse(
            base_id=base_record.submission_id or base_record.id or "unknown-base",
            base_title=base_sub.title if base_sub else "Untitled Base",
            base_created_at=base_record.created_at or now,
            base_schema_version=base_version,
            base_is_legacy=base_is_legacy,
            base_provenance=base_provenance,
            target_id=target_record.submission_id or target_record.id or "unknown-target",
            target_title=target_sub.title if target_sub else "Untitled Target",
            target_created_at=target_record.created_at or now,
            target_schema_version=target_version,
            target_is_legacy=target_is_legacy,
            target_provenance=target_provenance,
            schema_compatible=schema_compatible,
            provenance_compatibility=provenance_compatibility,
            headline=headline,
            statistics=statistics,
            patterns_added=patterns_added,
            patterns_removed=patterns_removed,
            patterns_retained=patterns_retained,
            unresolved_costs_diff=unresolved_costs_diff,
            unresolved_calls_diff=unresolved_calls_diff,
            scope_metrics=scope_diffs,
            project_metrics=project_metrics,
        )

    @staticmethod
    def _parse_record_provenance(
        raw_provenance: Any, role: str
    ) -> Tuple[Optional[AnalysisProvenance], bool, Optional[str]]:
        parsed, present = parse_stored_provenance(raw_provenance)
        if present and parsed is None:
            return (
                None,
                True,
                f"{role} provenance metadata is malformed and failed schema validation.",
            )
        return parsed, present, None

    @staticmethod
    def _major_version(version: str) -> str:
        return version.split(".", 1)[0]

    @classmethod
    def _evaluate_provenance_compatibility(
        cls,
        base_record: AnalysisResult,
        target_record: AnalysisResult,
        base_version: Optional[str],
        target_version: Optional[str],
        snapshot_schema_compatible: bool,
    ) -> Tuple[
        Optional[AnalysisProvenance],
        Optional[AnalysisProvenance],
        ProvenanceCompatibility,
        bool,
    ]:
        base_prov, base_present, base_err = cls._parse_record_provenance(
            base_record.provenance, "Baseline"
        )
        target_prov, target_present, target_err = cls._parse_record_provenance(
            target_record.provenance, "Target"
        )

        reasons: List[str] = []
        informational: List[str] = []
        affected: Set[MetricGroupName] = set()
        unavailable: Set[MetricGroupName] = set()
        incompatible = False
        legacy_qualified = False
        qualified = False

        if not snapshot_schema_compatible:
            incompatible = True
            reasons.append(
                f"Snapshot schema versions have incompatible major versions "
                f"({base_version} vs {target_version})."
            )

        if base_err:
            incompatible = True
            reasons.append(base_err)
        if target_err:
            incompatible = True
            reasons.append(target_err)

        if not incompatible and (base_prov is None or target_prov is None):
            legacy_qualified = True
            if base_prov is None and target_prov is None:
                reasons.append(
                    "Both baseline and target records lack provenance metadata; comparison falls back "
                    "to legacy rules and full reproducibility cannot be verified."
                )
            elif base_prov is None:
                reasons.append(
                    "Baseline record lacks provenance metadata; comparison is legacy-qualified "
                    "and full reproducibility cannot be verified."
                )
            else:
                reasons.append(
                    "Target record lacks provenance metadata; comparison is legacy-qualified "
                    "and full reproducibility cannot be verified."
                )
        elif not incompatible and base_prov is not None and target_prov is not None:
            # 1. Provenance schema version
            if base_prov.provenance_schema_version != target_prov.provenance_schema_version:
                if cls._major_version(base_prov.provenance_schema_version) != cls._major_version(
                    target_prov.provenance_schema_version
                ):
                    incompatible = True
                    reasons.append(
                        f"Incompatible provenance schema major versions "
                        f"({base_prov.provenance_schema_version} vs {target_prov.provenance_schema_version})."
                    )
                else:
                    informational.append(
                        f"Provenance schema version differs within major version "
                        f"({base_prov.provenance_schema_version} -> {target_prov.provenance_schema_version})."
                    )

            # 2. Metrics schema version
            if base_prov.metrics_schema_version != target_prov.metrics_schema_version:
                if cls._major_version(base_prov.metrics_schema_version) != cls._major_version(
                    target_prov.metrics_schema_version
                ):
                    incompatible = True
                    reasons.append(
                        f"Incompatible metrics schema major versions "
                        f"({base_prov.metrics_schema_version} vs {target_prov.metrics_schema_version})."
                    )
                else:
                    qualified = True
                    affected.update(METRICS_SCHEMA_GROUPS)
                    reasons.append(
                        f"Metrics schema version differs within major version "
                        f"({base_prov.metrics_schema_version} -> {target_prov.metrics_schema_version}); "
                        "scope and project metrics are qualified."
                    )

            # 3. Cost-model revision (never invalidates structural metrics on its own)
            if base_prov.cost_model_revision != target_prov.cost_model_revision:
                qualified = True
                affected.update(COST_DEPENDENT_GROUPS)
                if cls._major_version(base_prov.cost_model_revision) != cls._major_version(
                    target_prov.cost_model_revision
                ):
                    unavailable.update(COST_DEPENDENT_GROUPS)
                    reasons.append(
                        f"Cost-model major revision differs "
                        f"({base_prov.cost_model_revision} -> {target_prov.cost_model_revision}); "
                        "cost-dependent metrics are marked unavailable while structural metrics remain comparable."
                    )
                else:
                    reasons.append(
                        f"Cost-model revision differs "
                        f"({base_prov.cost_model_revision} -> {target_prov.cost_model_revision}); "
                        "cost-dependent complexity and unresolved inventories are qualified while "
                        "structural metrics remain comparable."
                    )

            # 4. Analyzer version
            if base_prov.analyzer_version != target_prov.analyzer_version:
                qualified = True
                affected.update(ALL_METRIC_GROUPS)
                reasons.append(
                    f"Analyzer version differs ({base_prov.analyzer_version} -> {target_prov.analyzer_version}); "
                    "analyzer heuristics or bugfixes may affect compared results."
                )

            # 5. Target Python syntax version
            if base_prov.target_python_syntax_version != target_prov.target_python_syntax_version:
                qualified = True
                affected.update(ALL_METRIC_GROUPS)
                reasons.append(
                    f"Target Python syntax version differs "
                    f"({base_prov.target_python_syntax_version} -> {target_prov.target_python_syntax_version}); "
                    "syntax parsing and version-specific semantics may affect compared results."
                )
            elif base_prov.target_python_syntax_explicit != target_prov.target_python_syntax_explicit:
                informational.append(
                    "Target Python syntax version matches "
                    f"({base_prov.target_python_syntax_version}), though explicitness differs "
                    f"({base_prov.target_python_syntax_explicit} vs {target_prov.target_python_syntax_explicit})."
                )

            # 6. Runtime Python version & implementation (informational when target syntax & analyzer match)
            # TODO(issue-214): Revisit runtime compatibility before introducing an explicit target
            # Python syntax selector, since SafeASTParser and FunctionIndex currently inspect the
            # active backend runtime AST/sys.version_info.
            if base_prov.backend_python_version != target_prov.backend_python_version:
                informational.append(
                    f"Backend Python runtime version differs "
                    f"({base_prov.backend_python_version} -> {target_prov.backend_python_version})."
                )
            if base_prov.backend_python_implementation != target_prov.backend_python_implementation:
                informational.append(
                    f"Backend Python implementation differs "
                    f"({base_prov.backend_python_implementation} -> {target_prov.backend_python_implementation})."
                )
            if base_prov.analyzer_build_id != target_prov.analyzer_build_id:
                informational.append(
                    f"Analyzer build ID differs "
                    f"({base_prov.analyzer_build_id or 'none'} -> {target_prov.analyzer_build_id or 'none'})."
                )

        if incompatible:
            status = "INCOMPATIBLE"
            effective_schema_compatible = False
            comparable_groups: List[MetricGroupName] = []
            affected_groups: List[MetricGroupName] = list(ALL_METRIC_GROUPS)
            unavailable_groups: List[MetricGroupName] = list(ALL_METRIC_GROUPS)
        elif legacy_qualified:
            status = "LEGACY_QUALIFIED"
            effective_schema_compatible = True
            comparable_groups = []
            affected_groups = list(ALL_METRIC_GROUPS)
            unavailable_groups = []
        elif qualified:
            status = "QUALIFIED"
            effective_schema_compatible = True
            comparable_groups = [g for g in ALL_METRIC_GROUPS if g not in affected]
            affected_groups = [g for g in ALL_METRIC_GROUPS if g in affected]
            unavailable_groups = [g for g in ALL_METRIC_GROUPS if g in unavailable]
        else:
            status = "COMPARABLE"
            effective_schema_compatible = True
            comparable_groups = list(ALL_METRIC_GROUPS)
            affected_groups = []
            unavailable_groups = []

        compat = ProvenanceCompatibility(
            status=status,
            fully_comparable=(status == "COMPARABLE"),
            base_provenance_present=base_present,
            target_provenance_present=target_present,
            reasons=reasons,
            informational_differences=informational,
            comparable_groups=comparable_groups,
            affected_groups=affected_groups,
            unavailable_groups=unavailable_groups,
        )
        return base_prov, target_prov, compat, effective_schema_compatible

    @classmethod
    def _diff_metric(
        cls,
        b_val: Optional[Any],
        t_val: Optional[Any],
        schema_compatible: bool = True,
    ) -> MetricDiff:
        if not schema_compatible:
            return MetricDiff(
                base_value=b_val,
                target_value=t_val,
                status="UNAVAILABLE",
                delta=None,
                percentage_change=None,
            )

        if b_val is None or t_val is None:
            return MetricDiff(
                base_value=b_val,
                target_value=t_val,
                status="UNAVAILABLE",
                delta=None,
                percentage_change=None,
            )

        # Both present: check numeric delta & percentage change
        if (
            isinstance(b_val, (int, float))
            and isinstance(t_val, (int, float))
            and not isinstance(b_val, bool)
            and not isinstance(t_val, bool)
        ):
            delta = round(float(t_val) - float(b_val), 4)
            pct: Optional[float] = None
            if float(b_val) == 0.0:
                pct = 0.0 if float(t_val) == 0.0 else None
            else:
                pct = round(((float(t_val) - float(b_val)) / abs(float(b_val))) * 100.0, 2)

            status = "IDENTICAL" if b_val == t_val else "CHANGED"
            return MetricDiff(
                base_value=b_val,
                target_value=t_val,
                status=status,
                delta=delta,
                percentage_change=pct,
            )

        status = "IDENTICAL" if b_val == t_val else "CHANGED"
        return MetricDiff(
            base_value=b_val,
            target_value=t_val,
            status=status,
            delta=None,
            percentage_change=None,
        )

    @classmethod
    def _compare_headline(
        cls,
        base_record: AnalysisResult,
        target_record: AnalysisResult,
        base_snap: Dict[str, Any],
        target_snap: Dict[str, Any],
        base_is_legacy: bool,
        target_is_legacy: bool,
        schema_compatible: bool,
    ) -> HeadlineDiff:
        base_hl = base_snap.get("headline", {})
        target_hl = target_snap.get("headline", {})

        b_time = base_hl.get("time_complexity") or base_record.time_complexity
        t_time = target_hl.get("time_complexity") or target_record.time_complexity

        b_tight = base_hl.get("tight_bound")
        t_tight = target_hl.get("tight_bound")

        b_space = base_hl.get("space_complexity") or base_record.space_complexity
        t_space = target_hl.get("space_complexity") or target_record.space_complexity

        # Auxiliary space
        b_aux = (base_snap.get("space_breakdown") or {}).get("auxiliary")
        t_aux = (target_snap.get("space_breakdown") or {}).get("auxiliary")

        b_conf = base_hl.get("confidence") or base_record.confidence
        t_conf = target_hl.get("confidence") or target_record.confidence

        b_status = base_hl.get("analysis_status") or ("LEGACY_RECORD" if base_is_legacy else "COMPLETE")
        t_status = target_hl.get("analysis_status") or ("LEGACY_RECORD" if target_is_legacy else "COMPLETE")

        b_complete = base_hl.get("analysis_complete")
        t_complete = target_hl.get("analysis_complete")

        # Recurrence relation
        b_rec = base_snap.get("recurrence")
        t_rec = target_snap.get("recurrence")
        b_expr = b_rec.get("expression") if b_rec and b_rec.get("present") else ("None" if b_rec is not None else None)
        t_expr = t_rec.get("expression") if t_rec and t_rec.get("present") else ("None" if t_rec is not None else None)

        return HeadlineDiff(
            time_complexity=cls._diff_metric(b_time, t_time, schema_compatible),
            tight_bound=cls._diff_metric(b_tight, t_tight, schema_compatible),
            space_complexity=cls._diff_metric(b_space, t_space, schema_compatible),
            auxiliary_space=cls._diff_metric(b_aux, t_aux, schema_compatible),
            confidence=cls._diff_metric(b_conf, t_conf, schema_compatible),
            analysis_status=cls._diff_metric(b_status, t_status, schema_compatible),
            analysis_complete=cls._diff_metric(b_complete, t_complete, schema_compatible),
            recurrence=cls._diff_metric(b_expr, t_expr, schema_compatible),
        )

    @classmethod
    def _compare_statistics(
        cls,
        base_record: AnalysisResult,
        target_record: AnalysisResult,
        base_snap: Dict[str, Any],
        target_snap: Dict[str, Any],
        schema_compatible: bool,
    ) -> Dict[str, MetricDiff]:
        base_stats = base_snap.get("statistics") or base_record.statistics or {}
        target_stats = target_snap.get("statistics") or target_record.statistics or {}

        keys = sorted(set(base_stats.keys()) | set(target_stats.keys()))
        diff_dict: Dict[str, MetricDiff] = {}
        for k in keys:
            if not schema_compatible:
                diff_dict[k] = MetricDiff(
                    base_value=base_stats.get(k),
                    target_value=target_stats.get(k),
                    status="UNAVAILABLE",
                    delta=None,
                    percentage_change=None,
                )
            elif k == "imported_modules":
                b_mods = base_stats.get(k)
                t_mods = target_stats.get(k)
                if b_mods is None or t_mods is None:
                    diff_dict[k] = MetricDiff(base_value=b_mods, target_value=t_mods, status="UNAVAILABLE", delta=None)
                else:
                    status = "IDENTICAL" if b_mods == t_mods else "CHANGED"
                    diff_dict[k] = MetricDiff(base_value=b_mods, target_value=t_mods, status=status, delta=None)
            else:
                diff_dict[k] = cls._diff_metric(base_stats.get(k), target_stats.get(k), schema_compatible)
        return diff_dict

    @staticmethod
    def _compare_patterns(
        base_record: AnalysisResult,
        target_record: AnalysisResult,
        base_snap: Dict[str, Any],
        target_snap: Dict[str, Any],
        schema_compatible: bool,
    ) -> Tuple[List[str], List[str], List[str]]:
        if not schema_compatible:
            return [], [], []

        base_p = base_snap.get("detected_patterns") or base_record.detected_patterns or []
        target_p = target_snap.get("detected_patterns") or target_record.detected_patterns or []
        base_counts = Counter(base_p)
        target_counts = Counter(target_p)

        patterns_added = []
        patterns_removed = []
        patterns_retained = []

        for pattern in dict.fromkeys(base_p + target_p):
            base_count = base_counts[pattern]
            target_count = target_counts[pattern]
            patterns_added.extend([pattern] * max(0, target_count - base_count))
            patterns_removed.extend([pattern] * max(0, base_count - target_count))
            patterns_retained.extend([pattern] * min(base_count, target_count))
        return patterns_added, patterns_removed, patterns_retained

    @staticmethod
    def _payload_fingerprint(value: Any) -> Any:
        """Canonical hashable fingerprint of a JSON-like payload.

        Two payloads that compare equal produce the same fingerprint, so
        exact occurrences can be indexed in a dict instead of matched by
        pairwise comparison. Numbers share one tag so 1, 1.0 and True --
        equal under ``==`` -- fingerprint alike; containers are tagged by
        type so a list never fingerprints as a tuple.
        """
        if isinstance(value, dict):
            return (
                "dict",
                tuple(
                    sorted(
                        (
                            (
                                ComparisonService._payload_fingerprint(k),
                                ComparisonService._payload_fingerprint(v),
                            )
                            for k, v in value.items()
                        ),
                        key=repr,
                    )
                ),
            )
        if isinstance(value, (list, tuple)):
            return (
                type(value).__name__,
                tuple(ComparisonService._payload_fingerprint(v) for v in value),
            )
        if isinstance(value, (set, frozenset)):
            return (
                type(value).__name__,
                frozenset(ComparisonService._payload_fingerprint(v) for v in value),
            )
        if isinstance(value, bool) or isinstance(value, (int, float)):
            return ("num", value)
        return (type(value).__name__, value)

    @staticmethod
    def _compare_unresolved_inventory(
        base_snap: Dict[str, Any],
        target_snap: Dict[str, Any],
        inventory_key: str,
        item_key_fn: Callable[[Dict[str, Any]], str],
        schema_compatible: bool,
    ) -> UnresolvedInventoryDiff:
        b_items = base_snap.get(inventory_key)
        t_items = target_snap.get(inventory_key)

        # Distinguish missing/malformed inventory from empty inventory.
        # A non-list inventory, or one containing non-dict entries, cannot be
        # compared occurrence-by-occurrence; report it as unavailable rather
        # than counting entries that the added/removed lists would drop.
        if (
            not schema_compatible
            or not isinstance(b_items, list)
            or not isinstance(t_items, list)
            or any(not isinstance(item, dict) for item in b_items)
            or any(not isinstance(item, dict) for item in t_items)
        ):
            return UnresolvedInventoryDiff(
                base_count=len(b_items) if isinstance(b_items, list) else None,
                target_count=len(t_items) if isinstance(t_items, list) else None,
                delta=None,
                status="UNAVAILABLE",
                added=[],
                removed=[],
                retained=[],
            )

        # Count-aware (multiset) comparison by the identity key: duplicate
        # occurrences sharing a key (e.g. two unresolved calls to the same
        # callee on one line) must each be preserved, otherwise the
        # added/removed/retained lists and the status derived from them
        # disagree with the occurrence counts and delta.
        b_by_key: Dict[str, List[int]] = defaultdict(list)
        for index, item in enumerate(b_items):
            b_by_key[item_key_fn(item)].append(index)
        t_by_key: Dict[str, List[int]] = defaultdict(list)
        for index, item in enumerate(t_items):
            t_by_key[item_key_fn(item)].append(index)

        matched_base: Set[int] = set()
        matched_target: Set[int] = set()
        for key, t_indices in t_by_key.items():
            b_indices = b_by_key.get(key, [])
            # Pair exact payloads first so that, when same-key occurrences
            # differ in details outside the key (col_offset, loop_depth,
            # reason), the occurrence left unmatched is the one that
            # actually appeared/disappeared. Index base occurrences by
            # canonical payload fingerprint, each mapped to a queue of
            # occurrence indices, so exact matching stays linear in the
            # group size instead of scanning every base occurrence for
            # every target occurrence (O(k^2) for k duplicates).
            base_queues: Dict[Any, Any] = defaultdict(deque)
            for b_index in b_indices:
                fingerprint = ComparisonService._payload_fingerprint(b_items[b_index])
                base_queues[fingerprint].append(b_index)
            for t_index in t_indices:
                fingerprint = ComparisonService._payload_fingerprint(t_items[t_index])
                queue = base_queues.get(fingerprint)
                if queue:
                    matched_base.add(queue.popleft())
                    matched_target.add(t_index)
            # Pair any remaining same-key occurrences in order; they are
            # retained under the existing key identity, showing the target
            # payload.
            remaining_base = [i for i in b_indices if i not in matched_base]
            remaining_target = [i for i in t_indices if i not in matched_target]
            for b_index, t_index in zip(remaining_base, remaining_target):
                matched_base.add(b_index)
                matched_target.add(t_index)

        added = [item for index, item in enumerate(t_items) if index not in matched_target]
        removed = [item for index, item in enumerate(b_items) if index not in matched_base]
        retained = [item for index, item in enumerate(t_items) if index in matched_target]

        delta = len(t_items) - len(b_items)
        status = "IDENTICAL" if len(added) == 0 and len(removed) == 0 else "CHANGED"

        return UnresolvedInventoryDiff(
            base_count=len(b_items),
            target_count=len(t_items),
            delta=delta,
            status=status,
            added=added,
            removed=removed,
            retained=retained,
        )

    @staticmethod
    def _exact_scope_key(s: Dict[str, Any]) -> str:
        """Deterministic exact key preserving scope type and complete canonical scope ID."""
        stype = s.get("scope_type", "function")
        sid = s.get("scope_id")
        if sid:
            return f"{stype}:{sid}"
        sname = s.get("name", "<anonymous>")
        slineno = s.get("lineno")
        return f"{stype}:{sname}@{slineno}"

    @staticmethod
    def _normalized_scope_key(s: Dict[str, Any]) -> str:
        """Derives a normalized logical identity by stripping only a terminal numeric line suffix (@\\d+$).

        Preserves the entire qualified parent hierarchy (e.g. ClassA.check vs ClassB.check)
        and scope_type.
        """
        stype = s.get("scope_type", "function")
        sid = s.get("scope_id")
        if sid:
            base_sid = re.sub(r"@\d+$", "", str(sid))
            return f"{stype}:{base_sid}"
        sname = s.get("name", "<anonymous>")
        return f"{stype}:{sname}"

    @classmethod
    def _create_matched_scope_diff(
        cls, b_s: Dict[str, Any], t_s: Dict[str, Any], schema_compatible: bool
    ) -> ScopeMetricDiff:
        b_cyc = b_s.get("cyclomatic", {}).get("cyclomatic_complexity")
        t_cyc = t_s.get("cyclomatic", {}).get("cyclomatic_complexity")

        b_vol = b_s.get("halstead", {}).get("volume")
        t_vol = t_s.get("halstead", {}).get("volume")

        b_eff = b_s.get("halstead", {}).get("effort")
        t_eff = t_s.get("halstead", {}).get("effort")

        b_depth = b_s.get("structural", {}).get("ast_depth")
        t_depth = t_s.get("structural", {}).get("ast_depth")

        b_nest = b_s.get("structural", {}).get("control_nesting_depth")
        t_nest = t_s.get("structural", {}).get("control_nesting_depth")

        cyc_diff = cls._diff_metric(b_cyc, t_cyc, schema_compatible)
        vol_diff = cls._diff_metric(b_vol, t_vol, schema_compatible)
        eff_diff = cls._diff_metric(b_eff, t_eff, schema_compatible)
        depth_diff = cls._diff_metric(b_depth, t_depth, schema_compatible)
        nest_diff = cls._diff_metric(b_nest, t_nest, schema_compatible)
        line_diff = cls._diff_metric(b_s.get("lineno"), t_s.get("lineno"), schema_compatible)

        has_changes = any(
            d.status == "CHANGED"
            for d in (cyc_diff, vol_diff, eff_diff, depth_diff, nest_diff, line_diff)
        )
        scope_status = "CHANGED" if has_changes else "IDENTICAL"

        return ScopeMetricDiff(
            canonical_id=t_s.get("scope_id") or b_s.get("scope_id", ""),
            scope_name=t_s.get("name") or b_s.get("name", "<anonymous>"),
            scope_type=t_s.get("scope_type") or b_s.get("scope_type", "function"),
            status=scope_status,
            line_number=line_diff,
            cyclomatic_complexity=cyc_diff,
            halstead_volume=vol_diff,
            halstead_effort=eff_diff,
            ast_depth=depth_diff,
            control_nesting_depth=nest_diff,
        )

    @classmethod
    def _create_removed_scope_diff(
        cls, b_s: Dict[str, Any], schema_compatible: bool
    ) -> ScopeMetricDiff:
        b_cyc = b_s.get("cyclomatic", {}).get("cyclomatic_complexity")
        b_vol = b_s.get("halstead", {}).get("volume")
        b_eff = b_s.get("halstead", {}).get("effort")
        b_depth = b_s.get("structural", {}).get("ast_depth")
        b_nest = b_s.get("structural", {}).get("control_nesting_depth")

        return ScopeMetricDiff(
            canonical_id=b_s.get("scope_id", ""),
            scope_name=b_s.get("name", "<anonymous>"),
            scope_type=b_s.get("scope_type", "function"),
            status="REMOVED",
            line_number=cls._diff_metric(b_s.get("lineno"), None, schema_compatible),
            cyclomatic_complexity=cls._diff_metric(b_cyc, None, schema_compatible),
            halstead_volume=cls._diff_metric(b_vol, None, schema_compatible),
            halstead_effort=cls._diff_metric(b_eff, None, schema_compatible),
            ast_depth=cls._diff_metric(b_depth, None, schema_compatible),
            control_nesting_depth=cls._diff_metric(b_nest, None, schema_compatible),
        )

    @classmethod
    def _create_added_scope_diff(
        cls, t_s: Dict[str, Any], schema_compatible: bool
    ) -> ScopeMetricDiff:
        t_cyc = t_s.get("cyclomatic", {}).get("cyclomatic_complexity")
        t_vol = t_s.get("halstead", {}).get("volume")
        t_eff = t_s.get("halstead", {}).get("effort")
        t_depth = t_s.get("structural", {}).get("ast_depth")
        t_nest = t_s.get("structural", {}).get("control_nesting_depth")

        return ScopeMetricDiff(
            canonical_id=t_s.get("scope_id", ""),
            scope_name=t_s.get("name", "<anonymous>"),
            scope_type=t_s.get("scope_type", "function"),
            status="ADDED",
            line_number=cls._diff_metric(None, t_s.get("lineno"), schema_compatible),
            cyclomatic_complexity=cls._diff_metric(None, t_cyc, schema_compatible),
            halstead_volume=cls._diff_metric(None, t_vol, schema_compatible),
            halstead_effort=cls._diff_metric(None, t_eff, schema_compatible),
            ast_depth=cls._diff_metric(None, t_depth, schema_compatible),
            control_nesting_depth=cls._diff_metric(None, t_nest, schema_compatible),
        )

    @classmethod
    def _create_unavailable_scope_diff(
        cls, s: Dict[str, Any], is_target: bool
    ) -> ScopeMetricDiff:
        cyc_val = s.get("cyclomatic", {}).get("cyclomatic_complexity")
        vol_val = s.get("halstead", {}).get("volume")
        eff_val = s.get("halstead", {}).get("effort")
        depth_val = s.get("structural", {}).get("ast_depth")
        nest_val = s.get("structural", {}).get("control_nesting_depth")
        line_val = s.get("lineno")

        b_line, t_line = (None, line_val) if is_target else (line_val, None)
        b_cyc, t_cyc = (None, cyc_val) if is_target else (cyc_val, None)
        b_vol, t_vol = (None, vol_val) if is_target else (vol_val, None)
        b_eff, t_eff = (None, eff_val) if is_target else (eff_val, None)
        b_depth, t_depth = (None, depth_val) if is_target else (depth_val, None)
        b_nest, t_nest = (None, nest_val) if is_target else (nest_val, None)

        return ScopeMetricDiff(
            canonical_id=s.get("scope_id", ""),
            scope_name=s.get("name", "<anonymous>"),
            scope_type=s.get("scope_type", "function"),
            status="UNAVAILABLE",
            line_number=MetricDiff(base_value=b_line, target_value=t_line, status="UNAVAILABLE"),
            cyclomatic_complexity=MetricDiff(base_value=b_cyc, target_value=t_cyc, status="UNAVAILABLE"),
            halstead_volume=MetricDiff(base_value=b_vol, target_value=t_vol, status="UNAVAILABLE"),
            halstead_effort=MetricDiff(base_value=b_eff, target_value=t_eff, status="UNAVAILABLE"),
            ast_depth=MetricDiff(base_value=b_depth, target_value=t_depth, status="UNAVAILABLE"),
            control_nesting_depth=MetricDiff(base_value=b_nest, target_value=t_nest, status="UNAVAILABLE"),
        )

    @classmethod
    def _compare_scopes(
        cls, base_snap: Dict[str, Any], target_snap: Dict[str, Any], schema_compatible: bool
    ) -> List[ScopeMetricDiff]:
        base_scopes: Optional[List[Dict[str, Any]]] = base_snap.get("scope_metrics")
        target_scopes: Optional[List[Dict[str, Any]]] = target_snap.get("scope_metrics")

        if base_scopes is None and target_scopes is None:
            return []

        # If schemas are incompatible or either side is missing its inventory, do NOT report false ADDED/REMOVED
        if not schema_compatible or base_scopes is None or target_scopes is None:
            active_scopes = target_scopes if target_scopes is not None else (base_scopes or [])
            unavailable_diffs: List[ScopeMetricDiff] = []
            for s in active_scopes:
                unavailable_diffs.append(
                    ScopeMetricDiff(
                        canonical_id=s.get("scope_id", ""),
                        scope_name=s.get("name", "<anonymous>"),
                        scope_type=s.get("scope_type", "function"),
                        status="UNAVAILABLE",
                        line_number=cls._diff_metric(None, s.get("lineno"), schema_compatible=False),
                        cyclomatic_complexity=cls._diff_metric(None, None, schema_compatible=False),
                        halstead_volume=cls._diff_metric(None, None, schema_compatible=False),
                        halstead_effort=cls._diff_metric(None, None, schema_compatible=False),
                        ast_depth=cls._diff_metric(None, None, schema_compatible=False),
                        control_nesting_depth=cls._diff_metric(None, None, schema_compatible=False),
                    )
                )
            return unavailable_diffs

        # Priority 1: Exact canonical identity matching (one-to-one)
        base_exact_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for s in base_scopes:
            base_exact_groups[cls._exact_scope_key(s)].append(s)

        target_exact_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for s in target_scopes:
            target_exact_groups[cls._exact_scope_key(s)].append(s)

        all_exact_keys = sorted(set(base_exact_groups.keys()) | set(target_exact_groups.keys()))
        diff_list: List[ScopeMetricDiff] = []
        unmatched_base: List[Dict[str, Any]] = []
        unmatched_target: List[Dict[str, Any]] = []

        for ek in all_exact_keys:
            b_list = base_exact_groups.get(ek, [])
            t_list = target_exact_groups.get(ek, [])

            if len(b_list) == 1 and len(t_list) == 1:
                diff_list.append(cls._create_matched_scope_diff(b_list[0], t_list[0], schema_compatible))
            else:
                unmatched_base.extend(b_list)
                unmatched_target.extend(t_list)

        # Priority 2: Safe line-number-independent matching on unmatched scopes
        base_norm_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for s in unmatched_base:
            base_norm_groups[cls._normalized_scope_key(s)].append(s)

        target_norm_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for s in unmatched_target:
            target_norm_groups[cls._normalized_scope_key(s)].append(s)

        all_norm_keys = sorted(set(base_norm_groups.keys()) | set(target_norm_groups.keys()))

        for nk in all_norm_keys:
            b_candidates = base_norm_groups.get(nk, [])
            t_candidates = target_norm_groups.get(nk, [])

            if len(b_candidates) == 1 and len(t_candidates) == 1:
                # Unambiguous line-shifted match
                diff_list.append(cls._create_matched_scope_diff(b_candidates[0], t_candidates[0], schema_compatible))
            elif len(b_candidates) > 0 and len(t_candidates) == 0:
                # Genuine removals
                for b_s in b_candidates:
                    diff_list.append(cls._create_removed_scope_diff(b_s, schema_compatible))
            elif len(b_candidates) == 0 and len(t_candidates) > 0:
                # Genuine additions
                for t_s in t_candidates:
                    diff_list.append(cls._create_added_scope_diff(t_s, schema_compatible))
            else:
                # Ambiguous duplicate candidates (candidates on both sides, but not 1-to-1)
                for b_s in b_candidates:
                    diff_list.append(cls._create_unavailable_scope_diff(b_s, is_target=False))
                for t_s in t_candidates:
                    diff_list.append(cls._create_unavailable_scope_diff(t_s, is_target=True))

        diff_list.sort(key=lambda d: d.canonical_id)
        return diff_list

    @classmethod
    def _compare_project_metrics(
        cls, base_snap: Dict[str, Any], target_snap: Dict[str, Any], schema_compatible: bool
    ) -> Optional[Dict[str, MetricDiff]]:
        base_pm = base_snap.get("project_metrics")
        target_pm = target_snap.get("project_metrics")

        if base_pm is None and target_pm is None:
            return None

        b_dict = base_pm if isinstance(base_pm, dict) else {}
        t_dict = target_pm if isinstance(target_pm, dict) else {}

        metric_fields = [
            "total_scopes",
            "procedural_scopes",
            "average_cyclomatic_complexity",
            "average_halstead_volume",
            "average_halstead_effort",
            "average_ast_depth",
            "average_control_nesting_depth",
        ]

        pm_diffs: Dict[str, MetricDiff] = {}
        for f in metric_fields:
            if not schema_compatible or base_pm is None or target_pm is None:
                pm_diffs[f] = MetricDiff(
                    base_value=b_dict.get(f),
                    target_value=t_dict.get(f),
                    status="UNAVAILABLE",
                    delta=None,
                    percentage_change=None,
                )
            else:
                pm_diffs[f] = cls._diff_metric(b_dict.get(f), t_dict.get(f), schema_compatible)
        return pm_diffs
