from typing import Any, Dict, List, Optional, Tuple

from app.models.models import AnalysisResult
from app.schemas.project import (
    HistoryTrendPoint,
    HistoryTrendRun,
    HistoryTrendSeries,
    HistoryTrendsResponse,
)
from app.services.comparison_service import ComparisonService


class HistoryTrendsService:
    """Build ordered, compatibility-aware trends from persisted analysis snapshots."""

    STATISTIC_LABELS = {
        "function_count": "Function count",
        "loop_count": "Loop count",
        "for_loop_count": "For-loop count",
        "while_loop_count": "While-loop count",
        "conditional_count": "Conditional count",
        "max_nesting_depth": "Maximum nesting depth",
        "recursion_count": "Recursion count",
        "operation_count": "Operation count",
        "comprehension_count": "Comprehension count",
    }

    PROJECT_LABELS = {
        "total_scopes": "Total scopes",
        "procedural_scopes": "Procedural scopes",
        "average_cyclomatic_complexity": "Average cyclomatic complexity",
        "average_halstead_volume": "Average Halstead volume",
        "average_halstead_effort": "Average Halstead effort",
        "average_ast_depth": "Average AST depth",
        "average_control_nesting_depth": "Average control nesting depth",
    }

    SCOPE_METRICS = {
        "cyclomatic_complexity": ("Cyclomatic complexity", "cyclomatic", "cyclomatic_complexity"),
        "halstead_volume": ("Halstead volume", "halstead", "volume"),
        "halstead_effort": ("Halstead effort", "halstead", "effort"),
        "ast_depth": ("AST depth", "structural", "ast_depth"),
        "control_nesting_depth": (
            "Control nesting depth",
            "structural",
            "control_nesting_depth",
        ),
    }

    @staticmethod
    def _numeric(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    @staticmethod
    def _snapshot(record: AnalysisResult) -> Dict[str, Any]:
        snapshot = record.comparison_snapshot
        return snapshot if isinstance(snapshot, dict) else {}

    @classmethod
    def _extract_metrics(
        cls, record: AnalysisResult
    ) -> Dict[str, Tuple[str, str, Optional[str], Optional[float], Optional[str]]]:
        snapshot = cls._snapshot(record)
        metrics: Dict[
            str, Tuple[str, str, Optional[str], Optional[float], Optional[str]]
        ] = {}

        # Big-O complexity is categorical data, not a numeric measurement.
        metrics["headline.time_complexity"] = (
            "Time complexity",
            "headline_complexity",
            None,
            None,
            None,
        )
        metrics["headline.space_complexity"] = (
            "Space complexity",
            "headline_complexity",
            None,
            None,
            None,
        )

        stats = snapshot.get("statistics")
        if not isinstance(stats, dict):
            stats = record.statistics if isinstance(record.statistics, dict) else {}

        for key, label in cls.STATISTIC_LABELS.items():
            if key not in stats:
                continue
            value = stats[key]
            metrics[f"statistics.{key}"] = (
                label,
                "code_statistics",
                "count",
                float(value) if cls._numeric(value) else None,
                None if cls._numeric(value) else "Metric value is not numeric.",
            )

        project = snapshot.get("project_metrics")
        if isinstance(project, dict):
            for key, label in cls.PROJECT_LABELS.items():
                if key not in project:
                    continue
                value = project[key]
                metrics[f"project_metrics.{key}"] = (
                    label,
                    "project_metrics",
                    None,
                    float(value) if cls._numeric(value) else None,
                    None if cls._numeric(value) else "Metric value is not numeric.",
                )

        for inventory_key, label in (
            ("unresolved_costs", "Unresolved cost count"),
            ("unresolved_calls", "Unresolved call count"),
        ):
            if inventory_key not in snapshot:
                continue
            inventory = snapshot[inventory_key]
            if not isinstance(inventory, list):
                metrics[f"{inventory_key}.count"] = (
                    label,
                    "unresolved_inventory",
                    "count",
                    None,
                    "Inventory data is malformed.",
                )
            else:
                metrics[f"{inventory_key}.count"] = (
                    label,
                    "unresolved_inventory",
                    "count",
                    float(len(inventory)),
                    None,
                )

        scopes = snapshot.get("scope_metrics")
        if isinstance(scopes, list):
            grouped: Dict[str, List[Dict[str, Any]]] = {}
            for scope in scopes:
                if not isinstance(scope, dict):
                    continue
                canonical_id = ComparisonService._normalized_scope_key(scope)
                grouped.setdefault(canonical_id, []).append(scope)

            for canonical_id, matches in grouped.items():
                for metric_key, (label, section, field) in cls.SCOPE_METRICS.items():
                    series_key = f"scope.{canonical_id}.{metric_key}"
                    if len(matches) != 1:
                        metrics[series_key] = (
                            f"{canonical_id} — {label}",
                            "scope_metrics",
                            None,
                            None,
                            "Ambiguous canonical scope identity; duplicate scopes were found.",
                        )
                        continue

                    section_data = matches[0].get(section)
                    value = (
                        section_data.get(field)
                        if isinstance(section_data, dict)
                        else None
                    )
                    metrics[series_key] = (
                        f"{canonical_id} — {label}",
                        "scope_metrics",
                        None,
                        float(value) if cls._numeric(value) else None,
                        None if cls._numeric(value) else "Metric is missing or unsupported.",
                    )

        return metrics

    @classmethod
    def build(cls, records: List[AnalysisResult]) -> HistoryTrendsResponse:
        if len(records) < 2:
            raise ValueError("At least two analysis runs are required.")

        run_metrics = [cls._extract_metrics(record) for record in records]
        run_compatibility: List[Dict[str, Any]] = []

        for index, record in enumerate(records):
            if index == 0:
                run_compatibility.append({
                    "status": "BASELINE",
                    "reasons": [],
                    "unavailable_groups": [],
                    "schema_compatible": True,
                })
                continue

            comparison = ComparisonService.compare_records(
                records[index - 1], record
            )
            compatibility = comparison.provenance_compatibility
            run_compatibility.append({
                "status": compatibility.status,
                "reasons": compatibility.reasons,
                "unavailable_groups": compatibility.unavailable_groups,
                "schema_compatible": getattr(comparison, "schema_compatible", True),
            })

        runs: List[HistoryTrendRun] = []
        for index, record in enumerate(records):
            snapshot = cls._snapshot(record)
            headline = snapshot.get("headline")
            headline = headline if isinstance(headline, dict) else {}

            compatibility = run_compatibility[index]
            runs.append(
                HistoryTrendRun(
                    submission_id=record.submission_id,
                    title=record.submission.title if record.submission else "Untitled",
                    created_at=record.created_at,
                    schema_version=snapshot.get("schema_version"),
                    is_legacy=record.comparison_snapshot is None,
                    analysis_status=headline.get("analysis_status"),
                    time_complexity=record.time_complexity,
                    space_complexity=record.space_complexity,
                    confidence=record.confidence,
                    compatibility_status=compatibility["status"],
                    compatibility_reasons=compatibility["reasons"],
                )
            )

        all_keys = sorted({
            key
            for metrics in run_metrics
            for key in metrics
        })

        series: List[HistoryTrendSeries] = []

        for key in all_keys:
            metadata = next(
                metrics[key]
                for metrics in run_metrics
                if key in metrics
            )
            label, metric_group, unit, _, _ = metadata
            points: List[HistoryTrendPoint] = []

            for index, record in enumerate(records):
                metric = run_metrics[index].get(key)
                compatibility = run_compatibility[index]
                unavailable_groups = compatibility["unavailable_groups"]

                if (
                    metric_group in unavailable_groups
                    or (
                        metric_group == "headline_complexity"
                        and not compatibility["schema_compatible"]
                    )
                ):
                    points.append(
                        HistoryTrendPoint(
                            submission_id=record.submission_id,
                            created_at=record.created_at,
                            value=None,
                            status="UNAVAILABLE",
                            reason="Metric group is incompatible with the preceding run.",
                        )
                    )
                    continue

                if metric is None:
                    points.append(
                        HistoryTrendPoint(
                            submission_id=record.submission_id,
                            created_at=record.created_at,
                            value=None,
                            status="UNAVAILABLE",
                            reason="Metric was not present in this analysis run.",
                        )
                    )
                    continue

                _, _, _, value, reason = metric

                if key in (
                    "headline.time_complexity",
                    "headline.space_complexity",
                ):
                    snapshot = cls._snapshot(record)
                    headline = snapshot.get("headline")
                    headline = headline if isinstance(headline, dict) else {}

                    attribute = (
                        "time_complexity"
                        if key == "headline.time_complexity"
                        else "space_complexity"
                    )
                    category_value = headline.get(attribute)
                    if not isinstance(category_value, str) or not category_value.strip():
                        category_value = getattr(record, attribute, None)

                    if (
                        not isinstance(category_value, str)
                        or not category_value.strip()
                    ):
                        points.append(
                            HistoryTrendPoint(
                                submission_id=record.submission_id,
                                created_at=record.created_at,
                                value=None,
                                category_value=None,
                                status="UNAVAILABLE",
                                reason="Complexity value is missing.",
                            )
                        )
                    else:
                        points.append(
                            HistoryTrendPoint(
                                submission_id=record.submission_id,
                                created_at=record.created_at,
                                value=None,
                                category_value=category_value.strip(),
                                status="AVAILABLE",
                                reason=None,
                            )
                        )
                    continue

                if value is None:
                    points.append(
                        HistoryTrendPoint(
                            submission_id=record.submission_id,
                            created_at=record.created_at,
                            value=None,
                            status="UNAVAILABLE",
                            reason=reason or "Metric value is unavailable.",
                        )
                    )
                    continue

                points.append(
                    HistoryTrendPoint(
                        submission_id=record.submission_id,
                        created_at=record.created_at,
                        value=value,
                        status="AVAILABLE",
                        reason=None,
                    )
                )

            series.append(
                HistoryTrendSeries(
                    metric=key,
                    label=label,
                    metric_group=metric_group,
                    unit=unit,
                    points=points,
                )
            )

        return HistoryTrendsResponse(runs=runs, series=series)
