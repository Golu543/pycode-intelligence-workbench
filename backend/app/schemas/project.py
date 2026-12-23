from typing import Optional, List, Dict, Any, Literal
from datetime import datetime
from pydantic import BaseModel, Field

from app.schemas.provenance import AnalysisProvenance


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None


class ProjectResponse(BaseModel):
    id: str
    name: str
    description: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class HistoryItemResponse(BaseModel):
    id: str
    submission_id: str
    title: str
    code_snippet: str
    time_complexity: str
    space_complexity: str
    confidence: str
    created_at: datetime

    model_config = {"from_attributes": True}


class HistoryPageResponse(BaseModel):
    items: List[HistoryItemResponse]
    next_cursor: Optional[str] = None


class HistoryDetailResponse(BaseModel):
    id: str
    submission_id: str
    title: str
    code: str
    time_complexity: str
    space_complexity: str
    confidence: str
    complexity_reasoning: str
    statistics: Dict[str, Any]
    structure: Dict[str, Any]
    graph_data: Dict[str, Any]
    detected_patterns: List[str]
    optimization_suggestions: List[str]
    comparison_snapshot: Optional[Dict[str, Any]] = None
    provenance: Optional[AnalysisProvenance] = None
    analysis_snapshot: Optional[Dict[str, Any]] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class MetricDiff(BaseModel):
    base_value: Optional[Any] = None
    target_value: Optional[Any] = None
    status: str = "IDENTICAL"  # IDENTICAL, CHANGED, UNAVAILABLE
    delta: Optional[float] = None
    percentage_change: Optional[float] = None


class HeadlineDiff(BaseModel):
    time_complexity: MetricDiff
    tight_bound: MetricDiff
    space_complexity: MetricDiff
    auxiliary_space: Optional[MetricDiff] = None
    confidence: MetricDiff
    analysis_status: MetricDiff
    analysis_complete: MetricDiff
    recurrence: Optional[MetricDiff] = None


class ScopeMetricDiff(BaseModel):
    canonical_id: str
    scope_name: str
    scope_type: str
    status: str  # IDENTICAL, CHANGED, ADDED, REMOVED, UNAVAILABLE
    line_number: MetricDiff
    cyclomatic_complexity: MetricDiff
    halstead_volume: MetricDiff
    halstead_effort: MetricDiff
    ast_depth: MetricDiff
    control_nesting_depth: MetricDiff


class UnresolvedInventoryDiff(BaseModel):
    base_count: Optional[int] = None
    target_count: Optional[int] = None
    delta: Optional[int] = None
    status: str = "IDENTICAL"  # IDENTICAL, CHANGED, UNAVAILABLE
    added: List[Dict[str, Any]] = Field(default_factory=list)
    removed: List[Dict[str, Any]] = Field(default_factory=list)
    retained: List[Dict[str, Any]] = Field(default_factory=list)


class HistoryCompareRequest(BaseModel):
    base_submission_id: str = Field(..., description="ID of the baseline code submission")
    target_submission_id: str = Field(..., description="ID of the target code submission to compare against baseline")


ProvenanceCompatibilityStatus = Literal[
    "COMPARABLE",
    "QUALIFIED",
    "LEGACY_QUALIFIED",
    "INCOMPATIBLE",
]

MetricGroupName = Literal[
    "headline_complexity",
    "unresolved_inventory",
    "code_statistics",
    "scope_metrics",
    "project_metrics",
]


class ProvenanceCompatibility(BaseModel):
    status: ProvenanceCompatibilityStatus
    fully_comparable: bool
    base_provenance_present: bool
    target_provenance_present: bool
    reasons: List[str] = Field(default_factory=list)
    informational_differences: List[str] = Field(default_factory=list)
    comparable_groups: List[MetricGroupName] = Field(default_factory=list)
    affected_groups: List[MetricGroupName] = Field(default_factory=list)
    unavailable_groups: List[MetricGroupName] = Field(default_factory=list)


class HistoryComparisonResponse(BaseModel):
    base_id: str
    base_title: str
    base_created_at: datetime
    base_schema_version: Optional[str] = None
    base_is_legacy: bool = False
    base_provenance: Optional[AnalysisProvenance] = None

    target_id: str
    target_title: str
    target_created_at: datetime
    target_schema_version: Optional[str] = None
    target_is_legacy: bool = False
    target_provenance: Optional[AnalysisProvenance] = None

    schema_compatible: bool = True
    provenance_compatibility: ProvenanceCompatibility
    headline: HeadlineDiff
    statistics: Dict[str, MetricDiff]
    patterns_added: List[str] = Field(default_factory=list)
    patterns_removed: List[str] = Field(default_factory=list)
    patterns_retained: List[str] = Field(default_factory=list)
    unresolved_costs_diff: UnresolvedInventoryDiff = Field(default_factory=UnresolvedInventoryDiff)
    unresolved_calls_diff: UnresolvedInventoryDiff = Field(default_factory=UnresolvedInventoryDiff)
    scope_metrics: List[ScopeMetricDiff] = Field(default_factory=list)
    project_metrics: Optional[Dict[str, MetricDiff]] = None
    disclaimer: str = (
        "Static analysis comparison. Illustrated metrics represent mathematical and structural "
        "code properties, not runtime benchmark performance or execution speed."
    )

class HistoryTrendsRequest(BaseModel):
    submission_ids: List[str] = Field(
        ...,
        min_length=2,
        max_length=20,
        description="Ordered analysis submission IDs to include in the trend.",
    )


class HistoryTrendRun(BaseModel):
    submission_id: str
    title: str
    created_at: datetime
    schema_version: Optional[str] = None
    is_legacy: bool = False
    analysis_status: Optional[str] = None
    time_complexity: Optional[str] = None
    space_complexity: Optional[str] = None
    confidence: Optional[str] = None
    compatibility_status: str
    compatibility_reasons: List[str] = Field(default_factory=list)


class HistoryTrendPoint(BaseModel):
    submission_id: str
    created_at: datetime
    value: Optional[float] = None
    category_value: Optional[str] = None
    status: Literal["AVAILABLE", "UNAVAILABLE"]
    reason: Optional[str] = None


class HistoryTrendSeries(BaseModel):
    metric: str
    label: str
    metric_group: MetricGroupName
    unit: Optional[str] = None
    points: List[HistoryTrendPoint] = Field(default_factory=list)


class HistoryTrendsResponse(BaseModel):
    runs: List[HistoryTrendRun] = Field(default_factory=list)
    series: List[HistoryTrendSeries] = Field(default_factory=list)
    disclaimer: str = (
        "Trends represent static-analysis metrics across saved runs. "
        "They do not represent runtime benchmark performance."
    )

class ProjectUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=255)
    description: Optional[str] = None
