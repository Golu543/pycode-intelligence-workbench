import type {
  AnalyzeResponse,
  CodeStatistics,
  CostEvidence,
  CodeStructureData,
  CodeStructureEdge,
  CodeStructureNode,
  CorrelationDimension,
  ProjectCorrelationReport,
  ProjectMetricsSummary,
  RecurrenceInfo,
  ScopeCyclomaticMetrics,
  ScopeHalsteadMetrics,
  ScopeStructuralMetrics,
  SpaceBreakdown,
  SyntaxErrorInfo,
  TheoreticalGraphData,
  UnifiedScopeMetrics,
  UnresolvedCostInfo,
} from "@/types/analysis";

/**
 * Version of the JSON report export format defined by this module.
 * This is the version of the exported file itself; the analysis payload
 * inside it carries its own analysis_schema_version from the backend
 * ("1.1" for current responses, null for legacy records).
 */
export const REPORT_VERSION = "1.0";

/** A contract type with every field present and never undefined. */
type NullNormalized<T> = {
  [K in keyof T]-?: Exclude<T[K], undefined> | null;
};

export type SnapshotRecurrence = NullNormalized<RecurrenceInfo>;
export type SnapshotUnresolvedCost = NullNormalized<UnresolvedCostInfo>;
export type SnapshotCostEvidence = NullNormalized<CostEvidence>;
export type SnapshotCyclomatic = NullNormalized<ScopeCyclomaticMetrics>;
export type SnapshotStructural = NullNormalized<ScopeStructuralMetrics>;
export type SnapshotHalstead = NullNormalized<ScopeHalsteadMetrics>;
export type SnapshotCorrelationDimension = NullNormalized<CorrelationDimension>;
export type SnapshotSyntaxError = NullNormalized<SyntaxErrorInfo>;
export type SnapshotSpaceBreakdown = NullNormalized<SpaceBreakdown>;
export type SnapshotStatistics = NullNormalized<CodeStatistics>;
export type SnapshotGraph = NullNormalized<TheoreticalGraphData>;

export interface SnapshotScopeMetrics {
  scope_id: string | null;
  name: string | null;
  scope_type: UnifiedScopeMetrics["scope_type"] | null;
  lineno: number | null;
  end_lineno: number | null;
  cyclomatic: SnapshotCyclomatic | null;
  structural: SnapshotStructural | null;
  halstead: SnapshotHalstead | null;
}

export interface SnapshotCorrelationReport {
  eligible_scope_count: number | null;
  dimensions: Record<string, SnapshotCorrelationDimension> | null;
  disclaimer: string | null;
}

export interface SnapshotProjectMetrics {
  total_scopes: number | null;
  procedural_scopes: number | null;
  module_scopes: number | null;
  class_scopes: number | null;
  average_statement_count: number | null;
  average_ast_depth: number | null;
  average_control_nesting_depth: number | null;
  average_cyclomatic_complexity: number | null;
  cyclomatic_evaluated_scopes: number | null;
  average_halstead_volume: number | null;
  average_halstead_effort: number | null;
  halstead_volume_evaluated_scopes: number | null;
  halstead_effort_evaluated_scopes: number | null;
  partial_coverage_volume_scopes: number | null;
  average_partial_halstead_volume: number | null;
  partial_coverage_effort_scopes: number | null;
  average_partial_halstead_effort: number | null;
  unclassified_syntax_scopes: number | null;
  correlation: SnapshotCorrelationReport | null;
}

export interface SnapshotStructure {
  nodes: Array<NullNormalized<CodeStructureNode>> | null;
  edges: Array<NullNormalized<CodeStructureEdge>> | null;
}

/**
 * The analysis payload of the export, with every typed field present
 * and never undefined. Fields the response omits (partial, unsupported,
 * or legacy payloads) are null at any depth of the typed shapes,
 * because JSON.stringify drops undefined keys while preserving null.
 * Numbers, arrays, and diagnostics pass through untouched: nothing is
 * rounded and a missing value is never turned into zero. Opaque record
 * payloads (functions, loops, recursion, call_graph, growth points,
 * operator/operand inventories) are preserved verbatim.
 */
export interface SnapshotAnalysis {
  success: boolean | null;
  time_complexity: string | null;
  tight_bound: string | null;
  space_complexity: string | null;
  space_breakdown: SnapshotSpaceBreakdown | null;
  confidence: AnalyzeResponse["confidence"] | null;
  confidence_reasons: string[] | null;
  complexity_reasoning: string | null;
  recurrence: SnapshotRecurrence | null;
  statistics: SnapshotStatistics | null;
  detected_patterns: string[] | null;
  optimization_suggestions: string[] | null;
  structure: SnapshotStructure | null;
  graph: SnapshotGraph | null;
  functions: Record<string, unknown>[] | null;
  loops: Record<string, unknown>[] | null;
  recursion: Record<string, unknown> | null;
  analysis_scope: AnalyzeResponse["analysis_scope"] | null;
  analysis_target: string | null;
  function_analyses: Record<string, unknown>[] | null;
  call_graph_complete: boolean | null;
  cost_model_complete: boolean | null;
  analysis_complete: boolean | null;
  analysis_status: AnalyzeResponse["analysis_status"] | null;
  analysis_schema_version: string | null;
  known_time_complexity: string | null;
  known_space_complexity: string | null;
  unresolved_costs: SnapshotUnresolvedCost[] | null;
  cost_evidence: SnapshotCostEvidence[] | null;
  cost_evidence_schema_version: string | null;
  cost_evidence_truncated: boolean | null;
  unresolved_calls: AnalyzeResponse["unresolved_calls"] | null;
  unsupported_patterns: string[] | null;
  limitations: string[] | null;
  call_graph: Record<string, unknown> | null;
  error: SnapshotSyntaxError | null;
  submission_id: string | null;
  persistence_status: AnalyzeResponse["persistence_status"] | null;
  persistence_warning: string | null;
  scope_metrics: SnapshotScopeMetrics[] | null;
  project_metrics: SnapshotProjectMetrics | null;
}

/**
 * The versioned JSON export of one complete analysis snapshot.
 * `source` and `analysis` are always the pair from a single analysis:
 * callers must pass the source that was actually analyzed together with
 * the response it produced, never a later-edited source. `generated_at`
 * is captured once when the analysis completes, so repeated exports of
 * the same snapshot are byte-identical.
 */
export interface AnalysisSnapshot {
  report_version: string;
  generated_at: string;
  source: {
    included: boolean;
    code?: string;
  };
  field_presence: string[];
  analysis: SnapshotAnalysis;
}

export interface SerializeSnapshotInput {
  source: string;
  includeSource: boolean;
  analysis: AnalyzeResponse;
  generatedAt: string;
  fieldPresence?: string[];
}

function normalizeRecurrence(value: RecurrenceInfo | null | undefined): SnapshotRecurrence | null {
  if (value === null || value === undefined) return null;
  return {
    present: value.present ?? null,
    expression: value.expression ?? null,
    is_solved: value.is_solved ?? null,
    branching_factor: value.branching_factor ?? null,
    total_call_sites: value.total_call_sites ?? null,
    derivation_steps: value.derivation_steps ?? null,
  };
}

function normalizeUnresolvedCost(value: UnresolvedCostInfo): SnapshotUnresolvedCost {
  return {
    operation: value.operation ?? null,
    line: value.line ?? null,
    context: value.context ?? null,
    loop_depth: value.loop_depth ?? null,
    reason: value.reason ?? null,
  };
}

function normalizeCostEvidence(value: CostEvidence): SnapshotCostEvidence {
  return {
    evidence_id: value.evidence_id,
    scope_id: value.scope_id,
    scope_name: value.scope_name,
    operation: value.operation,
    operation_kind: value.operation_kind,
    source_kind: value.source_kind,
    line: value.line ?? null,
    column: value.column ?? null,
    target: value.target ?? null,
    receiver_evidence: value.receiver_evidence ?? null,
    arguments: value.arguments ?? null,
    operation_bound: value.operation_bound,
    loop_depth: value.loop_depth,
    loop_multiplier: value.loop_multiplier ?? null,
    enclosing_loop_id: value.enclosing_loop_id ?? null,
    composition: value.composition,
    assumptions: value.assumptions ?? null,
    limitations: value.limitations ?? null,
    confidence: value.confidence,
  };
}
function normalizeCyclomatic(value: ScopeCyclomaticMetrics | null | undefined): SnapshotCyclomatic | null {
  if (value === null || value === undefined) return null;
  return {
    cyclomatic_status: value.cyclomatic_status ?? null,
    cyclomatic_complexity: value.cyclomatic_complexity ?? null,
    graph_cyclomatic: value.graph_cyclomatic ?? null,
    decision_cyclomatic: value.decision_cyclomatic ?? null,
    cyclomatic_discrepancy: value.cyclomatic_discrepancy ?? null,
    risk_rank: value.risk_rank ?? null,
    is_provisional: value.is_provisional ?? null,
    total_nodes: value.total_nodes ?? null,
    total_edges: value.total_edges ?? null,
    reachable_nodes: value.reachable_nodes ?? null,
    reachable_edges: value.reachable_edges ?? null,
    unreachable_basic_blocks: value.unreachable_basic_blocks ?? null,
    decision_points: value.decision_points ?? null,
    limitations: value.limitations ?? null,
  };
}

function normalizeStructural(value: ScopeStructuralMetrics | null | undefined): SnapshotStructural | null {
  if (value === null || value === undefined) return null;
  return {
    statement_count: value.statement_count ?? null,
    top_level_statement_count: value.top_level_statement_count ?? null,
    ast_node_count: value.ast_node_count ?? null,
    ast_depth: value.ast_depth ?? null,
    control_nesting_depth: value.control_nesting_depth ?? null,
    if_statement_count: value.if_statement_count ?? null,
    if_expression_count: value.if_expression_count ?? null,
    conditional_count: value.conditional_count ?? null,
    boolean_operator_count: value.boolean_operator_count ?? null,
    assertion_count: value.assertion_count ?? null,
    loop_count: value.loop_count ?? null,
    comprehension_count: value.comprehension_count ?? null,
    parameter_count: value.parameter_count ?? null,
    return_count: value.return_count ?? null,
    diagnostics: value.diagnostics ?? null,
  };
}

function normalizeHalstead(value: ScopeHalsteadMetrics | null | undefined): SnapshotHalstead | null {
  if (value === null || value === undefined) return null;
  return {
    distinct_operators: value.distinct_operators ?? null,
    distinct_operands: value.distinct_operands ?? null,
    total_operators: value.total_operators ?? null,
    total_operands: value.total_operands ?? null,
    vocabulary: value.vocabulary ?? null,
    length: value.length ?? null,
    volume: value.volume ?? null,
    difficulty: value.difficulty ?? null,
    effort: value.effort ?? null,
    theoretical_time_seconds: value.theoretical_time_seconds ?? null,
    theoretical_delivered_bugs: value.theoretical_delivered_bugs ?? null,
    volume_status: value.volume_status ?? null,
    difficulty_status: value.difficulty_status ?? null,
    effort_status: value.effort_status ?? null,
    undefined_reasons: value.undefined_reasons ?? null,
    syntax_coverage_status: value.syntax_coverage_status ?? null,
    unclassified_syntax_nodes: value.unclassified_syntax_nodes ?? null,
    operator_inventory: value.operator_inventory ?? null,
    operand_inventory: value.operand_inventory ?? null,
  };
}

function normalizeScopeMetrics(value: UnifiedScopeMetrics[] | null | undefined): SnapshotScopeMetrics[] | null {
  if (value === null || value === undefined) return null;
  return value.map((scope) => ({
    scope_id: scope.scope_id ?? null,
    name: scope.name ?? null,
    scope_type: scope.scope_type ?? null,
    lineno: scope.lineno ?? null,
    end_lineno: scope.end_lineno ?? null,
    cyclomatic: normalizeCyclomatic(scope.cyclomatic),
    structural: normalizeStructural(scope.structural),
    halstead: normalizeHalstead(scope.halstead),
  }));
}

function normalizeCorrelationReport(value: ProjectCorrelationReport | null | undefined): SnapshotCorrelationReport | null {
  if (value === null || value === undefined) return null;
  const dimensions: Record<string, SnapshotCorrelationDimension> = {};
  for (const [key, dimension] of Object.entries(value.dimensions ?? {})) {
    dimensions[key] = {
      dimension_name: dimension.dimension_name ?? null,
      pearson_r: dimension.pearson_r ?? null,
      spearman_rho: dimension.spearman_rho ?? null,
      sample_size: dimension.sample_size ?? null,
      status: dimension.status ?? null,
      diagnostic_message: dimension.diagnostic_message ?? null,
      pairs: dimension.pairs ?? null,
    };
  }
  return {
    eligible_scope_count: value.eligible_scope_count ?? null,
    dimensions: value.dimensions == null ? null : dimensions,
    disclaimer: value.disclaimer ?? null,
  };
}

function normalizeProjectMetrics(value: ProjectMetricsSummary | null | undefined): SnapshotProjectMetrics | null {
  if (value === null || value === undefined) return null;
  return {
    total_scopes: value.total_scopes ?? null,
    procedural_scopes: value.procedural_scopes ?? null,
    module_scopes: value.module_scopes ?? null,
    class_scopes: value.class_scopes ?? null,
    average_statement_count: value.average_statement_count ?? null,
    average_ast_depth: value.average_ast_depth ?? null,
    average_control_nesting_depth: value.average_control_nesting_depth ?? null,
    average_cyclomatic_complexity: value.average_cyclomatic_complexity ?? null,
    cyclomatic_evaluated_scopes: value.cyclomatic_evaluated_scopes ?? null,
    average_halstead_volume: value.average_halstead_volume ?? null,
    average_halstead_effort: value.average_halstead_effort ?? null,
    halstead_volume_evaluated_scopes: value.halstead_volume_evaluated_scopes ?? null,
    halstead_effort_evaluated_scopes: value.halstead_effort_evaluated_scopes ?? null,
    partial_coverage_volume_scopes: value.partial_coverage_volume_scopes ?? null,
    average_partial_halstead_volume: value.average_partial_halstead_volume ?? null,
    partial_coverage_effort_scopes: value.partial_coverage_effort_scopes ?? null,
    average_partial_halstead_effort: value.average_partial_halstead_effort ?? null,
    unclassified_syntax_scopes: value.unclassified_syntax_scopes ?? null,
    correlation: normalizeCorrelationReport(value.correlation),
  };
}

function normalizeStructure(value: CodeStructureData | null | undefined): SnapshotStructure | null {
  if (value === null || value === undefined) return null;
  return {
    nodes: value.nodes == null ? null : value.nodes.map((node: CodeStructureNode) => ({
      id: node.id ?? null,
      label: node.label ?? null,
      node_type: node.node_type ?? null,
      line: node.line ?? null,
      complexity: node.complexity ?? null,
      details: node.details ?? null,
    })),
    edges: value.edges == null ? null : value.edges.map((edge: CodeStructureEdge) => ({
      id: edge.id ?? null,
      source: edge.source ?? null,
      target: edge.target ?? null,
      label: edge.label ?? null,
    })),
  };
}

function normalizeSyntaxError(value: SyntaxErrorInfo | null | undefined): SnapshotSyntaxError | null {
  if (value === null || value === undefined) return null;
  return {
    line: value.line ?? null,
    column: value.column ?? null,
    message: value.message ?? null,
    snippet: value.snippet ?? null,
  };
}

function normalizeSpaceBreakdown(value: SpaceBreakdown | null | undefined): SnapshotSpaceBreakdown | null {
  if (value === null || value === undefined) return null;
  return {
    auxiliary: value.auxiliary ?? null,
    recursion_stack: value.recursion_stack ?? null,
    output: value.output ?? null,
    total_retained: value.total_retained ?? null,
    peak_live_heap: value.peak_live_heap ?? null,
    active_frames: value.active_frames ?? null,
    cache_retained: value.cache_retained ?? null,
  };
}

function normalizeStatistics(value: CodeStatistics | null | undefined): SnapshotStatistics | null {
  if (value === null || value === undefined) return null;
  return {
    function_count: value.function_count ?? null,
    loop_count: value.loop_count ?? null,
    for_loop_count: value.for_loop_count ?? null,
    while_loop_count: value.while_loop_count ?? null,
    conditional_count: value.conditional_count ?? null,
    max_nesting_depth: value.max_nesting_depth ?? null,
    recursion_detected: value.recursion_detected ?? null,
    recursion_count: value.recursion_count ?? null,
    operation_count: value.operation_count ?? null,
    comprehension_count: value.comprehension_count ?? null,
    imported_modules: value.imported_modules ?? null,
  };
}

function normalizeGraph(value: TheoreticalGraphData | null | undefined): SnapshotGraph | null {
  if (value === null || value === undefined) return null;
  return {
    active_complexity: value.active_complexity ?? null,
    growth_points: value.growth_points ?? null,
    disclaimer: value.disclaimer ?? null,
  };
}

/**
 * Serialize one analysis snapshot to JSON.
 *
 * The envelope and every field of the analysis are written explicitly,
 * in a fixed order, so the output is deterministic for a given input.
 * The result ends with a newline; it is safe to write straight to a
 * downloaded .json file.
 */
export function serializeAnalysisSnapshot(input: SerializeSnapshotInput): string {
  const analysis = input.analysis;
  const snapshot: AnalysisSnapshot = {
    report_version: REPORT_VERSION,
    generated_at: input.generatedAt,
    source: {
      included: input.includeSource,
      ...(input.includeSource ? { code: input.source } : {}),
    },
    field_presence: [...new Set(
      (input.fieldPresence ?? analysis.field_presence ?? []).filter(
        (key) => key !== "persistence_warning",
      )
    )].sort(),
    analysis: {
      success: analysis.success ?? null,
      time_complexity: analysis.time_complexity ?? null,
      tight_bound: analysis.tight_bound ?? null,
      space_complexity: analysis.space_complexity ?? null,
      space_breakdown: normalizeSpaceBreakdown(analysis.space_breakdown),
      confidence: analysis.confidence ?? null,
      confidence_reasons: analysis.confidence_reasons ?? null,
      complexity_reasoning: analysis.complexity_reasoning ?? null,
      recurrence: normalizeRecurrence(analysis.recurrence),
      statistics: normalizeStatistics(analysis.statistics),
      detected_patterns: analysis.detected_patterns ?? null,
      optimization_suggestions: analysis.optimization_suggestions ?? null,
      structure: normalizeStructure(analysis.structure),
      graph: normalizeGraph(analysis.graph),
      functions: analysis.functions ?? null,
      loops: analysis.loops ?? null,
      recursion: analysis.recursion ?? null,
      analysis_scope: analysis.analysis_scope ?? null,
      analysis_target: analysis.analysis_target ?? null,
      function_analyses: analysis.function_analyses ?? null,
      call_graph_complete: analysis.call_graph_complete ?? null,
      cost_model_complete: analysis.cost_model_complete ?? null,
      analysis_complete: analysis.analysis_complete ?? null,
      analysis_status: analysis.analysis_status ?? null,
      analysis_schema_version: analysis.analysis_schema_version ?? null,
      known_time_complexity: analysis.known_time_complexity ?? null,
      known_space_complexity: analysis.known_space_complexity ?? null,
      unresolved_costs: analysis.unresolved_costs ? analysis.unresolved_costs.map(normalizeUnresolvedCost) : null,
      cost_evidence: analysis.cost_evidence
        ? analysis.cost_evidence.map(normalizeCostEvidence)
        : null,
      cost_evidence_schema_version: analysis.cost_evidence_schema_version ?? null,
      cost_evidence_truncated: analysis.cost_evidence_truncated ?? null,
      unresolved_calls: analysis.unresolved_calls ?? null,
      unsupported_patterns: analysis.unsupported_patterns ?? null,
      limitations: analysis.limitations ?? null,
      call_graph: analysis.call_graph ?? null,
      error: normalizeSyntaxError(analysis.error),
      submission_id: analysis.submission_id ?? null,
      persistence_status: analysis.persistence_status ?? null,
      persistence_warning: null,
      scope_metrics: normalizeScopeMetrics(analysis.scope_metrics),
      project_metrics: normalizeProjectMetrics(analysis.project_metrics),
    },
  };
  return JSON.stringify(snapshot, null, 2) + "\n";
}


/**
 * Stable column headers for per-scope metrics CSV export.
 * Preserves scope identity, location, CFG status/complexity,
 * structural counts/depths, and Halstead coverage/values.
 */
export const SCOPE_METRICS_CSV_HEADERS = [
  "scope_id",
  "name",
  "scope_type",
  "lineno",
  "end_lineno",
  "cyclomatic_status",
  "cyclomatic_complexity",
  "risk_rank",
  "is_provisional",
  "total_nodes",
  "total_edges",
  "reachable_nodes",
  "reachable_edges",
  "unreachable_basic_blocks",
  "statement_count",
  "top_level_statement_count",
  "ast_node_count",
  "ast_depth",
  "control_nesting_depth",
  "if_statement_count",
  "if_expression_count",
  "conditional_count",
  "boolean_operator_count",
  "assertion_count",
  "loop_count",
  "comprehension_count",
  "parameter_count",
  "return_count",
  "syntax_coverage_status",
  "volume_status",
  "difficulty_status",
  "effort_status",
  "distinct_operators",
  "distinct_operands",
  "total_operators",
  "total_operands",
  "vocabulary",
  "length",
  "volume",
  "difficulty",
  "effort",
  "theoretical_time_seconds",
  "theoretical_delivered_bugs",
] as const;

/**
 * Escapes a single CSV cell according to RFC 4180.
 * Null, undefined, and non-finite numbers become empty cells, never zero.
 */
export function escapeCsvCell(value: string | number | boolean | null | undefined): string {
  if (value === null || value === undefined) {
    return "";
  }
  if (typeof value === "number") {
    return Number.isFinite(value) ? String(value) : "";
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  const str = String(value);
  if (str.includes(",") || str.includes('"') || str.includes("\n") || str.includes("\r")) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/**
 * Serializes per-scope metrics from an AnalyzeResponse into deterministic CSV
 * in canonical scope order without recalculating any metrics.
 */
export function serializeScopeMetricsCsv(analysis: AnalyzeResponse): string {
  const rows: string[] = [SCOPE_METRICS_CSV_HEADERS.join(",")];
  const scopes = Array.isArray(analysis.scope_metrics) ? analysis.scope_metrics : [];

  for (const scope of scopes) {
    const c = scope.cyclomatic;
    const s = scope.structural;
    const h = scope.halstead;

    const cells: Array<string | number | boolean | null | undefined> = [
      scope.scope_id,
      scope.name,
      scope.scope_type,
      scope.lineno,
      scope.end_lineno,
      c?.cyclomatic_status,
      c?.cyclomatic_complexity,
      c?.risk_rank,
      c?.is_provisional,
      c?.total_nodes,
      c?.total_edges,
      c?.reachable_nodes,
      c?.reachable_edges,
      c?.unreachable_basic_blocks,
      s?.statement_count,
      s?.top_level_statement_count,
      s?.ast_node_count,
      s?.ast_depth,
      s?.control_nesting_depth,
      s?.if_statement_count,
      s?.if_expression_count,
      s?.conditional_count,
      s?.boolean_operator_count,
      s?.assertion_count,
      s?.loop_count,
      s?.comprehension_count,
      s?.parameter_count,
      s?.return_count,
      h?.syntax_coverage_status,
      h?.volume_status,
      h?.difficulty_status,
      h?.effort_status,
      h?.distinct_operators,
      h?.distinct_operands,
      h?.total_operators,
      h?.total_operands,
      h?.vocabulary,
      h?.length,
      h?.volume,
      h?.difficulty,
      h?.effort,
      h?.theoretical_time_seconds,
      h?.theoretical_delivered_bugs,
    ];

    rows.push(cells.map(escapeCsvCell).join(","));
  }

  return `${rows.join("\n")}\n`;
}
