export interface SyntaxErrorInfo {
  line: number;
  column: number;
  message: string;
  snippet?: string;
}

export interface CodeStatistics {
  function_count: number;
  loop_count: number;
  for_loop_count: number;
  while_loop_count: number;
  conditional_count: number;
  max_nesting_depth: number;
  recursion_detected: boolean;
  recursion_count: number;
  operation_count: number;
  comprehension_count: number;
  imported_modules: string[];
}

export interface CodeStructureNode {
  id: string;
  label: string;
  node_type: string;
  line?: number;
  complexity?: string;
  details?: string;
}

export interface CodeStructureEdge {
  id: string;
  source: string;
  target: string;
  label?: string;
}

export interface CodeStructureData {
  nodes: CodeStructureNode[];
  edges: CodeStructureEdge[];
}

export interface SpaceBreakdown {
  auxiliary: string;
  recursion_stack: string;
  output: string;
  total_retained: string;
  peak_live_heap?: string;
  active_frames?: string;
  cache_retained?: string;
}

export interface RecurrenceInfo {
  present: boolean;
  expression?: string;
  is_solved: boolean;
  branching_factor: number;
  total_call_sites: number;
  derivation_steps: string[];
}

export interface TheoreticalGraphData {
  active_complexity: string;
  growth_points: Record<string, unknown>[];
  disclaimer: string;
}

export interface UnresolvedCallInfo {
  callee_name: string;
  line_number: number;
  reason: string;
}

export interface UnresolvedCostInfo {
  operation: string;
  line?: number;
  context?: string;
  loop_depth?: number;
  reason?: string;
}

export interface CallArgClassification {
  category: string;
  detail: string;
}

export interface CallGraphFunction {
  func_id: string;
  name: string;
  qualified_name: string;
  func_type: string;
  lineno: number;
  end_lineno?: number | null;
  parent_scope_id?: string | null;
  parameters: string[];
  parameter_kinds?: Record<string, string>;
  positional_parameters?: string[];
  parameter_defaults?: Record<string, unknown>;
  decorators?: string[];
  is_generator: boolean;
  is_async: boolean;
  is_async_generator: boolean;
  has_unknown_decorator: boolean;
  is_conditional: boolean;
  is_recursive: boolean;
}

export interface CallSiteInfo {
  caller_id: string;
  callee_id: string | null;
  callee_name: string;
  lineno: number;
  col_offset: number;
  is_in_loop: boolean;
  loop_depth: number;
  is_resolved: boolean;
  unresolved_reason?: string | null;
  args: string[];
  arg_classifications: CallArgClassification[];
  is_awaited: boolean;
  is_consumed_generator: boolean;
  is_builtin: boolean;
  is_in_async_loop: boolean;
}

export interface RecursionComponentInfo {
  component_id: number;
  functions: string[];
  is_mutual: boolean;
  is_solvable: boolean;
  solved_complexity?: string | null;
  explanation: string;
}

export interface CallGraphData {
  functions: CallGraphFunction[];
  call_sites: CallSiteInfo[];
  unresolved_calls: CallSiteInfo[];
  recursion_components: RecursionComponentInfo[];
  scc_count: number;
  mermaid: string;
  [key: string]: unknown;
}

export interface FunctionAnalysisSummary {
  func_id: string;
  name: string;
  func_type?: string;
  time_complexity?: string;
  tight_bound?: string | null;
  known_time_complexity?: string | null;
  known_space_complexity?: string | null;
  space_complexity?: string;
  confidence?: string;
  is_recursive?: boolean;
  reasoning?: string;
  patterns?: string[];
  unresolved_costs?: UnresolvedCostInfo[];
  unresolved_calls?: CallSiteInfo[];
  limitations?: string[];
  loops_count?: number;
  call_graph_complete?: boolean;
  cost_model_complete?: boolean;
  analysis_complete?: boolean;
  analysis_status?: string;
  [key: string]: unknown;
}

export interface AnalysisProvenance {
  provenance_schema_version: string;
  analyzer_version: string;
  analyzer_build_id?: string | null;
  backend_python_version: string;
  backend_python_implementation: string;
  target_python_syntax_version: string;
  target_python_syntax_explicit: boolean;
  metrics_schema_version: string;
  cost_model_revision: string;
}

export type ProvenanceCompatibilityStatus =
  | "COMPARABLE"
  | "QUALIFIED"
  | "LEGACY_QUALIFIED"
  | "INCOMPATIBLE";

export type MetricGroupName =
  | "headline_complexity"
  | "unresolved_inventory"
  | "code_statistics"
  | "scope_metrics"
  | "project_metrics";

export interface ProvenanceCompatibility {
  status: ProvenanceCompatibilityStatus;
  fully_comparable: boolean;
  base_provenance_present: boolean;
  target_provenance_present: boolean;
  reasons: string[];
  informational_differences: string[];
  comparable_groups: MetricGroupName[];
  affected_groups: MetricGroupName[];
  unavailable_groups: MetricGroupName[];
}

export type CostEvidenceOperationKind =
  | "call"
  | "builtin_operation"
  | "loop"
  | "callback"
  | "recurrence"
  | "allocation"
  | "class_definition";

export type CostEvidenceSourceKind =
  | "proven_builtin"
  | "resolved_user_function"
  | "inferred"
  | "unresolved";

export interface CostEvidence {
  evidence_id: string;
  scope_id: string;
  scope_name: string;
  operation: string;
  operation_kind: CostEvidenceOperationKind;
  source_kind: CostEvidenceSourceKind;
  line?: number | null;
  column?: number | null;
  target?: string | null;
  receiver_evidence?: string[];
  arguments?: string[];
  operation_bound: string;
  loop_depth: number;
  loop_multiplier?: string | null;
  enclosing_loop_id?: string | null;
  composition: string;
  assumptions?: string[];
  limitations?: string[];
  confidence: "HIGH" | "MEDIUM" | "LOW" | "UNSUPPORTED";
}
export interface AnalyzeResponse {
  success: boolean;
  time_complexity: string;
  tight_bound?: string;
  space_complexity: string;
  space_breakdown?: SpaceBreakdown;
  confidence: "HIGH" | "MEDIUM" | "LOW" | "UNSUPPORTED";
  confidence_reasons?: string[];
  complexity_reasoning: string;
  recurrence?: RecurrenceInfo;
  statistics: CodeStatistics;
  detected_patterns: string[];
  optimization_suggestions: string[];
  structure: CodeStructureData;
  graph: TheoreticalGraphData;
  functions: Record<string, unknown>[];
  loops: Record<string, unknown>[];
  recursion: Record<string, unknown>;
  analysis_scope?: "module" | "function" | "function_collection" | "legacy_unknown" | null;
  analysis_target?: string | null;
  function_analyses?: (FunctionAnalysisSummary | Record<string, unknown>)[];
  call_graph_complete?: boolean | null;
  cost_model_complete?: boolean | null;
  analysis_complete?: boolean | null;
  analysis_status?: "COMPLETE" | "PARTIAL" | "UNSUPPORTED" | "LEGACY_RECORD" | null;
  analysis_schema_version?: string | null;
  known_time_complexity?: string | null;
  known_space_complexity?: string | null;
  unresolved_costs?: UnresolvedCostInfo[];
  cost_evidence?: CostEvidence[];
  cost_evidence_schema_version?: string | null;
  cost_evidence_truncated?: boolean | null;
  unresolved_calls?: UnresolvedCallInfo[];
  unsupported_patterns?: string[];
  limitations?: string[];
  call_graph?: CallGraphData | Record<string, unknown> | null;
  error?: SyntaxErrorInfo;
  submission_id?: string;
  persistence_status?: "saved" | "failed" | "skipped" | null;
  persistence_warning?: string | null;
  scope_metrics?: UnifiedScopeMetrics[];
  project_metrics?: ProjectMetricsSummary | null;
  provenance?: AnalysisProvenance | null;
  generated_at?: string;
  field_presence?: string[];
}

// ============================================================================
// Phase 1B.2 / Phase 1C: Metrics Type Contracts
// ============================================================================

export interface UnclassifiedSyntaxRecord {
  node_class: string;
  lineno?: number | null;
  col_offset?: number | null;
  reason: string;
}

export interface ScopeStructuralMetrics {
  statement_count: number;
  top_level_statement_count: number;
  ast_node_count: number;
  ast_depth: number;
  control_nesting_depth: number;
  if_statement_count: number;
  if_expression_count: number;
  conditional_count: number;
  boolean_operator_count: number;
  assertion_count: number;
  loop_count: number;
  comprehension_count: number;
  parameter_count?: number | null;
  return_count?: number | null;
  diagnostics: string[];
}

export interface ScopeHalsteadMetrics {
  distinct_operators: number;
  distinct_operands: number;
  total_operators: number;
  total_operands: number;
  vocabulary: number;
  length: number;
  volume?: number | null;
  difficulty?: number | null;
  effort?: number | null;
  theoretical_time_seconds?: number | null;
  theoretical_delivered_bugs?: number | null;
  volume_status: "AVAILABLE" | "UNDEFINED_EMPTY_VOCABULARY";
  difficulty_status: "AVAILABLE" | "UNDEFINED_ZERO_OPERANDS";
  effort_status: "AVAILABLE" | "UNDEFINED_DEPENDENCY";
  undefined_reasons: string[];
  syntax_coverage_status: "FULL" | "PARTIAL" | "UNCLASSIFIED_SYNTAX";
  unclassified_syntax_nodes: UnclassifiedSyntaxRecord[];
  operator_inventory: Record<string, number>;
  operand_inventory: Record<string, number>;
}

export interface ScopeCyclomaticMetrics {
  cyclomatic_status: "COMPLETE" | "PARTIAL" | "UNSUPPORTED";
  cyclomatic_complexity?: number | null;
  graph_cyclomatic?: number | null;
  decision_cyclomatic?: number | null;
  cyclomatic_discrepancy?: number | null;
  risk_rank?: "A" | "B" | "C" | "D" | "E" | "F" | null;
  is_provisional: boolean;
  total_nodes: number;
  total_edges: number;
  reachable_nodes: number;
  reachable_edges: number;
  unreachable_basic_blocks: number;
  decision_points: Record<string, number>;
  limitations: string[];
}

export interface UnifiedScopeMetrics {
  scope_id: string;
  name: string;
  scope_type: "module" | "function" | "method" | "class_body";
  lineno?: number | null;
  end_lineno?: number | null;
  cyclomatic: ScopeCyclomaticMetrics;
  structural: ScopeStructuralMetrics;
  halstead: ScopeHalsteadMetrics;
}

export interface CorrelationDataPoint {
  scope_id: string;
  cyclomatic_complexity: number;
  metric_value: number;
}

export interface CorrelationDimension {
  dimension_name: string;
  pearson_r?: number | null;
  spearman_rho?: number | null;
  sample_size: number;
  status: "DESCRIPTIVE_ONLY" | "INSUFFICIENT_SAMPLE" | "ZERO_VARIANCE";
  diagnostic_message?: string | null;
  pairs: CorrelationDataPoint[];
}

export interface ProjectCorrelationReport {
  eligible_scope_count: number;
  dimensions: Record<string, CorrelationDimension>;
  disclaimer: string;
}

export interface ProjectMetricsSummary {
  total_scopes: number;
  procedural_scopes: number;
  module_scopes: number;
  class_scopes: number;
  average_statement_count?: number | null;
  average_ast_depth?: number | null;
  average_control_nesting_depth?: number | null;
  average_cyclomatic_complexity?: number | null;
  cyclomatic_evaluated_scopes: number;
  average_halstead_volume?: number | null;
  average_halstead_effort?: number | null;
  halstead_volume_evaluated_scopes: number;
  halstead_effort_evaluated_scopes: number;
  partial_coverage_volume_scopes: number;
  average_partial_halstead_volume?: number | null;
  partial_coverage_effort_scopes: number;
  average_partial_halstead_effort?: number | null;
  unclassified_syntax_scopes: number;
  correlation: ProjectCorrelationReport;
}

export interface HistoryItem {
  id: string;
  submission_id: string;
  title: string;
  code_snippet: string;
  time_complexity: string;
  space_complexity: string;
  confidence: string;
  created_at: string;
}

export interface HistoryFilters {
  q?: string;
  start_date?: string;
  end_date?: string;
  time_complexity?: string;
  space_complexity?: string;
  confidence?: string;
  analysis_status?: string;
  project_id?: string;
}

export interface HistoryPage {
  items: HistoryItem[];
  next_cursor: string | null;
}

/**
 * Outcome of `DELETE /api/history/{submission_id}`.
 * - `"deleted"`: the backend removed the record (HTTP 204).
 * - `"not_found"`: the record no longer exists, e.g. it was already deleted (HTTP 404).
 * Any other failure is raised as an Error by the API helper.
 */
export type HistoryDeleteOutcome = "deleted" | "not_found";

export interface PersistedAnalysisSnapshot {
  schema_version: string;
  generated_at: string;
  source: {
    included: boolean;
    code?: string;
  } | null;
  analysis: Record<string, unknown>;
  field_presence: string[];
}
export interface HistoryDetail extends HistoryItem {
  code: string;
  complexity_reasoning: string;
  statistics: CodeStatistics;
  structure: CodeStructureData;
  graph_data: TheoreticalGraphData;
  detected_patterns: string[];
  optimization_suggestions: string[];
  comparison_snapshot?: Record<string, unknown> | null;
  provenance?: AnalysisProvenance | null;
  analysis_snapshot?: PersistedAnalysisSnapshot | null;
}

export interface MetricDiff<T = unknown> {
  base_value?: T | null;
  target_value?: T | null;
  status: "IDENTICAL" | "CHANGED" | "UNAVAILABLE";
  delta?: number | null;
  percentage_change?: number | null;
}

export interface HeadlineDiff {
  time_complexity: MetricDiff<string>;
  tight_bound: MetricDiff<string>;
  space_complexity: MetricDiff<string>;
  auxiliary_space?: MetricDiff<string>;
  confidence: MetricDiff<string>;
  analysis_status: MetricDiff<string>;
  analysis_complete: MetricDiff<boolean>;
  recurrence?: MetricDiff<string>;
}

export interface ScopeMetricDiff {
  canonical_id: string;
  scope_name: string;
  scope_type: string;
  status: "IDENTICAL" | "CHANGED" | "ADDED" | "REMOVED" | "UNAVAILABLE";
  line_number: MetricDiff<number>;
  cyclomatic_complexity: MetricDiff<number>;
  halstead_volume: MetricDiff<number>;
  halstead_effort: MetricDiff<number>;
  ast_depth: MetricDiff<number>;
  control_nesting_depth: MetricDiff<number>;
}

export interface UnresolvedItemRecord {
  operation?: string;
  callee_name?: string;
  caller_id?: string;
  context?: string;
  line?: number | null;
  lineno?: number | null;
  loop_depth?: number | null;
  reason?: string | null;
  is_awaited?: boolean;
}

export interface UnresolvedInventoryDiff {
  base_count?: number | null;
  target_count?: number | null;
  delta?: number | null;
  status: "IDENTICAL" | "CHANGED" | "UNAVAILABLE" | string;
  added: UnresolvedItemRecord[];
  removed: UnresolvedItemRecord[];
  retained: UnresolvedItemRecord[];
}

export interface HistoryComparisonResponse {
  base_id: string;
  base_title: string;
  base_created_at: string;
  base_schema_version?: string | null;
  base_is_legacy: boolean;
  base_provenance?: AnalysisProvenance | null;

  target_id: string;
  target_title: string;
  target_created_at: string;
  target_schema_version?: string | null;
  target_is_legacy: boolean;
  target_provenance?: AnalysisProvenance | null;

  schema_compatible: boolean;
  provenance_compatibility?: ProvenanceCompatibility | null;
  headline: HeadlineDiff;
  statistics: Record<string, MetricDiff<number | string | boolean | string[]>>;
  patterns_added: string[];
  patterns_removed: string[];
  patterns_retained: string[];
  unresolved_costs_diff: UnresolvedInventoryDiff;
  unresolved_calls_diff?: UnresolvedInventoryDiff;
  scope_metrics: ScopeMetricDiff[];
  project_metrics?: Record<string, MetricDiff<number>> | null;
  disclaimer: string;
}


export interface HistoryTrendsRequest {
  submission_ids: string[];
}

export interface HistoryTrendRun {
  submission_id: string;
  title: string;
  created_at: string;
  schema_version?: string | null;
  is_legacy: boolean;
  analysis_status?: string | null;
  time_complexity?: string | null;
  space_complexity?: string | null;
  confidence?: string | null;
  compatibility_status: string;
  compatibility_reasons: string[];
}

export interface HistoryTrendPoint {
  submission_id: string;
  created_at: string;
  value: number | null;
  category_value?: string | null;
  status: "AVAILABLE" | "UNAVAILABLE";
  reason?: string | null;
}

export interface HistoryTrendSeries {
  metric: string;
  label: string;
  metric_group: MetricGroupName;
  unit?: string | null;
  points: HistoryTrendPoint[];
}

export interface HistoryTrendsResponse {
  runs: HistoryTrendRun[];
  series: HistoryTrendSeries[];
  disclaimer: string;
}
