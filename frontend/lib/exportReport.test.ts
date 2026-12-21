import { test } from "node:test";
import assert from "node:assert/strict";
import { serializeAnalysisSnapshot, REPORT_VERSION } from "./exportReport.ts";
import type { AnalyzeResponse } from "@/types/analysis";

const GENERATED_AT = "2026-11-30T12:00:00.000Z";
const SOURCE =
  "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)\n";

function completeAnalysis(): AnalyzeResponse {
  return {
    generated_at: GENERATED_AT,
    field_presence: ["unresolved_costs", "project_metrics"],
    success: true,
    time_complexity: "O(2^n)",
    tight_bound: "Theta(2^n)",
    space_complexity: "O(n)",
    space_breakdown: {
      auxiliary: "O(1)",
      recursion_stack: "O(n)",
      output: "O(1)",
      total_retained: "O(n)",
      peak_live_heap: "O(n)",
      active_frames: "O(n)",
      cache_retained: "O(1)",
    },
    confidence: "MEDIUM",
    confidence_reasons: ["Exponential recurrence with two recursive calls."],
    complexity_reasoning: "The function recurses twice per call.",
    recurrence: {
      present: true,
      expression: "T(n) = T(n-1) + T(n-2) + O(1)",
      is_solved: true,
      branching_factor: 2,
      total_call_sites: 2,
      derivation_steps: ["T(n) = T(n-1) + T(n-2) + O(1)"],
    },
    statistics: {
      function_count: 1,
      loop_count: 0,
      for_loop_count: 0,
      while_loop_count: 0,
      conditional_count: 1,
      max_nesting_depth: 1,
      recursion_detected: true,
      recursion_count: 2,
      operation_count: 5,
      comprehension_count: 0,
      imported_modules: [],
    },
    detected_patterns: ["recursion"],
    optimization_suggestions: ["Memoize repeated subcalls."],
    structure: {
      nodes: [{ id: "fib@1", label: "fib", node_type: "function", line: 1, complexity: "O(2^n)" }],
      edges: [],
    },
    graph: {
      active_complexity: "O(2^n)",
      growth_points: [{ n: 10, "O(1)": 1, "O(n)": 3.141592653589793 }],
      disclaimer: "Theoretical growth.",
    },
    functions: [{ name: "fib", line: 1 }],
    loops: [],
    recursion: { fib: { calls: 2 } },
    analysis_scope: "module",
    analysis_target: null,
    function_analyses: [],
    call_graph_complete: true,
    cost_model_complete: true,
    analysis_complete: true,
    analysis_status: "COMPLETE",
    analysis_schema_version: "1.1",
    known_time_complexity: null,
    known_space_complexity: null,
    unresolved_costs: [],
    unresolved_calls: [],
    unsupported_patterns: [],
    limitations: [],
    call_graph: { nodes: ["fib"], edges: [] },
    submission_id: "sub-123",
    persistence_status: "saved",
    persistence_warning: null,
    scope_metrics: [
      {
        scope_id: "fib@1",
        name: "fib",
        scope_type: "function",
        cyclomatic: {
          cyclomatic_status: "COMPLETE",
          cyclomatic_complexity: 2,
          graph_cyclomatic: 2,
          decision_cyclomatic: 2,
          cyclomatic_discrepancy: 0,
          risk_rank: "A",
          is_provisional: false,
          total_nodes: 4,
          total_edges: 5,
          reachable_nodes: 4,
          reachable_edges: 5,
          unreachable_basic_blocks: 0,
          decision_points: { if: 1 },
          limitations: [],
        },
        structural: {
          statement_count: 3,
          top_level_statement_count: 3,
          ast_node_count: 25,
          ast_depth: 5,
          control_nesting_depth: 1,
          if_statement_count: 1,
          if_expression_count: 0,
          conditional_count: 1,
          boolean_operator_count: 0,
          assertion_count: 0,
          loop_count: 0,
          comprehension_count: 0,
          parameter_count: 1,
          return_count: 2,
          diagnostics: [],
        },
        halstead: {
          distinct_operators: 8,
          distinct_operands: 5,
          total_operators: 14,
          total_operands: 9,
          vocabulary: 13,
          length: 23,
          volume: 123.45678901234568,
          difficulty: 7.2,
          effort: 888.8888888888889,
          theoretical_time_seconds: 49.382716049382715,
          theoretical_delivered_bugs: 0.04115226337448523,
          volume_status: "AVAILABLE",
          difficulty_status: "AVAILABLE",
          effort_status: "AVAILABLE",
          undefined_reasons: [],
          syntax_coverage_status: "FULL",
          unclassified_syntax_nodes: [],
          operator_inventory: { return: 2 },
          operand_inventory: { n: 5 },
        },
      },
    ],
    project_metrics: {
      total_scopes: 1,
      procedural_scopes: 1,
      module_scopes: 0,
      class_scopes: 0,
      average_statement_count: 3,
      average_ast_depth: 5,
      average_control_nesting_depth: 1,
      average_cyclomatic_complexity: 2,
      cyclomatic_evaluated_scopes: 1,
      average_halstead_volume: 123.45678901234568,
      average_halstead_effort: 888.8888888888889,
      halstead_volume_evaluated_scopes: 1,
      halstead_effort_evaluated_scopes: 1,
      partial_coverage_volume_scopes: 0,
      average_partial_halstead_volume: null,
      partial_coverage_effort_scopes: 0,
      average_partial_halstead_effort: null,
      unclassified_syntax_scopes: 0,
      correlation: {
        eligible_scope_count: 1,
        dimensions: {},
        disclaimer: "Correlation requires at least 3 scopes.",
      },
    },
  };
}

function parseSnapshot(
  analysis: AnalyzeResponse,
  source = SOURCE,
  fieldPresence = analysis.field_presence,
) {
  const text = serializeAnalysisSnapshot({
    source,
    includeSource: true,
    analysis,
    generatedAt: GENERATED_AT,
    fieldPresence,
  });
  return { text, parsed: JSON.parse(text) as Record<string, unknown> };
}

test("complete response: preserves the full snapshot with exact numbers", () => {
  const { text, parsed } = parseSnapshot(completeAnalysis());
  assert.equal(REPORT_VERSION, "1.0");
  assert.equal(parsed.report_version, "1.0");
  assert.equal(parsed.generated_at, GENERATED_AT);
  assert.deepEqual(parsed.source, { included: true, code: SOURCE });
  const analysis = parsed.analysis as Record<string, unknown>;
  assert.equal(analysis.time_complexity, "O(2^n)");
  assert.equal(analysis.tight_bound, "Theta(2^n)");
  assert.equal(analysis.analysis_status, "COMPLETE");
  assert.equal(analysis.analysis_complete, true);
  assert.equal(analysis.analysis_schema_version, "1.1");
  assert.equal(analysis.submission_id, "sub-123");
  const recurrence = analysis.recurrence as Record<string, unknown>;
  assert.equal(recurrence.present, true);
  assert.equal(recurrence.expression, "T(n) = T(n-1) + T(n-2) + O(1)");
  const scopeMetrics = analysis.scope_metrics as Record<string, unknown>[];
  const halstead = (scopeMetrics[0].halstead ?? {}) as Record<string, unknown>;
  assert.equal(halstead.volume, 123.45678901234568);
  assert.equal(halstead.effort, 888.8888888888889);
  const growthPoints = (analysis.graph as Record<string, unknown>).growth_points as Record<string, unknown>[];
  assert.equal(growthPoints[0]["O(n)"], 3.141592653589793);
  assert.deepEqual(analysis.unresolved_costs, []);
  assert.deepEqual(analysis.limitations, []);
  assert.ok(text.endsWith("\n"));
});

test("cost evidence: preserves all structured evidence and metadata", () => {
  const analysis = completeAnalysis();
  analysis.cost_evidence_schema_version = "1.0";
  analysis.cost_evidence_truncated = true;
  analysis.cost_evidence = [{
    evidence_id: "evidence-1",
    scope_id: "fib@1",
    scope_name: "fib",
    operation: "recursive call",
    operation_kind: "call",
    source_kind: "resolved_user_function",
    line: 4,
    column: 11,
    target: "fib",
    receiver_evidence: ["function call"],
    arguments: ["n - 1"],
    operation_bound: "O(2^n)",
    loop_depth: 0,
    loop_multiplier: null,
    enclosing_loop_id: null,
    composition: "Recursive branching",
    assumptions: ["Two recursive branches"],
    limitations: ["Input-dependent recursion"],
    confidence: "HIGH",
  }];

  const { parsed } = parseSnapshot(analysis);
  const out = parsed.analysis as Record<string, unknown>;

  assert.equal(out.cost_evidence_schema_version, "1.0");
  assert.equal(out.cost_evidence_truncated, true);
  assert.deepEqual(out.cost_evidence, [{
    evidence_id: "evidence-1",
    scope_id: "fib@1",
    scope_name: "fib",
    operation: "recursive call",
    operation_kind: "call",
    source_kind: "resolved_user_function",
    line: 4,
    column: 11,
    target: "fib",
    receiver_evidence: ["function call"],
    arguments: ["n - 1"],
    operation_bound: "O(2^n)",
    loop_depth: 0,
    loop_multiplier: null,
    enclosing_loop_id: null,
    composition: "Recursive branching",
    assumptions: ["Two recursive branches"],
    limitations: ["Input-dependent recursion"],
    confidence: "HIGH",
  }]);
});

test("cost evidence: legacy missing fields become null and empty values stay intact", () => {
  const analysis = completeAnalysis();
  const { parsed } = parseSnapshot(analysis);
  const out = parsed.analysis as Record<string, unknown>;

  assert.equal(out.cost_evidence, null);
  assert.equal(out.cost_evidence_schema_version, null);
  assert.equal(out.cost_evidence_truncated, null);

  analysis.cost_evidence = [];
  analysis.cost_evidence_schema_version = "1.0";
  analysis.cost_evidence_truncated = false;

  const updated = parseSnapshot(analysis).parsed.analysis as Record<string, unknown>;

  assert.deepEqual(updated.cost_evidence, []);
  assert.equal(updated.cost_evidence_schema_version, "1.0");
  assert.equal(updated.cost_evidence_truncated, false);
});
test("serializing the same snapshot twice is byte-identical", () => {
  const analysis = completeAnalysis();
  const first = serializeAnalysisSnapshot({ source: SOURCE, includeSource: true, analysis, generatedAt: GENERATED_AT });
  const second = serializeAnalysisSnapshot({ source: SOURCE, includeSource: true, analysis, generatedAt: GENERATED_AT });
  assert.equal(first, second);
});

test("partial response: missing optional fields become null, never undefined or zero", () => {
  const analysis = completeAnalysis();
  delete (analysis as unknown as Record<string, unknown>).tight_bound;
  delete (analysis as unknown as Record<string, unknown>).known_time_complexity;
  delete (analysis as unknown as Record<string, unknown>).project_metrics;
  delete (analysis as unknown as Record<string, unknown>).call_graph;
  analysis.analysis_status = "PARTIAL";
  analysis.analysis_complete = false;
  analysis.unresolved_costs = [
    { operation: "nested loop bound", line: 7, context: "for", loop_depth: 2, reason: "Input-dependent bound" },
  ];
  const { text, parsed } = parseSnapshot(analysis);
  const out = parsed.analysis as Record<string, unknown>;
  assert.equal(out.analysis_status, "PARTIAL");
  assert.equal(out.analysis_complete, false);
  assert.equal(out.tight_bound, null);
  assert.equal("tight_bound" in out, true);
  assert.equal(out.known_time_complexity, null);
  assert.equal(out.project_metrics, null);
  assert.equal(out.call_graph, null);
  assert.equal((out.unresolved_costs as Record<string, unknown>[])[0].operation, "nested loop bound");
  assert.equal((out.unresolved_costs as Record<string, unknown>[])[0].loop_depth, 2);
  assert.ok(text.includes('"tight_bound": null'));
});

test("unsupported response: recurrence without an expression stays explicit", () => {
  const analysis = completeAnalysis();
  analysis.confidence = "UNSUPPORTED";
  analysis.analysis_status = "UNSUPPORTED";
  analysis.analysis_complete = false;
  analysis.recurrence = {
    present: false,
    is_solved: false,
    branching_factor: 0,
    total_call_sites: 0,
    derivation_steps: [],
  };
  const { parsed } = parseSnapshot(analysis);
  const out = parsed.analysis as Record<string, unknown>;
  assert.equal(out.confidence, "UNSUPPORTED");
  assert.equal(out.analysis_status, "UNSUPPORTED");
  const recurrence = out.recurrence as Record<string, unknown>;
  assert.equal(recurrence.present, false);
  assert.equal(recurrence.expression, null);
  assert.equal("expression" in recurrence, true);
  assert.equal(out.known_time_complexity, null);
  assert.equal(out.known_space_complexity, null);
});

test("legacy response: missing recurrence/limitations/unresolved keys do not throw", () => {
  const base = completeAnalysis();
  const legacy: AnalyzeResponse = {
    success: true,
    time_complexity: base.time_complexity,
    space_complexity: base.space_complexity,
    confidence: base.confidence,
    complexity_reasoning: base.complexity_reasoning,
    statistics: base.statistics,
    structure: base.structure,
    graph: base.graph,
    detected_patterns: base.detected_patterns,
    optimization_suggestions: base.optimization_suggestions,
    functions: [],
    loops: [],
    recursion: {},
    analysis_scope: "legacy_unknown",
    analysis_complete: null,
    analysis_status: "LEGACY_RECORD",
    submission_id: "legacy-1",
  };
  const { parsed } = parseSnapshot(legacy);
  const out = parsed.analysis as Record<string, unknown>;
  assert.equal(out.analysis_status, "LEGACY_RECORD");
  assert.equal(out.analysis_scope, "legacy_unknown");
  assert.equal(out.analysis_complete, null);
  assert.equal(out.recurrence, null);
  assert.equal(out.limitations, null);
  assert.equal(out.unresolved_calls, null);
  assert.equal(out.unresolved_costs, null);
  assert.equal(out.scope_metrics, null);
  assert.equal(out.project_metrics, null);
  assert.equal(out.analysis_schema_version, null);
});

test("explicit undefined values are emitted as null, not stripped", () => {
  const analysis = completeAnalysis();
  (analysis as unknown as Record<string, unknown>).tight_bound = undefined;
  (analysis as unknown as Record<string, unknown>).project_metrics = undefined;
  const { text, parsed } = parseSnapshot(analysis);
  const out = parsed.analysis as Record<string, unknown>;
  assert.equal(out.tight_bound, null);
  assert.equal("tight_bound" in out, true);
  assert.equal(out.project_metrics, null);
  assert.ok(text.includes('"tight_bound": null'));
});

test("snapshot pairing: the exported source is the source passed in", () => {
  const analysis = completeAnalysis();
  const otherSource = "x = 1\n";
  const first = parseSnapshot(analysis, SOURCE);
  const second = parseSnapshot(analysis, otherSource);
  assert.deepEqual(first.parsed.source, { included: true, code: SOURCE });
  assert.deepEqual(second.parsed.source, { included: true, code: otherSource });
  assert.notEqual(first.text, second.text);
});

test("source exclusion omits source code from the JSON snapshot", () => {
  const privateSource = "PRIVATE_SOURCE_SENTINEL = 123";
  const text = serializeAnalysisSnapshot({
    source: privateSource,
    includeSource: false,
    analysis: completeAnalysis(),
    generatedAt: GENERATED_AT,
  });

  const parsed = JSON.parse(text) as AnalysisSnapshot;
  assert.deepEqual(parsed.source, { included: false });
  assert.equal("code" in parsed.source, false);
  assert.ok(!text.includes(privateSource));
});


test("nested optional metrics normalize to null at any depth", () => {
  const analysis = completeAnalysis();
  const scope = analysis.scope_metrics![0];
  delete scope.halstead.volume;
  delete scope.halstead.theoretical_time_seconds;
  delete scope.cyclomatic.cyclomatic_complexity;
  delete scope.structural.parameter_count;
  delete analysis.structure.nodes[0].line;
  delete analysis.project_metrics!.average_halstead_volume;
  analysis.unresolved_costs = [{ operation: "unknown op" }];
  const { parsed } = parseSnapshot(analysis);
  const out = parsed.analysis as Record<string, unknown>;
  const outScope = (out.scope_metrics as Record<string, unknown>[])[0];
  const outHalstead = outScope.halstead as Record<string, unknown>;
  assert.equal(outHalstead.volume, null);
  assert.equal("volume" in outHalstead, true);
  assert.equal(outHalstead.theoretical_time_seconds, null);
  assert.equal(outHalstead.difficulty, 7.2);
  const outCyclomatic = outScope.cyclomatic as Record<string, unknown>;
  assert.equal(outCyclomatic.cyclomatic_complexity, null);
  assert.equal(outCyclomatic.graph_cyclomatic, 2);
  const outStructural = outScope.structural as Record<string, unknown>;
  assert.equal(outStructural.parameter_count, null);
  assert.equal(outStructural.return_count, 2);
  const outNode = ((out.structure as Record<string, unknown>).nodes as Record<string, unknown>[])[0];
  assert.equal(outNode.line, null);
  assert.equal(outNode.label, "fib");
  const outProject = out.project_metrics as Record<string, unknown>;
  assert.equal(outProject.average_halstead_volume, null);
  assert.equal(outProject.average_halstead_effort, 888.8888888888889);
  const outCost = (out.unresolved_costs as Record<string, unknown>[])[0];
  assert.equal(outCost.operation, "unknown op");
  assert.equal(outCost.line, null);
  assert.equal(outCost.reason, null);
  });
  test("null structure nodes and edges stay null instead of becoming empty arrays", () => {
    const analysis = completeAnalysis();
    (analysis.structure as unknown as Record<string, unknown>).nodes = null;
    (analysis.structure as unknown as Record<string, unknown>).edges = null;
    const { parsed } = parseSnapshot(analysis);
    const outAnalysis = parsed.analysis as Record<string, unknown>;
    const outStructure = outAnalysis.structure as Record<string, unknown>;
    assert.equal(outStructure.nodes, null);
    assert.equal(outStructure.edges, null);
  });
  test("absent structure nodes and edges become null instead of empty arrays", () => {
    const analysis = completeAnalysis();
    delete (analysis.structure as unknown as Record<string, unknown>).nodes;
    delete (analysis.structure as unknown as Record<string, unknown>).edges;
    const { parsed } = parseSnapshot(analysis);
    const outAnalysis = parsed.analysis as Record<string, unknown>;
    const outStructure = outAnalysis.structure as Record<string, unknown>;
    assert.equal(outStructure.nodes, null);
    assert.equal(outStructure.edges, null);
  });
  test("null correlation dimensions stay null instead of becoming an empty object", () => {
    const analysis = completeAnalysis();
    (analysis.project_metrics!.correlation as unknown as Record<string, unknown>).dimensions = null;
    const { parsed } = parseSnapshot(analysis);
    const outAnalysis = parsed.analysis as Record<string, unknown>;
    const outMetrics = outAnalysis.project_metrics as Record<string, unknown>;
    const outCorrelation = outMetrics.correlation as Record<string, unknown>;
    assert.equal(outCorrelation.dimensions, null);
    assert.equal(outCorrelation.eligible_scope_count, 1);
  });
  test("absent correlation dimensions become null instead of an empty object", () => {
    const analysis = completeAnalysis();
    delete (analysis.project_metrics!.correlation as unknown as Record<string, unknown>).dimensions;
    const { parsed } = parseSnapshot(analysis);
    const outAnalysis = parsed.analysis as Record<string, unknown>;
    const outMetrics = outAnalysis.project_metrics as Record<string, unknown>;
    const outCorrelation = outMetrics.correlation as Record<string, unknown>;
    assert.equal(outCorrelation.dimensions, null);
    assert.equal(outCorrelation.eligible_scope_count, 1);
  });


import {
  escapeCsvCell,
  SCOPE_METRICS_CSV_HEADERS,
  serializeScopeMetricsCsv,
} from "./exportReport.ts";

test("escapeCsvCell: escapes commas, quotes, CR/LF, preserves Unicode, and maps null/undefined to empty", () => {
  assert.equal(escapeCsvCell(null), "");
  assert.equal(escapeCsvCell(undefined), "");
  assert.equal(escapeCsvCell(Number.NaN), "");
  assert.equal(escapeCsvCell(0), "0");
  assert.equal(escapeCsvCell(false), "false");
  assert.equal(escapeCsvCell("plain"), "plain");
  assert.equal(escapeCsvCell("a,b"), '"a,b"');
  assert.equal(escapeCsvCell('say "hi"'), '"say ""hi"""');
  assert.equal(escapeCsvCell("line1\nline2"), '"line1\nline2"');
  assert.equal(escapeCsvCell("line1\r\nline2"), '"line1\r\nline2"');
  assert.equal(escapeCsvCell("αβγ_日本語"), "αβγ_日本語");
});

test("serializeScopeMetricsCsv: preserves canonical order, empty null cells, and deterministic output", () => {
  const analysis = completeAnalysis();
  analysis.scope_metrics = [
    ...analysis.scope_metrics!,
    {
      scope_id: 'helper@10,"x"',
      name: "helper\nname",
      scope_type: "function",
      lineno: null,
      end_lineno: undefined,
      cyclomatic: {
        cyclomatic_status: "PARTIAL",
        cyclomatic_complexity: null,
        risk_rank: null,
        is_provisional: true,
        total_nodes: 2,
        total_edges: 1,
        reachable_nodes: 2,
        reachable_edges: 1,
        unreachable_basic_blocks: 0,
        decision_points: {},
        limitations: [],
      },
      structural: {
        statement_count: 1,
        top_level_statement_count: 1,
        ast_node_count: 4,
        ast_depth: 2,
        control_nesting_depth: 0,
        if_statement_count: 0,
        if_expression_count: 0,
        conditional_count: 0,
        boolean_operator_count: 0,
        assertion_count: 0,
        loop_count: 0,
        comprehension_count: 0,
        parameter_count: null,
        return_count: null,
        diagnostics: [],
      },
      halstead: {
        distinct_operators: 0,
        distinct_operands: 0,
        total_operators: 0,
        total_operands: 0,
        vocabulary: 0,
        length: 0,
        volume: null,
        difficulty: null,
        effort: null,
        theoretical_time_seconds: null,
        theoretical_delivered_bugs: null,
        volume_status: "UNDEFINED_EMPTY_VOCABULARY",
        difficulty_status: "UNDEFINED_ZERO_OPERANDS",
        effort_status: "UNDEFINED_DEPENDENCY",
        undefined_reasons: [],
        syntax_coverage_status: "FULL",
        unclassified_syntax_nodes: [],
        operator_inventory: {},
        operand_inventory: {},
      },
    },
  ];

  const csv1 = serializeScopeMetricsCsv(analysis);
  const csv2 = serializeScopeMetricsCsv(analysis);
  assert.equal(csv1, csv2);

  const lines = csv1.trimEnd().split("\n");
  assert.equal(lines[0], SCOPE_METRICS_CSV_HEADERS.join(","));
  assert.ok(lines[1].startsWith("fib@1,fib,function,"));
  assert.ok(SCOPE_METRICS_CSV_HEADERS.includes("if_statement_count"));
  assert.ok(SCOPE_METRICS_CSV_HEADERS.includes("if_expression_count"));
  assert.ok(SCOPE_METRICS_CSV_HEADERS.includes("boolean_operator_count"));
  assert.ok(SCOPE_METRICS_CSV_HEADERS.includes("assertion_count"));
  const headerIndex = new Map(SCOPE_METRICS_CSV_HEADERS.map((h, i) => [h, i]));
  const row1Cells = lines[1].split(",");
  assert.equal(row1Cells[headerIndex.get("if_statement_count")!], "1");
  assert.equal(row1Cells[headerIndex.get("if_expression_count")!], "0");
  assert.equal(row1Cells[headerIndex.get("boolean_operator_count")!], "0");
  assert.equal(row1Cells[headerIndex.get("assertion_count")!], "0");
  assert.ok(csv1.includes('"helper@10,""x"""'));
  assert.ok(csv1.includes('"helper\nname"'));
  // Null lineno/end_lineno/cyclomatic_complexity must be empty cells, not 0
  assert.ok(csv1.includes(',function,,,PARTIAL,,'));
  // No source code or credential metadata leaked
  assert.equal(csv1.includes("def fib"), false);
});

test("serializeScopeMetricsCsv: missing or empty scope_metrics emits header-only CSV", () => {
  const analysis = completeAnalysis();
  delete (analysis as unknown as Record<string, unknown>).scope_metrics;
  assert.equal(serializeScopeMetricsCsv(analysis), `${SCOPE_METRICS_CSV_HEADERS.join(",")}\n`);
});


import type { AnalysisSnapshot } from "./exportReport.ts";

test("field_presence distinguishes absent fields from explicitly empty values", () => {
  const analysis = completeAnalysis();
  analysis.unresolved_costs = [];
  delete (analysis as unknown as Record<string, unknown>).project_metrics;
  const fieldPresence = ["unresolved_costs"];

  const { parsed } = parseSnapshot(analysis, SOURCE, fieldPresence);
  const presence = parsed.field_presence as string[];
  const out = parsed.analysis as Record<string, unknown>;

  assert.ok(presence.includes("unresolved_costs"));
  assert.ok(!presence.includes("project_metrics"));
  assert.ok(!presence.includes("persistence_warning"));

  // The normalized payload remains backward-compatible.
  assert.deepEqual(out.unresolved_costs, []);
  assert.equal(out.project_metrics, null);
});

test("field_presence is sorted, unique, and excludes persistence warnings", () => {
  const analysis = completeAnalysis();
  const text = serializeAnalysisSnapshot({
    source: SOURCE,
    includeSource: true,
    analysis,
    generatedAt: GENERATED_AT,
    fieldPresence: [
      "statistics",
      "time_complexity",
      "statistics",
      "persistence_warning",
    ],
  });

  const parsed = JSON.parse(text) as AnalysisSnapshot;

  assert.deepEqual(parsed.field_presence, [
    "statistics",
    "time_complexity",
  ]);
});

test("versioned export supports typed JSON parse and round-trip", () => {
  const analysis = completeAnalysis();
  const text = serializeAnalysisSnapshot({
    source: SOURCE,
    includeSource: true,
    analysis,
    generatedAt: GENERATED_AT,
  });

  const parsed = JSON.parse(text) as AnalysisSnapshot;
  const roundTrip = JSON.parse(
    JSON.stringify(parsed),
  ) as AnalysisSnapshot;

  assert.equal(roundTrip.report_version, REPORT_VERSION);
  assert.equal(roundTrip.generated_at, GENERATED_AT);
  assert.deepEqual(roundTrip.source, { included: true, code: SOURCE });
  assert.equal(roundTrip.analysis.time_complexity, "O(2^n)");
  assert.deepEqual(roundTrip.field_presence, parsed.field_presence);
  assert.deepEqual(roundTrip, parsed);
});

test("persistence warnings are never included in exported analysis values", () => {
  const analysis = completeAnalysis();
  analysis.persistence_warning = "Internal database connection details";

  const { parsed } = parseSnapshot(analysis);
  const out = parsed.analysis as Record<string, unknown>;

  assert.equal(out.persistence_warning, null);
  assert.ok(
    !(parsed.field_presence as string[]).includes("persistence_warning"),
  );
  assert.equal(
    JSON.stringify(parsed).includes("Internal database connection details"),
    false,
  );
});
