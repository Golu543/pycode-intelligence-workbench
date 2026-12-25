import React from "react";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup, waitFor } from "@testing-library/react";
import type { AnalyzeResponse, HistoryDetail } from "@/types/analysis";

// Lightweight stand-ins for the editor and the heavy visual panels so the
// test exercises only the page's state flow (analyze -> edit -> stale).
vi.mock("@/components/CodeEditor", () => ({
  CodeEditor: (props: {
    code: string;
    onChange: (value: string) => void;
    onAnalyze: () => void;
    includeSource: boolean;
    onIncludeSourceChange: (checked: boolean) => void;
    onReset?: () => void;
  }) => (
    <div>
      <textarea
        aria-label="Python source"
        value={props.code}
        onChange={(event) => props.onChange(event.target.value)}
      />
      <label>
        <input
          type="checkbox"
          aria-label="Include source code in JSON export"
          checked={props.includeSource}
          onChange={(event) => props.onIncludeSourceChange(event.target.checked)}
        />
        Include source code in JSON export
      </label>
      <button onClick={props.onAnalyze}>Analyze Code</button>
      <button
        onClick={() => {
          props.onChange("");
          props.onReset?.();
        }}
      >
        Reset
      </button>
    </div>
  ),
}));
vi.mock("@/components/Navbar", () => ({
  Navbar: (props: {
    onOpenReport: () => void;
    onOpenHistory: () => void;
    hasResult: boolean;
  }) => (
    <div>
      <button onClick={props.onOpenHistory}>Open History</button>
      <button onClick={props.onOpenReport} disabled={!props.hasResult}>
        Export Report
      </button>
    </div>
  ),
}));
vi.mock("@/components/ComplexityOverview", () => ({
  ComplexityOverview: (props: { timeComplexity: string }) => (
    <div data-testid="time-complexity">{props.timeComplexity}</div>
  ),
}));
vi.mock("@/components/ReportModal", () => ({
  ReportModal: (props: { isOpen: boolean; code: string; result: AnalyzeResponse }) =>
    props.isOpen ? (
      <div>
        <pre data-testid="report-code">{props.code}</pre>
        <pre data-testid="report-result">{JSON.stringify(props.result)}</pre>
      </div>
    ) : null,
}));
vi.mock("@/components/StatisticsGrid", () => ({ StatisticsGrid: () => null }));
vi.mock("@/components/metrics/MetricsOverview", () => ({ MetricsOverview: () => null }));
vi.mock("@/components/metrics/ProjectCorrelationSection", () => ({
  ProjectCorrelationSection: () => null,
}));
vi.mock("@/components/metrics/ScopeMetricsTable", () => ({ ScopeMetricsTable: () => null }));
vi.mock("@/components/ComplexityChart", () => ({ ComplexityChart: () => null }));
vi.mock("@/components/StructureFlow", () => ({ StructureFlow: () => null }));
vi.mock("@/components/CallGraphExplorer", () => ({ CallGraphExplorer: () => null }));
vi.mock("@/components/ReasoningPanel", () => ({ ReasoningPanel: () => null }));
vi.mock("@/components/HistoryDrawer", () => ({
  HistoryDrawer: (props: {
    isOpen: boolean;
    onSelectSubmission: (id: string) => void;
  }) =>
    props.isOpen ? (
      <button onClick={() => props.onSelectSubmission("history-1")}>
        Restore History Record
      </button>
    ) : null,
}));

vi.mock("@/lib/api", () => ({
  analyzeCode: vi.fn(),
  checkBackendHealth: vi.fn(),
  getHistoryDetail: vi.fn(),
}));

import { analyzeCode, checkBackendHealth, getHistoryDetail } from "@/lib/api";
import { CODE_EXAMPLES } from "@/lib/examples";
import { isAnalysisStale } from "@/components/StaleResultNotice";
import Home from "./page";

const mockedAnalyzeCode = vi.mocked(analyzeCode);
const mockedHealth = vi.mocked(checkBackendHealth);
const mockedHistoryDetail = vi.mocked(getHistoryDetail);

function resultFor(timeComplexity: string): AnalyzeResponse {
  return {
    success: true,
    generated_at: "2026-12-19T00:00:00.000Z",
    field_presence: ["success", "time_complexity", "space_complexity", "confidence", "complexity_reasoning", "statistics", "structure", "graph", "detected_patterns", "optimization_suggestions", "scope_metrics"],
    time_complexity: timeComplexity,
    space_complexity: "O(1)",
    confidence: "HIGH",
    complexity_reasoning: "",
    statistics: { max_nesting_depth: 1 },
    structure: {},
    graph: {},
    detected_patterns: [],
    optimization_suggestions: [],
    scope_metrics: [],
  } as unknown as AnalyzeResponse;
}

const ORIGINAL = CODE_EXAMPLES[0].code;
const EDITED = ORIGINAL + "\n# edited after analysis\n";

async function analyzeAndWait(expectedComplexity: string) {
  fireEvent.click(screen.getByRole("button", { name: "Analyze Code" }));
  await waitFor(() =>
    expect(screen.getByTestId("time-complexity").textContent).toBe(expectedComplexity)
  );
}

function editSource(value: string) {
  fireEvent.change(screen.getByLabelText("Python source"), { target: { value } });
}

describe("isAnalysisStale", () => {
  it("is false without an analyzed source and when the source matches", () => {
    expect(isAnalysisStale(null, "x = 1")).toBe(false);
    expect(isAnalysisStale(undefined, "x = 1")).toBe(false);
    expect(isAnalysisStale("x = 1", "x = 1")).toBe(false);
  });

  it("is true for any difference, including whitespace", () => {
    expect(isAnalysisStale("x = 1", "x = 2")).toBe(true);
    expect(isAnalysisStale("x = 1", "x = 1\n")).toBe(true);
    expect(isAnalysisStale("x = 1", "")).toBe(true);
  });
});

describe("Home analysis outcomes", () => {
  beforeEach(() => {
    mockedAnalyzeCode.mockReset();
  });

  afterEach(cleanup);

  it.each(["COMPLETE", "PARTIAL"] as const)("keeps the dashboard for %s results", async (status) => {
    mockedAnalyzeCode.mockResolvedValueOnce({
      ...resultFor("O(n)"),
      analysis_status: status,
      analysis_complete: status === "COMPLETE",
    });
    render(<Home />);
    await analyzeAndWait("O(n)");
    expect(screen.queryByText("Unsupported analysis")).toBeNull();
  });

  it("replaces a previous result with diagnostics, not a final bound", async () => {
    mockedAnalyzeCode.mockResolvedValueOnce(resultFor("O(n²)")).mockResolvedValueOnce({
      ...resultFor("Unknown"),
      success: false,
      analysis_status: "UNSUPPORTED",
      confidence: "UNSUPPORTED",
      complexity_reasoning: "Cannot prove argument reduction.",
      confidence_reasons: ["Mutual recursion"],
      limitations: ["No closed form"],
      known_time_complexity: "O(1)",
      known_space_complexity: "O(n)",
      unresolved_costs: [{ operation: "merge", line: 7, reason: "Unknown size" }],
      unresolved_calls: [{ callee_name: "external", line_number: 9, reason: "Missing definition" }],
    });
    render(<Home />);
    await analyzeAndWait("O(n²)");
    fireEvent.click(screen.getByRole("button", { name: "Analyze Code" }));
    const panel = await screen.findByRole("region", { name: "Unsupported analysis" });
    for (const text of [
      "UNSUPPORTED", "Cannot prove argument reduction.", "Mutual recursion", "No closed form",
      "O(1)", "O(n)", "merge", "Unknown size", "external", "Missing definition",
    ]) {
      expect(panel.textContent).toContain(text);
    }
    expect(screen.queryByTestId("analysis-dashboard")).toBeNull();
    expect(screen.getByText("Export Report").hasAttribute("disabled")).toBe(true);
    expect(screen.queryByText(/Parsing Notice/)).toBeNull();
  });

  it("handles missing optional diagnostics and clears them on a transport failure", async () => {
    mockedAnalyzeCode.mockResolvedValueOnce({
      ...resultFor("Unknown"),
      success: false,
      analysis_status: "UNSUPPORTED",
      confidence: "UNSUPPORTED",
    }).mockRejectedValueOnce(new Error("Network unavailable"));
    render(<Home />);
    fireEvent.click(screen.getByRole("button", { name: "Analyze Code" }));
    await screen.findByText("Unsupported analysis");
    expect(screen.queryByText("Unresolved calls")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Analyze Code" }));
    await screen.findByText("Network unavailable");
    expect(screen.queryByText("Unsupported analysis")).toBeNull();
    expect(screen.queryByText(/Parsing Notice/)).toBeNull();
  });

  it("keeps invalid Python in the syntax alert", async () => {
    mockedAnalyzeCode.mockResolvedValueOnce({
      ...resultFor("Unknown"),
      success: false,
      error: { line: 1, column: 12, message: "invalid syntax", snippet: "def broken(:" },
    });
    render(<Home />);
    fireEvent.click(screen.getByRole("button", { name: "Analyze Code" }));
    await screen.findByText(/Syntax Error on Line 1, Column 12: invalid syntax/);
    expect(screen.queryByText("Unsupported analysis")).toBeNull();
    expect(screen.queryByTestId("analysis-dashboard")).toBeNull();
  });
});

describe("Home stale analysis results", () => {
  beforeEach(() => {
    mockedHealth.mockResolvedValue({
      status: "healthy",
      database: { connected: true, type: "SQLite" },
    } as Awaited<ReturnType<typeof checkBackendHealth>>);
    mockedAnalyzeCode.mockReset();
    mockedHistoryDetail.mockReset();
  });

  afterEach(() => {
    cleanup();
  });

  it("shows no stale notice right after analyzing", async () => {
    mockedAnalyzeCode.mockResolvedValueOnce(resultFor("O(n²)"));
    render(<Home />);
    await analyzeAndWait("O(n²)");

    expect(screen.queryByTestId("stale-result-notice")).toBeNull();
    expect(screen.getByTestId("analysis-dashboard").getAttribute("data-stale")).toBeNull();
  });

  it("marks the dashboard stale after the editor source changes", async () => {
    mockedAnalyzeCode.mockResolvedValueOnce(resultFor("O(n²)"));
    render(<Home />);
    await analyzeAndWait("O(n²)");

    editSource(EDITED);

    const notice = screen.getByTestId("stale-result-notice");
    expect(notice.getAttribute("role")).toBe("status");
    expect(notice.textContent).toContain("Results are from a previous version of the code");
    expect(notice.textContent).toContain("Re-run Analyze");
    expect(screen.getByTestId("analysis-dashboard").getAttribute("data-stale")).toBe("true");
    // The old result is kept visible (dimmed), not silently replaced.
    expect(screen.getByTestId("time-complexity").textContent).toBe("O(n²)");
  });

  it("clears the stale state when the source is changed back", async () => {
    mockedAnalyzeCode.mockResolvedValueOnce(resultFor("O(n²)"));
    render(<Home />);
    await analyzeAndWait("O(n²)");

    editSource(EDITED);
    expect(screen.getByTestId("stale-result-notice")).toBeTruthy();

    editSource(ORIGINAL);
    expect(screen.queryByTestId("stale-result-notice")).toBeNull();
  });

  it("re-analyzes the current editor source from the notice", async () => {
    mockedAnalyzeCode
      .mockResolvedValueOnce(resultFor("O(n²)"))
      .mockResolvedValueOnce(resultFor("O(n)"));
    render(<Home />);
    await analyzeAndWait("O(n²)");

    editSource(EDITED);
    fireEvent.click(screen.getByRole("button", { name: "Re-run Analyze" }));

    await waitFor(() => expect(screen.getByTestId("time-complexity").textContent).toBe("O(n)"));
    expect(mockedAnalyzeCode).toHaveBeenLastCalledWith(EDITED, undefined, false, null);
    expect(screen.queryByTestId("stale-result-notice")).toBeNull();
  });

  it("keeps the report export tied to the analyzed source snapshot", async () => {
    mockedAnalyzeCode.mockResolvedValueOnce(resultFor("O(n²)"));
    render(<Home />);
    await analyzeAndWait("O(n²)");

    editSource(EDITED);
    fireEvent.click(screen.getByRole("button", { name: "Export Report" }));

    expect(screen.getByTestId("report-code").textContent).toBe(ORIGINAL);
  });

  it("shows no stale notice after reset", async () => {
    mockedAnalyzeCode.mockResolvedValueOnce(resultFor("O(n²)"));
    render(<Home />);
    await analyzeAndWait("O(n²)");

    fireEvent.click(screen.getByRole("button", { name: "Reset" }));

    expect(screen.queryByTestId("stale-result-notice")).toBeNull();
    expect(screen.queryByTestId("analysis-dashboard")).toBeNull();
  });

  it("passes the source inclusion setting to the analysis API", async () => {
    mockedAnalyzeCode.mockResolvedValueOnce(resultFor("O(n²)"));
    render(<Home />);

    fireEvent.click(screen.getByLabelText("Include source code in JSON export"));
    await analyzeAndWait("O(n²)");

    expect(mockedAnalyzeCode).toHaveBeenLastCalledWith(ORIGINAL, undefined, true, null);
  });

  it("restores modern history comparison snapshots and exports the restored result", async () => {
    const detail = {
      id: "history-1",
      submission_id: "history-1",
      title: "Modern analysis",
      code_snippet: "print('modern')",
      code: "print('modern')",
      time_complexity: "O(1)",
      space_complexity: "O(1)",
      confidence: "HIGH",
      created_at: "2026-12-22T00:00:00.000Z",
      complexity_reasoning: "Persisted reasoning",
      statistics: { function_count: 1 },
      structure: {},
      graph_data: {},
      detected_patterns: [],
      optimization_suggestions: [],
      comparison_snapshot: {
        schema_version: "1.0.0",
        headline: {
          time_complexity: "O(n log n)",
          tight_bound: "Theta(n log n)",
          space_complexity: "O(n)",
          confidence: "MEDIUM",
          analysis_status: "PARTIAL",
          analysis_complete: false,
          cost_model_complete: false,
        },
        statistics: { function_count: 4 },
        detected_patterns: ["recursion"],
        unresolved_costs: [{ function_name: "helper" }],
        unresolved_calls: [{ name: "external_call" }],
        space_breakdown: {
          auxiliary: "O(n)",
          recursion_stack: "O(log n)",
          output: "O(1)",
          total_retained: "O(n)",
        },
        recurrence: {
          present: true,
          is_solved: true,
          branching_factor: 2,
          total_call_sites: 2,
          derivation_steps: [],
        },
        scope_metrics: [{ name: "main", time_complexity: "O(n log n)" }],
        project_metrics: {
          total_scopes: 1,
          procedural_scopes: 1,
          module_scopes: 0,
          class_scopes: 0,
        },
      },
      analysis_snapshot: {
        schema_version: "1.0.0",
        generated_at: "2026-12-22T00:00:00.000Z",
        source: { included: true, code: "print('original source')" },
        field_presence: ["time_complexity", "analysis_status"],
        analysis: {
          complexity_reasoning: "Restored detailed reasoning",
          functions: [{ name: "main" }],
          loops: [{ type: "for" }],
          recursion: { present: true },
          analysis_scope: "module",
        },
      },
    } as unknown as HistoryDetail;

    mockedHistoryDetail.mockResolvedValueOnce(detail);

    render(<Home />);
    fireEvent.click(screen.getByRole("button", { name: "Open History" }));
    fireEvent.click(screen.getByRole("button", { name: "Restore History Record" }));

    await waitFor(() =>
      expect(screen.getByTestId("time-complexity").textContent).toBe("O(n log n)")
    );

    fireEvent.click(screen.getByRole("button", { name: "Export Report" }));

    const report = JSON.parse(
      screen.getByTestId("report-result").textContent || "{}"
    ) as AnalyzeResponse;

    expect(report.analysis_status).toBe("PARTIAL");
    expect(report.analysis_complete).toBe(false);
    expect(report.cost_model_complete).toBe(false);
    expect(report.analysis_scope).toBe("module");
    expect(report.detected_patterns).toEqual(["recursion"]);
    expect(report.unresolved_costs).toHaveLength(1);
    expect(report.unresolved_calls).toHaveLength(1);
    expect(report.recurrence).toBeTruthy();
    expect(report.space_breakdown).toBeTruthy();
    expect(report.scope_metrics).toHaveLength(1);
    expect(report.project_metrics).toBeTruthy();
    expect(report.functions).toHaveLength(1);
    expect(screen.getByTestId("report-code").textContent).toBe("print('original source')");
  });

  it("uses an explicit legacy fallback when a history snapshot is missing", async () => {
    const detail = {
      id: "history-1",
      submission_id: "history-1",
      title: "Legacy analysis",
      code_snippet: "print('legacy')",
      code: "print('legacy')",
      time_complexity: "O(n)",
      space_complexity: "O(1)",
      confidence: "HIGH",
      created_at: "2026-12-20T00:00:00.000Z",
      complexity_reasoning: "Legacy reasoning",
      statistics: { function_count: 1 },
      structure: {},
      graph_data: {},
      detected_patterns: [],
      optimization_suggestions: [],
      comparison_snapshot: null,
      analysis_snapshot: null,
    } as unknown as HistoryDetail;

    mockedHistoryDetail.mockResolvedValueOnce(detail);

    render(<Home />);
    fireEvent.click(screen.getByRole("button", { name: "Open History" }));
    fireEvent.click(screen.getByRole("button", { name: "Restore History Record" }));

    await waitFor(() =>
      expect(screen.getByTestId("time-complexity").textContent).toBe("O(n)")
    );

    fireEvent.click(screen.getByRole("button", { name: "Export Report" }));

    const report = JSON.parse(
      screen.getByTestId("report-result").textContent || "{}"
    ) as AnalyzeResponse;

    expect(report.analysis_status).toBe("LEGACY_RECORD");
    expect(report.analysis_scope).toBe("legacy_unknown");
    expect(report.analysis_complete).toBeNull();
    expect(report.functions).toEqual([]);
    expect(report.loops).toEqual([]);
    expect(report.recursion).toEqual({});
    expect(screen.getByTestId("report-code").textContent).toBe("print('legacy')");
  });

});
