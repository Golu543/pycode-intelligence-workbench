import React from "react";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup, waitFor } from "@testing-library/react";
import type { AnalyzeResponse } from "@/types/analysis";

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
  Navbar: (props: { onOpenReport: () => void; hasResult: boolean }) => (
    <button onClick={props.onOpenReport} disabled={!props.hasResult}>
      Export Report
    </button>
  ),
}));
vi.mock("@/components/ComplexityOverview", () => ({
  ComplexityOverview: (props: { timeComplexity: string }) => (
    <div data-testid="time-complexity">{props.timeComplexity}</div>
  ),
}));
vi.mock("@/components/ReportModal", () => ({
  ReportModal: (props: { isOpen: boolean; code: string; result: AnalyzeResponse }) =>
    props.isOpen ? <pre data-testid="report-code">{props.code}</pre> : null,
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
vi.mock("@/components/HistoryDrawer", () => ({ HistoryDrawer: () => null }));

vi.mock("@/lib/api", () => ({
  analyzeCode: vi.fn(),
  checkBackendHealth: vi.fn(),
  getHistoryDetail: vi.fn(),
}));

import { analyzeCode, checkBackendHealth } from "@/lib/api";
import { CODE_EXAMPLES } from "@/lib/examples";
import { isAnalysisStale } from "@/components/StaleResultNotice";
import Home from "./page";

const mockedAnalyzeCode = vi.mocked(analyzeCode);
const mockedHealth = vi.mocked(checkBackendHealth);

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

describe("Home stale analysis results", () => {
  beforeEach(() => {
    mockedHealth.mockResolvedValue({
      status: "healthy",
      database: { connected: true, type: "SQLite" },
    } as Awaited<ReturnType<typeof checkBackendHealth>>);
    mockedAnalyzeCode.mockReset();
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
    expect(mockedAnalyzeCode).toHaveBeenLastCalledWith(EDITED, undefined, false);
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

    expect(mockedAnalyzeCode).toHaveBeenLastCalledWith(ORIGINAL, undefined, true);
  });
});
