"use client";

import React, { useState, useEffect } from "react";
import { CodeEditor } from "@/components/CodeEditor";
import { UnsupportedAnalysis } from "@/components/UnsupportedAnalysis";
import { ComplexityOverview } from "@/components/ComplexityOverview";
import { StatisticsGrid } from "@/components/StatisticsGrid";
import { MetricsOverview } from "@/components/metrics/MetricsOverview";
import { ProjectCorrelationSection } from "@/components/metrics/ProjectCorrelationSection";
import { ScopeMetricsTable } from "@/components/metrics/ScopeMetricsTable";
import { ComplexityChart } from "@/components/ComplexityChart";
import { StructureFlow } from "@/components/StructureFlow";
import { CallGraphExplorer } from "@/components/CallGraphExplorer";
import { ReasoningPanel } from "@/components/ReasoningPanel";
import { HistoryDrawer } from "@/components/HistoryDrawer";
import { ProvenanceDetails } from "@/components/ProvenanceDetails";
import { ReportModal } from "@/components/ReportModal";
import { StaleResultNotice, isAnalysisStale } from "@/components/StaleResultNotice";
import { Navbar } from "@/components/Navbar";
import { CODE_EXAMPLES, CodeExample } from "@/lib/examples";
import { analyzeCode, checkBackendHealth, getHistoryDetail, getProjects, createProject, Project } from "@/lib/api";
import { AnalyzeResponse } from "@/types/analysis";
import {
  AlertTriangle,
  Code2,
  TrendingUp,
  Network,
  GitFork,
  Sparkles,
} from "lucide-react";

export default function Home() {
  const [code, setCode] = useState(CODE_EXAMPLES[0].code);
  const [includeSource, setIncludeSource] = useState(false);
  const [projects, setProjects] = useState<Project[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState("");
  const [newProjectName, setNewProjectName] = useState("");
  const [isCreatingProject, setIsCreatingProject] = useState(false);
  const [activeTab, setActiveTab] = useState<"chart" | "structure" | "call_graph">("chart");
  const [selectedScopeId, setSelectedScopeId] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [analysisResult, setAnalysisResult] = useState<AnalyzeResponse | null>(null);
  // The exact pair from one analysis: the response, the source it was
  // produced from, and the canonical backend timestamp. The report modal
  // exports this snapshot, never the live editor text.
  const [analysisSnapshot, setAnalysisSnapshot] = useState<{
    result: AnalyzeResponse;
    code: string;
    includeSource: boolean;
    generatedAt: string;
    fieldPresence: string[];
  } | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [isHistoryOpen, setIsHistoryOpen] = useState(false);
  const [isReportOpen, setIsReportOpen] = useState(false);
  const [backendHealth, setBackendHealth] = useState({
    status: "checking",
    dbConnected: false,
    dbType: "Checking...",
  });

  // The snapshot holds the exact source that produced analysisResult (both
  // are set together on analyze/restore and cleared together on reset).
  // When the editor no longer matches it, the dashboard is marked stale.
  const isResultStale =
    analysisResult !== null &&
    (isAnalysisStale(analysisSnapshot?.code, code) ||
      analysisSnapshot?.includeSource !== includeSource);

  // Verify backend health on mount
  useEffect(() => {
    const checkHealth = async () => {
      try {
        const health = await checkBackendHealth();
        setBackendHealth({
          status: health.status,
          dbConnected: health.database.connected,
          dbType: health.database.type,
        });
      } catch {
        setBackendHealth({
          status: "offline",
          dbConnected: false,
          dbType: "Disconnected",
        });
      }
    };
    void checkHealth();
    const interval = setInterval(checkHealth, 15000);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    const loadProjects = async () => {
      try {
        setProjects(await getProjects());
      } catch {
        // Preserve standalone analysis if project loading fails.
      }
    };
    void loadProjects();
  }, []);

  const handleCreateProject = async () => {
    const name = newProjectName.trim();
    if (!name || isCreatingProject) return;

    setIsCreatingProject(true);
    setErrorMessage(null);
    try {
      const project = await createProject(name);
      setProjects((current) => [...current, project]);
      setSelectedProjectId(project.id);
      setNewProjectName("");
    } catch (err: unknown) {
      setErrorMessage(err instanceof Error ? err.message : "Could not create project.");
    } finally {
      setIsCreatingProject(false);
    }
  };

  const handleAnalyze = async () => {
    if (!code.trim() || isLoading) return;
    setIsLoading(true);
    setErrorMessage(null);

    try {
      const res = await analyzeCode(code, undefined, includeSource, selectedProjectId || null);
      if (!res.generated_at || !Array.isArray(res.field_presence)) {
        throw new Error("Analysis response is missing export metadata.");
      }
      setAnalysisResult(res);
      setAnalysisSnapshot({
        result: res,
        code,
        includeSource,
        generatedAt: res.generated_at,
        fieldPresence: res.field_presence,
      });
      if (!res.success && res.error) {
        setErrorMessage(
          `Syntax Error on Line ${res.error.line}, Column ${res.error.column}: ${res.error.message}`
        );
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Failed to connect to Python static analysis service.";
      setAnalysisResult(null);
      setAnalysisSnapshot(null);
      setErrorMessage(msg);
    } finally {
      setIsLoading(false);
    }
  };

  const handleReset = () => {
    setCode("");
    setAnalysisResult(null);
    setAnalysisSnapshot(null);
    setErrorMessage(null);
  };

  const handleSelectExample = (example: CodeExample) => {
    setCode(example.code);
    setErrorMessage(null);
  };

  const handleRestoreFromHistory = async (submissionId: string) => {
    try {
      setIsLoading(true);

      const detail = await getHistoryDetail(submissionId);
      const persisted = detail.analysis_snapshot;
      const comparison = detail.comparison_snapshot;

      const isRecord = (value: unknown): value is Record<string, unknown> =>
        typeof value === "object" && value !== null && !Array.isArray(value);

      // The backend currently persists comparison snapshot schema 1.0.0.
      // Unknown versions must not be interpreted as if they were compatible.
      const comparisonSupported =
        isRecord(comparison) && comparison.schema_version === "1.0.0";

      const headline =
        comparisonSupported && isRecord(comparison.headline)
          ? comparison.headline
          : {};

      const persistedAnalysis =
        persisted?.analysis && isRecord(persisted.analysis)
          ? persisted.analysis
          : null;

      const legacyResult: AnalyzeResponse = {
        success: true,
        time_complexity: detail.time_complexity,
        space_complexity: detail.space_complexity,
        confidence: detail.confidence as AnalyzeResponse["confidence"],
        complexity_reasoning: detail.complexity_reasoning,
        statistics: detail.statistics,
        structure: detail.structure,
        graph: detail.graph_data,
        detected_patterns: detail.detected_patterns,
        optimization_suggestions: detail.optimization_suggestions,
        functions: [],
        loops: [],
        recursion: {},
        analysis_scope: "legacy_unknown",
        analysis_complete: null,
        analysis_status: "LEGACY_RECORD",
        submission_id: detail.submission_id,
        provenance: detail.provenance ?? null,
      };

      // Keep the detailed persisted analysis whenever it is available.
      // Older records without that envelope use the explicit legacy result.
      const restoredResult: AnalyzeResponse = {
        ...legacyResult,
        ...(persistedAnalysis ?? {}),
        success: true,
        submission_id: detail.submission_id,
        provenance: detail.provenance ?? (
          persistedAnalysis?.provenance as AnalyzeResponse["provenance"]
        ) ?? null,
      } as AnalyzeResponse;

      if (comparisonSupported) {
        restoredResult.time_complexity =
          typeof headline.time_complexity === "string"
            ? headline.time_complexity
            : restoredResult.time_complexity;

        restoredResult.tight_bound =
          typeof headline.tight_bound === "string"
            ? headline.tight_bound
            : restoredResult.tight_bound;

        restoredResult.space_complexity =
          typeof headline.space_complexity === "string"
            ? headline.space_complexity
            : restoredResult.space_complexity;

        if (
          headline.confidence === "HIGH" ||
          headline.confidence === "MEDIUM" ||
          headline.confidence === "LOW" ||
          headline.confidence === "UNSUPPORTED"
        ) {
          restoredResult.confidence = headline.confidence;
        }

        if (
          headline.analysis_status === "COMPLETE" ||
          headline.analysis_status === "PARTIAL" ||
          headline.analysis_status === "UNSUPPORTED" ||
          headline.analysis_status === "LEGACY_RECORD"
        ) {
          restoredResult.analysis_status = headline.analysis_status;
        }

        if (typeof headline.analysis_complete === "boolean" ||
            headline.analysis_complete === null) {
          restoredResult.analysis_complete = headline.analysis_complete;
        }

        if (typeof headline.cost_model_complete === "boolean" ||
            headline.cost_model_complete === null) {
          restoredResult.cost_model_complete = headline.cost_model_complete;
        }

        if (isRecord(comparison.statistics)) {
          restoredResult.statistics =
            comparison.statistics as unknown as AnalyzeResponse["statistics"];
        }

        if (Array.isArray(comparison.detected_patterns)) {
          restoredResult.detected_patterns =
            comparison.detected_patterns as string[];
        }

        if (Array.isArray(comparison.unresolved_costs)) {
          restoredResult.unresolved_costs =
            comparison.unresolved_costs as AnalyzeResponse["unresolved_costs"];
        }

        if (Array.isArray(comparison.unresolved_calls)) {
          restoredResult.unresolved_calls =
            comparison.unresolved_calls as AnalyzeResponse["unresolved_calls"];
        }

        if (isRecord(comparison.space_breakdown)) {
          restoredResult.space_breakdown =
            comparison.space_breakdown as unknown as AnalyzeResponse["space_breakdown"];
        }

        if (isRecord(comparison.recurrence)) {
          restoredResult.recurrence =
            comparison.recurrence as unknown as AnalyzeResponse["recurrence"];
        }

        if (Array.isArray(comparison.scope_metrics)) {
          restoredResult.scope_metrics =
            comparison.scope_metrics as AnalyzeResponse["scope_metrics"];
        }

        if (isRecord(comparison.project_metrics)) {
          restoredResult.project_metrics =
            comparison.project_metrics as unknown as AnalyzeResponse["project_metrics"];
        }
      }

      const restoredIncludeSource = persisted?.source?.included === true;
      const restoredCode =
        restoredIncludeSource && typeof persisted?.source?.code === "string"
          ? persisted.source.code
          : detail.code;

      const restoredFieldPresence = Array.isArray(persisted?.field_presence)
        ? persisted.field_presence
        : [
            "time_complexity",
            "space_complexity",
            "confidence",
            "complexity_reasoning",
            "statistics",
            "structure",
            "graph",
            "detected_patterns",
            "optimization_suggestions",
            "submission_id",
            ...(detail.provenance !== undefined ? ["provenance"] : []),
          ];

      setIncludeSource(restoredIncludeSource);
      setCode(restoredCode);
      setAnalysisResult(restoredResult);
      setAnalysisSnapshot({
        result: restoredResult,
        code: restoredCode,
        includeSource: restoredIncludeSource,
        generatedAt: persisted?.generated_at || detail.created_at,
        fieldPresence: restoredFieldPresence,
      });
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Unknown error";
      setErrorMessage("Could not retrieve past analysis record: " + msg);
    } finally {
      setIsLoading(false);
    }
  };

  const unsupported = analysisResult?.analysis_status === "UNSUPPORTED";

  return (
    <div className="min-h-screen bg-[#09090b] text-zinc-100 flex flex-col font-sans selection:bg-emerald-500/20 selection:text-emerald-300">
      {/* Top Navigation */}
      <Navbar
        backendStatus={backendHealth}
        onOpenHistory={() => setIsHistoryOpen(true)}
        onOpenReport={() => setIsReportOpen(true)}
        hasResult={!!analysisResult && analysisResult.success && !unsupported}
      />

      {/* Main Workspace */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Monaco Code Editor */}
        <section className="lg:col-span-5 flex flex-col lg:sticky lg:top-20 lg:h-[calc(100vh-6rem)] h-[550px] sm:h-[650px]">
          <div className="mb-3 rounded-xl border border-zinc-800 bg-zinc-900/60 p-3 space-y-3">
            <select
              value={selectedProjectId}
              onChange={(event) => setSelectedProjectId(event.target.value)}
              aria-label="Select project"
              className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-200"
            >
              <option value="">Standalone analysis (no project)</option>
              {projects.map((project) => (
                <option key={project.id} value={project.id}>{project.name}</option>
              ))}
            </select>
            <div className="flex gap-2">
              <input
                value={newProjectName}
                onChange={(event) => setNewProjectName(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter") void handleCreateProject();
                }}
                placeholder="New project name"
                aria-label="New project name"
                className="min-w-0 flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-200"
              />
              <button
                type="button"
                onClick={() => void handleCreateProject()}
                disabled={!newProjectName.trim() || isCreatingProject}
                className="rounded-lg bg-emerald-600 px-3 py-2 text-xs font-semibold text-white disabled:opacity-50"
              >
                {isCreatingProject ? "Creating..." : "Create project"}
              </button>
            </div>
          </div>

          <CodeEditor
            code={code}
            onChange={setCode}
            onAnalyze={handleAnalyze}
            includeSource={includeSource}
            onIncludeSourceChange={setIncludeSource}
            onReset={handleReset}
            isLoading={isLoading}
            onSelectExample={handleSelectExample}
          />
        </section>

        {/* Right Column: Visual Complexity Dashboard */}
        <section className="lg:col-span-7 flex flex-col space-y-5">
          {/* Request or syntax error */}
          {errorMessage && (
            <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs flex items-start gap-3 shadow-lg">
              <AlertTriangle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <div className="font-semibold text-rose-200">
                  {analysisResult?.error ? "Static Analysis Parsing Notice" : "Request failed"}
                </div>
                <p className="font-mono">{errorMessage}</p>
                {analysisResult?.error?.snippet && (
                  <div className="p-2 rounded bg-black/40 border border-rose-500/20 font-mono text-[11px] text-zinc-300 mt-2">
                    Line {analysisResult.error.line}: {analysisResult.error.snippet}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Loading State */}
          {isLoading && (
            <div className="flex-1 min-h-[400px] flex flex-col items-center justify-center bg-zinc-900/40 border border-zinc-800 rounded-xl p-8 text-center">
              <div className="relative mb-4">
                <div className="w-12 h-12 rounded-full border-2 border-emerald-500/20 border-t-emerald-400 animate-spin" />
                <Sparkles className="w-5 h-5 text-emerald-400 absolute inset-0 m-auto animate-pulse" />
              </div>
              <h3 className="text-sm font-semibold text-zinc-200 mb-1">
                Analyzing Python Source Code
              </h3>
              <p className="text-xs text-zinc-400 max-w-sm">
                Parsing AST nodes, tracing loop bounds, detecting recursive branches, and deriving asymptotic growth...
              </p>
            </div>
          )}

          {/* Empty State */}
          {!isLoading && !analysisResult && !errorMessage && (
            <div className="flex-1 min-h-[500px] flex flex-col items-center justify-center bg-zinc-900/40 border border-zinc-800 rounded-xl p-8 text-center">
              <div className="w-14 h-14 rounded-2xl bg-zinc-800/80 border border-zinc-700/60 flex items-center justify-center text-zinc-400 mb-4 shadow-inner">
                <Code2 className="w-7 h-7 text-emerald-400" />
              </div>
              <h3 className="text-base font-semibold text-zinc-200 mb-1">
                Ready for Static Complexity Inspection
              </h3>
              <p className="text-xs text-zinc-400 max-w-md leading-relaxed mb-6">
                Paste Python source code into the Monaco Editor or pick an example preset, then click{" "}
                <span className="text-emerald-400 font-medium">Analyze Code</span> to derive time & space complexity, AST flow graph, and theoretical growth curves.
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 w-full max-w-md text-left">
                <div className="p-3 rounded-lg bg-zinc-950/60 border border-zinc-800/80">
                  <div className="text-[11px] font-semibold text-zinc-300">Deterministic AST</div>
                  <div className="text-[10px] text-zinc-500 mt-0.5">No arbitrary execution; safe static parsing</div>
                </div>
                <div className="p-3 rounded-lg bg-zinc-950/60 border border-zinc-800/80">
                  <div className="text-[11px] font-semibold text-zinc-300">Asymptotic Bounds</div>
                  <div className="text-[10px] text-zinc-500 mt-0.5">O(1), O(log n), O(n), O(n²), O(2^n)</div>
                </div>
                <div className="p-3 rounded-lg bg-zinc-950/60 border border-zinc-800/80">
                  <div className="text-[11px] font-semibold text-zinc-300">PostgreSQL History</div>
                  <div className="text-[10px] text-zinc-500 mt-0.5">Saved automatically to database</div>
                </div>
              </div>
            </div>
          )}

          {/* Stale Result Notice: the editor changed after this analysis */}
          {!isLoading && isResultStale && (
            <StaleResultNotice onReanalyze={handleAnalyze} isLoading={isLoading} />
          )}

          {/* Active Analysis Dashboard */}
          {!isLoading && unsupported && !analysisResult.error && (
            <UnsupportedAnalysis result={analysisResult} />
          )}

          {!isLoading && analysisResult && analysisResult.success && !unsupported && (
            <div
              data-testid="analysis-dashboard"
              data-stale={isResultStale ? "true" : undefined}
              className={`space-y-4 transition-opacity ${isResultStale ? "opacity-60" : ""}`}
            >
              {/* Persistence Failure Warning */}
              {analysisResult.persistence_status === "failed" && (
                <div
                  role="alert"
                  className="p-3.5 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-200 text-xs flex items-start gap-3"
                >
                  <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                  <div className="space-y-0.5">
                    <div className="font-semibold text-amber-100">
                      History Not Saved
                    </div>
                    <p className="text-amber-200/90">
                      {analysisResult.persistence_warning ??
                        "Analysis succeeded, but saving to history failed."}
                    </p>
                  </div>
                </div>
              )}

              {/* 1. Complexity Metric Cards */}
              <ComplexityOverview
                timeComplexity={analysisResult.time_complexity}
                tightBound={analysisResult.tight_bound}
                spaceComplexity={analysisResult.space_complexity}
                spaceBreakdown={analysisResult.space_breakdown}
                confidence={analysisResult.confidence}
                maxNesting={analysisResult.statistics.max_nesting_depth}
                analysisScope={analysisResult.analysis_scope}
                analysisTarget={analysisResult.analysis_target}
                analysisComplete={analysisResult.analysis_complete}
                analysisStatus={analysisResult.analysis_status}
                knownTimeComplexity={analysisResult.known_time_complexity}
                knownSpaceComplexity={analysisResult.known_space_complexity}
              />

              {/* 2. Analysis Statistics */}
              <StatisticsGrid stats={analysisResult.statistics} />

              {/* 3. Phase 1B.2 Project Metrics & Correlations */}
              <MetricsOverview metrics={analysisResult.project_metrics} />
              <ProjectCorrelationSection
                correlation={analysisResult.project_metrics?.correlation}
                hasProjectMetrics={Boolean(analysisResult.project_metrics)}
                scopes={analysisResult.scope_metrics}
              />
              <div id="scope-metrics-section">
                <ScopeMetricsTable
                  scopes={analysisResult.scope_metrics}
                  selectedScopeId={selectedScopeId}
                  onSelectScope={(scope) => setSelectedScopeId(scope?.scope_id ?? null)}
                />
              </div>

              {/* 4. Deep Dive Visualizations (Chart vs React Flow Graph vs Call Graph) */}
              <div className="bg-zinc-900/40 border border-zinc-800 rounded-xl overflow-hidden">
                {/* Visualizer Tabs Header */}
                <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2 bg-zinc-900/90 border-b border-zinc-800">
                  <div className="flex flex-wrap items-center gap-1">
                    <button
                      onClick={() => setActiveTab("chart")}
                      className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                        activeTab === "chart"
                          ? "bg-zinc-800 text-emerald-400 border border-zinc-700 shadow-xs"
                          : "text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      <TrendingUp className="w-3.5 h-3.5" />
                      <span>Growth Curve (Recharts)</span>
                    </button>
                    <button
                      onClick={() => setActiveTab("structure")}
                      className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                        activeTab === "structure"
                          ? "bg-zinc-800 text-emerald-400 border border-zinc-700 shadow-xs"
                          : "text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      <Network className="w-3.5 h-3.5" />
                      <span>Code Structure (React Flow)</span>
                    </button>
                    <button
                      onClick={() => setActiveTab("call_graph")}
                      className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                        activeTab === "call_graph"
                          ? "bg-zinc-800 text-emerald-400 border border-zinc-700 shadow-xs"
                          : "text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      <GitFork className="w-3.5 h-3.5" />
                      <span>Call Graph</span>
                      {analysisResult.unresolved_calls &&
                        analysisResult.unresolved_calls.length > 0 && (
                          <span className="ml-0.5 px-1.5 py-0.2 rounded-full text-[10px] font-mono bg-rose-500/20 text-rose-300 border border-rose-500/30">
                            {analysisResult.unresolved_calls.length}
                          </span>
                        )}
                    </button>
                  </div>

                  <span className="text-[10px] font-mono text-zinc-500">
                    Interactive Inspection
                  </span>
                </div>

                {/* Tab Body */}
                <div className="p-3">
                  {activeTab === "chart" ? (
                    <ComplexityChart graphData={analysisResult.graph} />
                  ) : activeTab === "structure" ? (
                    <StructureFlow structure={analysisResult.structure} />
                  ) : (
                    <CallGraphExplorer
                      rawCallGraph={analysisResult.call_graph}
                      analysisStatus={analysisResult.analysis_status}
                      functionAnalyses={analysisResult.function_analyses}
                      scopeMetrics={analysisResult.scope_metrics}
                      onInspectScope={(scopeId) => {
                        setSelectedScopeId(scopeId);
                        if (typeof document !== "undefined") {
                          document
                            .getElementById("scope-metrics-section")
                            ?.scrollIntoView({ behavior: "smooth", block: "start" });
                        }
                      }}
                    />
                  )}
                </div>
              </div>

              {/* 4. Complexity Explanation, Evidence & Optimization Notes */}
              <ReasoningPanel
                timeComplexity={analysisResult.time_complexity}
                tightBound={analysisResult.tight_bound}
                reasoning={analysisResult.complexity_reasoning}
                detectedPatterns={analysisResult.detected_patterns}
                optimizationSuggestions={analysisResult.optimization_suggestions}
                recurrence={analysisResult.recurrence}
                confidenceReasons={analysisResult.confidence_reasons}
                limitations={analysisResult.limitations}
                unresolvedCalls={analysisResult.unresolved_calls}
                costEvidence={analysisResult.cost_evidence}
                costEvidenceTruncated={analysisResult.cost_evidence_truncated}
                costEvidenceSchemaVersion={analysisResult.cost_evidence_schema_version}
              />

              {/* 5. Analyzer & Runtime Provenance */}
              <ProvenanceDetails
                provenance={analysisResult.provenance ?? null}
                title="Analyzer & Runtime Provenance"
              />
            </div>
          )}
        </section>
      </main>

      {/* History Drawer Modal */}
      <HistoryDrawer
        isOpen={isHistoryOpen}
        onClose={() => setIsHistoryOpen(false)}
        onSelectSubmission={handleRestoreFromHistory}
      />

      {/* Export Report Modal */}
      {analysisSnapshot && (
        <ReportModal
          isOpen={isReportOpen}
          onClose={() => setIsReportOpen(false)}
          result={analysisSnapshot.result}
          code={analysisSnapshot.code}
          includeSource={analysisSnapshot.includeSource}
          generatedAt={analysisSnapshot.generatedAt}
          fieldPresence={analysisSnapshot.fieldPresence}
        />
      )}
    </div>
  );
}
