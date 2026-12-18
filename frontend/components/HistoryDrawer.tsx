"use client";

import React, { useEffect, useState } from "react";
import { HistoryItem, HistoryComparisonResponse, HistoryFilters, HistoryTrendsResponse } from "@/types/analysis";
import { getHistory, compareHistory, getHistoryTrends, deleteHistoryItem } from "@/lib/api";
import {
  History,
  X,
  Clock,
  ArrowRight,
  RefreshCw,
  GitCompare,
  CheckSquare,
  Square,
  Trash2,
  Loader2,
  CheckCircle2,
  Info,
  TrendingUp,
} from "lucide-react";
import { CompareModal } from "@/components/CompareModal";
import { HistoryTrendsModal } from "@/components/HistoryTrendsModal";

interface HistoryDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  onSelectSubmission: (submissionId: string) => void;
}

export const HistoryDrawer: React.FC<HistoryDrawerProps> = ({
  isOpen,
  onClose,
  onSelectSubmission,
}) => {
  const [historyItems, setHistoryItems] = useState<HistoryItem[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // History filters and cursor pagination
  const [filterDraft, setFilterDraft] = useState<HistoryFilters>({});
  const [activeFilters, setActiveFilters] = useState<HistoryFilters>({});
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [isLoadingMore, setIsLoadingMore] = useState(false);
  const [loadMoreError, setLoadMoreError] = useState<string | null>(null);

  // Compare mode state
  const [isCompareMode, setIsCompareMode] = useState(false);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [isCompareModalOpen, setIsCompareModalOpen] = useState(false);
  const [comparisonData, setComparisonData] = useState<HistoryComparisonResponse | null>(null);
  const [isComparing, setIsComparing] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);

  // Multi-run trend state
  const [isTrendsModalOpen, setIsTrendsModalOpen] = useState(false);
  const [trendsData, setTrendsData] = useState<HistoryTrendsResponse | null>(null);
  const [isLoadingTrends, setIsLoadingTrends] = useState(false);
  const [trendsError, setTrendsError] = useState<string | null>(null);
  const [selectionLimitReached, setSelectionLimitReached] = useState(false);

  // Delete workflow state. A record leaves the list only after the API confirms it is gone.
  const [confirmingDeleteId, setConfirmingDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState<{ submissionId: string; message: string } | null>(null);
  const [deleteNotice, setDeleteNotice] = useState<{ kind: "success" | "info"; message: string } | null>(null);
  const deleteButtonRefs = React.useRef(new Map<string, HTMLButtonElement>());
  const cancelDeleteButtonRef = React.useRef<HTMLButtonElement | null>(null);

  // Move focus into the confirmation when it opens; Cancel is the safe default.
  useEffect(() => {
    if (confirmingDeleteId) {
      cancelDeleteButtonRef.current?.focus();
    }
  }, [confirmingDeleteId]);

  const loadHistory = React.useCallback(async () => {
    setIsLoading(true);
    setError(null);
    setDeleteNotice(null);
    setNextCursor(null);
    setLoadMoreError(null);
    try {
      const page = await getHistory(activeFilters);
      setHistoryItems(page.items);
      setNextCursor(page.next_cursor);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Failed to load history";
      setError(msg);
    } finally {
      setIsLoading(false);
    }
  }, [activeFilters]);

  const loadMoreHistory = async () => {
    if (!nextCursor || isLoadingMore) return;

    setIsLoadingMore(true);
    setLoadMoreError(null);

    try {
      const page = await getHistory(activeFilters, nextCursor);
      setHistoryItems((current) => [...current, ...page.items]);
      setNextCursor(page.next_cursor);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Failed to load more history";
      setLoadMoreError(msg);
    } finally {
      setIsLoadingMore(false);
    }
  };

  const updateFilter = (key: keyof HistoryFilters, value: string) => {
    setFilterDraft((current) => {
      const updated = { ...current };
      if (value.trim()) {
        updated[key] = value.trim();
      } else {
        delete updated[key];
      }
      return updated;
    });
  };

  const applyFilters = () => {
    setActiveFilters({ ...filterDraft });
  };

  const clearFilters = () => {
    setFilterDraft({});
    setActiveFilters({});
  };
  useEffect(() => {
    if (!isOpen) return;
    const timer = setTimeout(() => {
      void loadHistory();
    }, 0);
    return () => clearTimeout(timer);
  }, [isOpen, loadHistory]);

  const toggleSelectRun = (submissionId: string) => {
    setSelectionLimitReached(false);

    if (selectedIds.includes(submissionId)) {
      setSelectedIds((ids) => ids.filter((id) => id !== submissionId));
    } else if (selectedIds.length < 20) {
      setSelectedIds((ids) => [...ids, submissionId]);
    } else {
      setSelectionLimitReached(true);
    }
  };

  const handleRunTrends = async () => {
    if (selectedIds.length < 2 || selectedIds.length > 20) return;

    setIsLoadingTrends(true);
    setTrendsError(null);
    setTrendsData(null);
    setIsTrendsModalOpen(true);

    try {
      const result = await getHistoryTrends(selectedIds);
      setTrendsData(result);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Failed to load historical trends";
      setTrendsError(msg);
    } finally {
      setIsLoadingTrends(false);
    }
  };

  const handleRunComparison = async () => {
    if (selectedIds.length !== 2) return;
    setIsComparing(true);
    setCompareError(null);
    setIsCompareModalOpen(true);
    try {
      const result = await compareHistory(selectedIds[0], selectedIds[1]);
      setComparisonData(result);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Failed to compare historical runs";
      setCompareError(msg);
    } finally {
      setIsComparing(false);
    }
  };

  const handleClose = () => {
    setConfirmingDeleteId(null);
    setDeleteError(null);
    setDeleteNotice(null);
    onClose();
  };

  const openDeleteConfirmation = (submissionId: string) => {
    setConfirmingDeleteId(submissionId);
    setDeleteError(null);
    setDeleteNotice(null);
  };

  const cancelDelete = (submissionId: string) => {
    if (deletingId) return;
    setConfirmingDeleteId(null);
    setDeleteError(null);
    deleteButtonRefs.current.get(submissionId)?.focus();
  };

  const removeFromDrawer = (submissionId: string) => {
    setHistoryItems((items) => items.filter((entry) => entry.submission_id !== submissionId));
    setSelectedIds((ids) => ids.filter((id) => id !== submissionId));
  };

  const confirmDelete = async (item: HistoryItem) => {
    setDeletingId(item.submission_id);
    setDeleteError(null);
    try {
      const outcome = await deleteHistoryItem(item.submission_id);
      removeFromDrawer(item.submission_id);
      setConfirmingDeleteId(null);
      setDeleteNotice(
        outcome === "deleted"
          ? { kind: "success", message: `Deleted "${item.title}" from history.` }
          : {
              kind: "info",
              message: `"${item.title}" was already deleted or is no longer available, so it was removed from the list.`,
            }
      );
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Failed to delete analysis record";
      setDeleteError({ submissionId: item.submission_id, message: msg });
    } finally {
      setDeletingId(null);
    }
  };

  if (!isOpen) return null;

  return (
    <>
      <div className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-xs">
        <div className="w-full max-w-md h-full bg-zinc-900 border-l border-zinc-800 shadow-2xl flex flex-col p-4">
          {/* Header */}
          <div className="flex items-center justify-between pb-3 border-b border-zinc-800">
            <div className="flex items-center gap-2 text-zinc-100 font-semibold text-sm">
              <History className="w-4 h-4 text-emerald-400" />
              <span>Analysis History</span>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                onClick={() => {
                  setIsCompareMode(!isCompareMode);
                  if (isCompareMode) setSelectedIds([]);
                }}
                className={`px-2 py-1 text-xs rounded flex items-center gap-1 border transition ${
                  isCompareMode
                    ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
                    : "text-zinc-400 hover:text-zinc-200 border-zinc-800 hover:border-zinc-700 bg-zinc-950/40"
                }`}
                title="Toggle Compare Mode"
              >
                <GitCompare className="w-3.5 h-3.5" />
                <span>{isCompareMode ? "Comparing" : "Compare"}</span>
              </button>
              <button
                onClick={loadHistory}
                className="p-1 text-zinc-400 hover:text-zinc-200 transition"
                title="Refresh History"
              >
                <RefreshCw className={`w-4 h-4 ${isLoading ? "animate-spin" : ""}`} />
              </button>
              <button
                onClick={handleClose}
                className="p-1 text-zinc-400 hover:text-zinc-200 transition"
                title="Close Drawer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          </div>

          {/* Compare Mode Prompt / Action Bar */}
          {isCompareMode && (
            <div className="mt-3 p-2.5 bg-zinc-950/80 border border-zinc-800 rounded-lg flex items-center justify-between">
              <div>
                <p className="text-xs font-medium text-zinc-200">
                  {selectedIds.length === 0
                    ? "Select 2 runs to compare"
                    : selectedIds.length === 1
                    ? "Select at least one more run"
                    : `${selectedIds.length} runs selected`}
                </p>
                <p className="text-[11px] text-zinc-500">
                  Select 2?20 runs to compare or view metric trends.
                </p>
                {selectionLimitReached && (
                  <p role="alert" className="text-[11px] text-amber-400 mt-1">
                    Maximum 20 runs can be selected.
                  </p>
                )}
              </div>
              <div className="flex items-center gap-2">
                {selectedIds.length > 0 && (
                  <button
                    onClick={() => setSelectedIds([])}
                    className="text-[11px] text-zinc-400 hover:text-zinc-200 px-1.5 py-0.5 rounded transition"
                  >
                    Clear
                  </button>
                )}
                <button
                  onClick={handleRunComparison}
                  disabled={selectedIds.length !== 2 || isComparing}
                  className="px-2.5 py-1 text-xs font-medium bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 disabled:hover:bg-emerald-600 text-white rounded flex items-center gap-1.5 transition"
                >
                  <GitCompare className="w-3.5 h-3.5" />
                  <span>{isComparing ? "Comparing..." : "Compare"}</span>
                </button>
                <button
                  onClick={() => void handleRunTrends()}
                  disabled={selectedIds.length < 2 || selectedIds.length > 20 || isLoadingTrends}
                  className="px-2.5 py-1 text-xs font-medium bg-blue-600 hover:bg-blue-500 disabled:opacity-40 disabled:hover:bg-blue-600 text-white rounded flex items-center gap-1.5 transition"
                >
                  <TrendingUp className="w-3.5 h-3.5" />
                  <span>{isLoadingTrends ? "Loading..." : "View Trends"}</span>
                </button>
              </div>
            </div>
          )}

          {/* Delete outcome notice */}
          <div role="status" aria-live="polite">
            {deleteNotice && (
              <div
                className={`mt-3 p-2.5 rounded-lg border text-xs flex items-start gap-2 ${
                  deleteNotice.kind === "success"
                    ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-300"
                    : "bg-zinc-800/60 border-zinc-700 text-zinc-300"
                }`}
              >
                {deleteNotice.kind === "success" ? (
                  <CheckCircle2 className="w-3.5 h-3.5 mt-px shrink-0" aria-hidden="true" />
                ) : (
                  <Info className="w-3.5 h-3.5 mt-px shrink-0" aria-hidden="true" />
                )}
                <span>{deleteNotice.message}</span>
              </div>
            )}
          </div>

          {/* Search and filter controls */}
          <form
            onSubmit={(event) => {
              event.preventDefault();
              applyFilters();
            }}
            className="mt-3 p-3 rounded-lg border border-zinc-800 bg-zinc-950/60 space-y-3"
            aria-label="Filter analysis history"
          >
            <div>
              <label htmlFor="history-search" className="block text-xs text-zinc-400 mb-1">
                Search title or code
              </label>
              <input
                id="history-search"
                type="search"
                value={filterDraft.q ?? ""}
                onChange={(event) => updateFilter("q", event.target.value)}
                placeholder="Search history..."
                className="w-full rounded-md bg-zinc-900 border border-zinc-700 px-2.5 py-2 text-xs text-zinc-200"
              />
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label htmlFor="history-start-date" className="block text-xs text-zinc-400 mb-1">
                  Start date
                </label>
                <input
                  id="history-start-date"
                  type="date"
                  value={filterDraft.start_date ?? ""}
                  onChange={(event) => updateFilter("start_date", event.target.value)}
                  className="w-full min-w-0 rounded-md bg-zinc-900 border border-zinc-700 px-2 py-2 text-xs text-zinc-200"
                />
              </div>
              <div>
                <label htmlFor="history-end-date" className="block text-xs text-zinc-400 mb-1">
                  End date
                </label>
                <input
                  id="history-end-date"
                  type="date"
                  value={filterDraft.end_date ?? ""}
                  onChange={(event) => updateFilter("end_date", event.target.value)}
                  className="w-full min-w-0 rounded-md bg-zinc-900 border border-zinc-700 px-2 py-2 text-xs text-zinc-200"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label htmlFor="history-time-complexity" className="block text-xs text-zinc-400 mb-1">
                  Time complexity
                </label>
                <input
                  id="history-time-complexity"
                  type="text"
                  value={filterDraft.time_complexity ?? ""}
                  onChange={(event) => updateFilter("time_complexity", event.target.value)}
                  placeholder="e.g. O(n)"
                  className="w-full rounded-md bg-zinc-900 border border-zinc-700 px-2 py-2 text-xs text-zinc-200"
                />
              </div>
              <div>
                <label htmlFor="history-space-complexity" className="block text-xs text-zinc-400 mb-1">
                  Space complexity
                </label>
                <input
                  id="history-space-complexity"
                  type="text"
                  value={filterDraft.space_complexity ?? ""}
                  onChange={(event) => updateFilter("space_complexity", event.target.value)}
                  placeholder="e.g. O(1)"
                  className="w-full rounded-md bg-zinc-900 border border-zinc-700 px-2 py-2 text-xs text-zinc-200"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label htmlFor="history-confidence" className="block text-xs text-zinc-400 mb-1">
                  Confidence
                </label>
                <select
                  id="history-confidence"
                  value={filterDraft.confidence ?? ""}
                  onChange={(event) => updateFilter("confidence", event.target.value)}
                  className="w-full rounded-md bg-zinc-900 border border-zinc-700 px-2 py-2 text-xs text-zinc-200"
                >
                  <option value="">All confidence</option>
                  <option value="HIGH">High</option>
                  <option value="MEDIUM">Medium</option>
                  <option value="LOW">Low</option>
                  <option value="UNSUPPORTED">Unsupported</option>
                </select>
              </div>
              <div>
                <label htmlFor="history-analysis-status" className="block text-xs text-zinc-400 mb-1">
                  Analysis status
                </label>
                <select
                  id="history-analysis-status"
                  value={filterDraft.analysis_status ?? ""}
                  onChange={(event) => updateFilter("analysis_status", event.target.value)}
                  className="w-full rounded-md bg-zinc-900 border border-zinc-700 px-2 py-2 text-xs text-zinc-200"
                >
                  <option value="">All statuses</option>
                  <option value="COMPLETE">Complete</option>
                  <option value="PARTIAL">Partial</option>
                  <option value="UNSUPPORTED">Unsupported</option>
                  <option value="LEGACY_RECORD">Legacy record</option>
                </select>
              </div>
            </div>

            <div>
              <label htmlFor="history-project-id" className="block text-xs text-zinc-400 mb-1">
                Project ID
              </label>
              <input
                id="history-project-id"
                type="text"
                value={filterDraft.project_id ?? ""}
                onChange={(event) => updateFilter("project_id", event.target.value)}
                placeholder="Filter by project ID"
                className="w-full rounded-md bg-zinc-900 border border-zinc-700 px-2.5 py-2 text-xs text-zinc-200"
              />
            </div>

            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={clearFilters}
                className="px-3 py-1.5 rounded-md border border-zinc-700 text-xs text-zinc-300 hover:bg-zinc-800"
              >
                Clear filters
              </button>
              <button
                type="submit"
                disabled={isLoading}
                className="px-3 py-1.5 rounded-md bg-emerald-600 text-xs font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
              >
                Apply filters
              </button>
            </div>
          </form>
          {/* Content */}
          <div className="flex-1 overflow-y-auto py-3 space-y-2.5">
            {isLoading ? (
              <div className="flex flex-col items-center justify-center h-48 text-zinc-400 gap-2">
                <div className="w-5 h-5 border-2 border-emerald-400 border-t-transparent rounded-full animate-spin" />
                <span className="text-xs">Loading database records...</span>
              </div>
            ) : error ? (
              <div className="p-3 bg-rose-500/10 border border-rose-500/20 text-rose-300 text-xs rounded-lg">
                {error}
              </div>
            ) : historyItems.length === 0 ? (
              <div className="flex flex-col items-center justify-center h-48 text-zinc-500 text-xs text-center px-4">
                <Clock className="w-8 h-8 stroke-[1.5] mb-2 opacity-40" />
                <p>No past analysis records found.</p>
                <p className="text-[11px] text-zinc-600 mt-1">
                  Successful analyses are saved automatically when database persistence is available.
                </p>
              </div>
            ) : (
              historyItems.map((item) => {
                const selectionIndex = selectedIds.indexOf(item.submission_id);
                const isBase = selectionIndex === 0;
                const isTarget = selectionIndex === 1;
                const isSelected = selectionIndex !== -1;
                const isConfirmingDelete = confirmingDeleteId === item.submission_id;
                const isDeleting = deletingId === item.submission_id;
                const rowDeleteError =
                  deleteError?.submissionId === item.submission_id ? deleteError.message : null;
                const confirmPanelId = `history-delete-confirm-${item.submission_id}`;

                return (
                  <div
                    key={item.id}
                    data-testid={`history-item-${item.submission_id}`}
                    onClick={() => {
                      // An open delete confirmation owns the row until it is resolved.
                      if (isConfirmingDelete) return;
                      if (isCompareMode) {
                        toggleSelectRun(item.submission_id);
                      } else {
                        onSelectSubmission(item.submission_id);
                        handleClose();
                      }
                    }}
                    className={`p-3 bg-zinc-950/60 border rounded-lg cursor-pointer transition group relative ${
                      isSelected
                        ? isBase
                          ? "border-emerald-500/80 bg-emerald-950/10"
                          : isTarget
                          ? "border-blue-500/80 bg-blue-950/10"
                          : "border-violet-500/70 bg-violet-950/10"
                        : "border-zinc-800 hover:border-zinc-700"
                    }`}
                  >
                    <div className="flex items-center justify-between mb-1.5">
                      <div className="flex items-center gap-2">
                        {isCompareMode && (
                          <div className="text-zinc-400">
                            {isSelected ? (
                              <CheckSquare
                                className={`w-4 h-4 ${
                                  isBase
                                    ? "text-emerald-400"
                                    : isTarget
                                    ? "text-blue-400"
                                    : "text-violet-400"
                                }`}
                              />
                            ) : (
                              <Square className="w-4 h-4 text-zinc-600 group-hover:text-zinc-400" />
                            )}
                          </div>
                        )}
                        <span className="text-xs font-semibold text-zinc-200 group-hover:text-emerald-400 transition truncate max-w-[200px]">
                          {item.title}
                        </span>
                      </div>

                      <div className="flex items-center gap-1.5">
                        {isBase && (
                          <span className="text-[10px] font-medium font-mono px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">
                            BASE
                          </span>
                        )}
                        {isTarget && (
                          <span className="text-[10px] font-medium font-mono px-1.5 py-0.5 rounded bg-blue-500/20 text-blue-300 border border-blue-500/40">
                            TARGET
                          </span>
                        )}
                        {selectionIndex > 1 && (
                          <span className="text-[10px] font-medium font-mono px-1.5 py-0.5 rounded bg-violet-500/20 text-violet-300 border border-violet-500/40">
                            RUN {selectionIndex + 1}
                          </span>
                        )}
                        <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-zinc-800 text-zinc-300 border border-zinc-700/60">
                          {item.time_complexity}
                        </span>
                        <button
                          type="button"
                          ref={(el) => {
                            if (el) deleteButtonRefs.current.set(item.submission_id, el);
                            else deleteButtonRefs.current.delete(item.submission_id);
                          }}
                          onClick={(event) => {
                            // Never let the delete control trigger the row's restore/select handler.
                            event.stopPropagation();
                            openDeleteConfirmation(item.submission_id);
                          }}
                          disabled={deletingId !== null}
                          aria-label={`Delete analysis "${item.title}"`}
                          aria-expanded={isConfirmingDelete}
                          aria-controls={isConfirmingDelete ? confirmPanelId : undefined}
                          title="Delete analysis"
                          className="p-1 rounded text-zinc-500 hover:text-rose-400 hover:bg-rose-500/10 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-rose-400 disabled:opacity-40 disabled:hover:text-zinc-500 disabled:hover:bg-transparent transition"
                        >
                          <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                        </button>
                      </div>
                    </div>

                    <div className="text-[11px] font-mono text-zinc-400 bg-zinc-900/80 p-2 rounded border border-zinc-800/80 truncate mb-2">
                      {item.code_snippet}
                    </div>

                    <div className="flex items-center justify-between text-[10px] text-zinc-400">
                      <span>
                        {new Date(item.created_at).toLocaleTimeString([], {
                          hour: "2-digit",
                          minute: "2-digit",
                        })}
                      </span>
                      {isCompareMode ? (
                        <span className="text-[11px] text-zinc-500 group-hover:text-zinc-300">
                          {isSelected ? "Click to deselect" : "Click to select"}
                        </span>
                      ) : (
                        <div className="flex items-center gap-1 text-emerald-400 opacity-0 group-hover:opacity-100 transition">
                          <span>Load to Editor</span>
                          <ArrowRight className="w-3 h-3" />
                        </div>
                      )}
                    </div>

                    {isConfirmingDelete && (
                      <div
                        id={confirmPanelId}
                        role="group"
                        aria-labelledby={`${confirmPanelId}-title`}
                        aria-describedby={`${confirmPanelId}-description`}
                        onClick={(event) => event.stopPropagation()}
                        onKeyDown={(event) => {
                          event.stopPropagation();
                          if (event.key === "Escape") cancelDelete(item.submission_id);
                        }}
                        className="mt-2.5 p-2.5 rounded-md border border-rose-500/30 bg-rose-950/20 cursor-default"
                      >
                        <p id={`${confirmPanelId}-title`} className="text-xs font-medium text-rose-200">
                          Delete &ldquo;{item.title}&rdquo;?
                        </p>
                        <p
                          id={`${confirmPanelId}-description`}
                          className="text-[11px] text-zinc-400 mt-1 leading-relaxed"
                        >
                          Saved {new Date(item.created_at).toLocaleString()} &middot; {item.time_complexity} &middot; ID{" "}
                          <span className="font-mono">{item.submission_id.slice(0, 8)}</span>. This permanently removes
                          the record from the backend history and cannot be undone.
                        </p>
                        {rowDeleteError && (
                          <p role="alert" className="mt-2 text-[11px] text-rose-300">
                            Could not delete this record: {rowDeleteError}. The record was kept; you can retry.
                          </p>
                        )}
                        <div className="flex items-center justify-end gap-2 mt-2.5">
                          <button
                            type="button"
                            ref={cancelDeleteButtonRef}
                            onClick={() => cancelDelete(item.submission_id)}
                            disabled={isDeleting}
                            className="px-2.5 py-1 text-xs rounded border border-zinc-700 text-zinc-300 hover:text-zinc-100 hover:border-zinc-600 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-zinc-400 disabled:opacity-40 transition"
                          >
                            Cancel
                          </button>
                          <button
                            type="button"
                            onClick={() => void confirmDelete(item)}
                            disabled={isDeleting}
                            className="px-2.5 py-1 text-xs font-medium rounded bg-rose-600 hover:bg-rose-500 text-white flex items-center gap-1.5 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-rose-300 disabled:opacity-60 disabled:hover:bg-rose-600 transition"
                          >
                            {isDeleting ? (
                              <>
                                <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                                <span>Deleting...</span>
                              </>
                            ) : (
                              <>
                                <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                                <span>{rowDeleteError ? "Retry delete" : "Delete"}</span>
                              </>
                            )}
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })
            )}

            {loadMoreError && (
              <p role="alert" className="text-xs text-rose-400 text-center py-2">
                {loadMoreError}
              </p>
            )}

            {nextCursor && (
              <div className="flex justify-center py-3">
                <button
                  type="button"
                  onClick={() => void loadMoreHistory()}
                  disabled={isLoadingMore}
                  className="px-4 py-2 rounded-md border border-zinc-700 text-xs text-zinc-300 hover:bg-zinc-800 disabled:opacity-50"
                >
                  {isLoadingMore ? "Loading..." : "Load more"}
                </button>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Comparison Modal */}
      <CompareModal
        isOpen={isCompareModalOpen}
        onClose={() => setIsCompareModalOpen(false)}
        comparison={comparisonData}
        isLoading={isComparing}
        error={compareError}
      />

      <HistoryTrendsModal
        isOpen={isTrendsModalOpen}
        onClose={() => setIsTrendsModalOpen(false)}
        trends={trendsData}
        isLoading={isLoadingTrends}
        error={trendsError}
      />
    </>
  );
};
