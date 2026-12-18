"use client";

import React, { useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  HistoryTrendSeries,
  HistoryTrendsResponse,
} from "@/types/analysis";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  X,
} from "lucide-react";

interface HistoryTrendsModalProps {
  isOpen: boolean;
  onClose: () => void;
  trends: HistoryTrendsResponse | null;
  isLoading: boolean;
  error: string | null;
}

const GROUP_LABELS: Record<string, string> = {
  headline_complexity: "Headline complexity",
  unresolved_inventory: "Unresolved inventory",
  code_statistics: "Code statistics",
  scope_metrics: "Scope metrics",
  project_metrics: "Project metrics",
};

const GROUP_COLORS: Record<string, string> = {
  headline_complexity: "#a78bfa",
  unresolved_inventory: "#f59e0b",
  code_statistics: "#34d399",
  scope_metrics: "#60a5fa",
  project_metrics: "#22d3ee",
};

function formatDate(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    year: "2-digit",
  });
}

function compatibilityLabel(status: string): string {
  return status.replaceAll("_", " ").toLowerCase();
}

export function HistoryTrendsModal({
  isOpen,
  onClose,
  trends,
  isLoading,
  error,
}: HistoryTrendsModalProps) {
  const [selectedMetric, setSelectedMetric] = useState("");

  const effectiveSelectedMetric =
    trends?.series.some((item) => item.metric === selectedMetric)
      ? selectedMetric
      : (trends?.series[0]?.metric ?? "");

  const activeSeries = useMemo(
    () =>
      trends?.series.find(
        (item) => item.metric === effectiveSelectedMetric
      ) ?? null,
    [trends, effectiveSelectedMetric]
  );

  const chartData = useMemo(() => {
    if (!trends || !activeSeries) return [];

    return trends.runs.map((run, index) => {
      const point = activeSeries.points.find(
        (item) => item.submission_id === run.submission_id
      );

      return {
        runLabel: `Run ${index + 1}`,
        title: run.title,
        date: formatDate(run.created_at),
        value: point?.status === "AVAILABLE" ? point.value : null,
        categoryValue:
          point?.status === "AVAILABLE" ? point.category_value ?? null : null,
        status: point?.status ?? "UNAVAILABLE",
        reason: point?.reason ?? "No metric data was returned for this run.",
      };
    });
  }, [trends, activeSeries]);

  if (!isOpen) return null;

  const availableCount = activeSeries?.points.filter(
    (point) => point.status === "AVAILABLE"
  ).length ?? 0;

  const isCategoricalMetric =
    activeSeries?.metric === "headline.time_complexity" ||
    activeSeries?.metric === "headline.space_complexity";

  return (
    <div
      className="fixed inset-0 z-[100] flex items-center justify-center bg-black/70 p-3 sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-labelledby="history-trends-title"
    >
      <div className="flex max-h-[92vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl border border-zinc-700 bg-zinc-950 shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-4">
          <div className="flex items-center gap-3">
            <div className="rounded-lg bg-emerald-500/10 p-2">
              <BarChart3 className="h-5 w-5 text-emerald-400" />
            </div>
            <div>
              <h2
                id="history-trends-title"
                className="text-lg font-semibold text-zinc-100"
              >
                Analysis Run Trends
              </h2>
              <p className="text-xs text-zinc-500">
                Compare metric changes across saved analysis runs
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close trends"
            className="rounded-lg p-2 text-zinc-400 transition hover:bg-zinc-800 hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="min-h-0 flex-1 space-y-5 overflow-y-auto p-5">
          {isLoading && (
            <div className="flex min-h-48 items-center justify-center text-sm text-zinc-400">
              Loading metric trends...
            </div>
          )}

          {!isLoading && error && (
            <div className="flex items-start gap-3 rounded-xl border border-red-500/20 bg-red-500/5 p-4 text-sm text-red-300">
              <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0" />
              <p>{error}</p>
            </div>
          )}

          {!isLoading && !error && trends && (
            <>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {trends.runs.map((run, index) => (
                  <div
                    key={run.submission_id}
                    className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-3"
                  >
                    <div className="mb-2 flex items-center justify-between">
                      <span className="text-xs font-semibold text-emerald-400">
                        RUN {index + 1}
                      </span>
                      <span className="rounded-md bg-zinc-800 px-2 py-1 text-[10px] uppercase tracking-wide text-zinc-400">
                        {compatibilityLabel(run.compatibility_status)}
                      </span>
                    </div>
                    <p className="truncate text-sm font-medium text-zinc-200">
                      {run.title}
                    </p>
                    <p className="mt-1 text-xs text-zinc-500">
                      {formatDate(run.created_at)}
                    </p>
                    <div className="mt-2 flex flex-wrap gap-2 text-[11px] text-zinc-400">
                      {run.time_complexity && (
                        <span>Time: {run.time_complexity}</span>
                      )}
                      {run.space_complexity && (
                        <span>Space: {run.space_complexity}</span>
                      )}
                    </div>
                    {run.compatibility_reasons.length > 0 && (
                      <div className="mt-3 space-y-1 border-t border-zinc-800 pt-2">
                        {run.compatibility_reasons.map((reason, reasonIndex) => (
                          <p
                            key={`${run.submission_id}-${reasonIndex}`}
                            className="text-xs text-amber-300"
                          >
                            {reason}
                          </p>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>

              <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-4">
                <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
                  <div>
                    <h3 className="text-sm font-semibold text-zinc-100">
                      Metric trend
                    </h3>
                    <p className="mt-1 text-xs text-zinc-500">
                      {availableCount} of {activeSeries?.points.length ?? 0} runs have an available value.
                    </p>
                  </div>
                  <div className="w-full sm:max-w-xs">
                    <label
                      htmlFor="history-trend-metric"
                      className="mb-1 block text-xs text-zinc-400"
                    >
                      Select metric
                    </label>
                    <select
                      id="history-trend-metric"
                      value={selectedMetric}
                      onChange={(event) => setSelectedMetric(event.target.value)}
                      className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-200 outline-none focus:border-emerald-500"
                    >
                      {trends.series.map((series: HistoryTrendSeries) => (
                        <option key={series.metric} value={series.metric}>
                          {series.label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {activeSeries ? (
                  <>
                    <div className="mb-3 flex flex-wrap items-center gap-2">
                      <span
                        className="rounded-md px-2 py-1 text-xs"
                        style={{
                          color: GROUP_COLORS[activeSeries.metric_group] ?? "#a1a1aa",
                          backgroundColor: `${GROUP_COLORS[activeSeries.metric_group] ?? "#71717a"}18`,
                        }}
                      >
                        {GROUP_LABELS[activeSeries.metric_group] ?? activeSeries.metric_group}
                      </span>
                      {activeSeries.unit && (
                        <span className="text-xs text-zinc-500">
                          Unit: {activeSeries.unit}
                        </span>
                      )}
                    </div>

                    {isCategoricalMetric ? (
                      <div className="rounded-lg border border-zinc-800 bg-zinc-950/60 p-4">
                        <p className="mb-3 text-xs text-zinc-500">
                          Complexity classifications across the selected runs.
                          Big-O values are categorical, not numeric measurements.
                        </p>
                        <div className="flex flex-wrap gap-3">
                          {chartData.map((item) => (
                            <div
                              key={item.runLabel}
                              className="min-w-32 flex-1 rounded-lg border border-zinc-800 bg-zinc-900 p-3"
                            >
                              <p className="text-xs text-zinc-500">{item.runLabel}</p>
                              <p className="mt-1 truncate text-xs text-zinc-300">
                                {item.title}
                              </p>
                              {item.status === "AVAILABLE" ? (
                                <p className="mt-2 text-lg font-semibold text-emerald-400">
                                  {item.categoryValue}
                                </p>
                              ) : (
                                <p className="mt-2 text-xs text-amber-300">
                                  Unavailable
                                </p>
                              )}
                            </div>
                          ))}
                        </div>
                      </div>
                    ) : availableCount > 0 ? (
                      <div className="h-72 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart
                            data={chartData}
                            margin={{ top: 12, right: 18, left: 0, bottom: 8 }}
                          >
                            <CartesianGrid
                              stroke="#27272a"
                              strokeDasharray="3 3"
                            />
                            <XAxis
                              dataKey="runLabel"
                              stroke="#71717a"
                              tick={{ fill: "#a1a1aa", fontSize: 11 }}
                            />
                            <YAxis
                              stroke="#71717a"
                              tick={{ fill: "#a1a1aa", fontSize: 11 }}
                              width={65}
                            />
                            <Tooltip
                              contentStyle={{
                                backgroundColor: "#18181b",
                                border: "1px solid #3f3f46",
                                borderRadius: "8px",
                                color: "#f4f4f5",
                                fontSize: "12px",
                              }}
                              formatter={(value) => [
                                value === null || value === undefined
                                  ? "Unavailable"
                                  : `${value}${activeSeries.unit ? ` ${activeSeries.unit}` : ""}`,
                                activeSeries.label,
                              ]}
                              labelFormatter={(label, payload) => {
                                const item = payload?.[0]?.payload;
                                return item
                                  ? `${label} ? ${item.title} ? ${item.date}`
                                  : label;
                              }}
                            />
                            <Line
                              type="monotone"
                              dataKey="value"
                              name={activeSeries.label}
                              stroke={GROUP_COLORS[activeSeries.metric_group] ?? "#34d399"}
                              strokeWidth={2.5}
                              connectNulls={false}
                              dot={{ r: 4, fill: "#34d399" }}
                              activeDot={{ r: 6 }}
                              isAnimationActive={false}
                            />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    ) : (
                      <div className="flex min-h-40 items-center justify-center text-sm text-zinc-500">
                        No numeric values are available for this metric.
                      </div>
                    )}

                    <div className="mt-4 space-y-2">
                      <h4 className="text-xs font-semibold uppercase tracking-wide text-zinc-400">
                        Run values
                      </h4>
                      {chartData.map((item) => (
                        <div
                          key={item.runLabel}
                          className="flex flex-col gap-1 rounded-lg border border-zinc-800 bg-zinc-950/70 px-3 py-2 sm:flex-row sm:items-center sm:justify-between"
                        >
                          <div className="min-w-0">
                            <p className="truncate text-sm text-zinc-200">
                              {item.runLabel}: {item.title}
                            </p>
                            <p className="text-xs text-zinc-500">{item.date}</p>
                          </div>
                          {item.status === "AVAILABLE" ? (
                            <span className="flex shrink-0 items-center gap-1 text-sm font-medium text-emerald-400">
                              <CheckCircle2 className="h-4 w-4" />
                              {isCategoricalMetric ? item.categoryValue : item.value}
                              {!isCategoricalMetric && activeSeries.unit
                                ? ` ${activeSeries.unit}`
                                : ""}
                            </span>
                          ) : (
                            <span
                              className="max-w-sm text-xs text-amber-300 sm:text-right"
                              title={item.reason}
                            >
                              Unavailable: {item.reason}
                            </span>
                          )}
                        </div>
                      ))}
                    </div>
                  </>
                ) : (
                  <div className="py-12 text-center text-sm text-zinc-500">
                    No metric series are available for these runs.
                  </div>
                )}
              </div>

              <p className="rounded-lg border border-zinc-800 bg-zinc-900/40 p-3 text-xs leading-relaxed text-zinc-500">
                {trends.disclaimer}
              </p>
            </>
          )}
        </div>

        <div className="flex justify-end border-t border-zinc-800 px-5 py-3">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-zinc-700 px-4 py-2 text-sm text-zinc-300 transition hover:bg-zinc-800"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
