"use client";

import React, { useState } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";
import { TheoreticalGraphData } from "@/types/analysis";
import { Info, TrendingUp } from "lucide-react";
import { ChartView, ChartViewToggle } from "@/components/ChartViewToggle";

interface ComplexityChartProps {
  graphData: TheoreticalGraphData;
}

const isFiniteNumber = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);

const formatGrowthValue = (value: unknown): string => {
  if (!isFiniteNumber(value)) return "Unavailable";
  return value.toLocaleString("en-US", { maximumFractionDigits: 2 });
};

export const ComplexityChart: React.FC<ComplexityChartProps> = ({ graphData }) => {
  const active = graphData.active_complexity;
  const [view, setView] = useState<ChartView>("chart");

  // Visual styling dictionary for each curve
  const curveConfigs: Record<
    string,
    { color: string; strokeWidth: number; strokeDasharray?: string }
  > = {
    "O(1)": {
      color: active === "O(1)" ? "#10b981" : "#4b5563",
      strokeWidth: active === "O(1)" ? 3.5 : 1.5,
    },
    "O(log n)": {
      color: active === "O(log n)" ? "#10b981" : "#6b7280",
      strokeWidth: active === "O(log n)" ? 3.5 : 1.5,
    },
    "O(n)": {
      color: active === "O(n)" ? "#3b82f6" : "#475569",
      strokeWidth: active === "O(n)" ? 3.5 : 1.5,
    },
    "O(n log n)": {
      color: active === "O(n log n)" ? "#06b6d4" : "#4b5563",
      strokeWidth: active === "O(n log n)" ? 3.5 : 1.5,
    },
    "O(n²)": {
      color: active === "O(n²)" ? "#f59e0b" : "#64748b",
      strokeWidth: active === "O(n²)" ? 3.5 : 1.5,
    },
    "O(n³)": {
      color: active === "O(n³)" ? "#f97316" : "#52525b",
      strokeWidth: active === "O(n³)" ? 3.5 : 1.5,
    },
    "O(2^n)": {
      color: active === "O(2^n)" ? "#a855f7" : "#581c87",
      strokeWidth: active === "O(2^n)" ? 3.5 : 1.5,
    },
    "O(3^n)": {
      color: active === "O(3^n)" ? "#d946ef" : "#701a75",
      strokeWidth: active === "O(3^n)" ? 3.5 : 1.5,
    },
    "O(n!)": {
      color: active === "O(n!)" ? "#ef4444" : "#7f1d1d",
      strokeWidth: active === "O(n!)" ? 3.5 : 1.5,
    },
  };

  const hasActiveCurve = Object.prototype.hasOwnProperty.call(
    curveConfigs,
    active
  );

  const seriesKeys = Object.keys(curveConfigs);
  const points = Array.isArray(graphData.growth_points) ? graphData.growth_points : [];
  const totalCells = points.length * seriesKeys.length;
  const finiteCells = points.reduce(
    (count, point) =>
      count + seriesKeys.filter((key) => isFiniteNumber(point?.[key])).length,
    0
  );
  const omittedCells = totalCells - finiteCells;
  const tableSummary = `Showing ${points.length} input ${
    points.length === 1 ? "size" : "sizes"
  } ${
    hasActiveCurve
      ? `for active series ${active}`
      : "for comparison only. No supported active curve is available"
  }. Axis labels: Input Size (n) and Normalized Operations. ${
    omittedCells > 0
      ? `${omittedCells} missing or non-finite ${
          omittedCells === 1 ? "observation is" : "observations are"
        } marked Unavailable and omitted from the chart.`
      : "All observations are finite and plotted."
  }`;

  return (
    <div
      role="region"
      aria-label="Asymptotic Growth Comparison"
      className="flex flex-col h-full bg-zinc-900/60 border border-zinc-800 rounded-xl p-4"
    >
      {/* Chart Title and Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <div className="flex items-center gap-2">
          <TrendingUp className="w-4 h-4 text-emerald-400" />
          <h3 className="text-sm font-semibold text-zinc-200">
            Asymptotic Growth Comparison
          </h3>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <ChartViewToggle
            view={view}
            onChange={setView}
            label="Asymptotic Growth Comparison view"
          />
          <span className="text-zinc-400">Class:</span>
          <span className="font-mono font-bold px-2 py-0.5 rounded bg-zinc-800 text-emerald-400 border border-zinc-700">
            {hasActiveCurve ? active : "Unavailable"}
          </span>
        </div>
      </div>

      {!hasActiveCurve && (
        <p role="status" className="mb-2 text-xs text-amber-300">
          No chart curve represents this complexity accurately. The comparison
          curves are shown for reference only; none is highlighted.
        </p>
      )}
      {view === "chart" ? (
        <>
          {/* Recharts Container */}
          <div className="w-full h-64 min-h-[250px] relative">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={graphData.growth_points}
                margin={{ top: 10, right: 20, left: 0, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                <XAxis
                  dataKey="n"
                  stroke="#71717a"
                  fontSize={11}
                  label={{
                    value: "Input Size (n)",
                    position: "insideBottomRight",
                    offset: -5,
                    fill: "#71717a",
                    fontSize: 10,
                  }}
                />
                <YAxis
                  stroke="#71717a"
                  fontSize={11}
                  domain={[0, 4500]}
                  label={{
                    value: "Normalized Operations",
                    angle: -90,
                    position: "insideLeft",
                    fill: "#71717a",
                    fontSize: 10,
                  }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#18181b",
                    borderColor: "#3f3f46",
                    borderRadius: "0.5rem",
                    color: "#f4f4f5",
                    fontSize: "12px",
                    fontFamily: "monospace",
                  }}
                />
                <Legend
                  verticalAlign="top"
                  height={32}
                  wrapperStyle={{ fontSize: "10px", color: "#a1a1aa" }}
                />

                <Line
                  type="monotone"
                  dataKey="O(1)"
                  stroke={curveConfigs["O(1)"].color}
                  strokeWidth={curveConfigs["O(1)"].strokeWidth}
                  dot={active === "O(1)"}
                  isAnimationActive={true}
                />
                <Line
                  type="monotone"
                  dataKey="O(log n)"
                  stroke={curveConfigs["O(log n)"].color}
                  strokeWidth={curveConfigs["O(log n)"].strokeWidth}
                  dot={active === "O(log n)"}
                  isAnimationActive={true}
                />
                <Line
                  type="monotone"
                  dataKey="O(n)"
                  stroke={curveConfigs["O(n)"].color}
                  strokeWidth={curveConfigs["O(n)"].strokeWidth}
                  dot={active === "O(n)"}
                  isAnimationActive={true}
                />
                <Line
                  type="monotone"
                  dataKey="O(n log n)"
                  stroke={curveConfigs["O(n log n)"].color}
                  strokeWidth={curveConfigs["O(n log n)"].strokeWidth}
                  dot={active === "O(n log n)"}
                  isAnimationActive={true}
                />
                <Line
                  type="monotone"
                  dataKey="O(n²)"
                  stroke={curveConfigs["O(n²)"].color}
                  strokeWidth={curveConfigs["O(n²)"].strokeWidth}
                  dot={active === "O(n²)"}
                  isAnimationActive={true}
                />
                <Line
                  type="monotone"
                  dataKey="O(n³)"
                  stroke={curveConfigs["O(n³)"].color}
                  strokeWidth={curveConfigs["O(n³)"].strokeWidth}
                  dot={active === "O(n³)"}
                  isAnimationActive={true}
                />
                <Line
                  type="monotone"
                  dataKey="O(2^n)"
                  stroke={curveConfigs["O(2^n)"].color}
                  strokeWidth={curveConfigs["O(2^n)"].strokeWidth}
                  dot={active === "O(2^n)"}
                  isAnimationActive={true}
                />
                <Line
                  type="monotone"
                  dataKey="O(3^n)"
                  stroke={curveConfigs["O(3^n)"].color}
                  strokeWidth={curveConfigs["O(3^n)"].strokeWidth}
                  dot={active === "O(3^n)"}
                  isAnimationActive={true}
                />
                <Line
                  type="monotone"
                  dataKey="O(n!)"
                  stroke={curveConfigs["O(n!)"].color}
                  strokeWidth={curveConfigs["O(n!)"].strokeWidth}
                  dot={active === "O(n!)"}
                  isAnimationActive={true}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
          {omittedCells > 0 && (
            <p className="mt-1 text-[10px] text-amber-300/90 font-sans">
              {omittedCells} missing or non-finite observation
              {omittedCells === 1 ? " is" : "s are"} omitted from the chart and
              marked Unavailable in the data table.
            </p>
          )}
        </>
      ) : (
        <div
          role="region"
          aria-label="Theoretical growth comparison data table"
          tabIndex={0}
          className="w-full max-h-80 overflow-auto rounded-lg border border-zinc-800 focus:outline-hidden focus-visible:ring-2 focus-visible:ring-emerald-500"
        >
          <table className="w-full text-left border-collapse text-[11px] font-mono">
            <caption className="p-2.5 text-left text-[11px] font-sans text-zinc-300 bg-zinc-950/70 border-b border-zinc-800">
              {tableSummary}
            </caption>
            <thead className="sticky top-0 bg-zinc-900 text-zinc-400 uppercase tracking-wider text-[10px]">
              <tr className="border-b border-zinc-800">
                <th scope="col" className="py-2 px-2.5 whitespace-nowrap">
                  Input Size (n)
                </th>
                {seriesKeys.map((key) => (
                  <th
                    key={key}
                    scope="col"
                    className={`py-2 px-2.5 text-right whitespace-nowrap ${
                      key === active ? "text-emerald-400" : ""
                    }`}
                  >
                    {key}
                    {key === active ? " (active)" : ""}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/60">
              {points.length === 0 ? (
                <tr>
                  <td
                    colSpan={seriesKeys.length + 1}
                    className="py-6 px-3 text-center text-zinc-500 font-sans text-xs"
                  >
                    No theoretical growth data is available for this analysis.
                  </td>
                </tr>
              ) : (
                points.map((point, rowIndex) => (
                  <tr key={`growth-row-${rowIndex}`} className="bg-zinc-950/20">
                    <th
                      scope="row"
                      className="py-2 px-2.5 text-left font-semibold text-zinc-200 whitespace-nowrap"
                    >
                      {formatGrowthValue(point?.n)}
                    </th>
                    {seriesKeys.map((key) => (
                      <td
                        key={key}
                        className={`py-2 px-2.5 text-right whitespace-nowrap ${
                          isFiniteNumber(point?.[key])
                            ? key === active
                              ? "text-emerald-300 font-semibold"
                              : "text-zinc-300"
                            : "text-amber-300/90"
                        }`}
                      >
                        {formatGrowthValue(point?.[key])}
                      </td>
                    ))}
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      )}

      {/* Theoretical Disclaimer Note */}
      <div className="flex items-start gap-2 mt-2 pt-2 border-t border-zinc-800 text-[11px] text-zinc-400">
        <Info className="w-3.5 h-3.5 text-zinc-400 shrink-0 mt-0.5" />
        <p>
          <span className="text-zinc-300 font-medium">Theoretical Asymptotic Model: </span>
          {graphData.disclaimer}
        </p>
      </div>
    </div>
  );
};
