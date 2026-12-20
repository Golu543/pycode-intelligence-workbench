"use client";

import React from "react";

export type ChartView = "chart" | "table";

interface ChartViewToggleProps {
  view: ChartView;
  onChange: (view: ChartView) => void;
  label: string;
}

/** Keyboard-accessible switch between a chart and its equivalent data table. */
export const ChartViewToggle: React.FC<ChartViewToggleProps> = ({ view, onChange, label }) => (
  <div
    role="group"
    aria-label={label}
    className="inline-flex items-center rounded-lg border border-zinc-700/80 bg-zinc-950/70 p-0.5 text-[11px] font-medium"
  >
    <button
      type="button"
      aria-pressed={view === "chart"}
      onClick={() => onChange("chart")}
      className={`px-2 py-1 rounded-md transition focus:outline-hidden focus-visible:ring-2 focus-visible:ring-emerald-500 ${
        view === "chart"
          ? "bg-zinc-800 text-emerald-400 shadow-xs"
          : "text-zinc-400 hover:text-zinc-200"
      }`}
    >
      Chart
    </button>
    <button
      type="button"
      aria-pressed={view === "table"}
      onClick={() => onChange("table")}
      className={`px-2 py-1 rounded-md transition focus:outline-hidden focus-visible:ring-2 focus-visible:ring-emerald-500 ${
        view === "table"
          ? "bg-zinc-800 text-emerald-400 shadow-xs"
          : "text-zinc-400 hover:text-zinc-200"
      }`}
    >
      Data table
    </button>
  </div>
);
