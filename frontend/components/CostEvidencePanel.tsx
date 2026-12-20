"use client";

import React from "react";
import { ChevronRight, ListTree } from "lucide-react";
import type { CostEvidence, CostEvidenceSourceKind } from "@/types/analysis";

interface CostEvidencePanelProps {
  evidence?: CostEvidence[];
  truncated?: boolean | null;
  schemaVersion?: string | null;
}

const SOURCE_KIND_LABELS: Record<CostEvidenceSourceKind, string> = {
  proven_builtin: "Proven built-in",
  resolved_user_function: "Resolved user function",
  inferred: "Inferred",
  unresolved: "Unresolved",
};

const SOURCE_KIND_STYLES: Record<CostEvidenceSourceKind, string> = {
  proven_builtin: "bg-emerald-500/10 text-emerald-300 border-emerald-500/30",
  resolved_user_function: "bg-sky-500/10 text-sky-300 border-sky-500/30",
  inferred: "bg-amber-500/10 text-amber-300 border-amber-500/30",
  unresolved: "bg-rose-500/10 text-rose-300 border-rose-500/30",
};

function formatLocation(line: number | null | undefined, column: number | null | undefined) {
  if (line == null) return "unknown";
  return column == null ? `L${line}` : `L${line}:C${column}`;
}

function formatEvidenceList(items?: string[]) {
  return (items ?? []).filter(item => item && item.trim().length > 0);
}

export const CostEvidencePanel: React.FC<CostEvidencePanelProps> = ({
  evidence,
  truncated,
  schemaVersion,
}) => {
  if (!evidence || evidence.length === 0) return null;

  return (
    <details className="group rounded-xl border border-zinc-800 bg-zinc-900/60">
      <summary className="flex cursor-pointer list-none items-center justify-between gap-3 rounded-xl p-4 text-left focus:outline-hidden focus-visible:ring-2 focus-visible:ring-emerald-500 [&::-webkit-details-marker]:hidden">
        <div className="flex items-start gap-2.5">
          <ChevronRight className="mt-0.5 h-4 w-4 shrink-0 text-zinc-400 transition-transform group-open:rotate-90" />
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <ListTree className="h-4 w-4 text-emerald-400" />
              <h3 className="text-sm font-semibold text-zinc-200">
                Structured Cost Evidence
              </h3>
              <span className="rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
                {evidence.length} {evidence.length === 1 ? "record" : "records"}
              </span>
            </div>
            <p className="mt-1 text-[11px] text-zinc-400">
              Per-operation provenance, loop multipliers, assumptions and limitations.
              Collapsed by default to keep the dashboard compact.
            </p>
          </div>
        </div>
        <span className="hidden shrink-0 font-mono text-[10px] text-zinc-500 sm:block">
          Schema {schemaVersion || "1.0"}
        </span>
      </summary>

      <div className="border-t border-zinc-800 p-3">
        {truncated && (
          <p className="mb-2 rounded-lg border border-amber-500/20 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200">
            The evidence inventory was capped at {evidence.length} records; additional
            operations are omitted from this view.
          </p>
        )}

        <div
          role="region"
          aria-label="Structured cost evidence table"
          tabIndex={0}
          className="max-h-96 overflow-auto rounded-lg border border-zinc-800 focus:outline-hidden focus-visible:ring-2 focus-visible:ring-emerald-500"
        >
          <table className="w-full border-collapse text-left font-mono text-[11px]">
            <caption className="border-b border-zinc-800 bg-zinc-950/70 p-2.5 text-left font-sans text-[11px] text-zinc-300">
              Versioned per-operation cost evidence (schema {schemaVersion || "1.0"}).
              Each row links a modeled operation to its source location, loop multiplier
              and composition into the conclusion.
            </caption>
            <thead className="sticky top-0 bg-zinc-900 text-[10px] uppercase tracking-wider text-zinc-400">
              <tr className="border-b border-zinc-800">
                <th scope="col" className="whitespace-nowrap px-2.5 py-2">
                  Source
                </th>
                <th scope="col" className="whitespace-nowrap px-2.5 py-2">
                  Operation
                </th>
                <th scope="col" className="whitespace-nowrap px-2.5 py-2">
                  Classification
                </th>
                <th scope="col" className="whitespace-nowrap px-2.5 py-2">
                  Bound
                </th>
                <th scope="col" className="whitespace-nowrap px-2.5 py-2">
                  Loop
                </th>
                <th scope="col" className="min-w-64 px-2.5 py-2">
                  Composition &amp; Evidence
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/60">
              {evidence.map(record => {
                const receiverEvidence = formatEvidenceList(record.receiver_evidence);
                const assumptions = formatEvidenceList(record.assumptions);
                const limitations = formatEvidenceList(record.limitations);
                return (
                  <tr key={record.evidence_id} className="align-top bg-zinc-950/20">
                    <th scope="row" className="whitespace-nowrap px-2.5 py-2 text-left font-normal">
                      <span className="block font-sans font-semibold text-zinc-200">
                        {record.scope_name}
                      </span>
                      <span className="block text-[10px] text-zinc-500">
                        {formatLocation(record.line, record.column)}
                      </span>
                    </th>
                    <td className="px-2.5 py-2 text-zinc-200">
                      <span className="block">{record.operation}</span>
                      <span className="block text-[10px] text-zinc-500">
                        {record.operation_kind}
                        {record.target ? ` · ${record.target}` : ""}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-2.5 py-2">
                      <span
                        className={`inline-block rounded border px-1.5 py-0.5 font-sans text-[10px] ${
                          SOURCE_KIND_STYLES[record.source_kind]
                        }`}
                      >
                        {SOURCE_KIND_LABELS[record.source_kind]}
                      </span>
                      <span className="mt-1 block text-[10px] text-zinc-500">
                        {record.confidence} confidence
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-2.5 py-2 text-emerald-300">
                      {record.operation_bound}
                    </td>
                    <td className="whitespace-nowrap px-2.5 py-2 text-zinc-300">
                      {record.loop_depth > 0 ? (
                        <>
                          <span className="block">depth {record.loop_depth}</span>
                          {record.loop_multiplier && (
                            <span className="block text-[10px] text-zinc-500">
                              {record.loop_multiplier}
                            </span>
                          )}
                        </>
                      ) : (
                        <span className="text-zinc-600">—</span>
                      )}
                    </td>
                    <td className="min-w-64 px-2.5 py-2 font-sans text-[11px] leading-relaxed text-zinc-300">
                      <p>{record.composition}</p>
                      {receiverEvidence.length > 0 && (
                        <p className="mt-1 text-[10px] text-zinc-500">
                          Evidence: {receiverEvidence.join(" ")}
                        </p>
                      )}
                      {record.arguments && record.arguments.length > 0 && (
                        <p className="mt-1 text-[10px] text-zinc-500">
                          Arguments: {record.arguments.join(", ")}
                        </p>
                      )}
                      {assumptions.length > 0 && (
                        <p className="mt-1 text-[10px] text-amber-300/90">
                          Assumptions: {assumptions.join(" ")}
                        </p>
                      )}
                      {limitations.length > 0 && (
                        <p className="mt-1 text-[10px] text-rose-300/90">
                          Limitations: {limitations.join(" ")}
                        </p>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </details>
  );
};
