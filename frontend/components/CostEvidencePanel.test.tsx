import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import type { CostEvidence } from "@/types/analysis";
import { CostEvidencePanel } from "./CostEvidencePanel";

afterEach(cleanup);

const evidence: CostEvidence[] = [
  {
    evidence_id: "ev_0001",
    scope_id: "build@1",
    scope_name: "build",
    operation: "append",
    operation_kind: "call",
    source_kind: "proven_builtin",
    line: 4,
    column: 9,
    target: "list.append",
    receiver_evidence: ["Receiver list from 'list literal or comprehension'."],
    arguments: ["var:i"],
    operation_bound: "O(1)",
    loop_depth: 1,
    loop_multiplier: "n",
    enclosing_loop_id: "loop@3",
    composition: "Enclosed in loop depth 1 (multiplier n); per-iteration bound O(1) is absorbed.",
    assumptions: [],
    limitations: [],
    confidence: "HIGH",
  },
  {
    evidence_id: "ev_0002",
    scope_id: "build@1",
    scope_name: "build",
    operation: "transform",
    operation_kind: "call",
    source_kind: "unresolved",
    line: 5,
    column: 9,
    target: "transform",
    receiver_evidence: [],
    arguments: ["var:rows"],
    operation_bound: "Unknown",
    loop_depth: 1,
    loop_multiplier: "n",
    enclosing_loop_id: "loop@3",
    composition: "Unresolved operation excluded from proven bounds.",
    assumptions: ["Model assumes standard built-in behavior."],
    limitations: ["unresolved external call 'transform' on line 5"],
    confidence: "LOW",
  },
];

it("stays collapsed by default and exposes an accessible evidence table when opened", () => {
  render(
    <CostEvidencePanel
      evidence={evidence}
      schemaVersion="1.0"
      truncated={false}
    />
  );

  const details = screen.getByText("Structured Cost Evidence").closest("details");
  expect(details).toBeTruthy();
  expect(details?.hasAttribute("open")).toBe(false);
  expect(screen.getByText("2 records")).toBeTruthy();
  expect(screen.getByText(/Collapsed by default/)).toBeTruthy();

  const region = screen.getByRole("region", { name: "Structured cost evidence table" });
  expect(region.tabIndex).toBe(0);
  const table = within(region).getByRole("table");
  const caption = table.querySelector("caption")?.textContent ?? "";
  expect(caption).toContain("Versioned per-operation cost evidence (schema 1.0)");

  expect(within(table).getByRole("columnheader", { name: "Source" })).toBeTruthy();
  expect(within(table).getByRole("columnheader", { name: "Classification" })).toBeTruthy();
  expect(within(table).getByRole("columnheader", { name: "Loop" })).toBeTruthy();
  expect(within(table).getAllByRole("rowheader", { name: /build/ })).toHaveLength(2);
  expect(within(table).getAllByText("L4:C9")).toHaveLength(1);
  expect(within(table).getByText("Proven built-in")).toBeTruthy();
  expect(within(table).getByText("Unresolved")).toBeTruthy();
  expect(within(table).getByText("HIGH confidence")).toBeTruthy();
  expect(within(table).getByText("LOW confidence")).toBeTruthy();
  expect(within(table).getByText(/list\.append/)).toBeTruthy();
  expect(within(table).getAllByText("depth 1")).toHaveLength(2);
  expect(within(table).getAllByText("n")).toHaveLength(2);
  expect(within(table).getByText(/Enclosed in loop depth 1/)).toBeTruthy();
  expect(within(table).getByText(/unresolved external call/)).toBeTruthy();
});

it("shows a truncation notice and schema version when the inventory is capped", () => {
  render(
    <CostEvidencePanel
      evidence={[evidence[0]]}
      schemaVersion="1.0"
      truncated
    />
  );
  expect(screen.getByText(/capped at 1 records/)).toBeTruthy();
  expect(screen.getByText(/Schema 1.0/)).toBeTruthy();
});

it("renders nothing when no structured evidence is available", () => {
  const { container } = render(<CostEvidencePanel evidence={[]} />);
  expect(container.firstChild).toBeNull();
});
