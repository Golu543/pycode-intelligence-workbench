import React from "react";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup, waitFor, act } from "@testing-library/react";
import type { HistoryComparisonResponse, HistoryDeleteOutcome, HistoryItem, HistoryTrendsResponse } from "@/types/analysis";

vi.mock("@/lib/api", () => ({
  getHistory: vi.fn(),
  compareHistory: vi.fn(),
  getHistoryTrends: vi.fn(),
  deleteHistoryItem: vi.fn(),
}));

import { compareHistory, getHistory, getHistoryTrends, deleteHistoryItem } from "@/lib/api";
import { HistoryDrawer } from "./HistoryDrawer";

const mockedCompareHistory = vi.mocked(compareHistory);
const mockedGetHistory = vi.mocked(getHistory);
const mockedDeleteHistoryItem = vi.mocked(deleteHistoryItem);
const mockedGetHistoryTrends = vi.mocked(getHistoryTrends);

const ITEMS: HistoryItem[] = [
  {
    id: "result-1",
    submission_id: "11111111-aaaa-bbbb-cccc-000000000001",
    title: "Pair Finder",
    code_snippet: "def find_pairs(arr): ...",
    time_complexity: "O(n²)",
    space_complexity: "O(1)",
    confidence: "HIGH",
    created_at: "2026-12-08T10:00:00Z",
  },
  {
    id: "result-2",
    submission_id: "22222222-aaaa-bbbb-cccc-000000000002",
    title: "Binary Search",
    code_snippet: "def search(arr, x): ...",
    time_complexity: "O(log n)",
    space_complexity: "O(1)",
    confidence: "HIGH",
    created_at: "2026-12-08T11:00:00Z",
  },
];

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

async function renderDrawer() {
  const onClose = vi.fn();
  const onSelectSubmission = vi.fn();
  render(<HistoryDrawer isOpen onClose={onClose} onSelectSubmission={onSelectSubmission} />);
  await screen.findByText("Pair Finder");
  return { onClose, onSelectSubmission };
}

function openDeleteFor(title: string) {
  fireEvent.click(screen.getByRole("button", { name: `Delete analysis "${title}"` }));
}

beforeEach(() => {
  mockedGetHistory.mockResolvedValue({
    items: ITEMS.map((item) => ({ ...item })),
    next_cursor: null,
  });
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("HistoryDrawer filters and pagination", () => {
  it("applies the search filter through the paginated history API", async () => {
    await renderDrawer();

    fireEvent.change(screen.getByLabelText("Search title or code"), {
      target: { value: "Binary" },
    });

    fireEvent.click(screen.getByRole("button", { name: "Apply filters" }));

    await waitFor(() => {
      expect(mockedGetHistory).toHaveBeenLastCalledWith({ q: "Binary" });
    });
  });

  it("loads the next page and appends its history items", async () => {
    mockedGetHistory
      .mockResolvedValueOnce({
        items: [{ ...ITEMS[0] }],
        next_cursor: "cursor-page-2",
      })
      .mockResolvedValueOnce({
        items: [{ ...ITEMS[1] }],
        next_cursor: null,
      });

    await renderDrawer();

    fireEvent.click(screen.getByRole("button", { name: "Load more" }));

    await screen.findByText("Binary Search");

    expect(mockedGetHistory).toHaveBeenLastCalledWith({}, "cursor-page-2");
    expect(screen.getAllByText("Pair Finder").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Binary Search").length).toBeGreaterThan(0);
    expect(screen.queryByRole("button", { name: "Load more" })).toBeNull();
  });
});
describe("HistoryDrawer delete controls", () => {
  it("renders a keyboard-accessible delete button for every history item", async () => {
    await renderDrawer();
    for (const item of ITEMS) {
      const button = screen.getByRole("button", { name: `Delete analysis "${item.title}"` });
      expect(button.tagName).toBe("BUTTON");
      expect(button.getAttribute("type")).toBe("button");
      expect(button.getAttribute("aria-expanded")).toBe("false");
    }
  });

  it("does not trigger the row restore handler and asks for confirmation identifying the record", async () => {
    const { onClose, onSelectSubmission } = await renderDrawer();

    openDeleteFor("Pair Finder");

    expect(onSelectSubmission).not.toHaveBeenCalled();
    expect(onClose).not.toHaveBeenCalled();
    expect(mockedDeleteHistoryItem).not.toHaveBeenCalled();

    const confirm = screen.getByRole("group", { name: /Delete “Pair Finder”\?/ });
    expect(confirm.textContent).toContain("O(n²)");
    expect(confirm.textContent).toContain("11111111");
    expect(confirm.textContent).toContain("cannot be undone");
    expect(
      screen.getByRole("button", { name: 'Delete analysis "Pair Finder"' }).getAttribute("aria-expanded")
    ).toBe("true");

    // Focus moves to the safe default action.
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Cancel" }));

    // Clicking inside the confirmation does not restore the record either.
    fireEvent.click(confirm);
    expect(onSelectSubmission).not.toHaveBeenCalled();
  });

  it("cancels without calling the API and returns focus to the delete control", async () => {
    await renderDrawer();
    openDeleteFor("Pair Finder");

    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));

    expect(mockedDeleteHistoryItem).not.toHaveBeenCalled();
    expect(screen.queryByRole("group")).toBeNull();
    expect(screen.getAllByText("Pair Finder")[0]).toBeTruthy();
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: 'Delete analysis "Pair Finder"' })
    );
  });

  it("closes the confirmation with Escape", async () => {
    const { onClose } = await renderDrawer();
    openDeleteFor("Pair Finder");

    fireEvent.keyDown(screen.getByRole("button", { name: "Cancel" }), { key: "Escape" });

    expect(screen.queryByRole("group")).toBeNull();
    expect(onClose).not.toHaveBeenCalled();
    expect(mockedDeleteHistoryItem).not.toHaveBeenCalled();
  });

  it("shows a pending state and removes the record only after the API confirms deletion", async () => {
    const pending = deferred<HistoryDeleteOutcome>();
    mockedDeleteHistoryItem.mockReturnValue(pending.promise);
    const { onSelectSubmission } = await renderDrawer();

    openDeleteFor("Pair Finder");
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));

    expect(mockedDeleteHistoryItem).toHaveBeenCalledWith(ITEMS[0].submission_id);
    const pendingButton = screen.getByRole("button", { name: "Deleting..." });
    expect((pendingButton as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole("button", { name: "Cancel" }) as HTMLButtonElement).disabled).toBe(true);
    // Still listed while the request is in flight.
    expect(screen.getAllByText("Pair Finder")[0]).toBeTruthy();

    await act(async () => {
      pending.resolve("deleted");
    });

    expect(screen.queryByText("Pair Finder")).toBeNull();
    expect(screen.getAllByText("Binary Search")[0]).toBeTruthy();
    expect(screen.getByRole("status").textContent).toContain('Deleted "Pair Finder" from history.');
    expect(onSelectSubmission).not.toHaveBeenCalled();
  });

  it("keeps the record and shows a recoverable error when the API fails", async () => {
    mockedDeleteHistoryItem.mockRejectedValueOnce(new Error("Database unavailable"));
    await renderDrawer();

    openDeleteFor("Pair Finder");
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Database unavailable");
    expect(alert.textContent).toContain("The record was kept");
    expect(screen.getAllByText("Pair Finder")[0]).toBeTruthy();

    // Retrying succeeds and removes the record.
    mockedDeleteHistoryItem.mockResolvedValueOnce("deleted");
    fireEvent.click(screen.getByRole("button", { name: "Retry delete" }));

    await waitFor(() => expect(screen.queryByText("Pair Finder")).toBeNull());
    expect(mockedDeleteHistoryItem).toHaveBeenCalledTimes(2);
  });

  it("removes an already-missing record without leaving a broken item", async () => {
    mockedDeleteHistoryItem.mockResolvedValueOnce("not_found");
    await renderDrawer();

    openDeleteFor("Pair Finder");
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));

    await waitFor(() => expect(screen.queryByText("Pair Finder")).toBeNull());
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByRole("status").textContent).toContain("already deleted or is no longer available");
  });

  it("stays consistent with the backend when the drawer is refreshed after a deletion", async () => {
    mockedDeleteHistoryItem.mockResolvedValueOnce("deleted");
    await renderDrawer();

    openDeleteFor("Pair Finder");
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(screen.queryByText("Pair Finder")).toBeNull());

    // The backend now lists only the remaining record.
    mockedGetHistory.mockResolvedValueOnce({ items: [{ ...ITEMS[1] }], next_cursor: null });
    fireEvent.click(screen.getByTitle("Refresh History"));

    await screen.findByText("Binary Search");
    expect(mockedGetHistory).toHaveBeenCalledTimes(2);
    expect(screen.queryByText("Pair Finder")).toBeNull();
    expect(screen.getByRole("status").textContent).toBe("");
  });

  it("drops a deleted record from the compare selection", async () => {
    mockedDeleteHistoryItem.mockResolvedValueOnce("deleted");
    await renderDrawer();

    fireEvent.click(screen.getByTitle("Toggle Compare Mode"));
    fireEvent.click(screen.getByTestId(`history-item-${ITEMS[0].submission_id}`));
    expect(screen.getByText("BASE")).toBeTruthy();

    openDeleteFor("Pair Finder");
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));

    await waitFor(() => expect(screen.queryByText("Pair Finder")).toBeNull());
    expect(screen.queryByText("BASE")).toBeNull();
    expect(screen.getByText("Select 2 runs to compare")).toBeTruthy();
  });

  it("opens CompareModal with provenance compatibility when two runs are compared", async () => {
    const comparison: HistoryComparisonResponse = {
      base_id: ITEMS[0].submission_id,
      base_title: ITEMS[0].title,
      base_created_at: ITEMS[0].created_at,
      base_schema_version: "1.0.0",
      base_is_legacy: false,
      base_provenance: null,
      target_id: ITEMS[1].submission_id,
      target_title: ITEMS[1].title,
      target_created_at: ITEMS[1].created_at,
      target_schema_version: "1.0.0",
      target_is_legacy: false,
      target_provenance: {
        provenance_schema_version: "1.0.0",
        analyzer_version: "1.0.0",
        analyzer_build_id: null,
        backend_python_version: "3.13.14",
        backend_python_implementation: "CPython",
        target_python_syntax_version: "3.13",
        target_python_syntax_explicit: false,
        metrics_schema_version: "1.0.0",
        cost_model_revision: "1.0.0",
      },
      schema_compatible: true,
      provenance_compatibility: {
        status: "LEGACY_QUALIFIED",
        fully_comparable: false,
        base_provenance_present: false,
        target_provenance_present: true,
        reasons: ["Baseline record lacks provenance metadata; comparison is legacy-qualified."],
        informational_differences: [],
        comparable_groups: [],
        affected_groups: ["headline_complexity", "unresolved_inventory", "code_statistics", "scope_metrics", "project_metrics"],
        unavailable_groups: [],
      },
      headline: {
        time_complexity: { base_value: "O(n²)", target_value: "O(log n)", status: "CHANGED" },
        tight_bound: { base_value: null, target_value: "Θ(log n)", status: "UNAVAILABLE" },
        space_complexity: { base_value: "O(1)", target_value: "O(1)", status: "IDENTICAL" },
        confidence: { base_value: "HIGH", target_value: "HIGH", status: "IDENTICAL" },
        analysis_status: { base_value: "COMPLETE", target_value: "COMPLETE", status: "IDENTICAL" },
        analysis_complete: { base_value: true, target_value: true, status: "IDENTICAL" },
      },
      statistics: {},
      patterns_added: [],
      patterns_removed: [],
      patterns_retained: [],
      unresolved_costs_diff: {
        base_count: 0,
        target_count: 0,
        delta: 0,
        status: "IDENTICAL",
        added: [],
        removed: [],
        retained: [],
      },
      scope_metrics: [],
      disclaimer: "Static comparison disclaimer.",
    };
    mockedCompareHistory.mockResolvedValueOnce(comparison);
    await renderDrawer();

    fireEvent.click(screen.getByTitle("Toggle Compare Mode"));
    fireEvent.click(screen.getByTestId(`history-item-${ITEMS[0].submission_id}`));
    fireEvent.click(screen.getByTestId(`history-item-${ITEMS[1].submission_id}`));
    fireEvent.click(screen.getByRole("button", { name: "Compare" }));

    expect(mockedCompareHistory).toHaveBeenCalledWith(
      ITEMS[0].submission_id,
      ITEMS[1].submission_id
    );
    expect(await screen.findByText(/Compatibility Status: Legacy \/ Qualified/)).toBeTruthy();
    expect(
      screen.getByText("Baseline provenance metadata unavailable (historical record).")
    ).toBeTruthy();
  });
});


describe("HistoryDrawer metric trends", () => {
  const thirdItem: HistoryItem = {
    id: "result-3",
    submission_id: "33333333-aaaa-bbbb-cccc-000000000003",
    title: "Merge Sort",
    code_snippet: "def merge_sort(arr): ...",
    time_complexity: "O(n log n)",
    space_complexity: "O(n)",
    confidence: "HIGH",
    created_at: "2026-12-08T12:00:00Z",
  };

  const trends: HistoryTrendsResponse = {
    runs: [
      {
        submission_id: ITEMS[0].submission_id,
        title: ITEMS[0].title,
        created_at: ITEMS[0].created_at,
        is_legacy: false,
        compatibility_status: "COMPATIBLE",
        compatibility_reasons: [],
      },
      {
        submission_id: ITEMS[1].submission_id,
        title: ITEMS[1].title,
        created_at: ITEMS[1].created_at,
        is_legacy: false,
        compatibility_status: "COMPATIBLE",
        compatibility_reasons: [],
      },
      {
        submission_id: thirdItem.submission_id,
        title: thirdItem.title,
        created_at: thirdItem.created_at,
        is_legacy: false,
        compatibility_status: "COMPATIBLE",
        compatibility_reasons: [],
      },
    ],
    series: [
      {
        metric: "function_count",
        label: "Function count",
        metric_group: "code_statistics",
        unit: "functions",
        points: [
          {
            submission_id: ITEMS[0].submission_id,
            created_at: ITEMS[0].created_at,
            value: 4,
            status: "AVAILABLE",
          },
          {
            submission_id: ITEMS[1].submission_id,
            created_at: ITEMS[1].created_at,
            value: 6,
            status: "AVAILABLE",
          },
          {
            submission_id: thirdItem.submission_id,
            created_at: thirdItem.created_at,
            value: null,
            status: "UNAVAILABLE",
            reason: "Metric was not recorded for this run.",
          },
        ],
      },
    ],
    disclaimer: "Static-analysis trends only.",
  };

  beforeEach(() => {
    mockedGetHistory.mockResolvedValue({
      items: [...ITEMS.map((item) => ({ ...item })), { ...thirdItem }],
      next_cursor: null,
    });
    mockedGetHistoryTrends.mockResolvedValue(trends);
  });

  it("allows selecting three runs and requests trends for all selected runs", async () => {
    await renderDrawer();

    fireEvent.click(screen.getByTitle("Toggle Compare Mode"));

    const first = screen.getByTestId(`history-item-${ITEMS[0].submission_id}`);
    const second = screen.getByTestId(`history-item-${ITEMS[1].submission_id}`);
    const third = screen.getByTestId(`history-item-${thirdItem.submission_id}`);

    fireEvent.click(first);
    fireEvent.click(second);
    fireEvent.click(third);

    expect(screen.getByText("3 runs selected")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "View Trends" }));

    await screen.findByRole("heading", { name: "Analysis Run Trends" });

    expect(mockedGetHistoryTrends).toHaveBeenCalledWith([
      ITEMS[0].submission_id,
      ITEMS[1].submission_id,
      thirdItem.submission_id,
    ]);
  });

  it("displays metric trends and unavailable-value explanations", async () => {
    await renderDrawer();

    fireEvent.click(screen.getByTitle("Toggle Compare Mode"));
    fireEvent.click(screen.getByTestId(`history-item-${ITEMS[0].submission_id}`));
    fireEvent.click(screen.getByTestId(`history-item-${ITEMS[1].submission_id}`));
    fireEvent.click(screen.getByTestId(`history-item-${thirdItem.submission_id}`));
    fireEvent.click(screen.getByRole("button", { name: "View Trends" }));

    expect(
      await screen.findByRole("heading", { name: "Analysis Run Trends" })
    ).toBeTruthy();

    expect(screen.getByText("Function count")).toBeTruthy();
    expect(screen.getAllByText("Pair Finder")[0]).toBeTruthy();
    expect(screen.getAllByText("Binary Search")[0]).toBeTruthy();
    expect(screen.getAllByText("Merge Sort")[0]).toBeTruthy();
    expect(
      await screen.findByText("Unavailable: Metric was not recorded for this run.")
    ).toBeTruthy();
    expect(screen.getByText("Static-analysis trends only.")).toBeTruthy();
  });
});
