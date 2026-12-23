import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import type { TheoreticalGraphData } from "@/types/analysis";
import { ComplexityChart } from "./ComplexityChart";

// JSDOM does not lay out charts. These tests cover the view switch, table data and accessibility.
vi.mock("recharts", async importOriginal => ({
  ...await importOriginal<typeof import("recharts")>(),
  ResponsiveContainer: () => null,
}));

afterEach(cleanup);

const graphData: TheoreticalGraphData = {
  active_complexity: "O(n)",
  disclaimer: "Theoretical asymptotic model only.",
  growth_points: [
    {
      n: 1,
      "O(1)": 1,
      "O(log n)": 0,
      "O(n)": 1,
      "O(n log n)": 0,
      "O(n²)": 1,
      "O(n³)": 1,
      "O(2^n)": 2,
      "O(3^n)": 3,
      "O(n!)": 1,
    },
    {
      n: 4,
      "O(1)": 1,
      "O(log n)": 2,
      "O(n)": 4,
      "O(n log n)": 8,
      "O(n²)": 16,
      "O(n³)": 64,
      "O(2^n)": 16,
      "O(3^n)": 81,
      "O(n!)": 24,
    },
    {
      n: 8,
      "O(1)": null,
      "O(log n)": 3,
      "O(n)": Infinity,
      "O(n log n)": 24,
      "O(n²)": 64,
      "O(n³)": 512,
      "O(2^n)": 256,
      "O(3^n)": 5000,
      "O(n!)": 5000,
    },
  ],
};

it("switches by keyboard-accessible buttons between the growth chart and an equivalent table", () => {
  render(<ComplexityChart graphData={graphData} />);
  const chartButton = screen.getByRole("button", { name: "Chart" });
  const tableButton = screen.getByRole("button", { name: "Data table" });

  expect(chartButton.getAttribute("aria-pressed")).toBe("true");
  expect(tableButton.getAttribute("aria-pressed")).toBe("false");
  expect(chartButton.tabIndex).toBe(0);
  expect(tableButton.tabIndex).toBe(0);

  fireEvent.click(tableButton);
  expect(chartButton.getAttribute("aria-pressed")).toBe("false");
  expect(tableButton.getAttribute("aria-pressed")).toBe("true");

  const region = screen.getByRole("region", {
    name: "Theoretical growth comparison data table",
  });
  expect(region.tabIndex).toBe(0);
  const table = within(region).getByRole("table");
  const caption = table.querySelector("caption")?.textContent ?? "";

  expect(within(table).getByRole("columnheader", { name: "Input Size (n)" })).toBeTruthy();
  expect(within(table).getByRole("columnheader", { name: "O(n) (active)" })).toBeTruthy();
  expect(within(table).getByRole("columnheader", { name: "O(n!)" })).toBeTruthy();
  expect(caption).toContain("Showing 3 input sizes for active series O(n)");
  expect(caption).toContain("Axis labels: Input Size (n) and Normalized Operations");
  expect(caption).toContain(
    "2 missing or non-finite observations are marked Unavailable and omitted from the chart"
  );
  expect(within(table).getAllByText("Unavailable")).toHaveLength(2);
  expect(within(table).getByRole("rowheader", { name: "1" })).toBeTruthy();
  expect(screen.getByText("Theoretical asymptotic model only.")).toBeTruthy();

  fireEvent.click(chartButton);
  expect(chartButton.getAttribute("aria-pressed")).toBe("true");
  expect(screen.queryByRole("region", { name: "Theoretical growth comparison data table" })).toBeNull();
});

it("shows an empty table state while keeping the axis headers and disclaimer", () => {
  render(
    <ComplexityChart
      graphData={{ active_complexity: "O(1)", growth_points: [], disclaimer: "Model only." }}
    />
  );
  fireEvent.click(screen.getByRole("button", { name: "Data table" }));

  const region = screen.getByRole("region", {
    name: "Theoretical growth comparison data table",
  });
  expect(
    within(region).getByText("No theoretical growth data is available for this analysis.")
  ).toBeTruthy();
  expect(within(region).getByRole("columnheader", { name: "O(1) (active)" })).toBeTruthy();
  expect(screen.getByText("Model only.")).toBeTruthy();
});

it("does not highlight a curve when the complexity is unavailable", () => {
  render(
    <ComplexityChart
      graphData={{
        active_complexity: "UNAVAILABLE",
        growth_points: graphData.growth_points,
        disclaimer: "Theoretical model only.",
      }}
    />
  );

  expect(screen.getByText("Unavailable")).toBeTruthy();
  expect(screen.getByRole("status").textContent).toContain("none is highlighted");

  fireEvent.click(screen.getByRole("button", { name: "Data table" }));

  const region = screen.getByRole("region", {
    name: "Theoretical growth comparison data table",
  });

  expect(
    within(region).queryByRole("columnheader", { name: /active/ })
  ).toBeNull();
  expect(
    within(region).getByText(/No supported active curve is available/)
  ).toBeTruthy();
});