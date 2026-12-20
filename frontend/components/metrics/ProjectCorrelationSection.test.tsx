import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";

import { afterEach, expect, it, vi } from "vitest";

import type { CorrelationDimension, ProjectCorrelationReport } from "@/types/analysis";

import { ProjectCorrelationSection } from "./ProjectCorrelationSection";



// JSDOM does not lay out charts. These tests cover the data and status UI around the plot.

vi.mock("recharts", async importOriginal => ({

  ...await importOriginal<typeof import("recharts")>(),

  ResponsiveContainer: () => null,

}));



afterEach(cleanup);



const insufficient: CorrelationDimension = {

  dimension_name: "statement_count",

  status: "INSUFFICIENT_SAMPLE",

  sample_size: 2,

  pearson_r: null,

  diagnostic_message: "At least three paired observations are required.",

  pairs: [],

};

const zeroVariance: CorrelationDimension = {

  dimension_name: "ast_depth",

  status: "ZERO_VARIANCE",

  sample_size: 3,

  pearson_r: null,

  spearman_rho: null,

  diagnostic_message: "AST depth has zero variance.",

  pairs: [1, 2, 3].map(m => ({ scope_id: `f@${m}`, cyclomatic_complexity: m, metric_value: 3 })),

};

const report: ProjectCorrelationReport = {

  eligible_scope_count: 3,

  dimensions: {

    cyclomatic_vs_statement_count: insufficient,

    cyclomatic_vs_ast_depth: zeroVariance,

  },

  disclaimer: "Correlation is descriptive.",

};



it("distinguishes historical, unavailable, and empty reports", () => {

  const { rerender } = render(<ProjectCorrelationSection correlation={undefined} hasProjectMetrics={false} />);

  expect(screen.getByText("Historical Record")).toBeTruthy();

  rerender(<ProjectCorrelationSection correlation={null} />);

  expect(screen.getByText("Unavailable")).toBeTruthy();

  rerender(<ProjectCorrelationSection correlation={{ ...report, dimensions: {} }} />);

  expect(screen.getByText("0 Dimensions")).toBeTruthy();

  expect(screen.queryByRole("group", { name: "Correlation dimension selector" })).toBeNull();

});



it("preserves missing coefficients and sample counts when changing dimensions", () => {

  const { rerender } = render(<ProjectCorrelationSection correlation={report} />);

  const statement = screen.getByRole("button", { name: /Statement Count/ });

  const depth = screen.getByRole("button", { name: /AST Depth/ });

  expect(statement.getAttribute("aria-pressed")).toBe("true");

  const first = within(screen.getByRole("region", { name: /Statement Count detailed correlation analysis/ }));

  expect(first.getByText("Sample n < 3")).toBeTruthy();

  expect(first.getByText("2 scopes")).toBeTruthy();

  expect(first.getAllByText("—")).toHaveLength(2);

  expect(first.getByText(/No observation pairs available/)).toBeTruthy();

  expect(first.getAllByText("At least three paired observations are required.")).toHaveLength(2);



  fireEvent.click(depth);

  expect(depth.getAttribute("aria-pressed")).toBe("true");

  const second = within(screen.getByRole("region", { name: /AST Depth detailed correlation analysis/ }));

  expect(second.getByText("Zero Variance")).toBeTruthy();

  expect(second.getByText("3 scopes")).toBeTruthy();

  expect(second.getAllByText("—")).toHaveLength(2);

  expect(second.queryByText("0.00")).toBeNull();

  expect(second.getByText("AST depth has zero variance.")).toBeTruthy();

  expect(second.getByText(/Plotting 3 observation pairs; Backend sample size: 3/)).toBeTruthy();



  rerender(<ProjectCorrelationSection correlation={{ ...report }} />);

  expect(statement.getAttribute("aria-pressed")).toBe("true");

});



it("distinguishes a real zero coefficient and excludes non-finite plot coordinates", () => {

  render(<ProjectCorrelationSection correlation={{

    ...report,

    dimensions: {

      cyclomatic_vs_ast_depth: {

        ...zeroVariance,

        status: "DESCRIPTIVE_ONLY",

        pearson_r: 0,

        spearman_rho: -0.5,

        diagnostic_message: null,

        pairs: [

          ...zeroVariance.pairs.slice(0, 2),

          { scope_id: "invalid@9", cyclomatic_complexity: 4, metric_value: Infinity },

        ],

      },

    },

  }} />);

  const detail = within(screen.getByRole("region", { name: /AST Depth detailed correlation analysis/ }));

  expect(detail.getByText("Descriptive", { exact: true })).toBeTruthy();

  expect(detail.getByText("0.00")).toBeTruthy();

  expect(detail.getByText("-0.50")).toBeTruthy();

  expect(detail.getByText(/Plotting 2 observation pairs \(1 non-finite pair omitted\); Backend sample size: 3/)).toBeTruthy();

});



it("offers a keyboard-accessible correlation table with unavailable values and synced metric selection", () => {

  const dimension: CorrelationDimension = {

    ...zeroVariance,

    status: "DESCRIPTIVE_ONLY",

    pearson_r: 0.5,

    spearman_rho: 0.4,

    diagnostic_message: null,

    pairs: [

      { scope_id: "f@1", cyclomatic_complexity: 1, metric_value: 3 },

      { scope_id: "f@2", cyclomatic_complexity: 2, metric_value: 4 },

      { scope_id: "invalid@9", cyclomatic_complexity: 4, metric_value: Infinity },

    ],

  };

  render(

    <ProjectCorrelationSection

      correlation={{

        ...report,

        dimensions: {

          cyclomatic_vs_statement_count: insufficient,

          cyclomatic_vs_ast_depth: dimension,

        },

      }}

      scopes={[

        {

          scope_id: "f@1",

          name: "first_scope",

          scope_type: "function",

          lineno: 1,

          end_lineno: 4,

          cyclomatic: {} as never,

          structural: {} as never,

          halstead: {} as never,

        },

      ]}

    />

  );



  const tableButton = screen.getByRole("button", { name: "Data table" });

  const chartButton = screen.getByRole("button", { name: "Chart" });

  expect(tableButton.tabIndex).toBe(0);

  fireEvent.click(screen.getByRole("button", { name: /AST Depth/ }));

  fireEvent.click(tableButton);

  expect(tableButton.getAttribute("aria-pressed")).toBe("true");

  expect(chartButton.getAttribute("aria-pressed")).toBe("false");



  const region = screen.getByRole("region", {

    name: "Cyclomatic vs AST Depth correlation data table",

  });

  expect(region.tabIndex).toBe(0);

  const table = within(region).getByRole("table");

  const caption = table.querySelector("caption")?.textContent ?? "";

  expect(caption).toContain("Showing 3 paired observations for active metric Cyclomatic vs AST Depth");

  expect(caption).toContain("Axes: Cyclomatic Complexity (M) and Max AST Depth");

  expect(caption).toContain(

    "1 non-finite or missing pair is omitted from the chart and marked Unavailable"

  );

  expect(within(table).getByRole("columnheader", { name: "Cyclomatic Complexity (M)" })).toBeTruthy();

  expect(within(table).getByRole("columnheader", { name: "Max AST Depth" })).toBeTruthy();

  expect(within(table).getByRole("columnheader", { name: "Chart status" })).toBeTruthy();

  expect(within(table).getByRole("rowheader", { name: /first_scope/ })).toBeTruthy();

  expect(within(table).getByText("L1–L4")).toBeTruthy();

    expect(within(table).getAllByText("Plotted")).toHaveLength(2);
  const invalidRow = within(table).getByRole("rowheader", { name: /invalid@9/ }).closest("tr")!;
  expect(within(invalidRow).getAllByText("Unavailable").length).toBeGreaterThanOrEqual(1);
  expect(within(invalidRow).getByText("Unavailable (omitted from chart)")).toBeTruthy();




  // Changing the metric while the table is open keeps both views on the new metric.

  fireEvent.click(screen.getByRole("button", { name: /Statement Count/ }));

  expect(screen.getByRole("button", { name: /Statement Count/ }).getAttribute("aria-pressed")).toBe("true");

  const statementRegion = screen.getByRole("region", {

    name: "Cyclomatic vs Statement Count correlation data table",

  });

  expect(within(statementRegion).getByText(/No observation pairs available/)).toBeTruthy();

  expect(

    within(statementRegion).getByText(/At least three paired observations are required/)

  ).toBeTruthy();



  fireEvent.click(chartButton);

  expect(chartButton.getAttribute("aria-pressed")).toBe("true");

  expect(screen.queryByRole("cell")).toBeNull();

  expect(within(screen.getByRole("region", { name: /Statement Count detailed correlation analysis/ })).getByText(/No observation pairs available/)).toBeTruthy();

});
