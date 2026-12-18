import { describe, it, expect, afterEach, vi } from "vitest";
import { deleteHistoryItem, getHistory, getHistoryTrends } from "./api";

function mockFetch(response: Response) {
  const fetchMock = vi.fn().mockResolvedValue(response);
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("getHistory", () => {
  it("sends all supplied filters, cursor, and limit as query parameters", async () => {
    const payload = { items: [], next_cursor: null };
    const fetchMock = mockFetch(
      new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );

    await expect(
      getHistory(
        {
          q: "Binary Search",
          start_date: "2026-12-01",
          end_date: "2026-12-14",
          time_complexity: "O(log n)",
          space_complexity: "O(1)",
          confidence: "HIGH",
          analysis_status: "COMPLETE",
          project_id: "project-123",
        },
        "cursor-abc",
        10
      )
    ).resolves.toEqual(payload);

    const url = new URL(String(fetchMock.mock.calls[0][0]));
    expect(url.searchParams.get("limit")).toBe("10");
    expect(url.searchParams.get("q")).toBe("Binary Search");
    expect(url.searchParams.get("start_date")).toBe("2026-12-01");
    expect(url.searchParams.get("end_date")).toBe("2026-12-14");
    expect(url.searchParams.get("time_complexity")).toBe("O(log n)");
    expect(url.searchParams.get("space_complexity")).toBe("O(1)");
    expect(url.searchParams.get("confidence")).toBe("HIGH");
    expect(url.searchParams.get("analysis_status")).toBe("COMPLETE");
    expect(url.searchParams.get("project_id")).toBe("project-123");
    expect(url.searchParams.get("cursor")).toBe("cursor-abc");
  });

  it("omits empty filters and uses default pagination values", async () => {
    const fetchMock = mockFetch(
      new Response(JSON.stringify({ items: [], next_cursor: null }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );

    await getHistory({ q: "  ", confidence: "" });

    const url = new URL(String(fetchMock.mock.calls[0][0]));
    expect(url.searchParams.get("limit")).toBe("20");
    expect(url.searchParams.has("q")).toBe(false);
    expect(url.searchParams.has("confidence")).toBe(false);
    expect(url.searchParams.has("cursor")).toBe(false);
  });

  it("throws the server detail when history loading fails", async () => {
    mockFetch(
      new Response(JSON.stringify({ detail: "Invalid history cursor." }), {
        status: 422,
        headers: { "Content-Type": "application/json" },
      })
    );

    await expect(getHistory()).rejects.toThrow("Invalid history cursor.");
  });
});
describe("deleteHistoryItem", () => {
  it("issues DELETE /history/{submission_id} and resolves 'deleted' on 204", async () => {
    const fetchMock = mockFetch(new Response(null, { status: 204 }));

    await expect(deleteHistoryItem("abc-123")).resolves.toBe("deleted");

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toMatch(/\/history\/abc-123$/);
    expect(init).toMatchObject({ method: "DELETE" });
  });

  it("URL-encodes the submission id", async () => {
    const fetchMock = mockFetch(new Response(null, { status: 204 }));

    await deleteHistoryItem("a/b c");

    expect(String(fetchMock.mock.calls[0][0])).toMatch(/\/history\/a%2Fb%20c$/);
  });

  it("resolves 'not_found' when the record is already gone (404)", async () => {
    mockFetch(
      new Response(JSON.stringify({ detail: "Submission not found." }), {
        status: 404,
        headers: { "Content-Type": "application/json" },
      })
    );

    await expect(deleteHistoryItem("missing")).resolves.toBe("not_found");
  });

  it("throws the server detail for other failures", async () => {
    mockFetch(
      new Response(JSON.stringify({ detail: "Database unavailable" }), {
        status: 503,
        headers: { "Content-Type": "application/json" },
      })
    );

    await expect(deleteHistoryItem("abc")).rejects.toThrow("Database unavailable");
  });

  it("falls back to the status code when the error body is not JSON", async () => {
    mockFetch(new Response("boom", { status: 500 }));

    await expect(deleteHistoryItem("abc")).rejects.toThrow("Failed to delete analysis record: 500");
  });

  it("propagates network errors", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));

    await expect(deleteHistoryItem("abc")).rejects.toThrow("Failed to fetch");
  });
});


describe("getHistoryTrends", () => {
  const payload = {
    runs: [
      {
        submission_id: "run-1",
        title: "First run",
        created_at: "2026-12-08T10:00:00Z",
        is_legacy: false,
        compatibility_status: "COMPATIBLE",
        compatibility_reasons: [],
      },
      {
        submission_id: "run-2",
        title: "Second run",
        created_at: "2026-12-09T10:00:00Z",
        is_legacy: false,
        compatibility_status: "COMPATIBLE",
        compatibility_reasons: [],
      },
    ],
    series: [],
    disclaimer: "Static-analysis trends only.",
  };

  it("sends all selected run IDs in a POST request", async () => {
    const fetchMock = mockFetch(
      new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );

    await expect(
      getHistoryTrends(["run-1", "run-2"])
    ).resolves.toEqual(payload);

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];

    expect(String(url)).toMatch(/\/history\/trends$/);
    expect(init).toMatchObject({
      method: "POST",
      body: JSON.stringify({ submission_ids: ["run-1", "run-2"] }),
    });
  });

  it("supports more than two selected runs", async () => {
    const fetchMock = mockFetch(
      new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );

    await getHistoryTrends(["run-1", "run-2", "run-3"]);

    const [, init] = fetchMock.mock.calls[0];
    expect(JSON.parse(String(init?.body))).toEqual({
      submission_ids: ["run-1", "run-2", "run-3"],
    });
  });

  it("rejects fewer than two or more than twenty run IDs", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);

    await expect(getHistoryTrends(["run-1"])).rejects.toThrow(
      "Select between 2 and 20 analysis runs."
    );
    await expect(
      getHistoryTrends(Array.from({ length: 21 }, (_, index) => `run-${index}`))
    ).rejects.toThrow("Select between 2 and 20 analysis runs.");

    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("throws the server detail when trend loading fails", async () => {
    mockFetch(
      new Response(JSON.stringify({ detail: "Analysis run not found." }), {
        status: 404,
        headers: { "Content-Type": "application/json" },
      })
    );

    await expect(getHistoryTrends(["run-1", "run-2"])).rejects.toThrow(
      "Analysis run not found."
    );
  });

  it("throws an authentication error for unauthorized requests", async () => {
    mockFetch(new Response("Unauthorized", { status: 401 }));

    await expect(getHistoryTrends(["run-1", "run-2"])).rejects.toThrow(
      "Sign in to view historical trends."
    );
  });
});
