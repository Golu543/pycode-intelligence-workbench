import {
  AnalyzeResponse,
  HistoryFilters,
  HistoryPage,
  HistoryDetail,
  HistoryComparisonResponse,
  HistoryDeleteOutcome,
  HistoryTrendsRequest,
  HistoryTrendsResponse,
} from "@/types/analysis";
import { authHeaders } from "@/lib/auth";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api";

/** Raised when the backend rejects missing/expired credentials. */
export class AuthenticationRequiredError extends Error {
  constructor(message = "Sign in to access your analysis data.") {
    super(message);
    this.name = "AuthenticationRequiredError";
  }
}

async function jsonHeaders(): Promise<Record<string, string>> {
  return { "Content-Type": "application/json", ...(await authHeaders()) };
}

async function readErrorDetail(response: Response, fallback: string): Promise<string> {
  try {
    const data = await response.json();
    return data?.detail || fallback;
  } catch {
    return fallback;
  }
}

export interface Project {
  id: string;
  name: string;
  description: string | null;
  created_at: string;
  updated_at: string;
}

export async function getProjects(): Promise<Project[]> {
  const response = await fetch(`${API_BASE}/projects/`, {
    headers: await jsonHeaders(),
  });
  if (response.status === 401) {
    throw new AuthenticationRequiredError("Sign in to view projects.");
  }
  if (!response.ok) {
    throw new Error(await readErrorDetail(response, "Failed to load projects."));
  }
  return response.json();
}

export async function createProject(
  name: string,
  description?: string
): Promise<Project> {
  const response = await fetch(`${API_BASE}/projects/`, {
    method: "POST",
    headers: await jsonHeaders(),
    body: JSON.stringify({ name, description }),
  });
  if (response.status === 401) {
    throw new AuthenticationRequiredError("Sign in to create projects.");
  }
  if (!response.ok) {
    throw new Error(await readErrorDetail(response, "Failed to create project."));
  }
  return response.json();
}

export async function analyzeCode(
  code: string,
  title?: string,
  includeSource = false,
  projectId?: string | null
): Promise<AnalyzeResponse> {
  const response = await fetch(`${API_BASE}/analyze`, {
    method: "POST",
    headers: await jsonHeaders(),
    body: JSON.stringify({
      code,
      title: title || "Analysis Session",
      include_source: includeSource,
      ...(projectId ? { project_id: projectId } : {}),
    }),
  });

  if (response.status === 401) {
    throw new AuthenticationRequiredError("Sign in to analyze and save code.");
  }

  if (!response.ok) {
    const detail = await readErrorDetail(response, "Network request failed");
    throw new Error(detail);
  }

  return response.json();
}

export async function getHistory(
  filters: HistoryFilters = {},
  cursor: string | null = null,
  limit = 20
): Promise<HistoryPage> {
  const params = new URLSearchParams();
  params.set("limit", String(limit));

  for (const [key, value] of Object.entries(filters)) {
    if (typeof value === "string" && value.trim()) {
      params.set(key, value.trim());
    }
  }

  if (cursor) {
    params.set("cursor", cursor);
  }

  const response = await fetch(`${API_BASE}/history?${params.toString()}`, {
    method: "GET",
    headers: await jsonHeaders(),
  });

  if (response.status === 401) {
    throw new AuthenticationRequiredError("Sign in to view your analysis history.");
  }

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({ detail: null }));
    throw new Error(errorData.detail || `Failed to load history: ${response.status}`);
  }

  return response.json();
}

export async function getHistoryDetail(submissionId: string): Promise<HistoryDetail> {
  const response = await fetch(`${API_BASE}/history/${submissionId}`, {
    method: "GET",
    headers: await jsonHeaders(),
  });

  if (response.status === 401) {
    throw new AuthenticationRequiredError("Sign in to open a saved analysis.");
  }

  if (!response.ok) {
    throw new Error(`Failed to load analysis detail: ${response.status}`);
  }

  return response.json();
}

/**
 * Deletes a saved analysis through `DELETE /api/history/{submission_id}`.
 *
 * Resolves `"deleted"` on HTTP 204 and `"not_found"` on HTTP 404 (the record is
 * already gone, or it belongs to another user — the backend does not disclose
 * the difference). Throws an Error carrying the server detail for any other
 * failure, so callers can keep the record and surface a recoverable error.
 */
export async function deleteHistoryItem(submissionId: string): Promise<HistoryDeleteOutcome> {
  const response = await fetch(`${API_BASE}/history/${encodeURIComponent(submissionId)}`, {
    method: "DELETE",
    headers: await authHeaders(),
  });

  if (response.status === 401) {
    throw new AuthenticationRequiredError("Sign in to delete a saved analysis.");
  }

  if (response.status === 404) {
    return "not_found";
  }

  if (!response.ok) {
    const detail = await readErrorDetail(response, `Failed to delete analysis record: ${response.status}`);
    throw new Error(detail);
  }

  return "deleted";
}

export async function compareHistory(
  baseSubmissionId: string,
  targetSubmissionId: string
): Promise<HistoryComparisonResponse> {
  const response = await fetch(`${API_BASE}/history/compare`, {
    method: "POST",
    headers: await jsonHeaders(),
    body: JSON.stringify({
      base_submission_id: baseSubmissionId,
      target_submission_id: targetSubmissionId,
    }),
  });

  if (response.status === 401) {
    throw new AuthenticationRequiredError("Sign in to compare saved analyses.");
  }

  if (!response.ok) {
    const detail = await readErrorDetail(response, "Failed to compare runs");
    throw new Error(detail);
  }

  return response.json();
}

export async function getHistoryTrends(
  submissionIds: string[]
): Promise<HistoryTrendsResponse> {
  if (submissionIds.length < 2 || submissionIds.length > 20) {
    throw new Error("Select between 2 and 20 analysis runs.");
  }

  const request: HistoryTrendsRequest = { submission_ids: submissionIds };
  const response = await fetch(`${API_BASE}/history/trends`, {
    method: "POST",
    headers: await jsonHeaders(),
    body: JSON.stringify(request),
  });

  if (response.status === 401) {
    throw new AuthenticationRequiredError("Sign in to view historical trends.");
  }

  if (!response.ok) {
    const detail = await readErrorDetail(response, "Failed to load history trends");
    throw new Error(detail);
  }

  return response.json();
}

export async function checkBackendHealth(): Promise<{
  status: string;
  database: { connected: boolean; type: string; error?: string };
}> {
  try {
    // Health is public: it exposes no user data and no credentials are sent.
    const response = await fetch(`${API_BASE}/health`, {
      method: "GET",
      headers: { "Content-Type": "application/json" },
      signal: AbortSignal.timeout(3000),
    });
    if (!response.ok) {
      return { status: "degraded", database: { connected: false, type: "none" } };
    }
    return response.json();
  } catch {
    return { status: "offline", database: { connected: false, type: "disconnected" } };
  }
}
