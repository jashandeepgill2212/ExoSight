import {
  API_BASE_URL,
  ApiError,
  buildOfflineMessage,
  buildTimeoutMessage,
  isDisabledFeatureBody,
  isRemoteBackend,
} from "./api";
import type {
  ComparisonResponse,
  DataQualityResponse,
  DiagnosticsResponse,
  ExplainResponse,
  ExplorerDetailResponse,
  ExplorerListResponse,
  LabTargetListResponse,
  LightCurveResponse,
  ScientificReportResponse,
  UncertaintyResponse,
  UncertaintySampleDetail,
  UncertaintySampleItem,
} from "./v2_types";

const V2_GET_TIMEOUT_MS = isRemoteBackend() ? 45_000 : 12_000;
const V2_HEAVY_TIMEOUT_MS = isRemoteBackend() ? 55_000 : 25_000;

async function fetchV2Json<T>(path: string, timeoutMs = V2_GET_TIMEOUT_MS): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      method: "GET",
      signal: controller.signal,
      cache: "no-store",
    });
    let body: unknown = null;
    try {
      body = await response.json();
    } catch {
      body = null;
    }
    if (!response.ok) {
      const detail =
        body && typeof body === "object" && "detail" in body && typeof (body as { detail: unknown }).detail === "string"
          ? (body as { detail: string }).detail
          : `Backend returned HTTP ${response.status}.`;
      throw new ApiError(
        detail,
        response.status,
        false,
        response.status === 503 && isDisabledFeatureBody(body)
      );
    }
    return body as T;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof Error && err.name === "AbortError") {
      throw new ApiError(buildTimeoutMessage(path, timeoutMs), 0, true);
    }
    throw new ApiError(buildOfflineMessage(), 0, true);
  } finally {
    clearTimeout(timer);
  }
}

export interface ExplorerQueryParams {
  q?: string;
  disposition?: string;
  track?: string;
  acquisition_status?: string;
  period_min?: string;
  period_max?: string;
  depth_min?: string;
  depth_max?: string;
  duration_min?: string;
  duration_max?: string;
  sort_by?: string;
  sort_dir?: "asc" | "desc";
  page?: number;
  page_size?: number;
}

export function fetchExplorerList(params: ExplorerQueryParams): Promise<ExplorerListResponse> {
  const sp = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && String(v).trim() !== "") {
      sp.set(k, String(v).trim());
    }
  });
  return fetchV2Json<ExplorerListResponse>(`/api/v2/explorer?${sp.toString()}`);
}

export function fetchExplorerDetail(koiId: string): Promise<ExplorerDetailResponse> {
  return fetchV2Json<ExplorerDetailResponse>(`/api/v2/explorer/${encodeURIComponent(koiId)}`);
}

export function fetchModelComparison(): Promise<ComparisonResponse> {
  return fetchV2Json<ComparisonResponse>("/api/v2/comparison");
}

export function fetchDataQuality(): Promise<DataQualityResponse> {
  return fetchV2Json<DataQualityResponse>("/api/v2/data-quality");
}

export function fetchLabTargets(params: { q?: string; track?: string; limit?: number } = {}): Promise<LabTargetListResponse> {
  const sp = new URLSearchParams();
  if (params.q) sp.set("q", params.q.trim());
  if (params.track) sp.set("track", params.track);
  if (params.limit) sp.set("limit", String(params.limit));
  return fetchV2Json<LabTargetListResponse>(`/api/v2/transit-lab/targets?${sp.toString()}`);
}

export function fetchTargetLightCurve(
  koiId: string,
  params: { track?: string; policy?: string; quarter?: string; epoch_index?: string; max_points?: number } = {}
): Promise<LightCurveResponse> {
  const sp = new URLSearchParams();
  if (params.track) sp.set("track", params.track);
  if (params.policy) sp.set("policy", params.policy);
  if (params.quarter !== undefined && params.quarter !== "") sp.set("quarter", params.quarter);
  if (params.epoch_index !== undefined && params.epoch_index !== "") sp.set("epoch_index", params.epoch_index);
  if (params.max_points) sp.set("max_points", String(params.max_points));
  return fetchV2Json<LightCurveResponse>(`/api/v2/transit-lab/${encodeURIComponent(koiId)}/lightcurve?${sp.toString()}`, V2_HEAVY_TIMEOUT_MS);
}

export function fetchTargetDiagnostics(
  koiId: string,
  params: { track?: string; policy?: string } = {}
): Promise<DiagnosticsResponse> {
  const sp = new URLSearchParams();
  if (params.track) sp.set("track", params.track);
  if (params.policy) sp.set("policy", params.policy);
  return fetchV2Json<DiagnosticsResponse>(`/api/v2/diagnostics/${encodeURIComponent(koiId)}?${sp.toString()}`, V2_HEAVY_TIMEOUT_MS);
}

async function postV2Json<T>(path: string, payload: unknown, timeoutMs = V2_HEAVY_TIMEOUT_MS): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
      cache: "no-store",
    });
    let body: unknown = null;
    try {
      body = await response.json();
    } catch {
      body = null;
    }
    if (!response.ok) {
      const detail =
        body && typeof body === "object" && "detail" in body && typeof (body as { detail: unknown }).detail === "string"
          ? (body as { detail: string }).detail
          : `Backend returned HTTP ${response.status}.`;
      throw new ApiError(
        detail,
        response.status,
        false,
        response.status === 503 && isDisabledFeatureBody(body)
      );
    }
    return body as T;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof Error && err.name === "AbortError") {
      throw new ApiError(buildTimeoutMessage(path, timeoutMs), 0, true);
    }
    throw new ApiError(buildOfflineMessage(), 0, true);
  } finally {
    clearTimeout(timer);
  }
}

export function fetchUncertaintySamples(ensembleGroup = "default_policyB", limit = 16): Promise<{ ensemble_group: string; input_mode: string; items: UncertaintySampleItem[] }> {
  return fetchV2Json(`/api/v2/uncertainty/samples?ensemble_group=${encodeURIComponent(ensembleGroup)}&limit=${limit}`);
}

export function fetchUncertaintySampleWindow(ensembleGroup: string, testIndex: number): Promise<UncertaintySampleDetail> {
  return fetchV2Json(`/api/v2/uncertainty/sample/${encodeURIComponent(ensembleGroup)}/${testIndex}`);
}

export function runExplainWindow(payload: {
  window: [number[], number[]];
  model_group: string;
  seed: number;
  method: string;
  ig_steps: number;
  occlusion_width: number;
}): Promise<ExplainResponse> {
  return postV2Json<ExplainResponse>("/api/v2/explain", payload);
}

export function runUncertaintyWindow(payload: {
  window: [number[], number[]];
  ensemble_group: string;
}): Promise<UncertaintyResponse> {
  return postV2Json<UncertaintyResponse>("/api/v2/uncertainty", payload);
}

export function fetchScientificReport(includeExamples = true): Promise<ScientificReportResponse> {
  return fetchV2Json<ScientificReportResponse>(
    `/api/v2/reports/scientific?include_xai_example=${includeExamples}&include_uncertainty_example=${includeExamples}`,
    30_000
  );
}

export function getScientificReportHtmlUrl(includeExamples = true): string {
  return `${API_BASE_URL}/api/v2/reports/scientific/html?include_xai_example=${includeExamples}&include_uncertainty_example=${includeExamples}`;
}
