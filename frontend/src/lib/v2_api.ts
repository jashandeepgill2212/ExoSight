import {
  API_BASE_URL,
  fetchJsonWithRetry,
  isRemoteBackend,
  type RequestOptions,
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

function fetchV2Json<T>(
  path: string,
  timeoutMs = V2_GET_TIMEOUT_MS,
  options?: RequestOptions
): Promise<T> {
  return fetchJsonWithRetry<T>(
    path,
    { method: "GET" },
    {
      timeoutMs,
      retryOn503: true,
      signal: options?.signal,
    }
  );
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

export function fetchExplorerList(
  params: ExplorerQueryParams,
  options?: RequestOptions
): Promise<ExplorerListResponse> {
  const sp = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && String(v).trim() !== "") {
      sp.set(k, String(v).trim());
    }
  });
  return fetchV2Json<ExplorerListResponse>(
    `/api/v2/explorer?${sp.toString()}`,
    V2_GET_TIMEOUT_MS,
    options
  );
}

export function fetchExplorerDetail(
  koiId: string,
  options?: RequestOptions
): Promise<ExplorerDetailResponse> {
  return fetchV2Json<ExplorerDetailResponse>(
    `/api/v2/explorer/${encodeURIComponent(koiId)}`,
    V2_GET_TIMEOUT_MS,
    options
  );
}

export function fetchModelComparison(options?: RequestOptions): Promise<ComparisonResponse> {
  return fetchV2Json<ComparisonResponse>("/api/v2/comparison", V2_GET_TIMEOUT_MS, options);
}

export function fetchDataQuality(options?: RequestOptions): Promise<DataQualityResponse> {
  return fetchV2Json<DataQualityResponse>("/api/v2/data-quality", V2_GET_TIMEOUT_MS, options);
}

export function fetchLabTargets(
  params: { q?: string; track?: string; limit?: number } = {},
  options?: RequestOptions
): Promise<LabTargetListResponse> {
  const sp = new URLSearchParams();
  if (params.q) sp.set("q", params.q.trim());
  if (params.track) sp.set("track", params.track);
  if (params.limit) sp.set("limit", String(params.limit));
  return fetchV2Json<LabTargetListResponse>(
    `/api/v2/transit-lab/targets?${sp.toString()}`,
    V2_GET_TIMEOUT_MS,
    options
  );
}

export function fetchTargetLightCurve(
  koiId: string,
  params: { track?: string; policy?: string; quarter?: string; epoch_index?: string; max_points?: number } = {},
  options?: RequestOptions
): Promise<LightCurveResponse> {
  const sp = new URLSearchParams();
  if (params.track) sp.set("track", params.track);
  if (params.policy) sp.set("policy", params.policy);
  if (params.quarter !== undefined && params.quarter !== "") sp.set("quarter", params.quarter);
  if (params.epoch_index !== undefined && params.epoch_index !== "") sp.set("epoch_index", params.epoch_index);
  if (params.max_points) sp.set("max_points", String(params.max_points));
  return fetchV2Json<LightCurveResponse>(
    `/api/v2/transit-lab/${encodeURIComponent(koiId)}/lightcurve?${sp.toString()}`,
    V2_HEAVY_TIMEOUT_MS,
    options
  );
}

export function fetchTargetDiagnostics(
  koiId: string,
  params: { track?: string; policy?: string } = {},
  options?: RequestOptions
): Promise<DiagnosticsResponse> {
  const sp = new URLSearchParams();
  if (params.track) sp.set("track", params.track);
  if (params.policy) sp.set("policy", params.policy);
  return fetchV2Json<DiagnosticsResponse>(
    `/api/v2/diagnostics/${encodeURIComponent(koiId)}?${sp.toString()}`,
    V2_HEAVY_TIMEOUT_MS,
    options
  );
}

function postV2Json<T>(
  path: string,
  payload: unknown,
  timeoutMs = V2_HEAVY_TIMEOUT_MS,
  options?: RequestOptions
): Promise<T> {
  // Explainability and uncertainty POST requests are never auto-retried.
  return fetchJsonWithRetry<T>(
    path,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    {
      timeoutMs,
      retryOn503: false,
      signal: options?.signal,
    }
  );
}

export function fetchUncertaintySamples(
  ensembleGroup = "default_policyB",
  limit = 16,
  options?: RequestOptions
): Promise<{ ensemble_group: string; input_mode: string; items: UncertaintySampleItem[] }> {
  return fetchV2Json(
    `/api/v2/uncertainty/samples?ensemble_group=${encodeURIComponent(ensembleGroup)}&limit=${limit}`,
    V2_GET_TIMEOUT_MS,
    options
  );
}

export function fetchUncertaintySampleWindow(
  ensembleGroup: string,
  testIndex: number,
  options?: RequestOptions
): Promise<UncertaintySampleDetail> {
  return fetchV2Json(
    `/api/v2/uncertainty/sample/${encodeURIComponent(ensembleGroup)}/${testIndex}`,
    V2_GET_TIMEOUT_MS,
    options
  );
}

export function runExplainWindow(
  payload: {
    window: [number[], number[]];
    model_group: string;
    seed: number;
    method: string;
    ig_steps: number;
    occlusion_width: number;
  },
  options?: RequestOptions
): Promise<ExplainResponse> {
  return postV2Json<ExplainResponse>("/api/v2/explain", payload, V2_HEAVY_TIMEOUT_MS, options);
}

export function runUncertaintyWindow(
  payload: {
    window: [number[], number[]];
    ensemble_group: string;
  },
  options?: RequestOptions
): Promise<UncertaintyResponse> {
  return postV2Json<UncertaintyResponse>("/api/v2/uncertainty", payload, V2_HEAVY_TIMEOUT_MS, options);
}

export function fetchScientificReport(
  includeExamples = true,
  options?: RequestOptions
): Promise<ScientificReportResponse> {
  return fetchV2Json<ScientificReportResponse>(
    `/api/v2/reports/scientific?include_xai_example=${includeExamples}&include_uncertainty_example=${includeExamples}`,
    30_000,
    options
  );
}

export function getScientificReportHtmlUrl(includeExamples = true): string {
  return `${API_BASE_URL}/api/v2/reports/scientific/html?include_xai_example=${includeExamples}&include_uncertainty_example=${includeExamples}`;
}
