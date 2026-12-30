import {
  MAX_TRANSIENT_503_RETRIES,
  TRANSIENT_503_RETRY_DELAY_MS,
  createAbortError,
  createLinkedAbortController,
  executeWithTransient503Retry,
  isAbortError,
  isRetryableTransient503,
} from "./retry";
import type {
  HealthResponse,
  ModelInfoResponse,
  PredictionResponse,
  TransitWindowMatrix,
} from "./types";

export { isAbortError };

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

const IS_LOCAL_API = /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i.test(API_BASE_URL);
const DEFAULT_TIMEOUT_MS = IS_LOCAL_API ? 10_000 : 45_000;
const HEALTH_TIMEOUT_MS = IS_LOCAL_API ? 6_000 : 45_000;

export class ApiError extends Error {
  public readonly status: number;
  public readonly isOffline: boolean;
  public readonly isDisabledFeature: boolean;

  constructor(
    message: string,
    status = 0,
    isOffline = false,
    isDisabledFeature = false
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.isOffline = isOffline;
    this.isDisabledFeature = isDisabledFeature;
  }
}

export function isRemoteBackend(): boolean {
  return !IS_LOCAL_API;
}

export function buildTimeoutMessage(path: string, timeoutMs: number): string {
  if (IS_LOCAL_API) {
    return `Request to ${API_BASE_URL}${path} timed out after ${timeoutMs / 1000}s.`;
  }
  return `The remote scientific API is still waking up (timed out after ${timeoutMs / 1000}s). Free-tier servers sleep after inactivity — please retry in a few seconds.`;
}

export function buildOfflineMessage(): string {
  if (IS_LOCAL_API) {
    return `Unable to reach FastAPI backend at ${API_BASE_URL}. Ensure uvicorn is running.`;
  }
  return `Unable to reach the remote scientific API at ${API_BASE_URL}. It may be waking up from sleep or temporarily unavailable — please retry shortly.`;
}

export function isDisabledFeatureBody(body: unknown): boolean {
  return Boolean(
    body &&
      typeof body === "object" &&
      "reason" in body &&
      (body as { reason: unknown }).reason === "disabled_on_free_tier"
  );
}

export interface RequestOptions {
  signal?: AbortSignal;
}

export interface FetchJsonOptions {
  timeoutMs?: number;
  retryOn503?: boolean;
  signal?: AbortSignal;
}

async function fetchJsonOnce<T>(
  path: string,
  init: RequestInit,
  timeoutMs: number,
  externalSignal?: AbortSignal
): Promise<T> {
  const linked = createLinkedAbortController(timeoutMs, externalSignal);

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      signal: linked.signal,
      headers: {
        ...(init.headers || {}),
      },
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
        body &&
        typeof body === "object" &&
        "detail" in body &&
        typeof (body as { detail: unknown }).detail === "string"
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
    if (linked.didCallerAbort()) {
      throw createAbortError();
    }
    if (err instanceof ApiError) {
      throw err;
    }
    if (linked.didTimeout() || (err instanceof Error && err.name === "AbortError")) {
      throw new ApiError(buildTimeoutMessage(path, timeoutMs), 0, true);
    }
    throw new ApiError(buildOfflineMessage(), 0, true);
  } finally {
    linked.cleanup();
  }
}

export function fetchJsonWithRetry<T>(
  path: string,
  init: RequestInit = {},
  options: FetchJsonOptions = {}
): Promise<T> {
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const maxRetries = options.retryOn503 ? MAX_TRANSIENT_503_RETRIES : 0;

  return executeWithTransient503Retry({
    attempt: () => fetchJsonOnce<T>(path, init, timeoutMs, options.signal),
    shouldRetry: (err) =>
      err instanceof ApiError &&
      isRetryableTransient503(err.status, err.isDisabledFeature),
    maxRetries,
    retryDelayMs: TRANSIENT_503_RETRY_DELAY_MS,
    signal: options.signal,
  });
}

export function getHealth(options?: RequestOptions): Promise<HealthResponse> {
  return fetchJsonWithRetry<HealthResponse>(
    "/health",
    {
      method: "GET",
      headers: { "Content-Type": "application/json" },
    },
    {
      timeoutMs: HEALTH_TIMEOUT_MS,
      retryOn503: true,
      signal: options?.signal,
    }
  );
}

export function getModelInfo(options?: RequestOptions): Promise<ModelInfoResponse> {
  return fetchJsonWithRetry<ModelInfoResponse>(
    "/model/info",
    {
      method: "GET",
      headers: { "Content-Type": "application/json" },
    },
    {
      timeoutMs: IS_LOCAL_API ? 8_000 : 45_000,
      retryOn503: true,
      signal: options?.signal,
    }
  );
}

export function predictSingleWindow(
  window: TransitWindowMatrix,
  options?: RequestOptions
): Promise<PredictionResponse> {
  return fetchJsonWithRetry<PredictionResponse>(
    "/predict",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ window }),
    },
    {
      timeoutMs: IS_LOCAL_API ? 15_000 : 50_000,
      retryOn503: true,
      signal: options?.signal,
    }
  );
}
