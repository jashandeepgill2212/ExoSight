/**
 * Pure, dependency-free retry and cancellation helpers for transient HTTP 503
 * responses on Render Free-tier hosting (Phase S1R.8.2).
 *
 * Design guarantees:
 *   - Fixed 2-second retry delay (cross-origin Retry-After is not exposed by CORS).
 *   - Strictly at most 1 automatic retry (2 total attempts).
 *   - Retries ONLY transient HTTP 503 responses where disabled_on_free_tier is false.
 *   - Never retries HTTP 4xx, 429, 500, timeouts, or user-aborted requests.
 *   - Immediately clears pending retry timers when the caller AbortSignal fires.
 */

export const TRANSIENT_503_RETRY_DELAY_MS = 2_000;
export const MAX_TRANSIENT_503_RETRIES = 1;

export function createAbortError(): Error {
  const err = new Error("The operation was aborted.");
  err.name = "AbortError";
  return err;
}

export function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === "AbortError";
}

export function isRetryableTransient503(
  status: number,
  isDisabledFeature: boolean
): boolean {
  return status === 503 && !isDisabledFeature;
}

export function sleepWithAbort(
  delayMs: number,
  signal?: AbortSignal
): Promise<void> {
  if (signal?.aborted) {
    return Promise.reject(createAbortError());
  }
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(createAbortError());
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, delayMs);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export interface LinkedAbortHandle {
  signal: AbortSignal;
  didTimeout: () => boolean;
  didCallerAbort: () => boolean;
  cleanup: () => void;
}

export function createLinkedAbortController(
  timeoutMs: number,
  externalSignal?: AbortSignal
): LinkedAbortHandle {
  const controller = new AbortController();
  let timedOut = false;
  let callerAborted = false;

  const onExternalAbort = () => {
    callerAborted = true;
    clearTimeout(timer);
    controller.abort();
  };

  if (externalSignal?.aborted) {
    callerAborted = true;
    controller.abort();
    return {
      signal: controller.signal,
      didTimeout: () => false,
      didCallerAbort: () => true,
      cleanup: () => {},
    };
  }

  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  externalSignal?.addEventListener("abort", onExternalAbort, { once: true });

  return {
    signal: controller.signal,
    didTimeout: () => timedOut,
    didCallerAbort: () => callerAborted,
    cleanup: () => {
      clearTimeout(timer);
      externalSignal?.removeEventListener("abort", onExternalAbort);
    },
  };
}

export interface RetryOptions<T> {
  attempt: () => Promise<T>;
  shouldRetry: (err: unknown) => boolean;
  maxRetries?: number;
  retryDelayMs?: number;
  signal?: AbortSignal;
  sleep?: (delayMs: number, signal?: AbortSignal) => Promise<void>;
}

export async function executeWithTransient503Retry<T>({
  attempt,
  shouldRetry,
  maxRetries = MAX_TRANSIENT_503_RETRIES,
  retryDelayMs = TRANSIENT_503_RETRY_DELAY_MS,
  signal,
  sleep = sleepWithAbort,
}: RetryOptions<T>): Promise<T> {
  const boundedRetries = Math.max(0, Math.min(1, Math.floor(maxRetries)));

  for (let retryIndex = 0; ; retryIndex++) {
    if (signal?.aborted) {
      throw createAbortError();
    }
    try {
      return await attempt();
    } catch (err) {
      if (signal?.aborted || isAbortError(err)) {
        throw createAbortError();
      }
      if (retryIndex >= boundedRetries || !shouldRetry(err)) {
        throw err;
      }
      await sleep(retryDelayMs, signal);
      if (signal?.aborted) {
        throw createAbortError();
      }
    }
  }
}
