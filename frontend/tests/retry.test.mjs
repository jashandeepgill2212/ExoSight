import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { after, before, test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FRONTEND_DIR = path.resolve(__dirname, "..");
const RETRY_TS = path.join(FRONTEND_DIR, "src", "lib", "retry.ts");
const TSC_JS = path.join(FRONTEND_DIR, "node_modules", "typescript", "bin", "tsc");

let tmpDir;
let mod;

before(async () => {
  tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "exosight-retry-test-"));
  execFileSync(
    process.execPath,
    [
      TSC_JS,
      RETRY_TS,
      "--target",
      "ES2022",
      "--module",
      "ESNext",
      "--moduleResolution",
      "bundler",
      "--strict",
      "--skipLibCheck",
      "--outDir",
      tmpDir,
    ],
    { stdio: "inherit" }
  );
  const compiled = path.join(tmpDir, "retry.js");
  // Ensure Node treats emitted file as ESM regardless of tmp package.json.
  fs.writeFileSync(path.join(tmpDir, "package.json"), JSON.stringify({ type: "module" }));
  mod = await import(pathToFileURL(compiled).href);
});

after(() => {
  if (tmpDir && fs.existsSync(tmpDir)) {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

class FakeHttpError extends Error {
  constructor(status, isDisabledFeature = false) {
    super(`HTTP ${status}`);
    this.status = status;
    this.isDisabledFeature = isDisabledFeature;
  }
}

test("constants lock delay to 2000 ms and max retries to 1", () => {
  assert.equal(mod.TRANSIENT_503_RETRY_DELAY_MS, 2000);
  assert.equal(mod.MAX_TRANSIENT_503_RETRIES, 1);
});

test("transient 503 retries exactly once with exact 2000 ms delay and succeeds", async () => {
  let calls = 0;
  const delays = [];

  const result = await mod.executeWithTransient503Retry({
    attempt: async () => {
      calls += 1;
      if (calls === 1) throw new FakeHttpError(503, false);
      return "ok";
    },
    shouldRetry: (err) =>
      err instanceof FakeHttpError &&
      mod.isRetryableTransient503(err.status, err.isDisabledFeature),
    sleep: async (ms) => {
      delays.push(ms);
    },
  });

  assert.equal(result, "ok");
  assert.equal(calls, 2);
  assert.deepEqual(delays, [2000]);
});

test("persistent 503 stops after exactly 2 total attempts", async () => {
  let calls = 0;
  const delays = [];

  await assert.rejects(
    () =>
      mod.executeWithTransient503Retry({
        attempt: async () => {
          calls += 1;
          throw new FakeHttpError(503, false);
        },
        shouldRetry: (err) =>
          err instanceof FakeHttpError &&
          mod.isRetryableTransient503(err.status, err.isDisabledFeature),
        sleep: async (ms) => {
          delays.push(ms);
        },
      }),
    (err) => err instanceof FakeHttpError && err.status === 503
  );

  assert.equal(calls, 2);
  assert.deepEqual(delays, [2000]);
});

test("disabled_on_free_tier 503 is never retried", async () => {
  let calls = 0;

  await assert.rejects(
    () =>
      mod.executeWithTransient503Retry({
        attempt: async () => {
          calls += 1;
          throw new FakeHttpError(503, true);
        },
        shouldRetry: (err) =>
          err instanceof FakeHttpError &&
          mod.isRetryableTransient503(err.status, err.isDisabledFeature),
      }),
    (err) => err instanceof FakeHttpError && err.status === 503 && err.isDisabledFeature
  );

  assert.equal(calls, 1);
});

test("non-503 HTTP errors (400, 401, 403, 404, 413, 422, 429, 500) are never retried", async () => {
  for (const status of [400, 401, 403, 404, 413, 422, 429, 500]) {
    let calls = 0;
    await assert.rejects(
      () =>
        mod.executeWithTransient503Retry({
          attempt: async () => {
            calls += 1;
            throw new FakeHttpError(status, false);
          },
          shouldRetry: (err) =>
            err instanceof FakeHttpError &&
            mod.isRetryableTransient503(err.status, err.isDisabledFeature),
        }),
      (err) => err instanceof FakeHttpError && err.status === status
    );
    assert.equal(calls, 1, `Expected 0 retries for HTTP ${status}`);
  }
});

test("maxRetries=0 (explain/uncertainty POST) performs no retry even on transient 503", async () => {
  let calls = 0;

  await assert.rejects(
    () =>
      mod.executeWithTransient503Retry({
        attempt: async () => {
          calls += 1;
          throw new FakeHttpError(503, false);
        },
        shouldRetry: (err) =>
          err instanceof FakeHttpError &&
          mod.isRetryableTransient503(err.status, err.isDisabledFeature),
        maxRetries: 0,
      }),
    (err) => err instanceof FakeHttpError && err.status === 503
  );

  assert.equal(calls, 1);
});

test("cancellation during the 2-second retry delay aborts immediately and prevents second request", async () => {
  const controller = new AbortController();
  let calls = 0;
  const start = Date.now();

  const promise = mod.executeWithTransient503Retry({
    attempt: async () => {
      calls += 1;
      throw new FakeHttpError(503, false);
    },
    shouldRetry: (err) =>
      err instanceof FakeHttpError &&
      mod.isRetryableTransient503(err.status, err.isDisabledFeature),
    signal: controller.signal,
  });

  setTimeout(() => controller.abort(), 30);

  await assert.rejects(() => promise, (err) => mod.isAbortError(err));
  const elapsed = Date.now() - start;

  assert.equal(calls, 1);
  assert.ok(elapsed < 500, `Expected immediate abort (<500ms), got ${elapsed}ms`);
});

test("pre-aborted signal makes zero attempts", async () => {
  const controller = new AbortController();
  controller.abort();
  let calls = 0;

  await assert.rejects(
    () =>
      mod.executeWithTransient503Retry({
        attempt: async () => {
          calls += 1;
          return "should not run";
        },
        shouldRetry: () => true,
        signal: controller.signal,
      }),
    (err) => mod.isAbortError(err)
  );

  assert.equal(calls, 0);
});

test("createLinkedAbortController distinguishes caller abort from timeout", async () => {
  const caller = new AbortController();
  const hCaller = mod.createLinkedAbortController(5000, caller.signal);
  caller.abort();
  assert.equal(hCaller.signal.aborted, true);
  assert.equal(hCaller.didCallerAbort(), true);
  assert.equal(hCaller.didTimeout(), false);
  hCaller.cleanup();

  const hTimeout = mod.createLinkedAbortController(20);
  await new Promise((r) => setTimeout(r, 60));
  assert.equal(hTimeout.signal.aborted, true);
  assert.equal(hTimeout.didTimeout(), true);
  assert.equal(hTimeout.didCallerAbort(), false);
  hTimeout.cleanup();
});
