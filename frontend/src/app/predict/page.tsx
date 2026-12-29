"use client";

import React, { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  Keyboard,
  Loader2,
  Orbit,
  Send,
  ShieldAlert,
} from "lucide-react";
import { API_BASE_URL, ApiError, predictSingleWindow } from "@/lib/api";
import type { PredictionResponse, TransitWindowMatrix } from "@/lib/types";
import {
  EXPECTED_LENGTH,
  MAX_UPLOAD_BYTES,
  validateManualChannels,
  validateWindowCsv,
} from "@/lib/validation";
import { LightCurveChart } from "@/components/LightCurveChart";
import { SampleLibrary } from "@/components/SampleLibrary";
import { StatusPill } from "@/components/StatusPill";
import artifacts from "@/data/project_artifacts.json";

type InputMode = "csv" | "manual";

function MiniOrbitIndicator({ active }: { active: boolean }) {
  return (
    <div className="sci-card-subtle flex items-center gap-4 px-4 py-3">
      <svg
        viewBox="0 0 120 44"
        aria-hidden="true"
        className="h-10 w-28 shrink-0"
      >
        <defs>
          <radialGradient id="miniStar" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#fef3c7" />
            <stop offset="55%" stopColor="#f59e0b" stopOpacity="0.65" />
            <stop offset="100%" stopColor="#f59e0b" stopOpacity="0" />
          </radialGradient>
        </defs>
        <ellipse
          cx="60"
          cy="22"
          rx="52"
          ry="11"
          fill="none"
          stroke="rgba(125,211,252,0.32)"
          strokeDasharray="3 3"
        />
        <circle cx="60" cy="22" r="18" fill="url(#miniStar)" />
        <circle cx="60" cy="22" r="9.5" fill="#fde68a" />
        <g className={active ? "animate-transit motion-reduce:animate-none" : ""}>
          <circle cx="60" cy="24" r="3.4" fill="#02050c" stroke="#38bdf8" strokeWidth="1" />
        </g>
      </svg>
      <div className="text-[11px] leading-snug">
        <p className="font-mono font-semibold text-cosmos-cyan">
          {active ? "Transit window ready / scoring" : "Transit ephemeris aligned"}
        </p>
        <p className="text-slate-400">2 channels · 101 bins · BKJD center 0.0</p>
      </div>
    </div>
  );
}

export default function PredictPage() {
  const [mode, setMode] = useState<InputMode>("csv");
  const [csvFileName, setCsvFileName] = useState<string>("");
  const [ch0Text, setCh0Text] = useState<string>("");
  const [ch1Text, setCh1Text] = useState<string>("");

  const [validatedWindow, setValidatedWindow] = useState<TransitWindowMatrix | null>(null);
  const [validationMsg, setValidationMsg] = useState<string | null>(null);
  const [validationErr, setValidationErr] = useState<string | null>(null);

  const [submitting, setSubmitting] = useState(false);
  const [apiErr, setApiErr] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  const clearOutcome = () => {
    setApiErr(null);
    setResult(null);
  };

  const resetInputs = (nextMode: InputMode) => {
    setMode(nextMode);
    setValidatedWindow(null);
    setValidationMsg(null);
    setValidationErr(null);
    clearOutcome();
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    clearOutcome();
    setValidatedWindow(null);
    setValidationMsg(null);
    setValidationErr(null);

    const file = e.target.files?.[0];
    if (!file) {
      setCsvFileName("");
      return;
    }

    setCsvFileName(file.name);
    if (file.size > MAX_UPLOAD_BYTES) {
      setValidationErr(
        `File is too large (${(file.size / 1024).toFixed(1)} KB). Maximum allowed size is ${
          MAX_UPLOAD_BYTES / 1024
        } KB.`
      );
      return;
    }

    const lower = file.name.toLowerCase();
    if (lower.endsWith(".fits") || lower.endsWith(".fit") || lower.endsWith(".fz")) {
      setValidationErr(
        "Raw Kepler FITS files are not supported by the screening API. Upload a preprocessed CSV containing exactly 2 channels × 101 numeric points."
      );
      return;
    }

    try {
      const content = await file.text();
      const parsed = validateWindowCsv(file.name, file.size, content);
      if (parsed.ok && parsed.window) {
        setValidatedWindow(parsed.window);
        setValidationMsg(parsed.summary || "CSV validated.");
      } else {
        setValidationErr(parsed.error || "CSV validation failed.");
      }
    } catch {
      setValidationErr("Unable to read the selected file.");
    }
  };

  const handleValidateManual = () => {
    clearOutcome();
    setValidatedWindow(null);
    setValidationMsg(null);
    setValidationErr(null);

    const parsed = validateManualChannels(ch0Text, ch1Text);
    if (parsed.ok && parsed.window) {
      setValidatedWindow(parsed.window);
      setValidationMsg(parsed.summary || "Manual input validated.");
    } else {
      setValidationErr(parsed.error || "Manual input validation failed.");
    }
  };

  const handleSubmit = async () => {
    if (!validatedWindow) return;
    setSubmitting(true);
    setApiErr(null);
    setResult(null);

    try {
      const resp = await predictSingleWindow(validatedWindow);
      setResult(resp);
    } catch (err) {
      setApiErr(
        err instanceof ApiError
          ? err.message
          : "Unexpected error while requesting a screening score from the API."
      );
    } finally {
      setSubmitting(false);
    }
  };

  const prediction = result?.predictions[0];

  return (
    <div className="relative space-y-8">
      <header className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div className="space-y-3">
          <p className="font-mono text-xs font-semibold uppercase tracking-[0.2em] text-cosmos-cyan">
            Mission-Control Screening Console
          </p>
          <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
            Screen a Preprocessed Transit Window
          </h1>
          <p className="max-w-2xl text-sm leading-relaxed text-slate-300">
            Submit a validated{" "}
            <code className="font-mono text-cosmos-cyan">(2 × {EXPECTED_LENGTH})</code> window to{" "}
            <code className="font-mono text-xs text-slate-300">POST {API_BASE_URL}/predict</code>.
            Raw Kepler FITS uploads are rejected client- and server-side.
          </p>
        </div>
        <MiniOrbitIndicator active={Boolean(validatedWindow || submitting)} />
      </header>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="sci-card space-y-5 p-6 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div
              className="inline-flex rounded-full border border-white/[0.08] bg-black/45 p-1"
              role="tablist"
              aria-label="Input method"
            >
              <button
                type="button"
                role="tab"
                aria-selected={mode === "csv"}
                onClick={() => resetInputs("csv")}
                className={`inline-flex items-center gap-2 rounded-full px-4 py-1.5 text-sm font-medium transition focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan ${
                  mode === "csv"
                    ? "bg-cosmos-cyan/15 text-cosmos-cyan"
                    : "text-slate-400 hover:text-slate-100"
                }`}
              >
                <FileSpreadsheet className="h-4 w-4" aria-hidden="true" />
                Upload CSV
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === "manual"}
                onClick={() => resetInputs("manual")}
                className={`inline-flex items-center gap-2 rounded-full px-4 py-1.5 text-sm font-medium transition focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan ${
                  mode === "manual"
                    ? "bg-cosmos-cyan/15 text-cosmos-cyan"
                    : "text-slate-400 hover:text-slate-100"
                }`}
              >
                <Keyboard className="h-4 w-4" aria-hidden="true" />
                Manual Entry
              </button>
            </div>

            <a
              href="/samples/real_validation_window_sample.csv"
              download
              className="inline-flex items-center gap-1.5 rounded-full border border-cosmos-cyan/30 bg-cosmos-cyan/10 px-3 py-1.5 text-xs font-medium text-sky-200 transition hover:bg-cosmos-cyan/20"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              Download sample CSV ({artifacts.sample_meta.kepoi_name})
            </a>
          </div>

          {mode === "csv" ? (
            <div className="space-y-4">
              <label
                htmlFor="window-csv-upload"
                className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-white/[0.15] bg-black/35 px-6 py-10 text-center transition hover:border-cosmos-cyan/55 hover:bg-black/55"
              >
                <span className="flex h-12 w-12 items-center justify-center rounded-2xl border border-cosmos-cyan/35 bg-cosmos-cyan/10 text-cosmos-cyan">
                  <FileSpreadsheet className="h-6 w-6" aria-hidden="true" />
                </span>
                <span className="mt-3 text-sm font-medium text-white">
                  {csvFileName || "Select a preprocessed .csv window file"}
                </span>
                <span className="mt-1 text-xs text-slate-400">
                  Max {MAX_UPLOAD_BYTES / 1024} KB · Plain-text CSV only (2 channels × 101 points)
                </span>
                <input
                  id="window-csv-upload"
                  type="file"
                  accept=".csv,text/csv"
                  className="sr-only"
                  onChange={(e) => void handleFileChange(e)}
                />
              </label>

              <div className="sci-card-subtle min-w-0 space-y-2 p-4 text-xs text-slate-300">
                <p className="font-semibold text-white">Accepted CSV Schemas</p>
                <p>
                  <strong className="text-slate-200">Column layout:</strong> 101 rows with header{" "}
                  <code className="break-all font-mono text-cosmos-cyan sm:break-normal">
                    index,ch0_shape_normalized_flux,ch1_signed_log_relative_flux
                  </code>{" "}
                  (or 2 numeric columns without <code>index</code>).
                </p>
                <p>
                  <strong className="text-slate-200">Row layout:</strong> Exactly 2 rows of 101
                  comma-separated finite numbers (Row 1 = Ch0, Row 2 = Ch1).
                </p>
                <p className="text-slate-400">
                  NASA Kepler sample CSVs contain authentic preprocessed transit windows from the
                  sample library. Each file represents one 101-point, two-channel window. Archival
                  NASA labels and model screening predictions are documented separately in the
                  sample library.
                </p>
              </div>
            </div>
          ) : (
            <div className="space-y-4">
              <div>
                <label
                  htmlFor="ch0-input"
                  className="mb-1.5 block text-xs font-medium text-slate-200"
                >
                  Channel 0 —{" "}
                  <code className="font-mono text-cosmos-cyan">ch0_shape_normalized_flux</code> (101 numbers)
                </label>
                <textarea
                  id="ch0-input"
                  rows={4}
                  value={ch0Text}
                  onChange={(e) => {
                    setCh0Text(e.target.value);
                    setValidatedWindow(null);
                    setValidationMsg(null);
                    clearOutcome();
                  }}
                  placeholder="Paste 101 comma-, space-, or newline-separated finite numbers…"
                  className="w-full rounded-xl border border-white/[0.12] bg-black/55 px-3.5 py-2.5 font-mono text-xs text-slate-100 placeholder:text-slate-500 focus:border-cosmos-cyan focus:outline-none focus:ring-1 focus:ring-cosmos-cyan"
                />
              </div>
              <div>
                <label
                  htmlFor="ch1-input"
                  className="mb-1.5 block text-xs font-medium text-slate-200"
                >
                  Channel 1 —{" "}
                  <code className="font-mono text-cosmos-violet">ch1_signed_log_relative_flux</code> (101 numbers)
                </label>
                <textarea
                  id="ch1-input"
                  rows={4}
                  value={ch1Text}
                  onChange={(e) => {
                    setCh1Text(e.target.value);
                    setValidatedWindow(null);
                    setValidationMsg(null);
                    clearOutcome();
                  }}
                  placeholder="Paste 101 comma-, space-, or newline-separated finite numbers…"
                  className="w-full rounded-xl border border-white/[0.12] bg-black/55 px-3.5 py-2.5 font-mono text-xs text-slate-100 placeholder:text-slate-500 focus:border-cosmos-cyan focus:outline-none focus:ring-1 focus:ring-cosmos-cyan"
                />
              </div>
              <button type="button" onClick={handleValidateManual} className="sci-btn-secondary">
                <CheckCircle2 className="h-4 w-4 text-cosmos-cyan" aria-hidden="true" />
                Validate Input Values
              </button>
            </div>
          )}

          {validationErr && (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-xl border border-cosmos-rose/35 bg-cosmos-rose/10 p-3.5 text-xs text-rose-100"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-cosmos-rose" aria-hidden="true" />
              <span>{validationErr}</span>
            </div>
          )}
          {validationMsg && validatedWindow && (
            <div className="flex items-start gap-2.5 rounded-xl border border-cosmos-emerald/35 bg-cosmos-emerald/10 p-3.5 text-xs text-emerald-100">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-cosmos-emerald" aria-hidden="true" />
              <span>{validationMsg}</span>
            </div>
          )}

          <div className="flex items-center justify-end border-t border-white/[0.06] pt-4">
            <button
              type="button"
              disabled={!validatedWindow || submitting}
              onClick={() => void handleSubmit()}
              className="sci-btn-primary disabled:cursor-not-allowed disabled:opacity-40"
            >
              {submitting ? (
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              ) : (
                <Send className="h-4 w-4" aria-hidden="true" />
              )}
              {submitting ? "Scoring Window…" : "Run Screening Prediction"}
            </button>
          </div>
        </section>

        {/* Screening Result Panel */}
        <section className="sci-card space-y-5 p-6 lg:col-span-5">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-base font-semibold text-white">Screening Result</h2>
            {submitting ? (
              <StatusPill variant="info" label="Inferencing…" />
            ) : result ? (
              <StatusPill variant="online" label="Live API Response" />
            ) : apiErr ? (
              <StatusPill variant="offline" label="Request Failed" />
            ) : (
              <StatusPill variant="loading" label="Awaiting Input" />
            )}
          </div>

          {apiErr && (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-xl border border-cosmos-rose/35 bg-cosmos-rose/10 p-4 text-xs text-rose-100"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-cosmos-rose" aria-hidden="true" />
              <div className="space-y-1">
                <p className="font-semibold">Screening Request Failed</p>
                <p className="leading-relaxed">{apiErr}</p>
              </div>
            </div>
          )}

          {submitting ? (
            <div className="sci-card-subtle flex flex-col items-center justify-center px-6 py-16 text-center">
              <Loader2 className="h-7 w-7 animate-spin text-cosmos-cyan" aria-hidden="true" />
              <p className="mt-3 text-sm font-medium text-slate-200">
                Running CPU inference on ExoplanetCNN1D…
              </p>
            </div>
          ) : prediction && result ? (
            <div className="space-y-5">
              <div
                className={`rounded-2xl border p-4 ${
                  prediction.predicted_label === 1
                    ? "border-cosmos-emerald/40 bg-cosmos-emerald/10"
                    : "border-cosmos-rose/40 bg-cosmos-rose/10"
                }`}
              >
                <p className="font-mono text-[10px] uppercase tracking-widest text-slate-300">
                  Screening Signal Assessment
                </p>
                <p
                  className={`mt-1 text-xl font-bold ${
                    prediction.predicted_label === 1
                      ? "text-cosmos-emerald"
                      : "text-cosmos-rose"
                  }`}
                >
                  {prediction.predicted_label === 1
                    ? "Positive Screening Signal"
                    : "Negative Screening Signal"}
                </p>
                <p className="mt-1 font-mono text-xs text-slate-200">
                  Predicted training-label class: {prediction.predicted_class} (
                  {prediction.predicted_label}) · Threshold {result.threshold.toFixed(2)}
                </p>
                <p className="mt-1.5 text-[11px] leading-snug text-slate-300/85">
                  CONFIRMED and FALSE POSITIVE are the original NASA KOI label categories used to
                  train the pilot model — not confirmation or disproof of an exoplanet.
                </p>
              </div>

              <div className="space-y-3.5">
                <div>
                  <div className="mb-1.5 flex justify-between text-xs">
                    <span className="text-slate-300">Positive screening probability (class 1)</span>
                    <span className="font-mono font-semibold tabular-nums text-cosmos-emerald">
                      {(prediction.probability_positive * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-black/60">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-teal-300 transition-all duration-300 motion-reduce:transition-none"
                      style={{
                        width: `${Math.min(100, prediction.probability_positive * 100)}%`,
                      }}
                    />
                    <span
                      aria-hidden="true"
                      className="absolute inset-y-0 w-0.5 bg-cosmos-amber"
                      style={{ left: `${result.threshold * 100}%` }}
                    />
                  </div>
                </div>

                <div>
                  <div className="mb-1.5 flex justify-between text-xs">
                    <span className="text-slate-300">Negative screening probability (class 0)</span>
                    <span className="font-mono font-semibold tabular-nums text-cosmos-rose">
                      {(prediction.probability_negative * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-black/60">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-rose-500 to-pink-400 transition-all duration-300 motion-reduce:transition-none"
                      style={{
                        width: `${Math.min(100, prediction.probability_negative * 100)}%`,
                      }}
                    />
                  </div>
                </div>
              </div>

              <dl className="sci-card-subtle grid grid-cols-2 gap-3 p-3.5 text-xs">
                <div>
                  <dt className="text-slate-400">Model Name</dt>
                  <dd className="mt-0.5 font-mono text-white">{result.model_name}</dd>
                </div>
                <div>
                  <dt className="text-slate-400">Device</dt>
                  <dd className="mt-0.5 font-mono text-white">{result.device}</dd>
                </div>
                <div>
                  <dt className="text-slate-400">Threshold</dt>
                  <dd className="mt-0.5 font-mono tabular-nums text-white">
                    {result.threshold.toFixed(2)}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-400">Input Shape</dt>
                  <dd className="mt-0.5 font-mono text-cosmos-emerald">Passed (2×101)</dd>
                </div>
              </dl>

              <div className="flex items-start gap-2 rounded-xl border border-cosmos-amber/30 bg-cosmos-amber/[0.08] p-3 text-xs leading-relaxed text-amber-100">
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-cosmos-amber" aria-hidden="true" />
                <p>{result.disclaimer}</p>
              </div>
            </div>
          ) : (
            <div className="sci-card-subtle flex flex-col items-center justify-center px-6 py-14 text-center">
              <Orbit className="h-8 w-8 text-slate-600" aria-hidden="true" />
              <p className="mt-3 text-sm font-medium text-slate-300">Ready for screening</p>
              <p className="mt-1.5 max-w-xs text-xs leading-relaxed text-slate-400">
                Validate a preprocessed 2 × 101 transit window and run inference to view live
                screening probabilities. Placeholder predictions are never displayed.
              </p>
            </div>
          )}
        </section>
      </div>

      {validatedWindow && (
        <LightCurveChart
          windowData={validatedWindow}
          title={
            result
              ? "Preprocessed Transit Window Analyzed by ExoplanetCNN1D"
              : "Validated Transit Window Preview (Ready for Inference)"
          }
        />
      )}

      <SampleLibrary />
    </div>
  );
}
