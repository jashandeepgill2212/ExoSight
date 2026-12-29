"use client";

import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  Download,
  Info,
  XCircle,
} from "lucide-react";

interface SampleLibraryItem {
  filename: string;
  download_url: string;
  kepid: number;
  kepoi_name: string;
  archival_label: "CONFIRMED" | "FALSE POSITIVE";
  label_encoding: number;
  koi_period_days: number;
  koi_duration_hours: number;
  koi_depth_ppm_catalog: number;
  window_epoch_index: number;
  target_n_windows: number;
  target_mean_probability: number;
  target_predicted_class: "CONFIRMED" | "FALSE POSITIVE";
  target_prediction_correct: boolean;
  window_probability: number;
  window_predicted_class: "CONFIRMED" | "FALSE POSITIVE";
  window_prediction_correct: boolean;
  educational_category: string;
  description: string;
  csv_sha256: string;
  data_row_count: number;
  columns: string[];
}

interface SampleLibraryManifest {
  library_name: string;
  sample_count: number;
  confirmed_count: number;
  false_positive_count: number;
  unique_targets: number;
  classification_threshold: number;
  educational_note: string;
  scientific_caveat: string;
  samples: SampleLibraryItem[];
}

function formatProb(p: number): string {
  if (p < 0.0001) return "<0.01%";
  return `${(p * 100).toFixed(2)}%`;
}

function SampleCard({ sample }: { sample: SampleLibraryItem }) {
  const isConfirmedArchival = sample.archival_label === "CONFIRMED";
  const isCorrect = sample.target_prediction_correct;

  return (
    <article className="sci-card-subtle flex min-w-0 flex-col justify-between gap-3.5 p-4 transition hover:border-cosmos-cyan/35">
      <div className="min-w-0 space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div className="min-w-0">
            <h4 className="font-mono text-sm font-semibold text-white">
              {sample.kepoi_name}
            </h4>
            <p className="font-mono text-[11px] text-slate-400">
              KIC {sample.kepid} · Ep {sample.window_epoch_index} · {sample.target_n_windows} win
            </p>
          </div>
          <span
            className={`shrink-0 rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide ${
              isCorrect
                ? "border-cosmos-emerald/35 bg-cosmos-emerald/10 text-emerald-200"
                : "border-cosmos-amber/40 bg-cosmos-amber/10 text-amber-200"
            }`}
          >
            {isCorrect ? (
              <span className="inline-flex items-center gap-1">
                <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                Correctly classified
              </span>
            ) : (
              <span className="inline-flex items-center gap-1">
                <XCircle className="h-3 w-3" aria-hidden="true" />
                Misclassified
              </span>
            )}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2 rounded-xl border border-white/[0.06] bg-black/35 p-2.5 text-[11px]">
          <div className="min-w-0">
            <p className="text-[10px] uppercase tracking-wider text-slate-400">
              Archival KOI Label
            </p>
            <p
              className={`mt-0.5 font-mono text-[11px] font-semibold ${
                isConfirmedArchival ? "text-sky-300" : "text-slate-200"
              }`}
            >
              {sample.archival_label}
            </p>
          </div>
          <div className="min-w-0">
            <p className="text-[10px] uppercase tracking-wider text-slate-400">
              V1 Screening Output
            </p>
            <p className="mt-0.5 font-mono text-[11px] font-semibold text-white">
              {sample.target_predicted_class === "CONFIRMED" ? "Pos." : "Neg."} ·{" "}
              <span className="tabular-nums text-cosmos-cyan">
                {formatProb(sample.target_mean_probability)}
              </span>
            </p>
          </div>
        </div>

        <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-[10px] text-slate-400">
          <span>
            Target mean:{" "}
            <strong className="text-slate-200">{formatProb(sample.target_mean_probability)}</strong>{" "}
            ({sample.target_predicted_class})
          </span>
          <span>
            This window:{" "}
            <strong className="text-slate-200">{formatProb(sample.window_probability)}</strong>{" "}
            ({sample.window_predicted_class})
          </span>
        </div>

        <p className="text-xs leading-relaxed text-slate-300">{sample.description}</p>
      </div>

      <div className="flex items-center justify-between gap-2 border-t border-white/[0.06] pt-3">
        <span className="truncate font-mono text-[10px] text-slate-500">
          P={sample.koi_period_days.toFixed(2)}d · {sample.koi_depth_ppm_catalog.toLocaleString(undefined, { maximumFractionDigits: 1 })} ppm
        </span>
        <a
          href={sample.download_url}
          download={sample.filename}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-cosmos-cyan/35 bg-cosmos-cyan/10 px-3 py-1.5 text-xs font-medium text-sky-200 transition hover:bg-cosmos-cyan/20 focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan"
        >
          <Download className="h-3.5 w-3.5" aria-hidden="true" />
          Download CSV
        </a>
      </div>
    </article>
  );
}

export function SampleLibrary() {
  const [manifest, setManifest] = useState<SampleLibraryManifest | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetch("/samples/v3_sample_library_manifest.json", { cache: "no-store" })
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<SampleLibraryManifest>;
      })
      .then((data) => {
        if (active) setManifest(data);
      })
      .catch(() => {
        if (active) {
          setLoadError("Unable to load the NASA Kepler sample library manifest.");
        }
      });
    return () => {
      active = false;
    };
  }, []);

  const confirmedSamples =
    manifest?.samples.filter((s) => s.archival_label === "CONFIRMED") ?? [];
  const falsePositiveSamples =
    manifest?.samples.filter((s) => s.archival_label === "FALSE POSITIVE") ?? [];

  return (
    <section
      aria-labelledby="sample-library-heading"
      className="sci-card space-y-6 p-5 sm:p-6"
    >
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        <div className="space-y-2">
          <p className="inline-flex items-center gap-2 font-mono text-xs font-semibold uppercase tracking-[0.18em] text-cosmos-cyan">
            <Database className="h-3.5 w-3.5" aria-hidden="true" />
            Authentic Kepler DR25 Holdout · 10 Unique Stars
          </p>
          <h2
            id="sample-library-heading"
            className="text-2xl font-bold tracking-tight text-white"
          >
            NASA Kepler Sample Library
          </h2>
          <p className="max-w-3xl text-sm leading-relaxed text-slate-300">
            Explore authentic Kepler light-curve windows from 10 independently selected stars.
            Download a sample and test it with the ExoSight screening model.
          </p>
        </div>
        <a
          href="/samples/v3_sample_library_manifest.json"
          download="v3_sample_library_manifest.json"
          className="inline-flex shrink-0 items-center gap-1.5 self-start rounded-full border border-white/[0.14] bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-white/[0.09]"
        >
          <Download className="h-3.5 w-3.5" aria-hidden="true" />
          Download Provenance JSON
        </a>
      </div>

      <div className="flex items-start gap-2.5 rounded-xl border border-cosmos-cyan/25 bg-cosmos-cyan/[0.07] p-3.5 text-xs leading-relaxed text-sky-100">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-cosmos-cyan" aria-hidden="true" />
        <p>
          <strong className="text-white">How to use:</strong> Download any sample CSV, then upload
          it using the CSV input above to run a prediction. Scores shown on cards come from the
          frozen V1 screening evaluation (threshold{" "}
          <span className="font-mono">0.50</span>) — cards do not auto-call the API.
        </p>
      </div>

      {loadError && (
        <div
          role="alert"
          className="rounded-xl border border-cosmos-rose/35 bg-cosmos-rose/10 p-4 text-xs text-rose-100"
        >
          {loadError}
        </div>
      )}

      {!loadError && !manifest && (
        <p className="py-6 text-center text-xs text-slate-400">
          Loading sample library metadata…
        </p>
      )}

      {manifest && (
        <div className="space-y-7">
          <div className="space-y-3">
            <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-white/[0.07] pb-2">
              <h3 className="text-sm font-semibold text-white">
                Confirmed Planet Samples — {confirmedSamples.length} samples
              </h3>
              <span className="font-mono text-[10px] text-slate-400">
                Archival KOI label: CONFIRMED (1) · Includes 3 correct &amp; 2 misclassified
              </span>
            </div>
            <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2 xl:grid-cols-3">
              {confirmedSamples.map((sample) => (
                <SampleCard key={sample.filename} sample={sample} />
              ))}
            </div>
          </div>

          <div className="space-y-3">
            <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-white/[0.07] pb-2">
              <h3 className="text-sm font-semibold text-white">
                False Positive Samples — {falsePositiveSamples.length} samples
              </h3>
              <span className="font-mono text-[10px] text-slate-400">
                Archival KOI label: FALSE POSITIVE (0) · Includes 3 correct &amp; 2 misclassified
              </span>
            </div>
            <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2 xl:grid-cols-3">
              {falsePositiveSamples.map((sample) => (
                <SampleCard key={sample.filename} sample={sample} />
              ))}
            </div>
          </div>

          <div className="space-y-2 rounded-xl border border-cosmos-amber/30 bg-cosmos-amber/[0.08] p-4 text-xs leading-relaxed text-amber-100">
            <div className="flex items-start gap-2.5">
              <AlertTriangle
                className="mt-0.5 h-4 w-4 shrink-0 text-cosmos-amber"
                aria-hidden="true"
              />
              <div className="space-y-1.5">
                <p>{manifest.scientific_caveat}</p>
                <p className="text-amber-100/85">{manifest.educational_note}</p>
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
