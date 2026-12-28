"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BarChart3,
  Cpu,
  Database,
  GitBranch,
  Orbit,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Telescope,
} from "lucide-react";
import { API_BASE_URL, ApiError, getHealth, getModelInfo } from "@/lib/api";
import type { HealthResponse, ModelInfoResponse } from "@/lib/types";
import { ExoplanetHeroCanvas } from "@/components/ExoplanetHeroCanvas";
import { MetricCard } from "@/components/MetricCard";
import { StatusPill } from "@/components/StatusPill";

function pct(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return `${(val * 100).toFixed(2)}%`;
}

const FEATURES = [
  {
    title: "Authentic NASA Archives",
    desc: "Powered by Kepler DR25 long-cadence light curves and official KOI catalogue labels—zero synthetic data.",
    icon: Telescope,
  },
  {
    title: "Leakage-Free Partitioning",
    desc: "Train, validation, and test splits are strictly grouped by Kepler target ID so no star crosses partitions.",
    icon: ShieldCheck,
  },
  {
    title: "Dual-Channel Transits",
    desc: "Encodes both shape-normalized U/V profiles and signed-log depth across 101 gap-free window bins.",
    icon: GitBranch,
  },
  {
    title: "Mission-Control Benchmarks",
    desc: "Window- and target-level metrics evaluated alongside a Logistic Regression baseline and 95% bootstrap CIs.",
    icon: BarChart3,
  },
];

const WORKFLOW = [
  { id: "01", label: "Kepler DR25", detail: "1,620 quarter FITS files (BKJD)" },
  { id: "02", label: "Cleaning", detail: "Quality masks & asymmetric MAD" },
  { id: "03", label: "Extraction", detail: "2,175 gap-free (2 × 101) windows" },
  { id: "04", label: "1D CNN", detail: "43,681-param PyTorch classifier" },
  { id: "05", label: "Screening", detail: "Sigmoid score (threshold 0.50)" },
];

export default function HomePage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadStatus = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const h = await getHealth();
      setHealth(h);
      if (h.model_loaded) {
        const info = await getModelInfo();
        setModelInfo(info);
      } else {
        setModelInfo(null);
        setErrorMsg(h.error || "Trained model checkpoint is not loaded on the inference API.");
      }
    } catch (err) {
      setHealth(null);
      setModelInfo(null);
      setErrorMsg(
        err instanceof ApiError
          ? err.message
          : "Unable to reach the FastAPI inference service."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  return (
    <div className="space-y-10 sm:space-y-14">
      {/* Immersive 3D Planetary Hero */}
      <section className="relative grid grid-cols-1 items-center gap-6 pt-2 lg:grid-cols-12 lg:gap-4 lg:pt-4">
        <div className="relative z-10 space-y-6 lg:col-span-6">
          <div className="flex flex-wrap items-center gap-2">
            {loading ? (
              <StatusPill variant="loading" label="Connecting to API…" />
            ) : health?.status === "ok" && health.model_loaded ? (
              <>
                <StatusPill variant="online" label="Inference API Online" />
                <StatusPill variant="info" label="Checkpoint Loaded" />
              </>
            ) : health ? (
              <StatusPill variant="degraded" label="API Degraded" />
            ) : (
              <StatusPill variant="offline" label="API Offline" />
            )}
            <StatusPill variant="violet" label="NASA Kepler DR25" />
          </div>

          <div className="space-y-4">
            <h1 className="text-4xl font-bold leading-[1.08] tracking-tight text-white sm:text-5xl lg:text-[3.5rem]">
              Explore Transits{" "}
              <span className="block text-gradient">Across Deep Space</span>
            </h1>
            <p className="max-w-xl text-sm leading-relaxed text-slate-300 sm:text-base">
              ExoSight combines authentic NASA Kepler photometry with a PyTorch 1D
              Convolutional Neural Network to screen transit-centered light-curve
              windows—built for transparent scientific intelligence and live inspection.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <Link href="/overview" className="sci-btn-primary">
              <BarChart3 className="h-4 w-4" aria-hidden="true" />
              Explore Dashboard
            </Link>
            <Link href="/predict" className="sci-btn-secondary">
              <Orbit className="h-4 w-4 text-cosmos-cyan" aria-hidden="true" />
              Try Prediction
            </Link>
            <button
              type="button"
              onClick={() => void loadStatus()}
              className="inline-flex items-center gap-1.5 rounded-full px-3 py-2 text-xs font-medium text-slate-400 transition hover:bg-white/[0.06] hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
                aria-hidden="true"
              />
              Refresh
            </button>
          </div>

          <p className="font-mono text-[11px] text-slate-500">
            Endpoint: {API_BASE_URL} · Device: {health?.device ?? "cpu"} · Screening probabilities only
          </p>
        </div>

        {/* Unframed 3D Rotating Exoplanet */}
        <div className="relative lg:col-span-6">
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-6 rounded-full bg-gradient-to-tr from-sky-500/15 via-indigo-500/10 to-violet-500/15 blur-3xl"
          />
          <ExoplanetHeroCanvas />
          <div className="pointer-events-none mt-1 flex justify-center lg:justify-end">
            <span className="rounded-full border border-white/[0.08] bg-black/40 px-3 py-1 text-center font-mono text-[9.5px] uppercase tracking-widest text-slate-400 backdrop-blur-md sm:text-[10px]">
              Procedural 3D Exoplanet · Atmospheric GLSL Shader
            </span>
          </div>
        </div>
      </section>

      {/* Offline Alert */}
      {!loading && errorMsg && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-2xl border border-cosmos-rose/35 bg-cosmos-rose/10 p-4 text-sm text-rose-100 backdrop-blur-xl"
        >
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-cosmos-rose" aria-hidden="true" />
          <div className="space-y-1">
            <p className="font-semibold">Inference Service Unavailable</p>
            <p className="text-xs leading-relaxed text-rose-200/90 sm:text-sm">{errorMsg}</p>
            <p className="pt-1 font-mono text-[11px] text-rose-200/80">
              .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
            </p>
          </div>
        </div>
      )}

      {/* Live Telemetry Strip */}
      <section aria-labelledby="live-telemetry-heading" className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2
            id="live-telemetry-heading"
            className="flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.18em] text-slate-400"
          >
            <Activity className="h-3.5 w-3.5 text-cosmos-cyan" aria-hidden="true" />
            Live Mission Telemetry
          </h2>
          <span className="font-mono text-[11px] text-slate-500">
            GET /health · GET /model/info
          </span>
        </div>

        <div className="grid grid-cols-2 gap-3 sm:gap-4 lg:grid-cols-4">
          <MetricCard
            label="Active Model"
            value={modelInfo ? modelInfo.model_name : "—"}
            sublabel={
              modelInfo
                ? `Input (${modelInfo.input_shape.join(" × ")}) · Epoch ${modelInfo.best_epoch ?? "—"}`
                : "Requires active inference API"
            }
            accent="text-cosmos-cyan"
            icon={<Cpu className="h-4 w-4" aria-hidden="true" />}
          />
          <MetricCard
            label="Parameters"
            value={modelInfo ? modelInfo.parameter_count.toLocaleString("en-US") : "—"}
            sublabel={
              modelInfo
                ? `Frozen at serving (${modelInfo.inference_device})`
                : "Loaded dynamically from checkpoint"
            }
            icon={<GitBranch className="h-4 w-4" aria-hidden="true" />}
          />
          <MetricCard
            label="Pilot Corpus"
            value={
              modelInfo?.training_summary?.usable_targets
                ? `${modelInfo.training_summary.usable_targets} stars`
                : "—"
            }
            sublabel={
              modelInfo?.training_summary?.total_windows
                ? `${modelInfo.training_summary.total_windows.toLocaleString("en-US")} transit windows`
                : "Kepler DR25 binary corpus"
            }
            accent="text-cosmos-violet"
            icon={<Database className="h-4 w-4" aria-hidden="true" />}
          />
          <MetricCard
            label="Target Accuracy"
            value={pct(modelInfo?.evaluation_summary?.target_level_test_mean?.accuracy)}
            sublabel={
              modelInfo?.evaluation_summary
                ? `n=${modelInfo.evaluation_summary.target_level_test_mean.n_samples} stars · F1 ${pct(modelInfo.evaluation_summary.target_level_test_mean.f1)}`
                : "Held-out target-level evaluation"
            }
            accent="text-cosmos-emerald"
            icon={<BarChart3 className="h-4 w-4" aria-hidden="true" />}
          />
        </div>
      </section>

      {/* Capabilities */}
      <section className="space-y-5">
        <div className="space-y-1">
          <h2 className="text-xl font-semibold tracking-tight text-white">
            Engineered for Scientific Transparency
          </h2>
          <p className="text-sm text-slate-400">
            Reproducible workflows, honest uncertainty bounds, and strict separation between
            archival NASA labels and model screening scores.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {FEATURES.map(({ title, desc, icon: Icon }) => (
            <div key={title} className="sci-card-hover space-y-3 p-5">
              <span className="inline-flex h-10 w-10 items-center justify-center rounded-xl border border-cosmos-cyan/30 bg-cosmos-cyan/10 text-cosmos-cyan">
                <Icon className="h-5 w-5" aria-hidden="true" />
              </span>
              <h3 className="text-sm font-semibold text-white">{title}</h3>
              <p className="text-xs leading-relaxed text-slate-400">{desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Workflow Strip */}
      <section className="sci-card space-y-5 p-6 sm:p-7">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-lg font-semibold text-white">Detection &amp; Screening Pipeline</h2>
            <p className="text-xs text-slate-400">
              End-to-end trace from raw Kepler observations to screening probability.
            </p>
          </div>
          <Link
            href="/methodology"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-cosmos-cyan hover:underline"
          >
            Inspect methodology
            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Link>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
          {WORKFLOW.map((item) => (
            <div key={item.id} className="sci-card-subtle space-y-1.5 p-4">
              <span className="font-mono text-[11px] font-semibold text-cosmos-cyan">
                {item.id}
              </span>
              <p className="text-sm font-semibold text-white">{item.label}</p>
              <p className="text-xs leading-relaxed text-slate-400">{item.detail}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Disclaimer */}
      <section className="flex items-start gap-3 rounded-2xl border border-cosmos-amber/30 bg-cosmos-amber/[0.07] p-5 text-sm text-amber-100 backdrop-blur-md">
        <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-cosmos-amber" aria-hidden="true" />
        <p className="text-xs leading-relaxed text-amber-100/90 sm:text-sm">
          <strong className="text-amber-200">Screening Disclaimer:</strong>{" "}
          {modelInfo?.disclaimer ??
            "Model predictions are automated screening probabilities generated by an experimental 1D CNN trained on 99 NASA Kepler targets. They do NOT independently confirm or disprove an exoplanet."}
        </p>
      </section>
    </div>
  );
}
