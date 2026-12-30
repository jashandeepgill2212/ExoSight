"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, Sigma } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { isAbortError } from "@/lib/api";
import {
  fetchUncertaintySamples,
  fetchUncertaintySampleWindow,
  runUncertaintyWindow,
} from "@/lib/v2_api";
import type { UncertaintyResponse, UncertaintySampleItem } from "@/lib/v2_types";

const ENSEMBLE_OPTIONS = [
  { value: "default_policyB", label: "default_policyB (ch0+ch1, primary)" },
  { value: "default_policyA", label: "default_policyA (ch0+ch1, control)" },
  { value: "hard_policyB", label: "hard_policyB (ch0+ch1, exploratory)" },
  { value: "ch0_default_policyB", label: "default_policyB (ch0-only ablation)" },
];

export default function UncertaintyPage() {
  const [group, setGroup] = useState("default_policyB");
  const [samples, setSamples] = useState<UncertaintySampleItem[]>([]);
  const [selectedIdx, setSelectedIdx] = useState<number>(0);
  const [data, setData] = useState<UncertaintyResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const activeRequestRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchUncertaintySamples(group, 16, { signal: controller.signal })
      .then((res) => {
        if (controller.signal.aborted) return;
        setSamples(res.items);
        if (res.items.length > 0) setSelectedIdx(res.items[0].test_index);
      })
      .catch((err) => {
        if (!isAbortError(err)) setSamples([]);
      });
    return () => controller.abort();
  }, [group]);

  const execute = useCallback(async (g: string, idx: number) => {
    activeRequestRef.current?.abort();
    const controller = new AbortController();
    activeRequestRef.current = controller;
    setLoading(true);
    setError(null);
    try {
      const winObj = await fetchUncertaintySampleWindow(g, idx, { signal: controller.signal });
      if (controller.signal.aborted) return;
      const res = await runUncertaintyWindow(
        { window: winObj.window, ensemble_group: g },
        { signal: controller.signal }
      );
      if (controller.signal.aborted) return;
      setData(res);
    } catch (err) {
      if (isAbortError(err)) return;
      setError(err instanceof Error ? err.message : "Failed to run 5-seed ensemble.");
      setData(null);
    } finally {
      if (activeRequestRef.current === controller) {
        activeRequestRef.current = null;
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void execute(group, selectedIdx);
    return () => {
      activeRequestRef.current?.abort();
    };
  }, [execute, group, selectedIdx]);

  const barData = data
    ? data.per_seed_predictions.map((p) => ({
        name: `seed ${p.seed}`,
        prob: p.probability_positive,
        cls: p.predicted_class,
      }))
    : [];

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <p className="inline-flex items-center gap-2 rounded-full border border-cosmos-cyan/30 bg-cosmos-cyan/10 px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.14em] text-cosmos-cyan">
          <Sigma className="h-3.5 w-3.5" aria-hidden="true" />
          V2 Model Variability · Frozen 5-Seed Ensembles
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
          Prediction Uncertainty Engine
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-slate-300">
          Run homogeneous five-seed frozen Track B CNN ensembles (<code className="text-sky-300">42, 123, 2024, 3407, 7777</code>)
          without mixing policies or input modes. No MC Dropout and no test-set calibration fitting.
        </p>
      </header>

      <div className="flex items-start gap-2.5 rounded-2xl border border-amber-400/35 bg-amber-500/10 p-4 text-xs leading-relaxed text-amber-100">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-300" />
        <p>
          <strong>Model Variability ≠ Calibrated Uncertainty:</strong> Five-seed disagreement measures variability
          across trained initializations on the <em>same</em> frozen cohort. It is <strong>not</strong> a calibrated
          probability of prediction error and <strong>not</strong> a confidence interval for planet existence.
        </p>
      </div>

      <div className="grid gap-4 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 sm:grid-cols-2">
        <label className="text-xs text-slate-300">
          <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-400">Homogeneous 5-Seed Ensemble Group</span>
          <select
            value={group}
            onChange={(e) => setGroup(e.target.value)}
            className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-2 text-xs text-white"
          >
            {ENSEMBLE_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>{o.label}</option>
            ))}
          </select>
        </label>
        <label className="text-xs text-slate-300">
          <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-400">Frozen Track B Test Window</span>
          <select
            value={selectedIdx}
            onChange={(e) => setSelectedIdx(Number(e.target.value))}
            className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-2 text-xs text-white"
          >
            {samples.map((s) => (
              <option key={s.test_index} value={s.test_index}>
                {s.kepoi_name} · KIC {s.kepid} · ep {s.epoch_index} ({s.koi_disposition})
              </option>
            ))}
          </select>
        </label>
      </div>

      {error && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rose-400/35 bg-rose-500/10 p-4 text-sm text-rose-200">
          <span>{error}</span>
          <button
            type="button"
            disabled={loading}
            onClick={() => {
              if (!loading) void execute(group, selectedIdx);
            }}
            className="rounded-xl border border-rose-300/40 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-rose-400/20 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? "Retrying…" : "Retry"}
          </button>
        </div>
      )}
      {loading && <div className="py-16 text-center text-sm text-slate-400">Evaluating homogeneous 5-seed frozen CNN ensemble...</div>}

      {!loading && data && (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">5-Seed Mean ± SD</p>
              <p className="mt-1 font-mono text-xl font-semibold text-sky-300">
                {(data.summary.mean_probability * 100).toFixed(2)}% ± {(data.summary.std_probability_ddof1 * 100).toFixed(2)}%
              </p>
            </div>
            <div className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">Min / Max Range</p>
              <p className="mt-1 font-mono text-lg font-semibold text-white">
                {data.summary.min_probability.toFixed(4)} – {data.summary.max_probability.toFixed(4)}
              </p>
              <p className="text-[11px] text-slate-400">span {data.summary.range_probability.toFixed(4)}</p>
            </div>
            <div className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">Stability @ 0.50</p>
              <p className="mt-1 font-mono text-lg font-semibold text-emerald-300">
                {data.summary.is_unanimous ? "Unanimous (5/5)" : `${Math.round(data.summary.classification_stability * 5)}/5`}
              </p>
              <p className="text-[11px] text-slate-400">
                C: {data.summary.votes_confirmed} · FP: {data.summary.votes_false_positive}
              </p>
            </div>
            <div className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">Seed-42 Reproduction</p>
              <p className="mt-1 inline-flex items-center gap-1.5 font-mono text-sm font-semibold text-emerald-300">
                <CheckCircle2 className="h-4 w-4 shrink-0" />
                {data.saved_prediction_verification.match_mode === "exact_saved_test_window_reproduction"
                  ? `Δ = ${data.saved_prediction_verification.seed42_abs_diff}`
                  : "New inference"}
              </p>
              <p className="text-[11px] text-slate-400">
                {data.saved_prediction_verification.matches_within_1e5 ? "Exact match vs saved B4 CSV" : "Unmatched input"}
              </p>
            </div>
          </div>

          <section className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 sm:p-5">
            <h2 className="mb-1 text-sm font-semibold text-white">Per-Seed Screening Probabilities ({data.ensemble_label})</h2>
            <p className="mb-3 text-[11px] text-slate-400">Fixed threshold line at 0.50. Each bar represents one frozen checkpoint initialization.</p>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={barData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                  <XAxis dataKey="name" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 1]} stroke="#94a3b8" tick={{ fontSize: 11 }} width={44} />
                  <Tooltip contentStyle={{ backgroundColor: "#060d1c", borderColor: "rgba(255,255,255,0.14)", fontSize: 12 }} />
                  <ReferenceLine y={0.5} stroke="#fbbf24" strokeDasharray="4 4" label={{ value: "0.50", fill: "#fbbf24", fontSize: 10 }} />
                  <Bar dataKey="prob" name="P(CONFIRMED-like)" radius={[6, 6, 0, 0]}>
                    {barData.map((entry, idx) => (
                      <Cell key={idx} fill={entry.prob >= 0.5 ? "#38bdf8" : "#f43f5e"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>

          <div className="grid gap-4 md:grid-cols-2">
            <section className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 text-xs">
              <h3 className="mb-2 text-sm font-semibold text-white">CNN vs. Logistic Regression Diagnostic</h3>
              {data.cnn_vs_logreg_diagnostic?.available ? (
                <div className="space-y-1.5 text-slate-300">
                  <p>Saved LogReg prob: <strong className="font-mono text-white">{data.cnn_vs_logreg_diagnostic.saved_logreg_prob?.toFixed(4)}</strong> ({data.cnn_vs_logreg_diagnostic.logreg_predicted_class})</p>
                  <p>CNN 5-seed mean − LogReg: <strong className="font-mono text-sky-300">{data.cnn_vs_logreg_diagnostic.cnn_mean_minus_logreg?.toFixed(4)}</strong></p>
                  <p>Class disagreement @ 0.50: <strong className={data.cnn_vs_logreg_diagnostic.class_disagreement ? "text-amber-300" : "text-emerald-300"}>{data.cnn_vs_logreg_diagnostic.class_disagreement ? "Yes" : "No"}</strong></p>
                  <p className="pt-1 text-[11px] text-slate-400">{data.cnn_vs_logreg_diagnostic.note}</p>
                </div>
              ) : (
                <p className="text-slate-400">{data.cnn_vs_logreg_diagnostic?.note || "Unavailable."}</p>
              )}
            </section>

            <section className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 text-xs text-slate-300">
              <h3 className="mb-2 text-sm font-semibold text-white">Scientific Distinction</h3>
              <p className="leading-relaxed">{data.scientific_distinction}</p>
            </section>
          </div>
        </div>
      )}
    </div>
  );
}
