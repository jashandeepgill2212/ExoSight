"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, FlaskConical } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { isAbortError } from "@/lib/api";
import { fetchModelComparison } from "@/lib/v2_api";
import type { ComparisonResponse } from "@/lib/v2_types";

function fmtStat(v: number | null | undefined, d = 4): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "N/A";
  return v.toFixed(d);
}

function roleBadge(role: string): string {
  if (role === "primary") return "border-cosmos-cyan/40 bg-cosmos-cyan/15 text-cosmos-cyan";
  if (role === "control") return "border-emerald-400/35 bg-emerald-500/15 text-emerald-200";
  if (role.includes("ablation")) return "border-violet-400/40 bg-violet-500/15 text-violet-200";
  return "border-amber-400/35 bg-amber-500/15 text-amber-200";
}

export default function ModelsLabPage() {
  const [data, setData] = useState<ComparisonResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeTrack, setActiveTrack] = useState<"track_b" | "track_a">("track_b");
  const [level, setLevel] = useState<"target" | "window">("target");
  const activeRequestRef = useRef<AbortController | null>(null);

  const loadComparison = useCallback(async () => {
    activeRequestRef.current?.abort();
    const controller = new AbortController();
    activeRequestRef.current = controller;
    setLoading(true);
    setError(null);
    try {
      const res = await fetchModelComparison({ signal: controller.signal });
      if (controller.signal.aborted) return;
      setData(res);
    } catch (err) {
      if (isAbortError(err)) return;
      setError(err instanceof Error ? err.message : "Failed to load comparison metrics.");
      setData(null);
    } finally {
      if (activeRequestRef.current === controller) {
        activeRequestRef.current = null;
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadComparison();
    return () => {
      activeRequestRef.current?.abort();
    };
  }, [loadComparison]);

  if (loading) {
    return <div className="py-20 text-center text-sm text-slate-400">Loading verified Track A & Track B experiment artifacts...</div>;
  }
  if (error || !data) {
    return (
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rose-400/35 bg-rose-500/10 p-5 text-sm text-rose-200">
        <span>{error || "Model comparison artifacts unavailable."}</span>
        <button
          type="button"
          disabled={loading}
          onClick={() => {
            if (!loading) void loadComparison();
          }}
          className="rounded-xl border border-rose-300/40 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-rose-400/20 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {loading ? "Retrying…" : "Retry"}
        </button>
      </div>
    );
  }

  const tbChartData = data.track_b.groups.map((g) => {
    const tVal = g.validation?.target_mean?.roc_auc?.mean ?? 0;
    const tTest = (level === "target" ? g.test_target_mean : g.test_window_correlated)?.roc_auc?.mean ?? 0;
    return {
      name: g.group_label,
      Validation: Number(tVal.toFixed(4)),
      Test: Number(tTest.toFixed(4)),
    };
  });

  const taChartData = data.track_a.configurations.flatMap((c) => [
    {
      name: `${c.config_name.replace("default_", "")} CNN`,
      Validation: Number((c.cnn.validation?.target_mean?.roc_auc?.mean ?? 0).toFixed(4)),
      Test: Number(((level === "target" ? c.cnn.test_target_mean : c.cnn.test_window_correlated)?.roc_auc?.mean ?? 0).toFixed(4)),
    },
    {
      name: `${c.config_name.replace("default_", "")} LR`,
      Validation: Number((c.logreg.validation?.target_mean?.roc_auc?.mean ?? 0).toFixed(4)),
      Test: Number(((level === "target" ? c.logreg.test_target_mean : c.logreg.test_window_correlated)?.roc_auc ?? 0).toFixed(4)),
    },
  ]);

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <p className="inline-flex items-center gap-2 rounded-full border border-violet-400/35 bg-violet-500/15 px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.14em] text-violet-200">
          <FlaskConical className="h-3.5 w-3.5" aria-hidden="true" />
          V2 Research Hub · Read-Only Evaluation Artifacts
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
          Model Comparison Laboratory
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-slate-300">
          Compare frozen <strong className="text-white">Track A</strong> (<code className="text-sky-300">n = 15</code>{" "}
          independent test stars) and <strong className="text-white">Track B</strong> (
          <code className="text-sky-300">n = 45</code> independent test stars) separately across CNN,
          Logistic Regression, preprocessing policies, and the pre-registered channel-0-only ablation.
        </p>
      </header>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex rounded-xl border border-white/[0.1] bg-white/[0.03] p-1">
          <button
            type="button"
            onClick={() => setActiveTrack("track_b")}
            className={`rounded-lg px-4 py-1.5 text-xs font-semibold transition ${
              activeTrack === "track_b" ? "bg-cosmos-cyan/20 text-cosmos-cyan" : "text-slate-300 hover:text-white"
            }`}
          >
            Track B (n=45 Test Stars)
          </button>
          <button
            type="button"
            onClick={() => setActiveTrack("track_a")}
            className={`rounded-lg px-4 py-1.5 text-xs font-semibold transition ${
              activeTrack === "track_a" ? "bg-cosmos-cyan/20 text-cosmos-cyan" : "text-slate-300 hover:text-white"
            }`}
          >
            Track A (n=15 Test Stars)
          </button>
        </div>

        <div className="inline-flex rounded-xl border border-white/[0.1] bg-white/[0.03] p-1">
          <button
            type="button"
            onClick={() => setLevel("target")}
            className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
              level === "target" ? "bg-violet-500/25 text-violet-200" : "text-slate-300 hover:text-white"
            }`}
          >
            Target-Level (Primary)
          </button>
          <button
            type="button"
            onClick={() => setLevel("window")}
            className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
              level === "window" ? "bg-amber-500/25 text-amber-200" : "text-slate-300 hover:text-white"
            }`}
          >
            Window-Level (Correlated)
          </button>
        </div>
      </div>

      {activeTrack === "track_b" ? (
        <div className="space-y-6">
          <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 sm:p-5">
            <h2 className="mb-1 text-base font-semibold text-white">
              Validation vs. Test ROC-AUC — Track B ({level === "target" ? "Target-Level" : "Correlated Window-Level"})
            </h2>
            <p className="mb-4 text-xs text-slate-400">
              Loaded directly from frozen Stage B4 artifacts (40 runs across 5 seeds). Note the ~0.10 validation/test gap driven by false-positive depth shift (see table below).
            </p>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={tbChartData} margin={{ top: 10, right: 16, left: 0, bottom: 32 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                  <XAxis dataKey="name" stroke="#94a3b8" tick={{ fontSize: 10 }} angle={-20} textAnchor="end" interval={0} />
                  <YAxis domain={[0.6, 1.0]} stroke="#94a3b8" tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ backgroundColor: "#060d1c", borderColor: "rgba(255,255,255,0.12)", fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 12, paddingTop: 12 }} />
                  <Bar dataKey="Validation" fill="#a78bfa" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Test" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="overflow-hidden rounded-2xl border border-white/[0.09] bg-white/[0.03]">
            <div className="overflow-x-auto">
              <table className="w-full min-w-[920px] text-left text-xs">
                <thead className="border-b border-white/[0.08] bg-white/[0.03] text-[10px] uppercase tracking-[0.12em] text-slate-400">
                  <tr>
                    <th className="px-4 py-3">Model / Policy</th>
                    <th className="px-4 py-3">Role</th>
                    <th className="px-4 py-3">Val AUC (5-seed)</th>
                    <th className="px-4 py-3">Test AUC ({level})</th>
                    <th className="px-4 py-3">Test PR-AUC</th>
                    <th className="px-4 py-3">F1</th>
                    <th className="px-4 py-3">Brier / ECE(5)</th>
                    <th className="px-4 py-3">Seed-42 Boot 95% CI</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06]">
                  {data.track_b.groups.map((g) => {
                    const mBlock = level === "target" ? g.test_target_mean : g.test_window_correlated;
                    const ci = g.seed42_bootstrap_95_ci?.target_level_mean_prob?.roc_auc?.ci_95;
                    return (
                      <tr key={g.group} className="hover:bg-white/[0.04]">
                        <td className="px-4 py-2.5 font-medium text-white">
                          {g.group_label}
                          {g.is_deterministic_logreg && <span className="ml-1.5 text-[10px] text-slate-400">(lbfgs det.)</span>}
                        </td>
                        <td className="px-4 py-2.5">
                          <span className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-semibold ${roleBadge(g.role)}`}>
                            {g.role.replace("_", " ")}
                          </span>
                        </td>
                        <td className="px-4 py-2.5 font-mono text-slate-300">
                          {fmtStat(g.validation?.target_mean?.roc_auc?.mean)} ± {fmtStat(g.validation?.target_mean?.roc_auc?.std)}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-sky-300">
                          {fmtStat(mBlock?.roc_auc?.mean)} ± {fmtStat(mBlock?.roc_auc?.std_ddof1)}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-slate-200">{fmtStat(mBlock?.pr_auc?.mean)}</td>
                        <td className="px-4 py-2.5 font-mono text-slate-200">{fmtStat(mBlock?.f1?.mean)}</td>
                        <td className="px-4 py-2.5 font-mono text-slate-300">
                          {fmtStat(mBlock?.brier_score?.mean)} / {fmtStat(g.calibration.target_ece_5bins_mean)}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-slate-300">
                          {ci ? `[${ci[0].toFixed(3)}, ${ci[1].toFixed(3)}]` : "N/A"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            <div className="rounded-2xl border border-violet-400/25 bg-violet-500/10 p-4 text-xs leading-relaxed text-violet-100">
              <h3 className="mb-1 text-sm font-semibold text-white">Channel-0-Only Ablation (Exploratory)</h3>
              <p>
                Scope: {data.track_b.ch0_ablation_comparison.ablation_scope}. Zeroing channel 1 (log-depth)
                shifted 5-seed mean test ROC-AUC by{" "}
                <strong className="font-mono text-white">+{data.track_b.ch0_ablation_comparison.cnn_delta_roc_auc_mean.toFixed(4)}</strong>{" "}
                (CNN) and{" "}
                <strong className="font-mono text-white">+{data.track_b.ch0_ablation_comparison.logreg_delta_roc_auc_mean.toFixed(4)}</strong>{" "}
                (LogReg). Bootstrap CIs still overlap — no retroactive model selection was performed.
              </p>
            </div>
            <div className="rounded-2xl border border-amber-400/25 bg-amber-500/10 p-4 text-xs leading-relaxed text-amber-100">
              <h3 className="mb-1 text-sm font-semibold text-white">Single-KOI Subset & Source Prevalence Notes</h3>
              <p>{data.track_b.single_koi_subset_note}</p>
              <p className="mt-2">{data.track_b.eligible_cohort_prevalence_note}</p>
            </div>
          </div>

          <div className="overflow-hidden rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 sm:p-5">
            <h3 className="mb-1 text-sm font-semibold text-white">Track B Validation / Test False-Positive Depth Shift</h3>
            <p className="mb-3 text-xs text-slate-400">{data.track_b.val_test_fp_depth_shift.explanation}</p>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[600px] text-left text-xs">
                <thead className="border-b border-white/[0.08] text-[10px] uppercase tracking-wider text-slate-400">
                  <tr>
                    <th className="py-2 pr-3">Split</th>
                    <th className="py-2 pr-3">Targets (C / FP)</th>
                    <th className="py-2 pr-3">Med Depth C (ppm)</th>
                    <th className="py-2 pr-3">Med Depth FP (ppm)</th>
                    <th className="py-2 pr-3">Med Period C / FP (d)</th>
                    <th className="py-2">Multi-KOI (C / FP)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06] font-mono">
                  {data.track_b.val_test_fp_depth_shift.splits.map((s) => (
                    <tr key={s.split}>
                      <td className="py-2 pr-3 font-sans font-semibold text-white">{s.split}</td>
                      <td className="py-2 pr-3 text-slate-200">{s.n_targets} ({s.n_confirmed}/{s.n_false_positive})</td>
                      <td className="py-2 pr-3 text-emerald-300">{s.median_depth_confirmed_ppm?.toLocaleString()}</td>
                      <td className="py-2 pr-3 text-amber-300">{s.median_depth_fp_ppm?.toLocaleString()}</td>
                      <td className="py-2 pr-3 text-slate-300">{s.median_period_confirmed_days} / {s.median_period_fp_days}</td>
                      <td className="py-2 text-slate-300">{s.multi_koi_confirmed_count} / {s.multi_koi_fp_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-6">
          <div className="rounded-2xl border border-amber-400/25 bg-amber-500/10 p-4 text-xs text-amber-100">
            <strong>Track A (n = 15 independent test stars):</strong> {data.track_a.note}
          </div>
          <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 sm:p-5">
            <h2 className="mb-3 text-base font-semibold text-white">Track A ROC-AUC ({level === "target" ? "Target-Level" : "Correlated Window-Level"})</h2>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={taChartData} margin={{ top: 10, right: 16, left: 0, bottom: 36 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                  <XAxis dataKey="name" stroke="#94a3b8" tick={{ fontSize: 10 }} angle={-25} textAnchor="end" interval={0} />
                  <YAxis domain={[0.4, 1.0]} stroke="#94a3b8" tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ backgroundColor: "#060d1c", borderColor: "rgba(255,255,255,0.12)", fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 12, paddingTop: 12 }} />
                  <Bar dataKey="Validation" fill="#a78bfa" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Test" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="overflow-hidden rounded-2xl border border-white/[0.09] bg-white/[0.03]">
            <div className="overflow-x-auto">
              <table className="w-full min-w-[760px] text-left text-xs">
                <thead className="border-b border-white/[0.08] bg-white/[0.03] text-[10px] uppercase tracking-wider text-slate-400">
                  <tr>
                    <th className="px-4 py-3">Config</th>
                    <th className="px-4 py-3">Role</th>
                    <th className="px-4 py-3">CNN Test AUC</th>
                    <th className="px-4 py-3">CNN Val AUC</th>
                    <th className="px-4 py-3">LogReg Test AUC</th>
                    <th className="px-4 py-3">CNN s42 Boot 95% CI</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06]">
                  {data.track_a.configurations.map((c) => {
                    const ci = c.cnn.seed42_bootstrap_95_ci?.target_level?.roc_auc?.ci_95;
                    const cm = level === "target" ? c.cnn.test_target_mean : c.cnn.test_window_correlated;
                    const lm = level === "target" ? c.logreg.test_target_mean : c.logreg.test_window_correlated;
                    return (
                      <tr key={c.config_name}>
                        <td className="px-4 py-2.5 font-mono text-white">{c.config_name}</td>
                        <td className="px-4 py-2.5">
                          <span className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-semibold ${roleBadge(c.role)}`}>{c.role}</span>
                        </td>
                        <td className="px-4 py-2.5 font-mono text-sky-300">{fmtStat(cm?.roc_auc?.mean)} ± {fmtStat(cm?.roc_auc?.std)}</td>
                        <td className="px-4 py-2.5 font-mono text-slate-300">{fmtStat(c.cnn.validation?.target_mean?.roc_auc?.mean)}</td>
                        <td className="px-4 py-2.5 font-mono text-emerald-300">{fmtStat(lm?.roc_auc)}</td>
                        <td className="px-4 py-2.5 font-mono text-slate-300">{ci ? `[${ci[0].toFixed(3)}, ${ci[1].toFixed(3)}]` : "N/A"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      <div className="flex items-start gap-2.5 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 text-xs text-slate-300">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-300" />
        <p>{data.scientific_disclaimer}</p>
      </div>
    </div>
  );
}
