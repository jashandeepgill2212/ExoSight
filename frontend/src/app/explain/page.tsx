"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, Sparkles } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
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
  runExplainWindow,
} from "@/lib/v2_api";
import type { ExplainResponse, UncertaintySampleItem } from "@/lib/v2_types";

const MODEL_GROUPS = [
  { value: "default_policyB", label: "Track B — default_policyB (ch0+ch1, primary)" },
  { value: "default_policyA", label: "Track B — default_policyA (ch0+ch1, control)" },
  { value: "hard_policyB", label: "Track B — hard_policyB (ch0+ch1, exploratory)" },
  { value: "ch0_default_policyB", label: "Track B — default_policyB (ch0-only ablation)" },
  { value: "v1_pilot", label: "Frozen v1 Pilot CNN (99 targets)" },
];

export default function ExplainPage() {
  const [modelGroup, setModelGroup] = useState("default_policyB");
  const [seed, setSeed] = useState(42);
  const [channelView, setChannelView] = useState<"combined" | "ch0" | "ch1">("combined");
  const [samples, setSamples] = useState<UncertaintySampleItem[]>([]);
  const [selectedIdx, setSelectedIdx] = useState<number>(0);
  const [sampleLabel, setSampleLabel] = useState<string>("");
  const [data, setData] = useState<ExplainResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const activeExplainRef = useRef<AbortController | null>(null);

  const sampleGroup = modelGroup === "v1_pilot" ? "default_policyB" : modelGroup;

  useEffect(() => {
    const controller = new AbortController();
    fetchUncertaintySamples(sampleGroup, 16, { signal: controller.signal })
      .then((res) => {
        if (controller.signal.aborted) return;
        setSamples(res.items);
        if (res.items.length > 0) setSelectedIdx(res.items[0].test_index);
      })
      .catch((err) => {
        if (!isAbortError(err)) setSamples([]);
      });
    return () => controller.abort();
  }, [sampleGroup]);

  const executeExplain = useCallback(async (grp: string, s: number, idx: number) => {
    activeExplainRef.current?.abort();
    const controller = new AbortController();
    activeExplainRef.current = controller;
    setLoading(true);
    setError(null);
    try {
      const sg = grp === "v1_pilot" ? "default_policyB" : grp;
      const winObj = await fetchUncertaintySampleWindow(sg, idx, { signal: controller.signal });
      if (controller.signal.aborted) return;
      setSampleLabel(`${winObj.kepoi_name} (KIC ${winObj.kepid}, ep ${winObj.epoch_index}, archive: ${winObj.koi_disposition})`);
      const res = await runExplainWindow(
        {
          window: winObj.window,
          model_group: grp,
          seed: grp === "v1_pilot" ? 42 : s,
          method: "all",
          ig_steps: 128,
          occlusion_width: 5,
        },
        { signal: controller.signal }
      );
      if (controller.signal.aborted) return;
      setData(res);
    } catch (err) {
      if (isAbortError(err)) return;
      setError(err instanceof Error ? err.message : "Failed to compute attributions.");
      setData(null);
    } finally {
      if (activeExplainRef.current === controller) {
        activeExplainRef.current = null;
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void executeExplain(modelGroup, seed, selectedIdx);
    return () => {
      activeExplainRef.current?.abort();
    };
  }, [executeExplain, modelGroup, seed, selectedIdx]);

  const ig = data?.methods.integrated_gradients;
  const ixg = data?.methods.input_x_gradient;
  const occ = data?.methods.occlusion;

  const chartData = data
    ? data.input_window.ch0_shape_normalized.map((v, i) => ({
        bin: i,
        ch0: v,
        ch1: data.input_window.ch1_signed_log_relative[i],
        ig: channelView === "ch0" ? ig?.ch0[i] : channelView === "ch1" ? ig?.ch1[i] : ig?.combined[i],
        ixg: channelView === "ch0" ? ixg?.ch0_signed[i] : channelView === "ch1" ? ixg?.ch1_signed[i] : ixg?.combined_signed[i],
        occ: channelView === "ch0" ? occ?.ch0_prob_drop[i] : channelView === "ch1" ? occ?.ch1_prob_drop[i] : occ?.combined_prob_drop[i],
      }))
    : [];

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <p className="inline-flex items-center gap-2 rounded-full border border-violet-400/35 bg-violet-500/15 px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.14em] text-violet-200">
          <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
          V2 Model Introspection · Native PyTorch
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
          Explainable AI
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-slate-300">
          Inspect local model sensitivity via <strong className="text-white">Integrated Gradients</strong>,{" "}
          <strong className="text-white">Input × Gradient</strong>, and{" "}
          <strong className="text-white">Sliding-Window Occlusion</strong> over frozen{" "}
          <code className="text-sky-300">43,681</code>-parameter CNN checkpoints.
        </p>
      </header>

      <div className="flex items-start gap-2.5 rounded-2xl border border-amber-400/35 bg-amber-500/10 p-4 text-xs leading-relaxed text-amber-100">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-300" />
        <p>
          <strong>Scientific Interpretation:</strong> Attribution describes model sensitivity to input features.
          It does <strong>not</strong> establish physical transit causality, prove an exoplanet exists, or establish
          why a target received its classification.
        </p>
      </div>

      <div className="grid gap-4 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 sm:grid-cols-2 lg:grid-cols-4">
        <label className="text-xs text-slate-300 lg:col-span-2">
          <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-400">Frozen Checkpoint Group</span>
          <select
            value={modelGroup}
            onChange={(e) => setModelGroup(e.target.value)}
            className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-2 text-xs text-white"
          >
            {MODEL_GROUPS.map((g) => (
              <option key={g.value} value={g.value}>{g.label}</option>
            ))}
          </select>
        </label>
        <label className="text-xs text-slate-300">
          <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-400">Seed</span>
          <select
            value={seed}
            disabled={modelGroup === "v1_pilot"}
            onChange={(e) => setSeed(Number(e.target.value))}
            className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-2 text-xs text-white disabled:opacity-50"
          >
            {[42, 123, 2024, 3407, 7777].map((s) => (
              <option key={s} value={s}>seed {s}</option>
            ))}
          </select>
        </label>
        <label className="text-xs text-slate-300">
          <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-400">Track B Test Window</span>
          <select
            value={selectedIdx}
            onChange={(e) => setSelectedIdx(Number(e.target.value))}
            className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-2 text-xs text-white"
          >
            {samples.map((s) => (
              <option key={s.test_index} value={s.test_index}>
                {s.kepoi_name} · ep {s.epoch_index} ({s.koi_disposition})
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
              if (!loading) void executeExplain(modelGroup, seed, selectedIdx);
            }}
            className="rounded-xl border border-rose-300/40 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-rose-400/20 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? "Retrying…" : "Retry"}
          </button>
        </div>
      )}
      {loading && <div className="py-16 text-center text-sm text-slate-400">Computing PyTorch IG, Input×Gradient, and Occlusion attributions...</div>}

      {!loading && data && (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-3.5">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">Screening Probability</p>
              <p className="mt-1 font-mono text-2xl font-semibold text-sky-300">
                {(data.prediction.probability_positive * 100).toFixed(2)}%
              </p>
              <p className="text-[11px] text-slate-400">{data.prediction.predicted_class} (thr 0.50)</p>
            </div>
            <div className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-3.5">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">IG Completeness Error</p>
              <p className="mt-1 font-mono text-xl font-semibold text-emerald-300">
                {ig?.completeness_abs_error.toFixed(5)}
              </p>
              <p className="text-[11px] text-slate-400">rel {ig?.completeness_rel_error.toFixed(5)} ({ig?.steps} steps)</p>
            </div>
            <div className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-3.5">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">Max Occlusion Drop</p>
              <p className="mt-1 font-mono text-xl font-semibold text-amber-300">
                -{occ?.perturbation_summary.max_prob_drop.toFixed(4)}
              </p>
              <p className="text-[11px] text-slate-400">bin #{occ?.perturbation_summary.max_drop_bin} (w={occ?.window_width})</p>
            </div>
            <div className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-3.5">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">Checkpoint</p>
              <p className="mt-1 truncate font-mono text-xs font-semibold text-white">{data.checkpoint_name}</p>
              <p className="text-[11px] text-slate-400">{data.parameter_count.toLocaleString()} params · ep {data.best_epoch}</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-300">
            <span className="break-words">Active window: <strong className="font-mono text-white">{sampleLabel}</strong></span>
            <div className="inline-flex rounded-xl border border-white/[0.1] bg-white/[0.03] p-1">
              {(["combined", "ch0", "ch1"] as const).map((cv) => (
                <button
                  key={cv}
                  type="button"
                  onClick={() => setChannelView(cv)}
                  className={`rounded-lg px-3 py-1 text-xs font-semibold ${
                    channelView === cv ? "bg-cosmos-cyan/20 text-cosmos-cyan" : "text-slate-300"
                  }`}
                >
                  {cv === "combined" ? "Combined" : cv === "ch0" ? "Channel 0" : "Channel 1"}
                </button>
              ))}
            </div>
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            <section className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
              <h2 className="mb-1 text-sm font-semibold text-white">Model Input Window (2 × 101)</h2>
              <p className="mb-3 text-[11px] text-slate-400">
                {data.ch1_zeroed_in_memory ? "ch1 zeroed in-memory for ch0-only ablation checkpoint." : "Authentic two-channel preprocessed window."}
              </p>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                    <XAxis dataKey="bin" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                    <YAxis stroke="#94a3b8" tick={{ fontSize: 10 }} width={48} />
                    <Tooltip contentStyle={{ backgroundColor: "#060d1c", borderColor: "rgba(255,255,255,0.14)", fontSize: 11 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <ReferenceLine x={50} stroke="#fbbf24" strokeDasharray="3 3" />
                    <Line type="monotone" dataKey="ch0" name="ch0 Shape-Norm" stroke="#38bdf8" dot={false} strokeWidth={1.7} isAnimationActive={false} />
                    <Line type="monotone" dataKey="ch1" name="ch1 Signed Log" stroke="#a78bfa" dot={false} strokeWidth={1.7} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </section>

            <section className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
              <h2 className="mb-1 text-sm font-semibold text-white">Integrated Gradients & Input×Gradient ({channelView})</h2>
              <p className="mb-3 text-[11px] text-slate-400">
                Zero baseline · Δlogit = {ig?.target_delta_logit.toFixed(4)} · ΣIG = {ig?.attribution_sum.toFixed(4)} (half-step err {ig?.convergence_half_steps_abs_error.toFixed(5)}).
              </p>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                    <XAxis dataKey="bin" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                    <YAxis stroke="#94a3b8" tick={{ fontSize: 10 }} width={52} />
                    <Tooltip contentStyle={{ backgroundColor: "#060d1c", borderColor: "rgba(255,255,255,0.14)", fontSize: 11 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <ReferenceLine y={0} stroke="#64748b" strokeDasharray="3 3" />
                    <ReferenceLine x={50} stroke="#fbbf24" strokeDasharray="3 3" />
                    <Line type="monotone" dataKey="ig" name="Integrated Gradients" stroke="#10b981" dot={false} strokeWidth={1.8} isAnimationActive={false} />
                    <Line type="monotone" dataKey="ixg" name="Input × Gradient" stroke="#f59e0b" dot={false} strokeWidth={1.4} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>

          <section className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
            <h2 className="mb-1 text-sm font-semibold text-white">Sliding-Window Occlusion Sensitivity ({channelView})</h2>
            <p className="mb-3 text-[11px] text-slate-400">
              Window width {occ?.window_width}, zero replacement. Positive = probability drops when masked ({occ?.perturbation_summary.prob_original.toFixed(4)} → {occ?.perturbation_summary.prob_after_max_drop.toFixed(4)} at bin #{occ?.perturbation_summary.max_drop_bin}).
            </p>
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                  <XAxis dataKey="bin" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                  <YAxis stroke="#94a3b8" tick={{ fontSize: 10 }} width={56} />
                  <Tooltip contentStyle={{ backgroundColor: "#060d1c", borderColor: "rgba(255,255,255,0.14)", fontSize: 11 }} />
                  <ReferenceLine y={0} stroke="#64748b" strokeDasharray="3 3" />
                  <ReferenceLine x={50} stroke="#fbbf24" strokeDasharray="3 3" />
                  <Line type="monotone" dataKey="occ" name="Prob Drop (p_orig - p_occ)" stroke="#f43f5e" dot={false} strokeWidth={1.8} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
