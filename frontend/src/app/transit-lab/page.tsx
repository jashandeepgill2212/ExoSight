"use client";

import React, { useCallback, useEffect, useState } from "react";
import { AlertTriangle, Waves } from "lucide-react";
import {
  Brush,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ApiError, isRemoteBackend } from "@/lib/api";
import { fetchLabTargets, fetchTargetLightCurve } from "@/lib/v2_api";
import type { LabTargetItem, LightCurveResponse } from "@/lib/v2_types";

type StageTab = "raw" | "cleaned" | "phase" | "transit";

export default function TransitLabPage() {
  const [targets, setTargets] = useState<LabTargetItem[]>([]);
  const [searchQ, setSearchQ] = useState("");
  const [selectedKoi, setSelectedKoi] = useState("K00355.01");
  const [selectedTrack, setSelectedTrack] = useState("trackB");
  const [policy, setPolicy] = useState("default_policyB");
  const [quarter, setQuarter] = useState("");
  const [epochIdx, setEpochIdx] = useState("");
  const [stageTab, setStageTab] = useState<StageTab>("transit");

  const [data, setData] = useState<LightCurveResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [featureDisabled, setFeatureDisabled] = useState(false);

  useEffect(() => {
    fetchLabTargets({ q: searchQ, limit: 80 })
      .then((res) => setTargets(res.items))
      .catch((err) => {
        setTargets([]);
        if (err instanceof ApiError && err.isDisabledFeature) {
          setFeatureDisabled(true);
          setError(err.message);
        }
      });
  }, [searchQ]);

  const loadLightCurve = useCallback(async (koi: string, tr: string, pol: string, qr: string, ep: string) => {
    setLoading(true);
    setError(null);
    setFeatureDisabled(false);
    try {
      const res = await fetchTargetLightCurve(koi, {
        track: tr,
        policy: pol,
        quarter: qr,
        epoch_index: ep,
        max_points: 1200,
      });
      setData(res);
    } catch (err) {
      if (err instanceof ApiError && err.isDisabledFeature) {
        setFeatureDisabled(true);
      }
      setError(err instanceof Error ? err.message : "Failed to load light curve.");
      setData(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadLightCurve(selectedKoi, selectedTrack, policy, quarter, epochIdx);
  }, [loadLightCurve, selectedKoi, selectedTrack, policy, quarter, epochIdx]);

  const handleSelectTarget = (item: LabTargetItem) => {
    setSelectedKoi(item.kepoi_name);
    setSelectedTrack(item.track);
    if (!item.available_policies.includes(policy)) {
      setPolicy("default_policyB");
    }
    setQuarter("");
    setEpochIdx("");
  };

  const tc = data?.representations.transit_centered;
  const pf = data?.representations.phase_folded_normalized;

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <p className="inline-flex items-center gap-2 rounded-full border border-cosmos-cyan/30 bg-cosmos-cyan/10 px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.14em] text-cosmos-cyan">
          <Waves className="h-3.5 w-3.5" aria-hidden="true" />
          V2 Signal Physics Lab · Lossless DR25 NPZ
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
          Transit Analysis Laboratory
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-slate-300">
          Inspect <strong className="text-white">raw observed flux</strong>,{" "}
          <strong className="text-white">cleaned observed flux</strong>,{" "}
          <strong className="text-white">phase-folded normalized flux</strong>, and the{" "}
          <strong className="text-white">(2 × 101) CNN model-input window</strong> separately.
          All timestamps strictly follow <code className="text-sky-300">BKJD = BJD − 2454833.0</code>.
        </p>
      </header>

      <div className="grid gap-4 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 sm:grid-cols-2 lg:grid-cols-5">
        <label className="text-xs text-slate-300">
          <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-400">Filter Target List</span>
          <input
            value={searchQ}
            onChange={(e) => setSearchQ(e.target.value)}
            placeholder="Search KIC or KOI..."
            className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-cosmos-cyan focus:outline-none"
          />
        </label>
        <label className="text-xs text-slate-300 lg:col-span-2">
          <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-400">Select Local Target (Track A / B)</span>
          <select
            value={`${selectedTrack}:${selectedKoi}`}
            onChange={(e) => {
              const [tr, koi] = e.target.value.split(":");
              const found = targets.find((x) => x.track === tr && x.kepoi_name === koi);
              if (found) handleSelectTarget(found);
            }}
            className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-2 text-xs text-white focus:border-cosmos-cyan focus:outline-none"
          >
            {targets.length === 0 && (
              <option value={`${selectedTrack}:${selectedKoi}`}>{selectedKoi} ({selectedTrack})</option>
            )}
            {targets.map((t) => (
              <option key={`${t.track}:${t.kepoi_name}`} value={`${t.track}:${t.kepoi_name}`}>
                {t.kepoi_name} · KIC {t.kepid} · {t.koi_disposition} ({t.track}{t.usable ? "" : ", excluded"})
              </option>
            ))}
          </select>
        </label>
        <label className="text-xs text-slate-300">
          <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-400">Policy</span>
          <select
            value={policy}
            onChange={(e) => { setPolicy(e.target.value); setEpochIdx(""); }}
            className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-2 text-xs text-white"
          >
            <option value="default_policyA">default_policyA</option>
            <option value="default_policyB">default_policyB</option>
            <option value="hard_policyB">hard_policyB</option>
            {selectedTrack === "trackA" && <option value="default_policyC">default_policyC</option>}
            {selectedTrack === "trackA" && <option value="default_policyD">default_policyD</option>}
          </select>
        </label>
        <label className="text-xs text-slate-300">
          <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-400">Quarter</span>
          <select
            value={quarter}
            onChange={(e) => setQuarter(e.target.value)}
            className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-2 text-xs text-white"
          >
            <option value="">All Quarters</option>
            {(data?.quarters_available ?? []).map((q) => (
              <option key={q} value={String(q)}>Q{q}</option>
            ))}
          </select>
        </label>
      </div>

      {error && featureDisabled && (
        <div className="space-y-2 rounded-2xl border border-amber-400/35 bg-amber-500/10 p-5 text-sm text-amber-100">
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-300" />
            <div className="space-y-1.5">
              <p className="font-semibold text-white">
                Transit Analysis Laboratory Unavailable on Free Hosting Profile
              </p>
              <p className="text-xs leading-relaxed text-amber-100/90">{error}</p>
              <p className="text-xs text-slate-300">
                No simulated or fabricated light curves are displayed. Run ExoSight locally with{" "}
                <code className="text-sky-300">ENABLE_LIGHTCURVE_LAB=true</code> and the local DR25 NPZ
                archive to explore raw, cleaned, and phase-folded observations.
              </p>
            </div>
          </div>
        </div>
      )}

      {error && !featureDisabled && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rose-400/35 bg-rose-500/10 p-4 text-sm text-rose-200">
          <span>{error}</span>
          <button
            type="button"
            onClick={() => void loadLightCurve(selectedKoi, selectedTrack, policy, quarter, epochIdx)}
            className="rounded-xl border border-rose-300/40 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-400/20"
          >
            Retry
          </button>
        </div>
      )}

      {loading && (
        <div className="py-16 text-center text-sm text-slate-400">
          {isRemoteBackend()
            ? "Connecting to scientific API (free-tier servers may take 30–60s to wake from sleep)..."
            : "Loading lossless light curve & signal representations..."}
        </div>
      )}

      {!loading && data && (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-3.5">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">Target / Track</p>
              <p className="mt-1 font-mono text-sm font-semibold text-white">{data.target.kepoi_name} ({data.target.track})</p>
              <p className="text-[11px] text-slate-400">KIC {data.target.kepid} · {data.target.koi_disposition}</p>
            </div>
            <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-3.5">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">Ephemeris (BKJD)</p>
              <p className="mt-1 font-mono text-sm font-semibold text-sky-300">
                P = {data.ephemeris.koi_period_days?.toFixed(4) ?? "N/A"} d
              </p>
              <p className="text-[11px] text-slate-400">
                Dur {data.ephemeris.koi_duration_hours?.toFixed(2) ?? "N/A"} h · Cat depth {data.ephemeris.koi_depth_ppm_catalog?.toFixed(0) ?? "N/A"} ppm
              </p>
            </div>
            <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-3.5">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">Retention ({data.target.policy})</p>
              <p className="mt-1 font-mono text-sm font-semibold text-emerald-300">
                {data.conservation.clean_cadences.toLocaleString()} / {data.conservation.raw_cadences.toLocaleString()}
              </p>
              <p className="text-[11px] text-slate-400">Gaps preserved (no interpolation)</p>
            </div>
            <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-3.5">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">LRU Cache</p>
              <p className="mt-1 font-mono text-sm font-semibold text-violet-200">
                {data.cache_stats.current_size} / {data.cache_stats.capacity} targets
              </p>
              <p className="text-[11px] text-slate-400">
                Hits {data.cache_stats.hits} · Misses {data.cache_stats.misses} · Evict {data.cache_stats.evictions}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            {[
              { id: "transit" as StageTab, label: "Transit-Centered & Model Input" },
              { id: "phase" as StageTab, label: "Phase-Folded Normalized" },
              { id: "cleaned" as StageTab, label: "Cleaned Observed Flux" },
              { id: "raw" as StageTab, label: "Raw Observed Flux" },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setStageTab(tab.id)}
                className={`rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
                  stageTab === tab.id
                    ? "border-cosmos-cyan/45 bg-cosmos-cyan/15 text-cosmos-cyan"
                    : "border-white/[0.1] bg-white/[0.03] text-slate-300 hover:text-white"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {stageTab === "raw" && (
            <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 sm:p-5">
              <h2 className="text-sm font-semibold text-white">1. Raw Observed PDCSAP_FLUX (electrons/sec)</h2>
              <p className="mb-3 text-xs text-slate-400">
                {data.representations.raw_observed_flux.description} Showing {data.representations.raw_observed_flux.returned_points.toLocaleString()} of {data.representations.raw_observed_flux.source_points.toLocaleString()} points
                {data.representations.raw_observed_flux.downsampled_envelope ? " (min/max envelope downsampled)." : "."}
              </p>
              <div className="h-80 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={data.representations.raw_observed_flux.points}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                    <XAxis dataKey="time_bkjd" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                    <YAxis domain={["auto", "auto"]} stroke="#94a3b8" tick={{ fontSize: 10 }} width={64} />
                    <Tooltip contentStyle={{ backgroundColor: "#060d1c", borderColor: "rgba(255,255,255,0.14)", fontSize: 11 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="linear" dataKey="flux" name="Raw PDCSAP_FLUX" stroke="#94a3b8" dot={false} strokeWidth={1.1} isAnimationActive={false} />
                    <Brush dataKey="time_bkjd" height={22} stroke="#38bdf8" fill="#060d1c" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {stageTab === "cleaned" && (
            <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 sm:p-5">
              <h2 className="text-sm font-semibold text-white">2. Cleaned Observed Flux ({data.target.quality_bitmask_name})</h2>
              <p className="mb-3 text-xs text-slate-400">
                {data.representations.cleaned_and_global_normalized_flux.description} Showing{" "}
                {data.representations.cleaned_and_global_normalized_flux.returned_points.toLocaleString()} of{" "}
                {data.representations.cleaned_and_global_normalized_flux.source_points.toLocaleString()} points.
              </p>
              <div className="h-80 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={data.representations.cleaned_and_global_normalized_flux.points}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                    <XAxis dataKey="time_bkjd" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                    <YAxis domain={["auto", "auto"]} stroke="#94a3b8" tick={{ fontSize: 10 }} width={64} />
                    <Tooltip contentStyle={{ backgroundColor: "#060d1c", borderColor: "rgba(255,255,255,0.14)", fontSize: 11 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="linear" dataKey="global_norm_flux" name="Global Normalized Relative Flux" stroke="#38bdf8" dot={false} strokeWidth={1.1} isAnimationActive={false} />
                    <Brush dataKey="time_bkjd" height={22} stroke="#38bdf8" fill="#060d1c" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {stageTab === "phase" && (
            <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 sm:p-5">
              <h2 className="text-sm font-semibold text-white">3. Phase-Folded Cleaned Observations</h2>
              {!pf?.available ? (
                <p className="py-10 text-center text-sm text-amber-200">{pf?.reason || "Phase fold unavailable."}</p>
              ) : (
                <>
                  <p className="mb-3 text-xs text-slate-400">
                    Folded at P = {pf.period_days?.toFixed(5)} d, t0 = {pf.epoch_bkjd?.toFixed(4)} BKJD ({pf.source_observation_count?.toLocaleString()} clean observations; showing {pf.points.length}).
                  </p>
                  <div className="h-80 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart margin={{ top: 10, right: 16, bottom: 16, left: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                        <XAxis type="number" dataKey="phase_days" name="Phase (d)" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                        <YAxis type="number" dataKey="norm_flux" name="Rel. Flux" stroke="#94a3b8" tick={{ fontSize: 10 }} width={64} />
                        <Tooltip contentStyle={{ backgroundColor: "#060d1c", borderColor: "rgba(255,255,255,0.14)", fontSize: 11 }} />
                        <ReferenceLine x={0} stroke="#fbbf24" strokeDasharray="3 3" label={{ value: "Midpoint", fill: "#fbbf24", fontSize: 10 }} />
                        <ReferenceLine y={0} stroke="#64748b" strokeDasharray="3 3" />
                        <Scatter name="Cleaned Phase-Folded" data={pf.points} fill="#38bdf8" opacity={0.65} isAnimationActive={false} />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                </>
              )}
            </div>
          )}

          {stageTab === "transit" && (
            <div className="space-y-4">
              {!tc?.available ? (
                <div className="rounded-2xl border border-amber-400/30 bg-amber-500/10 p-5 text-sm text-amber-100">
                  {tc?.reason || "No usable transit window under this policy."}
                </div>
              ) : (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/[0.09] bg-white/[0.03] px-4 py-3 text-xs">
                    <div className="text-slate-300">
                      Epoch <strong className="font-mono text-white">#{tc.selected_epoch_index}</strong> · Midpoint{" "}
                      <strong className="font-mono text-sky-300">{tc.selected_midpoint_bkjd?.toFixed(4)} BKJD</strong> · Measured dip{" "}
                      <strong className="font-mono text-emerald-300">{tc.measured_dip_ppm?.toFixed(1) ?? "N/A"} ppm</strong> ·{" "}
                      {tc.epochs_usable} / {tc.epochs_total_predicted} predicted epochs usable
                    </div>
                    <select
                      value={String(tc.selected_epoch_index ?? "")}
                      onChange={(e) => setEpochIdx(e.target.value)}
                      className="rounded-lg border border-white/[0.12] bg-[#040914] px-2.5 py-1 text-xs text-white"
                    >
                      {tc.epochs.filter((e) => e.usable).map((e) => (
                        <option key={e.epoch_index} value={String(e.epoch_index)}>
                          Epoch #{e.epoch_index} ({e.midpoint_bkjd.toFixed(2)} BKJD)
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="grid gap-5 lg:grid-cols-2">
                    <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
                      <h3 className="text-sm font-semibold text-white">Local Observed Normalized Flux (Measured Cadences)</h3>
                      <p className="mb-3 text-[11px] text-slate-400">Shaded amber = predicted transit core (±0.5·Tdur); dashed = OOT baseline boundary (±0.75·Tdur).</p>
                      <div className="h-72 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={tc.local_observed_points}>
                            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                            <XAxis dataKey="rel_days" type="number" domain={["dataMin", "dataMax"]} stroke="#94a3b8" tick={{ fontSize: 10 }} />
                            <YAxis stroke="#94a3b8" tick={{ fontSize: 10 }} width={60} />
                            <Tooltip contentStyle={{ backgroundColor: "#060d1c", borderColor: "rgba(255,255,255,0.14)", fontSize: 11 }} />
                            {tc.transit_core_half_days && (
                              <ReferenceArea x1={-tc.transit_core_half_days} x2={tc.transit_core_half_days} fill="#fbbf24" fillOpacity={0.12} />
                            )}
                            <ReferenceLine x={0} stroke="#fbbf24" strokeDasharray="3 3" />
                            <ReferenceLine y={0} stroke="#64748b" strokeDasharray="3 3" />
                            <Line type="linear" dataKey="local_norm_flux" name="Local Norm Flux" stroke="#38bdf8" strokeWidth={1.6} dot={{ r: 2.2 }} isAnimationActive={false} />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    </div>

                    {tc.model_input_window && (
                      <div className="rounded-2xl border border-violet-400/25 bg-violet-500/[0.06] p-4">
                        <h3 className="text-sm font-semibold text-white">4. Resampled CNN Model-Input Window (2 × 101)</h3>
                        <p className="mb-3 text-[11px] text-violet-200/80">{tc.model_input_window.note}</p>
                        <div className="h-72 w-full">
                          <ResponsiveContainer width="100%" height="100%">
                            <LineChart
                              data={tc.model_input_window.ch0_shape_normalized.map((v, i) => ({
                                bin: i,
                                ch0: v,
                                ch1: tc.model_input_window!.ch1_signed_log_relative[i],
                              }))}
                            >
                              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                              <XAxis dataKey="bin" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                              <YAxis stroke="#94a3b8" tick={{ fontSize: 10 }} width={52} />
                              <Tooltip contentStyle={{ backgroundColor: "#060d1c", borderColor: "rgba(255,255,255,0.14)", fontSize: 11 }} />
                              <Legend wrapperStyle={{ fontSize: 11 }} />
                              <ReferenceLine x={50} stroke="#fbbf24" strokeDasharray="3 3" />
                              <Line type="monotone" dataKey="ch0" name="ch0: Shape-Norm" stroke="#38bdf8" dot={false} strokeWidth={1.8} isAnimationActive={false} />
                              <Line type="monotone" dataKey="ch1" name="ch1: Signed Log" stroke="#a78bfa" dot={false} strokeWidth={1.8} isAnimationActive={false} />
                            </LineChart>
                          </ResponsiveContainer>
                        </div>
                      </div>
                    )}
                  </div>
                </>
              )}
            </div>
          )}

          {data.missing_cadence_summary.gaps_in_selected_cleaned.length > 0 && (
            <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 text-xs">
              <h3 className="mb-2 font-semibold text-white">
                Detected Observation Gaps &gt; 0.25 d ({data.missing_cadence_summary.gaps_in_selected_cleaned.length} shown)
              </h3>
              <div className="flex flex-wrap gap-2 font-mono text-[11px] text-slate-300">
                {data.missing_cadence_summary.gaps_in_selected_cleaned.slice(0, 12).map((g, idx) => (
                  <span key={idx} className="rounded-lg bg-white/[0.05] px-2.5 py-1">
                    {g.start_bkjd.toFixed(2)} → {g.end_bkjd.toFixed(2)} ({g.duration_days.toFixed(2)} d)
                  </span>
                ))}
              </div>
            </div>
          )}

          <div className="flex items-start gap-2.5 rounded-2xl border border-amber-400/25 bg-amber-500/10 p-4 text-xs text-amber-100">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-300" />
            <p>{data.scientific_disclaimer}</p>
          </div>
        </div>
      )}
    </div>
  );
}
