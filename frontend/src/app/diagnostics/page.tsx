"use client";

import React, { useCallback, useEffect, useState } from "react";
import { AlertTriangle, ShieldQuestion } from "lucide-react";
import { ApiError, isRemoteBackend } from "@/lib/api";
import { fetchLabTargets, fetchTargetDiagnostics } from "@/lib/v2_api";
import type { DiagnosticsResponse, LabTargetItem } from "@/lib/v2_types";

function statusClass(status: string): string {
  if (status === "Available") return "border-emerald-400/35 bg-emerald-500/15 text-emerald-200";
  if (status === "Insufficient Data") return "border-amber-400/35 bg-amber-500/15 text-amber-200";
  return "border-slate-500/40 bg-slate-500/15 text-slate-300";
}

export default function DiagnosticsPage() {
  const [targets, setTargets] = useState<LabTargetItem[]>([]);
  const [searchQ, setSearchQ] = useState("");
  const [selectedKoi, setSelectedKoi] = useState("K00355.01");
  const [selectedTrack, setSelectedTrack] = useState("trackB");
  const [policy, setPolicy] = useState("default_policyB");
  const [data, setData] = useState<DiagnosticsResponse | null>(null);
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

  const load = useCallback(async (koi: string, tr: string, pol: string) => {
    setLoading(true);
    setError(null);
    setFeatureDisabled(false);
    try {
      const res = await fetchTargetDiagnostics(koi, { track: tr, policy: pol });
      setData(res);
    } catch (err) {
      if (err instanceof ApiError && err.isDisabledFeature) {
        setFeatureDisabled(true);
      }
      setError(err instanceof Error ? err.message : "Failed to run diagnostics.");
      setData(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load(selectedKoi, selectedTrack, policy);
  }, [load, selectedKoi, selectedTrack, policy]);

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <p className="inline-flex items-center gap-2 rounded-full border border-amber-400/35 bg-amber-500/15 px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.14em] text-amber-200">
          <ShieldQuestion className="h-3.5 w-3.5" aria-hidden="true" />
          V2 Diagnostic Engine · Read-Only Heuristics
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
          False-Positive Diagnostic Engine
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-slate-300">
          Investigative astrophysical screening checks computed directly from original unbinned
          observations, exact <code className="text-sky-300">SAP_QUALITY</code> bitmasks, and the
          frozen cumulative KOI sibling map.
        </p>
      </header>

      <div className="flex items-start gap-2.5 rounded-2xl border border-amber-400/35 bg-amber-500/10 p-4 text-xs leading-relaxed text-amber-100">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-300" />
        <p>
          <strong>Important Scientific Classification Notice:</strong>{" "}
          Heuristic astrophysical screening indicators — <strong>not</strong> confirmed false-positive
          classifications. Never label a target as a confirmed eclipsing binary or confirmed planet
          solely from these calculations.
        </p>
      </div>

      <div className="grid gap-4 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 sm:grid-cols-2 lg:grid-cols-4">
        <label className="text-xs text-slate-300">
          <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-400">Filter Targets</span>
          <input
            value={searchQ}
            onChange={(e) => setSearchQ(e.target.value)}
            placeholder="Search KIC or KOI..."
            className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-cosmos-cyan focus:outline-none"
          />
        </label>
        <label className="text-xs text-slate-300 lg:col-span-2">
          <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-400">Target</span>
          <select
            value={`${selectedTrack}:${selectedKoi}`}
            onChange={(e) => {
              const [tr, koi] = e.target.value.split(":");
              const found = targets.find((x) => x.track === tr && x.kepoi_name === koi);
              if (found) {
                setSelectedKoi(found.kepoi_name);
                setSelectedTrack(found.track);
                if (!found.available_policies.includes(policy)) setPolicy("default_policyB");
              }
            }}
            className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-2 text-xs text-white"
          >
            {targets.length === 0 && (
              <option value={`${selectedTrack}:${selectedKoi}`}>{selectedKoi} ({selectedTrack})</option>
            )}
            {targets.map((t) => (
              <option key={`${t.track}:${t.kepoi_name}`} value={`${t.track}:${t.kepoi_name}`}>
                {t.kepoi_name} · KIC {t.kepid} · {t.koi_disposition} ({t.track})
              </option>
            ))}
          </select>
        </label>
        <label className="text-xs text-slate-300">
          <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-400">Quality Policy</span>
          <select
            value={policy}
            onChange={(e) => setPolicy(e.target.value)}
            className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-2 text-xs text-white"
          >
            <option value="default_policyA">default_policyA</option>
            <option value="default_policyB">default_policyB</option>
            <option value="hard_policyB">hard_policyB</option>
          </select>
        </label>
      </div>

      {error && featureDisabled && (
        <div className="space-y-2 rounded-2xl border border-amber-400/35 bg-amber-500/10 p-5 text-sm text-amber-100">
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-300" />
            <div className="space-y-1.5">
              <p className="font-semibold text-white">
                False-Positive Diagnostic Engine Unavailable on Free Hosting Profile
              </p>
              <p className="text-xs leading-relaxed text-amber-100/90">{error}</p>
              <p className="text-xs text-slate-300">
                No fabricated diagnostic scores are shown. Run ExoSight locally with{" "}
                <code className="text-sky-300">ENABLE_LIGHTCURVE_LAB=true</code> and the local DR25 NPZ
                archive to run all heuristic astrophysical screening checks.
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
            onClick={() => void load(selectedKoi, selectedTrack, policy)}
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
            : "Computing heuristic diagnostic indicators from raw observations..."}
        </div>
      )}

      {!loading && data && (
        <div className="space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-white/[0.09] bg-white/[0.03] px-4 py-3 text-xs text-slate-300">
            <span>
              <strong className="font-mono text-white">{data.target.kepoi_name}</strong> (KIC {data.target.kepid}) ·{" "}
              {data.target.koi_disposition} · {data.target.track} ({data.target.split})
            </span>
            <span className="font-mono text-[11px] text-slate-400">{data.target.quality_bitmask_name} ({data.target.quality_bitmask_value.toLocaleString()})</span>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            {data.indicators.map((ind) => (
              <section key={ind.id} className="flex min-w-0 flex-col justify-between overflow-hidden rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 sm:p-5">
                <div className="min-w-0 space-y-2.5">
                  <div className="flex items-start justify-between gap-3">
                    <h2 className="min-w-0 break-words text-sm font-semibold text-white">{ind.title}</h2>
                    <span className={`shrink-0 rounded-full border px-2.5 py-0.5 text-[10px] font-semibold ${statusClass(ind.status)}`}>
                      {ind.status}
                    </span>
                  </div>
                  <p className="break-words text-xs leading-relaxed text-slate-200">{ind.summary}</p>
                  {ind.value && (
                    <pre className="max-w-full overflow-x-auto rounded-xl bg-black/30 p-2.5 font-mono text-[11px] text-sky-200">
                      {JSON.stringify(ind.value, null, 2)}
                    </pre>
                  )}
                  <div className="min-w-0 space-y-1 break-words text-[11px] leading-relaxed text-slate-400">
                    <p><strong className="text-slate-300">Method:</strong> {ind.method_formula}</p>
                    <p><strong className="text-slate-300">Availability:</strong> {ind.data_availability}</p>
                    <p><strong className="text-slate-300">Limitations:</strong> {ind.limitations}</p>
                  </div>
                </div>
              </section>
            ))}
          </div>

          <section className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 sm:p-5">
            <h2 className="mb-3 text-sm font-semibold text-white">Diagnostics Not Computable With Current Local Data</h2>
            <div className="grid gap-3 sm:grid-cols-2">
              {data.unavailable_external_diagnostics.map((u) => (
                <div key={u.name} className="min-w-0 rounded-xl border border-white/[0.08] bg-white/[0.02] p-3 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="min-w-0 break-words font-semibold text-slate-200">{u.name}</span>
                    <span className="shrink-0 rounded-full border border-slate-500/40 px-2 py-0.5 text-[10px] text-slate-300">{u.status}</span>
                  </div>
                  <p className="mt-1 break-words text-[11px] text-slate-400">{u.reason}</p>
                </div>
              ))}
            </div>
          </section>

          <p className="text-[11px] text-slate-400">
            Label provenance: <code className="text-amber-300">{data.label_provenance}</code>. {data.headline_classification_notice}
          </p>
        </div>
      )}
    </div>
  );
}
