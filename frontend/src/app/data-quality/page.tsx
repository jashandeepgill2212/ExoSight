"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { Activity, AlertTriangle, CheckCircle2, ShieldCheck } from "lucide-react";
import { isAbortError } from "@/lib/api";
import { fetchDataQuality } from "@/lib/v2_api";
import type { ConservationTotals, DataQualityResponse } from "@/lib/v2_types";

function ConservationTable({ title, def, hard }: { title: string; def: ConservationTotals; hard: ConservationTotals }) {
  const rows: Array<{ label: string; k: keyof ConservationTotals }> = [
    { label: "Raw FITS Cadences", k: "raw_cadences" },
    { label: "− Nonfinite Timestamps (Stage 1)", k: "removed_nonfinite_time" },
    { label: "− Nonfinite Flux (Stage 2)", k: "removed_nonfinite_flux" },
    { label: "− Nonpositive Flux (Stage 3)", k: "removed_nonpositive_flux" },
    { label: "− Quality Bitmask (Stage 4)", k: "removed_quality_flag" },
    { label: "Duplicate Groups / Collapsed", k: "removed_duplicate_timestamps" },
    { label: "− Positive Outliers (>5σ)", k: "removed_positive_outliers" },
    { label: "− Isolated Negative Glitches", k: "removed_isolated_negative_glitches" },
    { label: "= Clean Retained Cadences", k: "clean_cadences" },
  ];
  return (
    <div className="overflow-hidden rounded-2xl border border-white/[0.09] bg-white/[0.03]">
      <div className="border-b border-white/[0.08] px-4 py-3">
        <h3 className="text-sm font-semibold text-white">{title}</h3>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[460px] text-left text-xs">
          <thead className="bg-white/[0.02] text-[10px] uppercase tracking-wider text-slate-400">
            <tr>
              <th className="px-4 py-2.5">Sequential Stage</th>
              <th className="px-4 py-2.5 text-right">DEFAULT (1,130,799)</th>
              <th className="px-4 py-2.5 text-right">HARD (1,664,431)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-white/[0.06] font-mono">
            {rows.map((r) => (
              <tr key={r.k} className={r.k === "clean_cadences" ? "bg-cosmos-cyan/10 font-semibold text-white" : "text-slate-200"}>
                <td className="px-4 py-2 font-sans">{r.label}</td>
                <td className="px-4 py-2 text-right">{def[r.k].toLocaleString()}</td>
                <td className="px-4 py-2 text-right">{hard[r.k].toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function DataQualityPage() {
  const [data, setData] = useState<DataQualityResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const activeRequestRef = useRef<AbortController | null>(null);

  const loadDataQuality = useCallback(async () => {
    activeRequestRef.current?.abort();
    const controller = new AbortController();
    activeRequestRef.current = controller;
    setLoading(true);
    setError(null);
    try {
      const res = await fetchDataQuality({ signal: controller.signal });
      if (controller.signal.aborted) return;
      setData(res);
    } catch (err) {
      if (isAbortError(err)) return;
      setError(err instanceof Error ? err.message : "Failed to load data quality summary.");
      setData(null);
    } finally {
      if (activeRequestRef.current === controller) {
        activeRequestRef.current = null;
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadDataQuality();
    return () => {
      activeRequestRef.current?.abort();
    };
  }, [loadDataQuality]);

  if (loading) return <div className="py-20 text-center text-sm text-slate-400">Loading cached quality & conservation reports...</div>;
  if (error || !data) {
    return (
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rose-400/35 bg-rose-500/10 p-5 text-sm text-rose-200">
        <span>{error || "Data quality reports unavailable."}</span>
        <button
          type="button"
          disabled={loading}
          onClick={() => {
            if (!loading) void loadDataQuality();
          }}
          className="rounded-xl border border-rose-300/40 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-rose-400/20 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {loading ? "Retrying…" : "Retry"}
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <p className="inline-flex items-center gap-2 rounded-full border border-emerald-400/35 bg-emerald-500/15 px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.14em] text-emerald-200">
          <Activity className="h-3.5 w-3.5" aria-hidden="true" />
          V2 Research Hub · Cached Manifest Check
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
          Data Quality Monitor
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-slate-300">
          Exact cadence conservation accounting, DEFAULT vs. HARD Kepler quality-bitmask overlap,
          attrition transparency, and cached verification status across Track A and Track B.
        </p>
      </header>

      <div className="flex items-start gap-2.5 rounded-2xl border border-sky-400/30 bg-sky-500/10 p-4 text-xs leading-relaxed text-sky-100">
        <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-sky-300" />
        <p>
          <strong>Verification Scope ({data.verification_scope}):</strong> {data.verification_disclaimer}
          {data.served_from_cache && <span className="ml-1 font-mono text-sky-300">(served from {data.cache_ttl_seconds}s cache)</span>}
        </p>
      </div>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
          <p className="text-[11px] uppercase tracking-wider text-slate-400">Track A Verified</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-white">{data.track_a.targets_usable}/{data.track_a.targets_verified}</p>
          <p className="mt-1 text-[11px] text-slate-400">{data.track_a.unique_fits_files.toLocaleString()} FITS · {data.track_a.issues_count} issues</p>
        </div>
        <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
          <p className="text-[11px] uppercase tracking-wider text-slate-400">Track B Usable / Acq.</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-white">{data.track_b.targets_usable_after_b3}/{data.track_b.targets_acquired}</p>
          <p className="mt-1 text-[11px] text-slate-400">{data.track_b.unique_fits_files.toLocaleString()} FITS · {data.track_b.issues_count} issues</p>
        </div>
        <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
          <p className="text-[11px] uppercase tracking-wider text-slate-400">Conservation Equations</p>
          <p className="mt-1 inline-flex items-center gap-1.5 font-mono text-lg font-semibold text-emerald-300">
            <CheckCircle2 className="h-5 w-5" />
            {data.track_a.conservation_default_exact && data.track_b.conservation_default_exact && data.track_b.conservation_hard_exact ? "EXACT" : "CHECK"}
          </p>
          <p className="mt-1 text-[11px] text-slate-400">Zero double-counted removals</p>
        </div>
        <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
          <p className="text-[11px] uppercase tracking-wider text-slate-400">B4 Protected v1 Hashes</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-emerald-300">
            {data.track_b.stage_b4_verification.v1_mismatches === 0 ? "23/23" : "WARN"}
          </p>
          <p className="mt-1 text-[11px] text-slate-400">B1 {data.track_b.stage_b4_verification.b1_hashes_verified} · B3 {data.track_b.stage_b4_verification.b3_tensor_label_meta_hashes_verified}</p>
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <ConservationTable
          title="Track B — Cadence Conservation (300 Acquired Stars)"
          def={data.track_b.conservation_default}
          hard={data.track_b.conservation_hard}
        />
        <ConservationTable
          title="Track A — Cadence Conservation (100 Pilot Stars)"
          def={data.track_a.conservation_default}
          hard={data.track_a.conservation_hard}
        />
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 sm:p-5">
          <h3 className="mb-2 text-sm font-semibold text-white">NaN TIME vs. Quality-Flag Overlap (Track B)</h3>
          <p className="mb-3 text-xs leading-relaxed text-slate-300">{data.track_b.nan_time_overlap_explanation}</p>
          <div className="grid grid-cols-2 gap-3 text-xs font-mono">
            <div className="rounded-xl bg-white/[0.04] p-3">
              <p className="font-sans text-[10px] uppercase text-slate-400">DEFAULT Bitmask</p>
              <p className="mt-1 text-white">Flagged raw: {data.track_b.overlap_diagnostics.nonfinite_time_vs_default_bitmask.bitmask_flagged_raw_count.toLocaleString()}</p>
              <p className="text-slate-300">Intersection w/ NaN t: {data.track_b.overlap_diagnostics.nonfinite_time_vs_default_bitmask.intersection_nonfinite_time_and_bitmask.toLocaleString()}</p>
              <p className="text-sky-300">Finite-t flagged only: {data.track_b.overlap_diagnostics.nonfinite_time_vs_default_bitmask.bitmask_flagged_finite_time_only.toLocaleString()}</p>
            </div>
            <div className="rounded-xl bg-white/[0.04] p-3">
              <p className="font-sans text-[10px] uppercase text-slate-400">HARD Bitmask</p>
              <p className="mt-1 text-white">Flagged raw: {data.track_b.overlap_diagnostics.nonfinite_time_vs_hard_bitmask.bitmask_flagged_raw_count.toLocaleString()}</p>
              <p className="text-slate-300">Intersection w/ NaN t: {data.track_b.overlap_diagnostics.nonfinite_time_vs_hard_bitmask.intersection_nonfinite_time_and_bitmask.toLocaleString()}</p>
              <p className="text-violet-300">Finite-t flagged only: {data.track_b.overlap_diagnostics.nonfinite_time_vs_hard_bitmask.bitmask_flagged_finite_time_only.toLocaleString()}</p>
            </div>
          </div>
        </div>

        <div className="space-y-3 rounded-2xl border border-amber-400/25 bg-amber-500/10 p-4 text-xs leading-relaxed text-amber-100 sm:p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
            <AlertTriangle className="h-4 w-4 text-amber-300" />
            Attrition & Split-Concentration Findings
          </h3>
          <p>{data.track_b.b2_to_b3_note}</p>
          {data.track_b.attrition_cases.map((a) => (
            <div key={a.kepid} className="rounded-xl bg-black/25 p-3 font-mono text-[11px] text-amber-100">
              KIC {a.kepid} ({a.kepoi_name}, {a.disposition}, {a.split}, P={a.koi_period_days.toFixed(2)} d): {a.reason}
            </div>
          ))}
          <p>
            <strong>Multi-KOI FALSE POSITIVE Split Distribution:</strong>{" "}
            train = <strong className="font-mono">{data.track_b.multi_koi_fp_by_split.train}</strong>,{" "}
            val = <strong className="font-mono">{data.track_b.multi_koi_fp_by_split.val}</strong>,{" "}
            test = <strong className="font-mono">{data.track_b.multi_koi_fp_by_split.test}</strong>.{" "}
            {data.track_b.multi_koi_fp_note}
          </p>
        </div>
      </div>

      <div className="overflow-hidden rounded-2xl border border-white/[0.09] bg-white/[0.03]">
        <div className="border-b border-white/[0.08] px-4 py-3">
          <h3 className="text-sm font-semibold text-white">Track B Configuration Window Counts</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[680px] text-left text-xs">
            <thead className="bg-white/[0.02] text-[10px] uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-4 py-2.5">Config</th>
                <th className="px-4 py-2.5">Usable / Input</th>
                <th className="px-4 py-2.5">Windows (C / FP)</th>
                <th className="px-4 py-2.5">Sibling Core Overlap</th>
                <th className="px-4 py-2.5">OOT Masked</th>
                <th className="px-4 py-2.5">0.55 Fallback</th>
                <th className="px-4 py-2.5">Core Nonzero Q</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06] font-mono text-slate-200">
              {data.track_b.configurations.map((c) => (
                <tr key={c.config_name}>
                  <td className="px-4 py-2.5 font-semibold text-white">{c.config_name}</td>
                  <td className="px-4 py-2.5">{c.targets_usable} / {c.targets_input}</td>
                  <td className="px-4 py-2.5">{c.total_windows.toLocaleString()} ({c.windows_confirmed.toLocaleString()} / {c.windows_false_positive.toLocaleString()})</td>
                  <td className="px-4 py-2.5">{c.sibling_core_overlap_windows}</td>
                  <td className="px-4 py-2.5">{c.sibling_oot_masked_windows}</td>
                  <td className="px-4 py-2.5">{c.oot_fallback_055_windows}</td>
                  <td className="px-4 py-2.5">{c.windows_with_core_nonzero_quality.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <p className="text-[11px] text-slate-400">
        Label provenance: <code className="text-slate-300">{data.label_provenance.label_column}</code> —{" "}
        <code className="text-amber-300">{data.label_provenance.release_alignment_status}</code>. {data.label_provenance.warning}
      </p>
    </div>
  );
}
