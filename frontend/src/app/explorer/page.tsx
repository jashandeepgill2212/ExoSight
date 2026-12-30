"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, ChevronLeft, ChevronRight, Database, Search, X } from "lucide-react";
import { isAbortError } from "@/lib/api";
import { fetchExplorerDetail, fetchExplorerList } from "@/lib/v2_api";
import type {
  ExplorerCandidate,
  ExplorerDetailResponse,
  ExplorerListResponse,
} from "@/lib/v2_types";

function fmt(val: number | null, digits = 2, suffix = ""): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "Unavailable";
  return `${val.toLocaleString(undefined, { maximumFractionDigits: digits })}${suffix}`;
}

function dispBadge(disp: string): string {
  if (disp === "CONFIRMED") return "border-emerald-400/35 bg-emerald-500/15 text-emerald-200";
  if (disp === "FALSE POSITIVE") return "border-rose-400/35 bg-rose-500/15 text-rose-200";
  return "border-amber-400/35 bg-amber-500/15 text-amber-200";
}

function acqLabel(status: string): string {
  const map: Record<string, string> = {
    acquired_and_processed: "Acquired & Processed",
    acquired_rejected_b3: "Acquired (0 windows B3)",
    acquired_excluded_geometry: "Acquired (Geom. Excluded)",
    backup_queue: "Backup Queue",
    unacquired: "Unacquired",
  };
  return map[status] || status;
}

export default function ExplorerPage() {
  const [data, setData] = useState<ExplorerListResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [q, setQ] = useState("");
  const [disposition, setDisposition] = useState("");
  const [track, setTrack] = useState("");
  const [acqStatus, setAcqStatus] = useState("");
  const [periodMin, setPeriodMin] = useState("");
  const [periodMax, setPeriodMax] = useState("");
  const [depthMin, setDepthMin] = useState("");
  const [depthMax, setDepthMax] = useState("");
  const [durationMin, setDurationMin] = useState("");
  const [durationMax, setDurationMax] = useState("");
  const [sortBy, setSortBy] = useState("kepid");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("asc");
  const [page, setPage] = useState(1);

  const [selected, setSelected] = useState<ExplorerDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const activeListRef = useRef<AbortController | null>(null);

  const load = useCallback(async (targetPage = page) => {
    activeListRef.current?.abort();
    const controller = new AbortController();
    activeListRef.current = controller;
    setLoading(true);
    setError(null);
    try {
      const res = await fetchExplorerList(
        {
          q,
          disposition,
          track,
          acquisition_status: acqStatus,
          period_min: periodMin,
          period_max: periodMax,
          depth_min: depthMin,
          depth_max: depthMax,
          duration_min: durationMin,
          duration_max: durationMax,
          sort_by: sortBy,
          sort_dir: sortDir,
          page: targetPage,
          page_size: 25,
        },
        { signal: controller.signal }
      );
      if (controller.signal.aborted) return;
      setData(res);
    } catch (err) {
      if (isAbortError(err)) return;
      setError(err instanceof Error ? err.message : "Failed to load NASA KOI catalogue.");
      setData(null);
    } finally {
      if (activeListRef.current === controller) {
        activeListRef.current = null;
        setLoading(false);
      }
    }
  }, [q, disposition, track, acqStatus, periodMin, periodMax, depthMin, depthMax, durationMin, durationMax, sortBy, sortDir, page]);

  useEffect(() => {
    void load(page);
    return () => {
      activeListRef.current?.abort();
    };
  }, [load, page]);

  const handleApply = (e: React.FormEvent) => {
    e.preventDefault();
    setPage(1);
    void load(1);
  };

  const handleReset = () => {
    setQ("");
    setDisposition("");
    setTrack("");
    setAcqStatus("");
    setPeriodMin("");
    setPeriodMax("");
    setDepthMin("");
    setDepthMax("");
    setDurationMin("");
    setDurationMax("");
    setSortBy("kepid");
    setSortDir("asc");
    setPage(1);
  };

  const openDetail = async (koi: ExplorerCandidate) => {
    setDetailLoading(true);
    try {
      const d = await fetchExplorerDetail(koi.kepoi_name);
      setSelected(d);
    } catch {
      setSelected(null);
    } finally {
      setDetailLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <p className="inline-flex items-center gap-2 rounded-full border border-cosmos-cyan/30 bg-cosmos-cyan/10 px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.14em] text-cosmos-cyan">
          <Database className="h-3.5 w-3.5" aria-hidden="true" />
          V2 Research Hub · Read-Only Snapshot
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
          NASA Candidate Explorer
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-slate-300">
          Browse all <strong className="text-white">9,564</strong> rows of the frozen NASA Exoplanet
          Archive cumulative KOI snapshot retrieved on <strong className="text-white">2026-12-26</strong>{" "}
          (not a live feed). Inspect Track A / Track B membership, acquisition state, and host-star siblings.
        </p>
      </header>

      <div className="flex items-start gap-2.5 rounded-2xl border border-amber-400/30 bg-amber-500/10 p-4 text-xs leading-relaxed text-amber-100">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-300" aria-hidden="true" />
        <p>
          <strong>Provenance Warning:</strong> Labels reflect the cumulative archival{" "}
          <code className="rounded bg-black/30 px-1 py-0.5">koi_disposition</code> snapshot (2026-12-26)
          and have <strong>not</strong> been verified as equivalent to DR25-specific Robovetter
          dispositions. Missing catalogue measurements are displayed as <em>Unavailable</em> — never fabricated.
        </p>
      </div>

      {data && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          {[
            { label: "Total KOI Rows", value: data.catalogue_summary.total_rows.toLocaleString() },
            { label: "Unique Host KICs", value: data.catalogue_summary.unique_kepids.toLocaleString() },
            { label: "CONFIRMED Rows", value: (data.catalogue_summary.disposition_counts.CONFIRMED ?? 0).toLocaleString() },
            { label: "FALSE POSITIVE Rows", value: (data.catalogue_summary.disposition_counts["FALSE POSITIVE"] ?? 0).toLocaleString() },
          ].map((c) => (
            <div key={c.label} className="rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 backdrop-blur-xl">
              <p className="text-[11px] uppercase tracking-[0.12em] text-slate-400">{c.label}</p>
              <p className="mt-1 font-mono text-2xl font-semibold text-white">{c.value}</p>
            </div>
          ))}
        </div>
      )}

      <form
        onSubmit={handleApply}
        className="space-y-3 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 backdrop-blur-xl sm:p-5"
      >
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <label className="block text-xs text-slate-300">
            <span className="mb-1 block text-[11px] uppercase tracking-wider text-slate-400">KIC or KOI Search</span>
            <div className="relative">
              <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
              <input
                value={q}
                onChange={(e) => setQ(e.target.value)}
                placeholder="e.g. 7117003 or K00752.01"
                className="w-full rounded-xl border border-white/[0.12] bg-[#040914] py-2 pl-8 pr-3 text-xs text-white placeholder-slate-500 focus:border-cosmos-cyan focus:outline-none"
              />
            </div>
          </label>
          <label className="block text-xs text-slate-300">
            <span className="mb-1 block text-[11px] uppercase tracking-wider text-slate-400">Disposition</span>
            <select
              value={disposition}
              onChange={(e) => { setDisposition(e.target.value); setPage(1); }}
              className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-2 text-xs text-white focus:border-cosmos-cyan focus:outline-none"
            >
              <option value="">All Dispositions</option>
              <option value="CONFIRMED">CONFIRMED</option>
              <option value="CANDIDATE">CANDIDATE</option>
              <option value="FALSE POSITIVE">FALSE POSITIVE</option>
            </select>
          </label>
          <label className="block text-xs text-slate-300">
            <span className="mb-1 block text-[11px] uppercase tracking-wider text-slate-400">Cohort Track</span>
            <select
              value={track}
              onChange={(e) => { setTrack(e.target.value); setPage(1); }}
              className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-2 text-xs text-white focus:border-cosmos-cyan focus:outline-none"
            >
              <option value="">All Tracks</option>
              <option value="Track A">Track A</option>
              <option value="Track B">Track B</option>
              <option value="Track B Backup">Track B Backup</option>
              <option value="Unacquired">Unacquired</option>
            </select>
          </label>
          <label className="block text-xs text-slate-300">
            <span className="mb-1 block text-[11px] uppercase tracking-wider text-slate-400">Acquisition Status</span>
            <select
              value={acqStatus}
              onChange={(e) => { setAcqStatus(e.target.value); setPage(1); }}
              className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-2 text-xs text-white focus:border-cosmos-cyan focus:outline-none"
            >
              <option value="">All States</option>
              <option value="acquired_and_processed">Acquired & Processed</option>
              <option value="acquired_rejected_b3">Acquired (0 windows B3)</option>
              <option value="acquired_excluded_geometry">Acquired (Geom. Excluded)</option>
              <option value="backup_queue">Backup Queue</option>
              <option value="unacquired">Unacquired</option>
            </select>
          </label>
        </div>

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {[
            { lbl: "Period Min (d)", val: periodMin, set: setPeriodMin },
            { lbl: "Period Max (d)", val: periodMax, set: setPeriodMax },
            { lbl: "Depth Min (ppm)", val: depthMin, set: setDepthMin },
            { lbl: "Depth Max (ppm)", val: depthMax, set: setDepthMax },
            { lbl: "Duration Min (h)", val: durationMin, set: setDurationMin },
            { lbl: "Duration Max (h)", val: durationMax, set: setDurationMax },
          ].map((f) => (
            <label key={f.lbl} className="block text-xs text-slate-300">
              <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-400">{f.lbl}</span>
              <input
                type="number"
                step="any"
                min="0"
                value={f.val}
                onChange={(e) => f.set(e.target.value)}
                className="w-full rounded-xl border border-white/[0.12] bg-[#040914] px-2.5 py-1.5 text-xs text-white focus:border-cosmos-cyan focus:outline-none"
              />
            </label>
          ))}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <select
              value={sortBy}
              onChange={(e) => { setSortBy(e.target.value); setPage(1); }}
              className="rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-1.5 text-xs text-white"
            >
              <option value="kepid">Sort: KIC ID</option>
              <option value="kepoi_name">Sort: KOI ID</option>
              <option value="koi_disposition">Sort: Disposition</option>
              <option value="koi_period">Sort: Period</option>
              <option value="koi_depth">Sort: Depth</option>
              <option value="koi_duration">Sort: Duration</option>
              <option value="multiplicity">Sort: Multiplicity</option>
            </select>
            <select
              value={sortDir}
              onChange={(e) => { setSortDir(e.target.value as "asc" | "desc"); setPage(1); }}
              className="rounded-xl border border-white/[0.12] bg-[#040914] px-3 py-1.5 text-xs text-white"
            >
              <option value="asc">Ascending</option>
              <option value="desc">Descending</option>
            </select>
          </div>
          <div className="flex gap-2">
            <button
              type="button"
              onClick={handleReset}
              className="rounded-xl border border-white/[0.14] px-3.5 py-1.5 text-xs font-medium text-slate-300 hover:bg-white/[0.06]"
            >
              Reset
            </button>
            <button
              type="submit"
              className="rounded-xl border border-cosmos-cyan/40 bg-cosmos-cyan/15 px-4 py-1.5 text-xs font-semibold text-cosmos-cyan hover:bg-cosmos-cyan/25"
            >
              Apply Filters
            </button>
          </div>
        </div>
      </form>

      {error && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rose-400/35 bg-rose-500/10 p-4 text-sm text-rose-200">
          <span>{error}</span>
          <button
            type="button"
            disabled={loading}
            onClick={() => {
              if (!loading) void load(page);
            }}
            className="rounded-xl border border-rose-300/40 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-rose-400/20 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? "Retrying…" : "Retry"}
          </button>
        </div>
      )}

      <div className="overflow-hidden rounded-2xl border border-white/[0.09] bg-white/[0.03] backdrop-blur-xl">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[780px] text-left text-xs">
            <thead className="border-b border-white/[0.08] bg-white/[0.03] text-[10px] uppercase tracking-[0.12em] text-slate-400">
              <tr>
                <th className="px-4 py-3">KOI ID</th>
                <th className="px-4 py-3">KIC ID</th>
                <th className="px-4 py-3">Disposition</th>
                <th className="px-4 py-3">Period (d)</th>
                <th className="px-4 py-3">Depth (ppm)</th>
                <th className="px-4 py-3">Duration (h)</th>
                <th className="px-4 py-3">Track / Split</th>
                <th className="px-4 py-3">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06]">
              {loading ? (
                <tr>
                  <td colSpan={8} className="px-4 py-10 text-center text-slate-400">
                    Loading frozen NASA KOI catalogue...
                  </td>
                </tr>
              ) : !data || data.items.length === 0 ? (
                <tr>
                  <td colSpan={8} className="px-4 py-10 text-center text-slate-400">
                    No KOI records matched the active filters.
                  </td>
                </tr>
              ) : (
                data.items.map((item) => (
                  <tr
                    key={item.kepoi_name}
                    onClick={() => void openDetail(item)}
                    className="cursor-pointer transition hover:bg-white/[0.05]"
                  >
                    <td className="px-4 py-2.5 font-mono font-medium text-sky-300">{item.kepoi_name}</td>
                    <td className="px-4 py-2.5 font-mono text-slate-200">{item.kepid ?? "Unavailable"}</td>
                    <td className="px-4 py-2.5">
                      <span className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-semibold ${dispBadge(item.koi_disposition)}`}>
                        {item.koi_disposition}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 font-mono text-slate-200">{fmt(item.koi_period_days, 3)}</td>
                    <td className="px-4 py-2.5 font-mono text-slate-200">{fmt(item.koi_depth_ppm, 1)}</td>
                    <td className="px-4 py-2.5 font-mono text-slate-200">{fmt(item.koi_duration_hours, 2)}</td>
                    <td className="px-4 py-2.5 text-slate-300">
                      {item.cohort_track}
                      {item.split ? <span className="ml-1 text-[10px] text-slate-400">({item.split})</span> : null}
                    </td>
                    <td className="px-4 py-2.5 text-[11px] text-slate-300">{acqLabel(item.acquisition_status)}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {data && (
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.08] px-4 py-3 text-xs text-slate-300">
            <p>
              Showing page <strong className="text-white">{data.pagination.page}</strong> of{" "}
              <strong className="text-white">{data.pagination.total_pages}</strong> (
              {data.pagination.total_matching.toLocaleString()} matching rows)
            </p>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-white/[0.12] px-2.5 py-1 disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Prev
              </button>
              <button
                type="button"
                disabled={page >= data.pagination.total_pages}
                onClick={() => setPage((p) => p + 1)}
                className="inline-flex items-center gap-1 rounded-lg border border-white/[0.12] px-2.5 py-1 disabled:opacity-40"
              >
                Next <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}
      </div>

      {(detailLoading || selected) && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
          <div className="w-full max-w-xl rounded-2xl border border-white/[0.14] bg-[#060d1c] p-5 shadow-2xl">
            <div className="flex items-start justify-between gap-4">
              <div>
                <p className="text-[11px] uppercase tracking-[0.14em] text-cosmos-cyan">KOI Detail Record</p>
                <h2 className="mt-1 font-mono text-2xl font-bold text-white">
                  {detailLoading ? "Loading..." : selected?.candidate.kepoi_name}
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setSelected(null)}
                aria-label="Close detail"
                className="rounded-lg border border-white/[0.12] p-1.5 text-slate-300 hover:bg-white/[0.08]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            {selected && (
              <div className="mt-4 space-y-4 text-xs text-slate-300">
                <div className="grid grid-cols-2 gap-3">
                  <div><span className="text-slate-400">Host KIC:</span> <strong className="font-mono text-white">{selected.candidate.kepid ?? "Unavailable"}</strong></div>
                  <div><span className="text-slate-400">Disposition:</span> <strong className="text-white">{selected.candidate.koi_disposition}</strong></div>
                  <div><span className="text-slate-400">Period:</span> <strong className="font-mono text-white">{fmt(selected.candidate.koi_period_days, 5, " d")}</strong></div>
                  <div><span className="text-slate-400">Epoch (BKJD):</span> <strong className="font-mono text-white">{fmt(selected.candidate.koi_time0bk_bkjd, 5)}</strong></div>
                  <div><span className="text-slate-400">Duration:</span> <strong className="font-mono text-white">{fmt(selected.candidate.koi_duration_hours, 4, " h")}</strong></div>
                  <div><span className="text-slate-400">Depth:</span> <strong className="font-mono text-white">{fmt(selected.candidate.koi_depth_ppm, 1, " ppm")}</strong></div>
                  <div><span className="text-slate-400">Track / Split:</span> <strong className="text-white">{selected.candidate.cohort_track} {selected.candidate.split ? `(${selected.candidate.split})` : ""}</strong></div>
                  <div><span className="text-slate-400">Status:</span> <strong className="text-white">{acqLabel(selected.candidate.acquisition_status)}</strong></div>
                </div>
                {selected.siblings_on_host_star.length > 0 && (
                  <div className="border-t border-white/[0.08] pt-3">
                    <p className="mb-2 font-semibold text-white">Sibling KOIs on Host Star ({selected.siblings_on_host_star.length})</p>
                    <div className="space-y-1.5">
                      {selected.siblings_on_host_star.map((sib) => (
                        <div key={sib.kepoi_name} className="flex items-center justify-between rounded-lg bg-white/[0.04] px-3 py-1.5">
                          <span className="font-mono text-sky-300">{sib.kepoi_name}</span>
                          <span>{sib.koi_disposition}</span>
                          <span className="font-mono text-slate-400">{fmt(sib.koi_period_days, 2, " d")}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
                <p className="text-[11px] text-slate-400">{selected.unavailable_fields_note}</p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
