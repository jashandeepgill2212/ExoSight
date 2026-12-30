"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, ExternalLink, FileText, Printer } from "lucide-react";
import { isAbortError } from "@/lib/api";
import { fetchScientificReport, getScientificReportHtmlUrl } from "@/lib/v2_api";
import type { ScientificReportResponse } from "@/lib/v2_types";

export default function ReportsPage() {
  const [data, setData] = useState<ScientificReportResponse | null>(null);
  const [includeExamples, setIncludeExamples] = useState(true);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const activeRequestRef = useRef<AbortController | null>(null);

  const loadReport = useCallback(async (withExamples: boolean) => {
    activeRequestRef.current?.abort();
    const controller = new AbortController();
    activeRequestRef.current = controller;
    setLoading(true);
    setError(null);
    try {
      const res = await fetchScientificReport(withExamples, { signal: controller.signal });
      if (controller.signal.aborted) return;
      setData(res);
    } catch (err) {
      if (isAbortError(err)) return;
      setError(err instanceof Error ? err.message : "Failed to generate report.");
      setData(null);
    } finally {
      if (activeRequestRef.current === controller) {
        activeRequestRef.current = null;
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadReport(includeExamples);
    return () => {
      activeRequestRef.current?.abort();
    };
  }, [includeExamples, loadReport]);

  const htmlUrl = getScientificReportHtmlUrl(includeExamples);

  const handlePrint = () => {
    window.open(htmlUrl, "_blank", "noopener,noreferrer");
  };

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <p className="inline-flex items-center gap-2 rounded-full border border-sky-400/35 bg-sky-500/15 px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.14em] text-sky-200">
          <FileText className="h-3.5 w-3.5" aria-hidden="true" />
          V2 Scientific Reporting · Zero-Dependency HTML/SVG
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
          Scientific Report Generator
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-slate-300">
          Generate a complete, standalone, print-ready HTML/SVG report dynamically from frozen Track A
          and Track B artifacts — ready for browser <strong className="text-white">Print → Save as PDF</strong>{" "}
          with zero external PDF dependencies.
        </p>
      </header>

      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
        <label className="inline-flex cursor-pointer items-center gap-2.5 text-xs text-slate-200">
          <input
            type="checkbox"
            checked={includeExamples}
            onChange={(e) => setIncludeExamples(e.target.checked)}
            className="h-4 w-4 rounded border-white/20 bg-[#040914] accent-sky-400"
          />
          Include live representative XAI & 5-seed uncertainty snapshots
        </label>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={handlePrint}
            className="inline-flex items-center gap-1.5 rounded-xl border border-cosmos-cyan/45 bg-cosmos-cyan/15 px-4 py-2 text-xs font-semibold text-cosmos-cyan hover:bg-cosmos-cyan/25"
          >
            <Printer className="h-3.5 w-3.5" /> Open Print / Save as PDF
          </button>
          <a
            href={htmlUrl}
            download="exosight_scientific_report_v2.html"
            className="inline-flex items-center gap-1.5 rounded-xl border border-white/[0.14] px-4 py-2 text-xs font-semibold text-slate-200 hover:bg-white/[0.06]"
          >
            <ExternalLink className="h-3.5 w-3.5" /> Download HTML
          </a>
        </div>
      </div>

      {error && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rose-400/35 bg-rose-500/10 p-4 text-sm text-rose-200">
          <span>{error}</span>
          <button
            type="button"
            disabled={loading}
            onClick={() => {
              if (!loading) void loadReport(includeExamples);
            }}
            className="rounded-xl border border-rose-300/40 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-rose-400/20 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? "Retrying…" : "Retry"}
          </button>
        </div>
      )}

      {loading && (
        <div className="py-16 text-center text-sm text-slate-400">
          Assembling dynamic report from frozen Track A & Track B artifacts...
        </div>
      )}

      {!loading && data && (
        <div className="space-y-5">
          {data.warnings.length > 0 && (
            <div className="rounded-2xl border border-amber-400/35 bg-amber-500/10 p-4 text-xs text-amber-100">
              <strong className="flex items-center gap-1.5 text-white">
                <AlertTriangle className="h-4 w-4 text-amber-300" />
                Artifact Availability Warnings
              </strong>
              <ul className="mt-2 list-disc space-y-1 pl-5">
                {data.warnings.map((w, i) => <li key={i}>{w}</li>)}
              </ul>
            </div>
          )}

          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">Protocol</p>
              <p className="mt-1 truncate font-mono text-xs font-semibold text-white">{data.protocol_track_b}</p>
            </div>
            <div className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">API / Report Version</p>
              <p className="mt-1 font-mono text-sm font-semibold text-sky-300">{data.api_version} / {data.report_version}</p>
            </div>
            <div className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">Mandatory Disclosures</p>
              <p className="mt-1 inline-flex items-center gap-1.5 font-mono text-sm font-semibold text-emerald-300">
                <CheckCircle2 className="h-4 w-4" /> {data.mandatory_disclosures.length} included
              </p>
            </div>
            <div className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">Reproducibility Paths</p>
              <p className="mt-1 font-mono text-sm font-semibold text-violet-200">{data.reproducibility_artifacts.length} artifacts</p>
            </div>
          </div>

          <section className="overflow-hidden rounded-2xl border border-white/[0.12] bg-white shadow-2xl">
            <iframe
              title="ExoSight Print-Ready Scientific Report Preview"
              src={htmlUrl}
              className="h-[720px] w-full bg-white"
            />
          </section>

          <section className="min-w-0 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4 text-xs text-slate-300">
            <h2 className="mb-2 text-sm font-semibold text-white">Mandatory Scientific Disclosures Included</h2>
            <ul className="list-disc space-y-1.5 pl-5 leading-relaxed">
              {data.mandatory_disclosures.map((d, idx) => <li key={idx}>{d}</li>)}
            </ul>
          </section>
        </div>
      )}
    </div>
  );
}
