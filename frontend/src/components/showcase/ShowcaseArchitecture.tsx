import React from "react";
import { ArrowDown, ArrowRight, Cpu, Globe, ShieldCheck, Server, FileCheck2 } from "lucide-react";

const ARCH_NODES = [
  {
    step: "01",
    title: "User Browser",
    subtitle: "CSV / Manual (2 × 101)",
    detail: "Client-side validation (256 KB max), raw FITS rejection, no placeholder scores.",
    icon: Globe,
    border: "border-cosmos-cyan/35",
    iconColor: "text-cosmos-cyan bg-cosmos-cyan/10 border-cosmos-cyan/30",
  },
  {
    step: "02",
    title: "Next.js 15 Frontend",
    subtitle: "Vercel Hobby",
    detail: "App Router, TypeScript, Recharts, Three.js, 45–50s timeout, 1× transient 503 retry.",
    icon: Server,
    border: "border-cosmos-blue/35",
    iconColor: "text-cosmos-blue bg-cosmos-blue/10 border-cosmos-blue/30",
  },
  {
    step: "03",
    title: "FastAPI Backend",
    subtitle: "Render Free CPU · 1 Worker",
    detail: "Security headers, HSTS, CORS allowlist, rate limits (60/20/10), body limits, concurrency gate.",
    icon: ShieldCheck,
    border: "border-cosmos-indigo/35",
    iconColor: "text-cosmos-indigo bg-cosmos-indigo/10 border-cosmos-indigo/30",
  },
  {
    step: "04",
    title: "PyTorch ExoplanetCNN1D",
    subtitle: "43,681 Params · CPU",
    detail: "torch==2.16.0+cpu, weights_only=True loader, dual-channel (2 × 101) input, thr = 0.50.",
    icon: Cpu,
    border: "border-cosmos-violet/35",
    iconColor: "text-cosmos-violet bg-cosmos-violet/10 border-cosmos-violet/30",
  },
  {
    step: "05",
    title: "Response & Caveats",
    subtitle: "HTTPS JSON · Screening Only",
    detail: "Returns positive/negative probabilities alongside mandatory scientific screening disclosures.",
    icon: FileCheck2,
    border: "border-cosmos-emerald/35",
    iconColor: "text-cosmos-emerald bg-cosmos-emerald/10 border-cosmos-emerald/30",
  },
] as const;

export function ShowcaseArchitecture() {
  return (
    <div className="sci-card space-y-5 p-5 sm:p-7">
      <div className="grid grid-cols-1 items-stretch gap-3 lg:grid-cols-[1fr_auto_1fr_auto_1fr_auto_1fr_auto_1fr] lg:gap-2">
        {ARCH_NODES.map((node, idx) => {
          const Icon = node.icon;
          return (
            <React.Fragment key={node.step}>
              <div
                className={`sci-card-subtle flex flex-col gap-2.5 border ${node.border} p-4`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className={`inline-flex h-8 w-8 items-center justify-center rounded-lg border ${node.iconColor}`}
                  >
                    <Icon className="h-4 w-4" aria-hidden="true" />
                  </span>
                  <span className="font-mono text-[11px] font-semibold text-slate-400">
                    {node.step}
                  </span>
                </div>
                <div className="space-y-0.5">
                  <h3 className="text-sm font-semibold text-white">{node.title}</h3>
                  <p className="font-mono text-[11px] text-cosmos-cyan">{node.subtitle}</p>
                </div>
                <p className="mt-auto text-xs leading-relaxed text-slate-300">
                  {node.detail}
                </p>
              </div>
              {idx < ARCH_NODES.length - 1 ? (
                <div
                  aria-hidden="true"
                  className="flex items-center justify-center text-cosmos-cyan/70"
                >
                  <ArrowDown className="h-4 w-4 lg:hidden" />
                  <ArrowRight className="hidden h-4 w-4 lg:block" />
                </div>
              ) : null}
            </React.Fragment>
          );
        })}
      </div>

      <p className="border-t border-white/[0.06] pt-4 text-xs leading-relaxed text-slate-400">
        Production API security controls verified from{" "}
        <code className="font-mono text-slate-300">backend/app/middleware.py</code>,{" "}
        <code className="font-mono text-slate-300">render.yaml</code>, and{" "}
        <code className="font-mono text-slate-300">requirements-deploy.lock.txt</code>. Local
        NPZ-dependent routes (<code className="font-mono text-slate-300">/transit-lab</code>,{" "}
        <code className="font-mono text-slate-300">/diagnostics</code>) return an honest HTTP{" "}
        <code className="font-mono text-slate-300">503 disabled_on_free_tier</code> on Render
        Free.
      </p>
    </div>
  );
}
