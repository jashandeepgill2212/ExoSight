import React from "react";

type Variant = "online" | "degraded" | "offline" | "loading" | "info" | "violet";

const VARIANT_CLASSES: Record<Variant, string> = {
  online: "border-cosmos-emerald/35 bg-cosmos-emerald/10 text-cosmos-emerald",
  degraded: "border-cosmos-amber/35 bg-cosmos-amber/10 text-cosmos-amber",
  offline: "border-cosmos-rose/35 bg-cosmos-rose/10 text-cosmos-rose",
  loading: "border-white/15 bg-white/[0.04] text-slate-300",
  info: "border-cosmos-cyan/35 bg-cosmos-cyan/10 text-cosmos-cyan",
  violet: "border-cosmos-violet/35 bg-cosmos-violet/10 text-cosmos-violet",
};

const DOT_CLASSES: Record<Variant, string> = {
  online: "bg-cosmos-emerald",
  degraded: "bg-cosmos-amber",
  offline: "bg-cosmos-rose",
  loading: "bg-slate-400 animate-pulse",
  info: "bg-cosmos-cyan",
  violet: "bg-cosmos-violet",
};

export function StatusPill({
  variant,
  label,
}: {
  variant: Variant;
  label: string;
}) {
  return (
    <span className={`sci-badge whitespace-nowrap ${VARIANT_CLASSES[variant]}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${DOT_CLASSES[variant]}`} aria-hidden="true" />
      {label}
    </span>
  );
}
