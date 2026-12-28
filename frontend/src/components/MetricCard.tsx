import React from "react";

export function MetricCard({
  label,
  value,
  sublabel,
  accent = "text-slate-50",
  icon,
}: {
  label: string;
  value: string;
  sublabel?: string;
  accent?: string;
  icon?: React.ReactNode;
}) {
  return (
    <div className="sci-card-hover min-w-0 p-3.5 sm:p-5">
      <div className="flex items-start justify-between gap-1.5 sm:gap-2">
        <p className="min-w-0 text-[10px] font-medium uppercase leading-snug tracking-wider text-slate-400 sm:text-[11px]">
          {label}
        </p>
        {icon && (
          <span className="hidden shrink-0 rounded-lg border border-white/[0.06] bg-white/[0.03] p-1.5 text-slate-400 sm:inline-flex">
            {icon}
          </span>
        )}
      </div>
      <p
        className={`mt-2 break-words font-mono text-[15px] font-semibold tabular-nums leading-tight tracking-tight sm:mt-3 sm:text-2xl ${accent}`}
      >
        {value}
      </p>
      {sublabel && (
        <p className="mt-1.5 text-[11px] leading-snug text-slate-400 sm:text-xs sm:leading-relaxed">
          {sublabel}
        </p>
      )}
    </div>
  );
}
