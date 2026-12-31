import React from "react";

export function ShowcaseSectionHeader({
  eyebrow,
  title,
  description,
  id,
  accentClass = "text-cosmos-cyan",
}: {
  eyebrow: string;
  title: string;
  description?: string;
  id?: string;
  accentClass?: string;
}) {
  return (
    <div className="space-y-2">
      <p
        className={`font-mono text-[11px] font-semibold uppercase tracking-[0.2em] ${accentClass}`}
      >
        {eyebrow}
      </p>
      <h2
        id={id}
        className="text-2xl font-bold tracking-tight text-white sm:text-3xl"
      >
        {title}
      </h2>
      {description ? (
        <p className="max-w-3xl text-sm leading-relaxed text-slate-300 sm:text-base">
          {description}
        </p>
      ) : null}
    </div>
  );
}
