import React from "react";

export function ChartFigure({
  src,
  alt,
  title,
  caption,
}: {
  src: string;
  alt: string;
  title: string;
  caption: string;
}) {
  return (
    <figure className="sci-card min-w-0 overflow-hidden">
      <div className="border-b border-white/[0.06] px-4 py-3 sm:px-5 sm:py-3.5">
        <h3 className="text-[13px] font-semibold leading-snug text-slate-100 sm:text-sm">
          {title}
        </h3>
      </div>
      <div className="bg-[#0b1120] p-1.5 sm:p-3.5">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={src}
          alt={alt}
          className="block h-auto w-full max-w-full rounded-md object-contain"
          loading="lazy"
        />
      </div>
      <figcaption className="border-t border-white/[0.06] px-4 py-2.5 text-[11.5px] leading-relaxed text-slate-400 sm:px-5 sm:py-3 sm:text-xs">
        {caption}
      </figcaption>
    </figure>
  );
}
