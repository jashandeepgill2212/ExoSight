import React from "react";
import { ArrowUpRight, Clock, Film } from "lucide-react";
import type { ExplainerVideoItem } from "@/data/showcase_data";

export function ShowcaseMediaCard({ video }: { video: ExplainerVideoItem }) {
  const isVertical = video.id === "vertical";

  return (
    <article className="sci-card flex flex-col overflow-hidden">
      <div className="flex flex-1 items-center justify-center bg-[#040914] p-4 sm:p-5">
        <div
          className={`relative w-full overflow-hidden rounded-xl border border-white/[0.08] ${
            isVertical ? "mx-auto max-w-[260px] aspect-[9/16]" : "aspect-video"
          }`}
        >
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={video.posterSrc}
            alt={video.posterAlt}
            loading="lazy"
            decoding="async"
            className="h-full w-full object-cover"
          />
          <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/80 via-black/35 to-transparent p-3">
            <span className="sci-badge border-cosmos-cyan/40 bg-[#02050c]/80 text-sky-200 backdrop-blur-md">
              <Film className="h-3 w-3" aria-hidden="true" />
              {video.formatLabel}
            </span>
          </div>
        </div>
      </div>

      <div className="space-y-3 border-t border-white/[0.06] p-5">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-base font-semibold text-white">{video.title}</h3>
            <span className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-400">
              <Clock className="h-3 w-3" aria-hidden="true" />
              {video.duration}
            </span>
          </div>
          <p className="font-mono text-[11px] text-cosmos-cyan">{video.resolution}</p>
        </div>

        <p className="text-xs leading-relaxed text-slate-300 sm:text-sm">
          {video.summary}
        </p>

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.06] pt-3">
          {video.youtubeUrl ? (
            <a
              href={video.youtubeUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="sci-btn-primary px-4 py-2 text-xs"
            >
              {isVertical ? "Watch on YouTube Shorts" : "Watch on YouTube"}
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            </a>
          ) : (
            <span className="sci-badge border-amber-400/35 bg-amber-400/10 px-3 py-1.5 text-amber-200">
              External YouTube Link Pending Upload
            </span>
          )}
          <span className="font-mono text-[10.5px] text-slate-400">
            {video.sizeNote}
          </span>
        </div>
      </div>
    </article>
  );
}
