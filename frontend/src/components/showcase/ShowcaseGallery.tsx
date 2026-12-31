"use client";

import React, { useCallback, useEffect, useId, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { ChevronLeft, ChevronRight, ExternalLink, Maximize2, X } from "lucide-react";
import type { GalleryItem } from "@/data/showcase_data";

export function ShowcaseGallery({ items }: { items: GalleryItem[] }) {
  const [activeIndex, setActiveIndex] = useState<number | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const titleId = useId();
  const captionId = useId();

  const activeItem = activeIndex !== null ? items[activeIndex] : null;

  const openLightbox = useCallback(
    (index: number, trigger: HTMLButtonElement) => {
      triggerRef.current = trigger;
      setActiveIndex(index);
    },
    []
  );

  const closeLightbox = useCallback(() => {
    setActiveIndex(null);
  }, []);

  const showPrev = useCallback(() => {
    setActiveIndex((prev) =>
      prev === null ? null : (prev - 1 + items.length) % items.length
    );
  }, [items.length]);

  const showNext = useCallback(() => {
    setActiveIndex((prev) => (prev === null ? null : (prev + 1) % items.length));
  }, [items.length]);

  const isOpen = activeIndex !== null;

  useEffect(() => {
    if (!isOpen) return;

    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    const focusTimer = window.setTimeout(() => {
      closeBtnRef.current?.focus();
    }, 0);

    return () => {
      window.clearTimeout(focusTimer);
      document.body.style.overflow = prevOverflow;
      triggerRef.current?.focus();
    };
  }, [isOpen]);

  useEffect(() => {
    if (!isOpen) return;

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        closeLightbox();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        showPrev();
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        showNext();
      } else if (e.key === "Tab" && dialogRef.current) {
        const focusable = Array.from(
          dialogRef.current.querySelectorAll<HTMLElement>(
            'button:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])'
          )
        );
        if (focusable.length === 0) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (e.shiftKey) {
          if (
            document.activeElement === first ||
            !dialogRef.current.contains(document.activeElement)
          ) {
            e.preventDefault();
            last.focus();
          }
        } else if (
          document.activeElement === last ||
          !dialogRef.current.contains(document.activeElement)
        ) {
          e.preventDefault();
          first.focus();
        }
      }
    };

    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [isOpen, closeLightbox, showPrev, showNext]);

  const groups: Array<{
    key: GalleryItem["category"];
    heading: string;
    subtitle: string;
    colsClass: string;
  }> = [
    {
      key: "Live Application",
      heading: "Live Application Captures",
      subtitle: "Authentic 1440 × 900 screenshots from the deployed ExoSight platform.",
      colsClass: "grid-cols-1 md:grid-cols-2",
    },
    {
      key: "Kepler Light Curves",
      heading: "Authentic Kepler DR25 Light Curves",
      subtitle: "Genuine preprocessing and transit-window plots bundled with the project.",
      colsClass: "grid-cols-1 md:grid-cols-2",
    },
    {
      key: "Model Evaluation",
      heading: "Evaluation Diagnostic Plot",
      subtitle: "Frozen V1 pilot ROC curve compared against the Logistic Regression baseline.",
      colsClass: "grid-cols-1 max-w-3xl",
    },
  ];

  return (
    <>
      <div className="space-y-8">
        {groups.map((grp) => {
          const subset = items
            .map((item, globalIndex) => ({ item, globalIndex }))
            .filter(({ item }) => item.category === grp.key);
          if (subset.length === 0) return null;
          return (
            <div key={grp.key} className="space-y-3.5">
              <div className="space-y-0.5">
                <h3 className="text-base font-semibold text-white">{grp.heading}</h3>
                <p className="text-xs text-slate-400 sm:text-sm">{grp.subtitle}</p>
              </div>
              <div className={`grid gap-4 ${grp.colsClass}`}>
                {subset.map(({ item, globalIndex }) => (
                  <figure
                    key={item.id}
                    className="sci-card-hover flex flex-col overflow-hidden"
                  >
                    <div className="bg-[#050b18] p-2 sm:p-3">
                      <button
                        type="button"
                        onClick={(e) => openLightbox(globalIndex, e.currentTarget)}
                        aria-label={`Open image viewer: ${item.title}`}
                        className="group relative block w-full cursor-zoom-in overflow-hidden rounded-lg text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan"
                      >
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                          src={item.src}
                          alt={item.alt}
                          loading="lazy"
                          decoding="async"
                          className="block h-auto w-full rounded-lg object-contain transition duration-300 group-hover:scale-[1.01] motion-reduce:transition-none"
                        />
                        <span
                          aria-hidden="true"
                          className="pointer-events-none absolute right-2.5 top-2.5 inline-flex h-8 w-8 items-center justify-center rounded-lg border border-white/15 bg-[#02050c]/75 text-slate-200 opacity-0 backdrop-blur-md transition group-hover:opacity-100 group-focus-visible:opacity-100"
                        >
                          <Maximize2 className="h-4 w-4" />
                        </span>
                      </button>
                    </div>
                    <figcaption className="flex flex-1 flex-col gap-1 border-t border-white/[0.06] px-4 py-3 sm:px-5">
                      <span className="text-sm font-semibold text-slate-100">
                        {item.title}
                      </span>
                      <span className="text-xs leading-relaxed text-slate-300">
                        {item.caption}
                      </span>
                    </figcaption>
                  </figure>
                ))}
              </div>
            </div>
          );
        })}
      </div>

      {activeItem !== null && activeIndex !== null && typeof document !== "undefined"
        ? createPortal(
            <div
              className="fixed inset-0 z-50 flex items-center justify-center bg-[#02050c]/90 p-3 backdrop-blur-md sm:p-6"
              onClick={closeLightbox}
            >
              <div
                ref={dialogRef}
                role="dialog"
                aria-modal="true"
                aria-labelledby={titleId}
                aria-describedby={captionId}
                onClick={(e) => e.stopPropagation()}
                className="flex max-h-[92vh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-white/[0.14] bg-[#060d1d] shadow-[0_24px_80px_rgba(0,0,0,0.8)]"
              >
                {/* Dialog Header */}
                <div className="flex items-start justify-between gap-3 border-b border-white/[0.08] px-4 py-3 sm:px-5">
                  <div className="min-w-0 space-y-0.5">
                    <p className="font-mono text-[10.5px] font-semibold uppercase tracking-wider text-cosmos-cyan">
                      {activeItem.category} · {activeIndex + 1} / {items.length}
                    </p>
                    <h3
                      id={titleId}
                      className="truncate text-sm font-semibold text-white sm:text-base"
                    >
                      {activeItem.title}
                    </h3>
                  </div>
                  <div className="flex shrink-0 items-center gap-2">
                    <a
                      href={activeItem.src}
                      target="_blank"
                      rel="noopener noreferrer"
                      aria-label={`Open ${activeItem.title} in new tab`}
                      className="inline-flex h-9 w-9 items-center justify-center rounded-xl border border-white/[0.12] bg-white/[0.04] text-slate-300 transition hover:border-cosmos-cyan/45 hover:bg-white/[0.08] hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan"
                    >
                      <ExternalLink className="h-4 w-4" aria-hidden="true" />
                    </a>
                    <button
                      ref={closeBtnRef}
                      type="button"
                      onClick={closeLightbox}
                      aria-label="Close image viewer"
                      className="inline-flex h-9 w-9 items-center justify-center rounded-xl border border-white/[0.12] bg-white/[0.04] text-slate-200 transition hover:border-cosmos-cyan/45 hover:bg-white/[0.08] hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan"
                    >
                      <X className="h-5 w-5" aria-hidden="true" />
                    </button>
                  </div>
                </div>

                {/* Image Viewport */}
                <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-auto bg-[#030711] p-3 sm:p-5">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={activeItem.src}
                    alt={activeItem.alt}
                    className="max-h-[64vh] w-auto max-w-full rounded-lg object-contain sm:max-h-[70vh]"
                  />
                </div>

                {/* Dialog Footer with Caption & Controls */}
                <div className="flex flex-col gap-3 border-t border-white/[0.08] px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:px-5">
                  <p
                    id={captionId}
                    className="text-xs leading-relaxed text-slate-300 sm:text-sm"
                  >
                    {activeItem.caption}
                  </p>
                  <div className="flex shrink-0 items-center justify-end gap-2">
                    <button
                      type="button"
                      onClick={showPrev}
                      aria-label="Previous image"
                      className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.05] px-3.5 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cosmos-cyan/45 hover:bg-white/[0.1] hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan"
                    >
                      <ChevronLeft className="h-4 w-4" aria-hidden="true" />
                      <span>Previous</span>
                    </button>
                    <button
                      type="button"
                      onClick={showNext}
                      aria-label="Next image"
                      className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.05] px-3.5 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cosmos-cyan/45 hover:bg-white/[0.1] hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan"
                    >
                      <span>Next</span>
                      <ChevronRight className="h-4 w-4" aria-hidden="true" />
                    </button>
                  </div>
                </div>
              </div>
            </div>,
            document.body
          )
        : null}
    </>
  );
}
