"use client";

import React, { useEffect, useRef } from "react";

interface Star {
  x: number;
  y: number;
  r: number;
  baseAlpha: number;
  speed: number;
  phase: number;
  tint: string;
}

/**
 * Ultra-lightweight 2D Canvas starfield twinkling subtly behind page content.
 * Automatically pauses when tab is hidden and renders static dots under reduced motion.
 */
export function SpaceBackground() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const tints = ["226,232,240", "186,230,253", "196,181,253", "254,243,199"];
    let stars: Star[] = [];
    let w = 0;
    let h = 0;

    const seedStars = () => {
      w = window.innerWidth;
      h = window.innerHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const count = w < 768 ? 55 : 115;
      stars = Array.from({ length: count }, (_, i) => ({
        x: Math.random() * w,
        y: Math.random() * h,
        r: 0.45 + Math.random() * 1.15,
        baseAlpha: 0.18 + Math.random() * 0.48,
        speed: 0.3 + Math.random() * 0.85,
        phase: Math.random() * Math.PI * 2,
        tint: tints[i % tints.length],
      }));
    };

    const draw = (tSec: number) => {
      ctx.clearRect(0, 0, w, h);
      for (const s of stars) {
        const twinkle = reducedMotion ? 1 : 0.65 + 0.35 * Math.sin(tSec * s.speed + s.phase);
        const alpha = s.baseAlpha * twinkle;
        ctx.fillStyle = `rgba(${s.tint}, ${alpha.toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    seedStars();
    draw(0);

    let rafId = 0;
    let visible = document.visibilityState === "visible";
    const start = performance.now();

    const loop = (now: number) => {
      if (reducedMotion || !visible) {
        rafId = 0;
        return;
      }
      draw((now - start) / 1000);
      rafId = window.requestAnimationFrame(loop);
    };

    const onVisibility = () => {
      visible = document.visibilityState === "visible";
      if (visible && !reducedMotion && rafId === 0) {
        rafId = window.requestAnimationFrame(loop);
      }
    };

    window.addEventListener("resize", seedStars);
    document.addEventListener("visibilitychange", onVisibility);

    if (!reducedMotion) {
      rafId = window.requestAnimationFrame(loop);
    }

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      window.removeEventListener("resize", seedStars);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0 h-full w-full opacity-90"
    />
  );
}
