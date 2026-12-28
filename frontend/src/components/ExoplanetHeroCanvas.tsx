"use client";

import dynamic from "next/dynamic";
import React from "react";
import { ExoplanetFallback } from "./ExoplanetFallback";

const ExoplanetScene = dynamic(() => import("./ExoplanetScene"), {
  ssr: false,
  loading: () => <ExoplanetFallback label="Loading 3D exoplanet visual" />,
});

export function ExoplanetHeroCanvas({ className = "" }: { className?: string }) {
  return (
    <div className={`relative h-[260px] w-full sm:h-[380px] lg:h-[470px] ${className}`}>
      <ExoplanetScene />
    </div>
  );
}
