"use client";

import React, { useMemo } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { TransitWindowMatrix } from "@/lib/types";

interface LightCurvePoint {
  bin: number;
  relativePos: number;
  ch0: number;
  ch1: number;
}

export function LightCurveChart({
  windowData,
  title = "Submitted Preprocessed Transit Window (2 × 101)",
}: {
  windowData: TransitWindowMatrix;
  title?: string;
}) {
  const data = useMemo<LightCurvePoint[]>(() => {
    const [ch0, ch1] = windowData;
    const len = ch0.length;
    return ch0.map((v, i) => ({
      bin: i,
      relativePos: Number((((i - (len - 1) / 2) / ((len - 1) / 2))).toFixed(3)),
      ch0: Number(v.toFixed(6)),
      ch1: Number(ch1[i].toFixed(6)),
    }));
  }, [windowData]);

  return (
    <div className="sci-card p-5">
      <div className="mb-4 flex flex-col gap-1 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h3 className="text-base font-semibold text-slate-100">{title}</h3>
          <p className="text-xs text-slate-400">
            Normalized transit-centered window (bin 50 = relative position 0.0, predicted transit midpoint).
            This is <strong className="text-slate-300">not</strong> a complete raw Kepler light curve.
          </p>
        </div>
        <span className="font-mono text-[11px] text-cosmos-cyan">
          101 time bins · 2 channels
        </span>
      </div>

      <div className="h-[340px] w-full" role="img" aria-label="Interactive two-channel normalized transit window line chart">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
            <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
            <XAxis
              dataKey="relativePos"
              stroke="#94a3b8"
              tick={{ fill: "#94a3b8", fontSize: 11 }}
              label={{
                value: "Relative Window Position (0 = predicted transit midpoint)",
                position: "insideBottom",
                offset: -12,
                fill: "#cbd5e1",
                fontSize: 12,
              }}
            />
            <YAxis
              stroke="#94a3b8"
              tick={{ fill: "#94a3b8", fontSize: 11 }}
              label={{
                value: "Normalized Flux Value",
                angle: -90,
                position: "insideLeft",
                offset: 12,
                fill: "#cbd5e1",
                fontSize: 12,
              }}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#081021",
                border: "1px solid #2a416e",
                borderRadius: "8px",
                fontSize: "12px",
                color: "#e2e8f0",
              }}
              labelFormatter={(label) => `Relative pos: ${label}`}
            />
            <Legend
              verticalAlign="top"
              height={32}
              wrapperStyle={{ fontSize: "12px", color: "#cbd5e1" }}
            />
            <ReferenceLine y={0} stroke="#64748b" strokeDasharray="4 4" />
            <ReferenceLine x={0} stroke="#fbbf24" strokeDasharray="3 3" label={{ value: "Midpoint", fill: "#fbbf24", fontSize: 10, position: "insideTopRight" }} />
            <Line
              type="monotone"
              dataKey="ch0"
              name="Ch0: Shape-Normalized Flux"
              stroke="#38bdf8"
              strokeWidth={2}
              dot={false}
              activeDot={{ r: 4, fill: "#38bdf8" }}
            />
            <Line
              type="monotone"
              dataKey="ch1"
              name="Ch1: Signed Log Relative Flux"
              stroke="#a78bfa"
              strokeWidth={2}
              dot={false}
              activeDot={{ r: 4, fill: "#a78bfa" }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
