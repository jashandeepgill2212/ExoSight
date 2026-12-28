"use client";

import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

interface ArchiveClassRow {
  label: string;
  count: number;
  color: string;
  share: number;
}

interface SplitRow {
  split: string;
  confirmed: number;
  falsePositive: number;
}

export function OverviewCharts({
  archiveData,
  splitData,
}: {
  archiveData: ArchiveClassRow[];
  splitData: SplitRow[];
}) {
  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
      <div className="sci-card p-5 sm:p-6">
        <div className="mb-4">
          <h3 className="text-sm font-semibold text-slate-100">
            NASA KOI Cumulative Archive Distribution (N = 9,564)
          </h3>
          <p className="mt-0.5 text-xs text-slate-400">
            Actual disposition counts from <code className="font-mono">koi_catalog.csv</code>.
            CANDIDATE entries are excluded from binary model training.
          </p>
        </div>
        <div className="h-[280px] w-full" role="img" aria-label="Bar chart of NASA KOI archive class distribution">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={archiveData} margin={{ top: 10, right: 16, left: -4, bottom: 8 }}>
              <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
              <XAxis
                dataKey="label"
                stroke="#94a3b8"
                tick={{ fill: "#cbd5e1", fontSize: 11.5 }}
              />
              <YAxis
                stroke="#94a3b8"
                tick={{ fill: "#94a3b8", fontSize: 11 }}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#070d1a",
                  border: "1px solid rgba(255,255,255,0.14)",
                  borderRadius: "10px",
                  fontSize: "12px",
                  color: "#e2e8f0",
                }}
                formatter={(value, _name, item) => [
                  `${Number(value).toLocaleString()} KOIs (${item.payload.share}%)`,
                  "Count",
                ]}
              />
              <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                {archiveData.map((entry) => (
                  <Cell key={entry.label} fill={entry.color} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="sci-card p-5 sm:p-6">
        <div className="mb-4">
          <h3 className="text-sm font-semibold text-slate-100">
            Target-Grouped Pilot Split (Windows by Class)
          </h3>
          <p className="mt-0.5 text-xs text-slate-400">
            2,175 extracted gap-free transit windows across 99 unique Kepler targets
            (zero star overlap across splits).
          </p>
        </div>
        <div className="h-[280px] w-full" role="img" aria-label="Bar chart of extracted transit windows by split and NASA label">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={splitData} margin={{ top: 10, right: 16, left: -4, bottom: 8 }}>
              <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
              <XAxis
                dataKey="split"
                stroke="#94a3b8"
                tick={{ fill: "#cbd5e1", fontSize: 11.5 }}
              />
              <YAxis
                stroke="#94a3b8"
                tick={{ fill: "#94a3b8", fontSize: 11 }}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#070d1a",
                  border: "1px solid rgba(255,255,255,0.14)",
                  borderRadius: "10px",
                  fontSize: "12px",
                  color: "#e2e8f0",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "12px", color: "#cbd5e1" }} />
              <Bar
                dataKey="confirmed"
                name="CONFIRMED (1)"
                fill="#34d399"
                radius={[4, 4, 0, 0]}
              />
              <Bar
                dataKey="falsePositive"
                name="FALSE POSITIVE (0)"
                fill="#fb7185"
                radius={[4, 4, 0, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
