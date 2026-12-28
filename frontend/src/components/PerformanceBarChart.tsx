"use client";

import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

interface ComparisonRow {
  metric: string;
  cnn: number;
  baseline: number;
}

export function PerformanceBarChart({
  data,
  title,
}: {
  data: ComparisonRow[];
  title: string;
}) {
  return (
    <div className="sci-card p-5">
      <h3 className="mb-3 text-sm font-semibold text-slate-100">{title}</h3>
      <div className="h-[260px] w-full" role="img" aria-label={title}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 8, right: 16, left: -8, bottom: 8 }}>
            <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
            <XAxis
              dataKey="metric"
              stroke="#94a3b8"
              tick={{ fill: "#cbd5e1", fontSize: 12 }}
            />
            <YAxis
              domain={[0, 100]}
              stroke="#94a3b8"
              tick={{ fill: "#94a3b8", fontSize: 11 }}
              tickFormatter={(v) => `${v}%`}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#081021",
                border: "1px solid #2a416e",
                borderRadius: "8px",
                fontSize: "12px",
                color: "#e2e8f0",
              }}
              formatter={(value) => [`${Number(value).toFixed(2)}%`, ""]}
            />
            <Legend wrapperStyle={{ fontSize: "12px", color: "#cbd5e1" }} />
            <Bar dataKey="cnn" name="1D CNN (PyTorch)" fill="#38bdf8" radius={[4, 4, 0, 0]} />
            <Bar
              dataKey="baseline"
              name="Logistic Regression Baseline"
              fill="#a78bfa"
              radius={[4, 4, 0, 0]}
            />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
