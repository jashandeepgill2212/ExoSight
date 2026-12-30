import React from "react";
import type { Metadata } from "next";
import { AlertTriangle } from "lucide-react";
import artifacts from "@/data/project_artifacts.json";
import { ChartFigure } from "@/components/ChartFigure";
import { PerformanceBarChart } from "@/components/PerformanceBarChart";

export const metadata: Metadata = {
  alternates: {
    canonical: "https://exo-sight-mu.vercel.app/performance",
  },
};

function pct(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${(v * 100).toFixed(2)}%`;
}

export default function PerformancePage() {
  const ev = artifacts.evaluation;
  const cw = ev.window_level_test_metrics;
  const ct = ev.target_level_test_metrics_mean;
  const bw = ev.baseline_comparison.test_window_metrics;
  const bt = ev.baseline_comparison.test_target_metrics;
  const ciWin = ev.cluster_bootstrap_95_ci.window_level;
  const ciTgt = ev.cluster_bootstrap_95_ci.target_level;

  const windowChartData = [
    { metric: "Accuracy", cnn: cw.accuracy * 100, baseline: bw.accuracy * 100 },
    { metric: "Precision", cnn: cw.precision * 100, baseline: bw.precision * 100 },
    { metric: "Recall", cnn: cw.recall * 100, baseline: bw.recall * 100 },
    { metric: "F1", cnn: cw.f1 * 100, baseline: bw.f1 * 100 },
    { metric: "ROC-AUC", cnn: (cw.roc_auc ?? 0) * 100, baseline: (bw.roc_auc ?? 0) * 100 },
  ];

  const targetChartData = [
    { metric: "Accuracy", cnn: ct.accuracy * 100, baseline: bt.accuracy * 100 },
    { metric: "Precision", cnn: ct.precision * 100, baseline: bt.precision * 100 },
    { metric: "Recall", cnn: ct.recall * 100, baseline: bt.recall * 100 },
    { metric: "F1", cnn: ct.f1 * 100, baseline: bt.f1 * 100 },
    { metric: "ROC-AUC", cnn: (ct.roc_auc ?? 0) * 100, baseline: (bt.roc_auc ?? 0) * 100 },
  ];

  return (
    <div className="relative space-y-10">
      <div
        aria-hidden="true"
        className="planet-horizon-accent pointer-events-none absolute -left-28 -top-12 -z-10 h-96 w-96 rounded-full blur-2xl"
      />

      <header className="space-y-3">
        <p className="font-mono text-xs font-semibold uppercase tracking-[0.2em] text-cosmos-cyan">
          Mission-Control Evaluation Telemetry
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
          Model Performance &amp; Baseline Analytics
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-slate-300">
          Metrics and curves generated directly from{" "}
          <code className="font-mono text-xs text-slate-200">
            ml/evaluation/evaluation_report.json
          </code>{" "}
          at fixed decision threshold{" "}
          <code className="font-mono text-cosmos-cyan">{ev.threshold.toFixed(2)}</code> (not tuned
          on test labels). Best checkpoint epoch:{" "}
          <code className="font-mono text-cosmos-cyan">{ev.best_epoch}</code>.
        </p>
      </header>

      {/* Mission-Control KPI Strip */}
      <section className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        {[
          { label: "CNN Win Acc", value: pct(cw.accuracy), color: "text-cosmos-cyan" },
          { label: "CNN Win F1", value: pct(cw.f1), color: "text-cosmos-cyan" },
          { label: "CNN Win AUC", value: pct(cw.roc_auc), color: "text-cosmos-cyan" },
          { label: "CNN Target Acc", value: pct(ct.accuracy), color: "text-cosmos-emerald" },
          { label: "CNN Target F1", value: pct(ct.f1), color: "text-cosmos-emerald" },
          { label: "CNN Target AUC", value: pct(ct.roc_auc), color: "text-cosmos-emerald" },
        ].map((kpi) => (
          <div key={kpi.label} className="sci-card p-4 text-center">
            <p className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
              {kpi.label}
            </p>
            <p className={`mt-1.5 font-mono text-xl font-bold tabular-nums ${kpi.color}`}>
              {kpi.value}
            </p>
          </div>
        ))}
      </section>

      {/* Prominent 15-star limitation */}
      <div
        role="note"
        className="flex items-start gap-3 rounded-2xl border border-cosmos-amber/35 bg-cosmos-amber/[0.08] p-5 text-sm text-amber-100 backdrop-blur-md"
      >
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-cosmos-amber" aria-hidden="true" />
        <div className="space-y-1">
          <p className="font-semibold text-amber-200">
            Independent Test Sample Limitation (n = 15 Kepler Stars)
          </p>
          <p className="text-xs leading-relaxed text-amber-100/90 sm:text-sm">
            The held-out test set contains only <strong>15 independent stars</strong> (7 CONFIRMED,
            8 FALSE POSITIVE; 353 correlated transit windows). Cluster-bootstrap 95% confidence
            intervals are wide (target-level accuracy{" "}
            <code className="font-mono">
              [{pct(ciTgt.accuracy.ci_95[0])}, {pct(ciTgt.accuracy.ci_95[1])}]
            </code>
            , ROC-AUC{" "}
            <code className="font-mono">
              [{pct(ciTgt.roc_auc.ci_95[0])}, {pct(ciTgt.roc_auc.ci_95[1])}]
            </code>
            ). Interpret these results as an honest pilot benchmark, not definitive performance.
          </p>
        </div>
      </div>

      {/* Interactive Recharts Comparison */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <PerformanceBarChart
          data={windowChartData}
          title="Window-Level Metrics (n = 353 windows, correlated within 15 stars)"
        />
        <PerformanceBarChart
          data={targetChartData}
          title="Target-Level Metrics (n = 15 independent stars, mean probability)"
        />
      </div>

      {/* Exact Metrics Table */}
      <section className="sci-card space-y-4 p-6">
        <h2 className="text-base font-semibold text-white">
          1D CNN vs. Logistic Regression Baseline
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-white/[0.08] text-slate-400">
                <th className="py-2.5 pr-4 font-medium">Model &amp; Level</th>
                <th className="py-2.5 px-2 font-medium">n</th>
                <th className="py-2.5 px-2 font-medium">Accuracy</th>
                <th className="py-2.5 px-2 font-medium">Precision</th>
                <th className="py-2.5 px-2 font-medium">Recall</th>
                <th className="py-2.5 px-2 font-medium">F1-Score</th>
                <th className="py-2.5 px-2 font-medium">Specificity</th>
                <th className="py-2.5 px-2 font-medium">ROC-AUC</th>
                <th className="py-2.5 pl-2 font-medium">PR-AUC</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums text-slate-200">
              <tr className="border-b border-white/[0.05] bg-white/[0.02]">
                <td className="py-3 pr-4 font-sans font-medium text-cosmos-cyan">1D CNN — Window</td>
                <td className="py-3 px-2">{cw.n_samples}</td>
                <td className="py-3 px-2">{pct(cw.accuracy)}</td>
                <td className="py-3 px-2">{pct(cw.precision)}</td>
                <td className="py-3 px-2">{pct(cw.recall)}</td>
                <td className="py-3 px-2">{pct(cw.f1)}</td>
                <td className="py-3 px-2">{pct(cw.specificity)}</td>
                <td className="py-3 px-2">{pct(cw.roc_auc)}</td>
                <td className="py-3 pl-2">{pct(cw.pr_auc)}</td>
              </tr>
              <tr className="border-b border-white/[0.05]">
                <td className="py-3 pr-4 font-sans text-slate-300">LogReg Baseline — Window</td>
                <td className="py-3 px-2">{bw.n_samples}</td>
                <td className="py-3 px-2">{pct(bw.accuracy)}</td>
                <td className="py-3 px-2">{pct(bw.precision)}</td>
                <td className="py-3 px-2">{pct(bw.recall)}</td>
                <td className="py-3 px-2">{pct(bw.f1)}</td>
                <td className="py-3 px-2">{pct(bw.specificity)}</td>
                <td className="py-3 px-2">{pct(bw.roc_auc)}</td>
                <td className="py-3 pl-2">{pct(bw.pr_auc)}</td>
              </tr>
              <tr className="border-b border-white/[0.05] bg-white/[0.02]">
                <td className="py-3 pr-4 font-sans font-medium text-cosmos-emerald">1D CNN — Target (mean)</td>
                <td className="py-3 px-2">{ct.n_samples}</td>
                <td className="py-3 px-2">{pct(ct.accuracy)}</td>
                <td className="py-3 px-2">{pct(ct.precision)}</td>
                <td className="py-3 px-2">{pct(ct.recall)}</td>
                <td className="py-3 px-2">{pct(ct.f1)}</td>
                <td className="py-3 px-2">{pct(ct.specificity)}</td>
                <td className="py-3 px-2">{pct(ct.roc_auc)}</td>
                <td className="py-3 pl-2">{pct(ct.pr_auc)}</td>
              </tr>
              <tr>
                <td className="py-3 pr-4 font-sans text-slate-300">LogReg Baseline — Target</td>
                <td className="py-3 px-2">{bt.n_samples}</td>
                <td className="py-3 px-2">{pct(bt.accuracy)}</td>
                <td className="py-3 px-2">{pct(bt.precision)}</td>
                <td className="py-3 px-2">{pct(bt.recall)}</td>
                <td className="py-3 px-2">{pct(bt.f1)}</td>
                <td className="py-3 px-2">{pct(bt.specificity)}</td>
                <td className="py-3 px-2">{pct(bt.roc_auc)}</td>
                <td className="py-3 pl-2">{pct(bt.pr_auc)}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="text-xs leading-relaxed text-slate-400">
          Window-level 95% cluster-bootstrap CIs (B = 2,000, resampled by{" "}
          <code className="font-mono">kepid</code>): Accuracy [{pct(ciWin.accuracy.ci_95[0])},{" "}
          {pct(ciWin.accuracy.ci_95[1])}] · F1 [{pct(ciWin.f1.ci_95[0])},{" "}
          {pct(ciWin.f1.ci_95[1])}] · ROC-AUC [{pct(ciWin.roc_auc.ci_95[0])},{" "}
          {pct(ciWin.roc_auc.ci_95[1])}].
        </p>
      </section>

      {/* Diagnostic Plots */}
      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-white">Evaluation Diagnostic Plots</h2>
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          <ChartFigure
            src="/charts/model_training/confusion_matrix_window.png"
            alt="Window-level confusion matrix for 353 test windows"
            title="Confusion Matrix — Window Level"
            caption="353 test windows at fixed threshold 0.50: TN=109, FP=69, FN=37, TP=138."
          />
          <ChartFigure
            src="/charts/model_training/confusion_matrix_target.png"
            alt="Target-level confusion matrix for 15 independent test stars"
            title="Confusion Matrix — Target Level (Mean Prob)"
            caption="15 independent test stars aggregated by mean probability: TN=5, FP=3, FN=1, TP=6."
          />
          <ChartFigure
            src="/charts/model_training/roc_curve.png"
            alt="ROC curves comparing 1D CNN and Logistic Regression baseline"
            title="ROC Curves (CNN vs. Baseline)"
            caption="Held-out test ROC curves at both window and target aggregation levels."
          />
          <ChartFigure
            src="/charts/model_training/precision_recall_curve.png"
            alt="Precision-recall curves comparing 1D CNN and Logistic Regression baseline"
            title="Precision–Recall Curves (CNN vs. Baseline)"
            caption="Held-out test PR curves with no-skill positive-rate baseline."
          />
        </div>
      </section>

      {/* Training History */}
      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-white">Training &amp; Validation History</h2>
        <ChartFigure
          src="/charts/model_training/training_overview.png"
          alt="Combined training and validation loss, accuracy, and F1 curves across 71 epochs"
          title="Training Overview (71 Epochs · Best Epoch 56)"
          caption="Checkpoint selected strictly on minimum validation BCE loss (0.4155 at epoch 56). Early stopping triggered at epoch 71."
        />
        <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
          <ChartFigure
            src="/charts/model_training/loss_curve.png"
            alt="Training and validation BCE loss curve"
            title="Loss Curve (BCE)"
            caption="Train vs. validation binary cross-entropy loss."
          />
          <ChartFigure
            src="/charts/model_training/accuracy_curve.png"
            alt="Training and validation accuracy curve"
            title="Accuracy Curve"
            caption="Train vs. validation accuracy per epoch."
          />
          <ChartFigure
            src="/charts/model_training/f1_curve.png"
            alt="Training and validation F1-score curve"
            title="F1-Score Curve"
            caption="Train vs. validation F1-score per epoch."
          />
        </div>
      </section>

      {/* Per-Star Test Table */}
      <section className="sci-card space-y-3 p-6">
        <h2 className="text-base font-semibold text-white">
          Per-Star Test Predictions (15 Independent Kepler Targets)
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-white/[0.08] text-slate-400">
                <th className="py-2.5 pr-3 font-medium">Kepler ID</th>
                <th className="py-2.5 px-2 font-medium">KOI Name</th>
                <th className="py-2.5 px-2 font-medium">NASA KOI Label</th>
                <th className="py-2.5 px-2 font-medium">Windows</th>
                <th className="py-2.5 px-2 font-medium">Mean Prob</th>
                <th className="py-2.5 px-2 font-medium">Median Prob</th>
                <th className="py-2.5 pl-2 font-medium">Outcome (mean)</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums text-slate-200">
              {ev.target_level_predictions.map((row) => (
                <tr key={row.kepid} className="border-b border-white/[0.04] last:border-0">
                  <td className="py-2.5 pr-3">{row.kepid}</td>
                  <td className="py-2.5 px-2">{row.kepoi_name}</td>
                  <td className="py-2.5 px-2 font-sans">
                    <span
                      className={
                        row.koi_disposition === "CONFIRMED"
                          ? "text-cosmos-emerald"
                          : "text-cosmos-rose"
                      }
                    >
                      {row.koi_disposition}
                    </span>
                  </td>
                  <td className="py-2.5 px-2">{row.n_windows}</td>
                  <td className="py-2.5 px-2">{row.mean_prob.toFixed(4)}</td>
                  <td className="py-2.5 px-2">{row.median_prob.toFixed(4)}</td>
                  <td className="py-2.5 pl-2 font-sans">
                    {row.correct_mean ? (
                      <span className="text-cosmos-emerald">Correct</span>
                    ) : (
                      <span className="text-cosmos-amber">Misclassified</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
