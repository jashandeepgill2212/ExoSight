"""Generate exploratory visualizations from the authentic NASA KOI catalogue.

Charts saved under docs/dataset_analysis/:
1. class_distribution.png        - KOI disposition counts and percentages
2. orbital_period_distribution.png - Orbital period distribution (log scale, days)
3. transit_depth_distribution.png  - Transit depth distribution (log scale, ppm)
4. transit_duration_distribution.png - Transit duration distribution (hours)

All plots use only real data from data/raw/koi_catalog.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "docs" / "dataset_analysis"

CLASS_ORDER = ["CONFIRMED", "CANDIDATE", "FALSE POSITIVE"]
CLASS_COLORS = {
    "CONFIRMED": "#22c55e",       # green
    "CANDIDATE": "#38bdf8",       # sky blue
    "FALSE POSITIVE": "#f43f5e",  # rose red
}


def apply_space_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0b1120",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "axes.titlecolor": "#f8fafc",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "text.color": "#e2e8f0",
            "grid.color": "#1e293b",
            "grid.linewidth": 0.8,
            "legend.facecolor": "#0f172a",
            "legend.edgecolor": "#334155",
            "font.size": 10,
        }
    )


def plot_class_distribution(df: pd.DataFrame, out_path: Path) -> None:
    counts = df["koi_disposition"].value_counts()
    labels = [c for c in CLASS_ORDER if c in counts.index] + [
        str(c) for c in counts.index if c not in CLASS_ORDER
    ]
    values = [int(counts[c]) for c in labels]
    colors = [CLASS_COLORS.get(c, "#94a3b8") for c in labels]
    total = len(df)

    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=160)
    bars = ax.bar(labels, values, color=colors, width=0.58, edgecolor="#0f172a", linewidth=1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)
    ax.set_title(
        f"NASA Kepler KOI Catalogue — Class Distribution (N = {total:,})",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Number of KOIs")
    ax.set_xlabel("KOI Disposition (NASA Exoplanet Archive)")
    ax.set_ylim(0, max(values) * 1.18)

    for bar, val in zip(bars, values):
        pct = (val / total) * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(values) * 0.02,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.text(
        0.5,
        0.01,
        "Source: NASA Exoplanet Archive Cumulative KOI Table (authentic records only)",
        ha="center",
        fontsize=8,
        color="#94a3b8",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_log_feature_distribution(
    df: pd.DataFrame,
    column: str,
    title: str,
    xlabel: str,
    out_path: Path,
    bins_count: int = 50,
    clip_upper_quantile: float | None = None,
) -> None:
    numeric = pd.to_numeric(df[column], errors="coerce")
    valid_df = df.loc[np.isfinite(numeric) & (numeric > 0)].copy()
    valid_df[column] = numeric.loc[valid_df.index]

    n_valid = len(valid_df)
    n_excluded = len(df) - n_valid
    values = valid_df[column].to_numpy()

    if clip_upper_quantile is not None:
        hi = float(np.quantile(values, clip_upper_quantile))
        lo = float(values.min())
        plot_note = f"Log scale; x-axis covers min to {clip_upper_quantile * 100:.1f}th percentile ({hi:,.1f})"
        bins = np.logspace(np.log10(lo), np.log10(hi), bins_count)
    else:
        lo = float(values.min())
        hi = float(values.max())
        plot_note = "Log scale across full positive range"
        bins = np.logspace(np.log10(lo), np.log10(hi), bins_count)

    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=160)
    for cls in CLASS_ORDER:
        sub = valid_df.loc[valid_df["koi_disposition"] == cls, column]
        if len(sub) == 0:
            continue
        ax.hist(
            sub,
            bins=bins,
            alpha=0.32,
            label=f"{cls} (n={len(sub):,})",
            color=CLASS_COLORS[cls],
            edgecolor="none",
        )
        ax.hist(
            sub,
            bins=bins,
            histtype="step",
            linewidth=1.6,
            color=CLASS_COLORS[cls],
        )

    ax.set_xscale("log")
    ax.grid(True, which="major", linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of KOIs")
    ax.legend(title="KOI Disposition", frameon=True)

    fig.text(
        0.5,
        0.01,
        f"Source: NASA KOI Table | Valid positive: {n_valid:,} | Excluded missing/invalid: {n_excluded:,} | {plot_note}",
        ha="center",
        fontsize=8,
        color="#94a3b8",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_transit_duration_distribution(df: pd.DataFrame, out_path: Path) -> None:
    numeric = pd.to_numeric(df["koi_duration"], errors="coerce")
    valid_df = df.loc[np.isfinite(numeric) & (numeric > 0)].copy()
    valid_df["koi_duration"] = numeric.loc[valid_df.index]

    n_valid = len(valid_df)
    n_excluded = len(df) - n_valid
    p99 = float(valid_df["koi_duration"].quantile(0.99))
    bins = np.linspace(0, p99, 55)

    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=160)
    for cls in CLASS_ORDER:
        sub = valid_df.loc[valid_df["koi_disposition"] == cls, "koi_duration"]
        if len(sub) == 0:
            continue
        ax.hist(
            sub,
            bins=bins,
            alpha=0.32,
            label=f"{cls} (n={len(sub):,})",
            color=CLASS_COLORS[cls],
            edgecolor="none",
        )
        ax.hist(
            sub,
            bins=bins,
            histtype="step",
            linewidth=1.6,
            color=CLASS_COLORS[cls],
        )

    ax.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title(
        "Transit Duration Distribution by KOI Disposition (0–99th Percentile)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Transit Duration (hours)")
    ax.set_ylabel("Number of KOIs")
    ax.legend(title="KOI Disposition", frameon=True)

    fig.text(
        0.5,
        0.01,
        f"Source: NASA KOI Table | Valid positive: {n_valid:,} | Excluded missing/invalid: {n_excluded:,} | "
        f"99th percentile cutoff: {p99:.2f} hr (extreme tail truncated for readability)",
        ha="center",
        fontsize=8,
        color="#94a3b8",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_charts(catalog_path: Path, output_dir: Path) -> list[Path]:
    if not catalog_path.is_file():
        raise FileNotFoundError(
            f"Catalogue not found at {catalog_path}. Run scripts/download_koi_catalog.py first."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    apply_space_theme()
    df = pd.read_csv(catalog_path, comment="#", low_memory=False)

    created: list[Path] = []

    p1 = output_dir / "class_distribution.png"
    plot_class_distribution(df, p1)
    created.append(p1)

    p2 = output_dir / "orbital_period_distribution.png"
    plot_log_feature_distribution(
        df,
        column="koi_period",
        title="Orbital Period Distribution by KOI Disposition",
        xlabel="Orbital Period (days, log scale)",
        out_path=p2,
        clip_upper_quantile=0.995,
    )
    created.append(p2)

    p3 = output_dir / "transit_depth_distribution.png"
    plot_log_feature_distribution(
        df,
        column="koi_depth",
        title="Transit Depth Distribution by KOI Disposition",
        xlabel="Transit Depth (ppm, log scale)",
        out_path=p3,
        clip_upper_quantile=0.995,
    )
    created.append(p3)

    p4 = output_dir / "transit_duration_distribution.png"
    plot_transit_duration_distribution(df, p4)
    created.append(p4)

    return created


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Explore NASA KOI catalogue with plots.")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    outputs = generate_charts(args.catalog, args.output_dir)
    print(f"Generated {len(outputs)} charts from authentic KOI catalogue:")
    for path in outputs:
        print(f"  [OK] {path}")
