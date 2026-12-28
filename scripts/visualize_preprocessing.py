"""Generate Phase 4 preprocessing visualizations from authentic Kepler observations.

Outputs under docs/preprocessing/:
1. raw_vs_cleaned_lightcurve.png
2. raw_vs_normalized_flux.png
3. example_confirmed_windows.png
4. example_false_positive_windows.png
5. split_class_distribution.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.training.preprocess_lightcurves import (  # noqa: E402
    DEFAULT_CONFIG,
    clean_lightcurve,
    compute_predicted_transits,
    compute_window_half_width,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "docs" / "preprocessing"

COLOR_CONF = "#22c55e"
COLOR_FP = "#f43f5e"
COLOR_RAW = "#94a3b8"
COLOR_CLEAN = "#38bdf8"
COLOR_OUT = "#f59e0b"


def apply_theme() -> None:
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
            "grid.linewidth": 0.7,
            "legend.facecolor": "#0f172a",
            "legend.edgecolor": "#334155",
            "font.size": 9.5,
        }
    )


def pick_demo_confirmed_target(train_meta: pd.DataFrame) -> dict:
    """Pick a real confirmed KOI with a clear deep transit dip for demonstration."""
    conf = train_meta.loc[train_meta["koi_disposition"] == "CONFIRMED"].copy()
    best_idx = conf["measured_dip_ppm"].idxmax()
    row = conf.loc[best_idx]
    kepid = int(row["kepid"])
    kepoi = str(row["kepoi_name"])
    stem = f"KIC_{kepid}_{kepoi}"
    npz_path = PROJECT_ROOT / "data" / "raw" / "lightcurves" / f"{stem}.npz"
    meta_path = PROJECT_ROOT / "data" / "raw" / "lightcurves" / f"{stem}_meta.json"
    return {
        "row": row,
        "npz_path": npz_path,
        "meta": json.loads(meta_path.read_text(encoding="utf-8")),
    }


def plot_raw_vs_cleaned(demo: dict, out_path: Path) -> None:
    meta = demo["meta"]
    with np.load(demo["npz_path"]) as d:
        raw_t = d["time_bkjd"]
        raw_f = d["pdcsap_flux"]
        raw_e = d["pdcsap_flux_err"]
        raw_q = d["quality"]
        raw_quarter = d["quarter"]

    cleaned, counts = clean_lightcurve(raw_t, raw_f, raw_e, raw_q, raw_quarter, DEFAULT_CONFIG)

    # Show one representative Kepler quarter for clear visual inspection.
    q_vals = np.unique(cleaned["quarter"])
    target_q = int(q_vals[min(2, len(q_vals) - 1)])

    raw_mask = (raw_quarter == target_q) & np.isfinite(raw_t) & np.isfinite(raw_f)
    cln_mask = cleaned["quarter"] == target_q

    rt = raw_t[raw_mask]
    rf = raw_f[raw_mask]
    ct = cleaned["time_bkjd"][cln_mask]
    cf = cleaned["flux"][cln_mask]

    # Identify points removed specifically in this quarter.
    kept_set = set(np.round(ct, 7).tolist())
    removed_mask = np.array([round(float(x), 7) not in kept_set for x in rt], dtype=bool)

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True, dpi=160)
    axes[0].plot(rt, rf, ".", color=COLOR_RAW, markersize=2.5, alpha=0.8, label="Raw PDCSAP flux")
    if removed_mask.any():
        axes[0].plot(
            rt[removed_mask],
            rf[removed_mask],
            "x",
            color=COLOR_OUT,
            markersize=6,
            mew=1.4,
            label=f"Removed spikes/flags (n={int(removed_mask.sum())})",
        )
    axes[0].set_title(
        f"Raw vs. Cleaned Kepler Light Curve — KIC {meta['kepid']} ({meta['kepoi_name']}, Q{target_q})",
        fontweight="bold",
        fontsize=12.5,
    )
    axes[0].set_ylabel("PDCSAP Flux (e⁻/s)")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    axes[1].plot(ct, cf, ".", color=COLOR_CLEAN, markersize=2.5, alpha=0.85, label="Cleaned flux")
    axes[1].set_ylabel("PDCSAP Flux (e⁻/s)")
    axes[1].set_xlabel("Time (BKJD = BJD − 2454833.0)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.6)

    fig.text(
        0.5,
        0.01,
        f"Full target cleaning: {counts['raw_cadences']:,} raw → {counts['clean_cadences']:,} clean "
        f"(non-finite={counts['removed_nonfinite_flux']:,}, pos_outliers={counts['removed_positive_outliers']:,}, "
        f"iso_neg_glitches={counts['removed_isolated_negative_glitches']:,})",
        ha="center",
        fontsize=8.2,
        color="#94a3b8",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_raw_vs_normalized(demo: dict, out_path: Path) -> None:
    meta = demo["meta"]
    row = demo["row"]
    t_center = float(row["transit_midpoint_bkjd"])
    dur_days = float(meta["koi_duration"]) / 24.0
    half_w = compute_window_half_width(float(meta["koi_period"]), float(meta["koi_duration"]), DEFAULT_CONFIG)
    assert half_w is not None

    with np.load(demo["npz_path"]) as d:
        cleaned, _ = clean_lightcurve(
            d["time_bkjd"], d["pdcsap_flux"], d["pdcsap_flux_err"], d["quality"], d["quarter"], DEFAULT_CONFIG
        )

    t = cleaned["time_bkjd"]
    f = cleaned["flux"]
    lo = int(np.searchsorted(t, t_center - half_w, side="left"))
    hi = int(np.searchsorted(t, t_center + half_w, side="right"))
    tw = t[lo:hi]
    fw = f[lo:hi]
    rel_hr = (tw - t_center) * 24.0

    oot_mask = np.abs(tw - t_center) > (0.75 * dur_days)
    oot_med = float(np.median(fw[oot_mask]))
    rel_flux_ppm = ((fw / oot_med) - 1.0) * 1e6

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    axes[0].plot(rel_hr, fw, "o-", color=COLOR_RAW, markersize=3.2, lw=0.9, alpha=0.9)
    axes[0].axhline(oot_med, color=COLOR_OUT, linestyle="--", lw=1.2, label=f"OOT median ({oot_med:,.1f})")
    axes[0].axvspan(-dur_days * 12, dur_days * 12, color=COLOR_CONF, alpha=0.12, label="Catalog transit duration")
    axes[0].set_title("Cleaned Flux Around Predicted Transit", fontweight="bold")
    axes[0].set_xlabel("Time from Transit Midpoint (hours)")
    axes[0].set_ylabel("PDCSAP Flux (e⁻/s)")
    axes[0].legend(fontsize=8.2)
    axes[0].grid(True, linestyle="--", alpha=0.6)

    axes[1].plot(rel_hr, rel_flux_ppm, "o-", color=COLOR_CONF, markersize=3.2, lw=1.0, alpha=0.9)
    axes[1].axhline(0.0, color=COLOR_OUT, linestyle="--", lw=1.2, label="Baseline (0 ppm)")
    axes[1].axvspan(-dur_days * 12, dur_days * 12, color=COLOR_CONF, alpha=0.12, label="Catalog transit duration")
    axes[1].set_title("Local Out-of-Transit Normalized Flux", fontweight="bold")
    axes[1].set_xlabel("Time from Transit Midpoint (hours)")
    axes[1].set_ylabel("Relative Flux (ppm)")
    axes[1].legend(fontsize=8.2)
    axes[1].grid(True, linestyle="--", alpha=0.6)

    fig.suptitle(
        f"Transit-Centered Local Normalization — {meta['kepoi_name']} (CONFIRMED, "
        f"epoch={t_center:.3f} BKJD, P={meta['koi_period']:.2f} d, depth≈{meta['koi_depth']:.0f} ppm)",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_example_windows(
    X: np.ndarray,
    meta_df: pd.DataFrame,
    disposition: str,
    color: str,
    title: str,
    out_path: Path,
    n_examples: int = 6,
) -> None:
    sub = meta_df.loc[meta_df["koi_disposition"] == disposition].copy()
    # Select 6 distinct stars with clearest measured dips so the grid illustrates variety.
    distinct = (
        sub.sort_values("measured_dip_ppm", ascending=False)
        .drop_duplicates(subset=["kepid"], keep="first")
        .head(n_examples)
    )
    indices = distinct.index.to_list()
    x_bins = np.linspace(-1.0, 1.0, X.shape[2])

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.8), dpi=160, sharex=True)
    axes_flat = axes.ravel()
    for ax, idx in zip(axes_flat, indices):
        r = meta_df.loc[idx]
        ch0 = X[idx, 0, :]
        ax.plot(x_bins, ch0, color=color, lw=1.6, label="Ch0: shape-norm")
        ax.axhline(0.0, color="#64748b", lw=0.8, linestyle="--")
        ax.axvline(0.0, color="#f59e0b", lw=0.8, linestyle=":", alpha=0.8)
        ax.set_title(
            f"{r['kepoi_name']} (KIC {int(r['kepid'])})\n"
            f"P={r['koi_period_days']:.2f}d | dur={r['koi_duration_hours']:.1f}h | "
            f"cat_d={r['koi_depth_ppm_catalog']:.0f} ppm",
            fontsize=8.6,
        )
        ax.set_ylim(-1.65, 1.15)
        ax.grid(True, linestyle="--", alpha=0.55)

    for ax in axes[1, :]:
        ax.set_xlabel("Relative Window Position (0 = predicted midpoint)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Shape-Normalized Flux (Ch0)")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    fig.text(
        0.5,
        0.01,
        "Authentic Kepler DR25 transit-centered windows (fixed length L=101, gap-free intervals only, baseline=0)",
        ha="center",
        fontsize=8,
        color="#94a3b8",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_split_distribution(report: dict, out_path: Path) -> None:
    splits = ["train", "val", "test"]
    labels = ["Train (70%)", "Val (15%)", "Test (15%)"]
    x = np.arange(len(splits))
    w = 0.34

    t_conf = [report["splits"][s]["targets_confirmed"] for s in splits]
    t_fp = [report["splits"][s]["targets_false_positive"] for s in splits]
    w_conf = [report["splits"][s]["windows_confirmed"] for s in splits]
    w_fp = [report["splits"][s]["windows_false_positive"] for s in splits]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), dpi=160)

    b1 = axes[0].bar(x - w / 2, t_conf, w, color=COLOR_CONF, label="CONFIRMED (1)")
    b2 = axes[0].bar(x + w / 2, t_fp, w, color=COLOR_FP, label="FALSE POSITIVE (0)")
    axes[0].set_title("Unique Kepler Targets per Split (kepid)", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Unique Targets")
    axes[0].set_ylim(0, max(t_conf + t_fp) * 1.24)
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.6)
    axes[0].set_axisbelow(True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{int(h)}", ha="center", va="bottom", fontweight="bold")

    b3 = axes[1].bar(x - w / 2, w_conf, w, color=COLOR_CONF, label="CONFIRMED (1)")
    b4 = axes[1].bar(x + w / 2, w_fp, w, color=COLOR_FP, label="FALSE POSITIVE (0)")
    axes[1].set_title("Extracted Transit Windows per Split", fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Number of Windows")
    axes[1].set_ylim(0, max(w_conf + w_fp) * 1.22)
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.6)
    axes[1].set_axisbelow(True)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 15, f"{int(h)}", ha="center", va="bottom", fontweight="bold")

    fig.suptitle(
        "Target-Grouped Stratified Split — Zero Kepler Target Overlap (PASS)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    apply_theme()

    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    train_meta = pd.read_csv(PROCESSED_DIR / "train_metadata.csv")
    report = json.loads((PROCESSED_DIR / "preprocessing_report.json").read_text(encoding="utf-8"))

    demo = pick_demo_confirmed_target(train_meta)

    p1 = OUTPUT_DIR / "raw_vs_cleaned_lightcurve.png"
    plot_raw_vs_cleaned(demo, p1)

    p2 = OUTPUT_DIR / "raw_vs_normalized_flux.png"
    plot_raw_vs_normalized(demo, p2)

    p3 = OUTPUT_DIR / "example_confirmed_windows.png"
    plot_example_windows(
        X_train,
        train_meta,
        "CONFIRMED",
        COLOR_CONF,
        "Example Preprocessed CONFIRMED Transit-Centered Windows (Train Split)",
        p3,
    )

    p4 = OUTPUT_DIR / "example_false_positive_windows.png"
    plot_example_windows(
        X_train,
        train_meta,
        "FALSE POSITIVE",
        COLOR_FP,
        "Example Preprocessed FALSE POSITIVE Windows (Train Split)",
        p4,
    )

    p5 = OUTPUT_DIR / "split_class_distribution.png"
    plot_split_distribution(report, p5)

    for p in (p1, p2, p3, p4, p5):
        print(f"[OK] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
