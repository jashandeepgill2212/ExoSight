"""Read-only Model Comparison Laboratory service (Track A & Track B).

Reads strictly from frozen Stage 4 / Stage B4 evaluation artifacts.
Never hardcodes model metrics; computes validation 5-seed summaries and
Track B split covariate comparisons directly from saved JSON/CSV artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.config import PROJECT_ROOT

DEFAULT_TRACKA_MASTER_PATH = (
    PROJECT_ROOT / "data" / "evaluation_v2" / "trackA" / "stage4" / "metrics" / "stage4_master_metrics.json"
)
DEFAULT_TRACKB_DIR = PROJECT_ROOT / "data" / "evaluation_v2" / "trackB" / "stageB4"
DEFAULT_TRACKB_PROCESSED_B = PROJECT_ROOT / "data" / "processed_v2" / "trackB" / "default_policyB"


class ComparisonArtifactError(RuntimeError):
    """Raised when required frozen comparison artifacts are missing or corrupted."""


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.exists():
        raise ComparisonArtifactError(f"Required comparison artifact is unavailable: {label}.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ComparisonArtifactError(f"Failed to parse comparison artifact: {label}.") from exc


def _mean_std_from_runs(runs: list[dict[str, Any]], block: str, metric: str) -> dict[str, Any] | None:
    vals = [
        float(r[block][metric])
        for r in runs
        if isinstance(r.get(block), dict) and r[block].get(metric) is not None
    ]
    if not vals:
        return None
    return {
        "mean": round(float(np.mean(vals)), 4),
        "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
        "min": round(float(np.min(vals)), 4),
        "max": round(float(np.max(vals)), 4),
        "n_seeds": len(vals),
    }


def _summarize_tracka_val(runs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "target_mean": {
            mk: _mean_std_from_runs(runs, "val_target_metrics_mean", mk)
            for mk in ("accuracy", "precision", "recall", "f1", "specificity", "roc_auc", "pr_auc")
        },
        "window_correlated": {
            mk: _mean_std_from_runs(runs, "val_window_metrics", mk)
            for mk in ("accuracy", "f1", "roc_auc", "pr_auc")
        },
    }


def _summarize_trackb_val(runs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "target_mean": {
            mk: _mean_std_from_runs(runs, "val_target_metrics_mean", mk)
            for mk in ("accuracy", "precision", "recall", "f1", "specificity", "roc_auc", "pr_auc", "brier_score", "log_loss")
        },
        "window_correlated": {
            mk: _mean_std_from_runs(runs, "val_window_metrics", mk)
            for mk in ("accuracy", "f1", "roc_auc", "pr_auc", "brier_score", "log_loss")
        },
    }


def _compute_split_depth_shift(processed_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sp in ("train", "val", "test"):
        mp = processed_dir / f"{sp}_metadata.csv"
        if not mp.exists():
            continue
        df = pd.read_csv(mp)
        u = df.drop_duplicates("kepid")
        c_df = u.loc[u["label"] == 1]
        fp_df = u.loc[u["label"] == 0]
        rows.append(
            {
                "split": sp,
                "n_targets": int(len(u)),
                "n_confirmed": int(len(c_df)),
                "n_false_positive": int(len(fp_df)),
                "median_depth_confirmed_ppm": round(float(c_df["koi_depth_ppm_catalog"].median()), 1) if len(c_df) else None,
                "median_depth_fp_ppm": round(float(fp_df["koi_depth_ppm_catalog"].median()), 1) if len(fp_df) else None,
                "median_period_confirmed_days": round(float(c_df["koi_period_days"].median()), 2) if len(c_df) else None,
                "median_period_fp_days": round(float(fp_df["koi_period_days"].median()), 2) if len(fp_df) else None,
                "multi_koi_confirmed_count": int((c_df["multiplicity_full_catalog"] > 1).sum()),
                "multi_koi_fp_count": int((fp_df["multiplicity_full_catalog"] > 1).sum()),
            }
        )
    return rows


class ComparisonServiceV2:
    """Read-only loader for Track A and Track B verified comparison metrics."""

    def __init__(
        self,
        tracka_master_path: Path = DEFAULT_TRACKA_MASTER_PATH,
        trackb_dir: Path = DEFAULT_TRACKB_DIR,
        trackb_processed_b_dir: Path = DEFAULT_TRACKB_PROCESSED_B,
    ) -> None:
        self.tracka_master_path = tracka_master_path
        self.trackb_dir = trackb_dir
        self.trackb_processed_b_dir = trackb_processed_b_dir

    def get_comparison_payload(self) -> dict[str, Any]:
        # ---- Track A (frozen Stage 4) ----
        ta_master = _load_json(self.tracka_master_path, "trackA/stage4_master_metrics.json")
        ta_ps = ta_master.get("primary_summary", {})
        ta_cnn_runs = ta_master.get("primary_cnn_runs", {})
        ta_lr_runs = ta_master.get("primary_logreg_runs", {})

        tracka_configs: list[dict[str, Any]] = []
        for cfg in ("default_policyA", "default_policyB", "default_policyC", "default_policyD", "hard_policyB"):
            if cfg not in ta_ps:
                continue
            ps = ta_ps[cfg]
            role = "control" if cfg == "default_policyA" else ("primary" if cfg == "default_policyB" else "exploratory")
            c_runs = ta_cnn_runs.get(cfg, [])
            l_runs = ta_lr_runs.get(cfg, [])
            tracka_configs.append(
                {
                    "config_name": cfg,
                    "role": role,
                    "cnn": {
                        "n_seeds": len(c_runs),
                        "test_target_mean": ps.get("cnn_target_mean_stats"),
                        "test_target_median": ps.get("cnn_target_median_stats"),
                        "test_window_correlated": ps.get("cnn_window_stats"),
                        "validation": _summarize_tracka_val(c_runs) if c_runs else None,
                        "seed42_bootstrap_95_ci": ps.get("cnn_seed42_cluster_bootstrap_95_ci"),
                    },
                    "logreg": {
                        "deterministic_lbfgs": bool(ps.get("logreg_deterministic_across_seeds", True)),
                        "test_target_mean": ps.get("logreg_target_mean_metrics"),
                        "test_target_median": ps.get("logreg_target_median_metrics"),
                        "test_window_correlated": ps.get("logreg_window_metrics"),
                        "validation": _summarize_tracka_val(l_runs) if l_runs else None,
                        "seed42_bootstrap_95_ci": ps.get("logreg_cluster_bootstrap_95_ci"),
                    },
                }
            )

        # ---- Track B (frozen Stage B4) ----
        tb_five = _load_json(self.trackb_dir / "metrics" / "five_seed_summary.json", "trackB/five_seed_summary.json")
        tb_abl = _load_json(
            self.trackb_dir / "metrics" / "ch0_ablation_comparison.json", "trackB/ch0_ablation_comparison.json"
        )
        tb_boot = _load_json(
            self.trackb_dir / "bootstrap" / "bootstrap_ci_summary.json", "trackB/bootstrap_ci_summary.json"
        )
        tb_master = _load_json(
            self.trackb_dir / "metrics" / "master_metrics_summary.json", "trackB/master_metrics_summary.json"
        )

        # Load per-run validation summaries directly from frozen B4 run JSONs.
        seeds = [42, 123, 2024, 3407, 7777]
        tb_val_by_group: dict[str, dict[str, Any]] = {}
        group_specs = [
            ("primary_cnn|default_policyA", "primary_cnn", "primary_cnn_default_policyA_s"),
            ("primary_logreg|default_policyA", "primary_logreg", "primary_logreg_default_policyA_s"),
            ("primary_cnn|default_policyB", "primary_cnn", "primary_cnn_default_policyB_s"),
            ("primary_logreg|default_policyB", "primary_logreg", "primary_logreg_default_policyB_s"),
            ("primary_cnn|hard_policyB", "primary_cnn", "primary_cnn_hard_policyB_s"),
            ("primary_logreg|hard_policyB", "primary_logreg", "primary_logreg_hard_policyB_s"),
            ("ch0_cnn|default_policyB", "ch0_ablation", "ch0_cnn_default_policyB_s"),
            ("ch0_logreg|default_policyB", "ch0_ablation", "ch0_logreg_default_policyB_s"),
        ]
        for gk, folder, pref in group_specs:
            runs = [
                _load_json(self.trackb_dir / folder / f"{pref}{s}.json", f"trackB/{folder}/{pref}{s}.json")
                for s in seeds
            ]
            tb_val_by_group[gk] = _summarize_trackb_val(runs)

        role_map = {
            "primary_cnn|default_policyA": "control",
            "primary_logreg|default_policyA": "control",
            "primary_cnn|default_policyB": "primary",
            "primary_logreg|default_policyB": "primary",
            "primary_cnn|hard_policyB": "exploratory",
            "primary_logreg|hard_policyB": "exploratory",
            "ch0_cnn|default_policyB": "ablation_exploratory",
            "ch0_logreg|default_policyB": "ablation_exploratory",
        }
        tb_groups: list[dict[str, Any]] = []
        boot_cis = tb_boot.get("seed42_conditional_cis", {})
        for g in tb_five.get("groups", []):
            gk = str(g["group"])
            tb_groups.append(
                {
                    "group": gk,
                    "group_label": g.get("group_label"),
                    "role": role_map.get(gk, "exploratory"),
                    "n_seeds": g.get("n_seeds", 5),
                    "is_ablation_ch0_only": gk.startswith("ch0_"),
                    "is_deterministic_logreg": "logreg" in gk,
                    "test_target_mean": g.get("target_mean"),
                    "test_target_median": g.get("target_median"),
                    "test_window_correlated": g.get("window_correlated"),
                    "single_koi_subset_n37_exploratory": g.get("single_koi_exploratory_n37"),
                    "validation": tb_val_by_group.get(gk),
                    "calibration": {
                        "target_ece_5bins_mean": g.get("ece_target_5bins_mean"),
                        "target_ece_5bins_std": g.get("ece_target_5bins_std"),
                        "window_ece_10bins_mean": g.get("ece_window_10bins_mean"),
                    },
                    "seed42_bootstrap_95_ci": boot_cis.get(gk),
                }
            )

        depth_shift = _compute_split_depth_shift(self.trackb_processed_b_dir)

        return {
            "source_status": "verified_read_only_artifacts",
            "track_a": {
                "protocol": "Track A v2 (matched-data v1 cohort)",
                "test_independent_stars": 15,
                "usable_targets": 99,
                "note": (
                    "Track A reuses the original 100-target v1 cohort (99 usable, KIC 8367298 excluded for geometry) "
                    "with only 15 independent test stars. Confidence intervals are wide; no configuration achieved "
                    "statistically clean separation over Policy A."
                ),
                "frozen_v1_reference": {
                    "best_epoch": ta_master.get("frozen_v1_reference", {}).get("best_epoch"),
                    "cnn_target_mean": ta_master.get("frozen_v1_reference", {}).get("cnn_target_metrics_mean"),
                    "logreg_target_mean": ta_master.get("frozen_v1_reference", {}).get("logreg_target_metrics_mean"),
                },
                "configurations": tracka_configs,
            },
            "track_b": {
                "protocol": tb_master.get("protocol_id", "ExoSight-TrackB-v2.0.1-FROZEN"),
                "total_runs": tb_master.get("total_runs", 40),
                "b2_acquired_targets": 300,
                "b3_usable_targets": 299,
                "test_independent_stars": 45,
                "test_class_counts": {"confirmed": 23, "false_positive": 22},
                "single_koi_subset_note": (
                    "The single-KOI n=37 diagnostic (15 CONFIRMED, 22 FALSE POSITIVE) is a SUBSET of the "
                    "45-star Track B test set — NOT an independent validation cohort."
                ),
                "val_test_fp_depth_shift": {
                    "explanation": (
                        "Random n=45 splitting assigned markedly shallower false positives to validation "
                        "than to training or test, creating a ~0.10 ROC-AUC gap between validation and test "
                        "for depth-sensitive models. Neither split alone represents universal population performance."
                    ),
                    "splits": depth_shift,
                },
                "groups": tb_groups,
                "ch0_ablation_comparison": tb_abl,
                "separation_note": tb_five.get("separation_note"),
                "eligible_cohort_prevalence_note": (
                    "Prevalence-adjusted PPV/NPV use π = 1,879 / 6,172 (30.44%) from the eligible source cohort, "
                    "NOT an independently established real-world exoplanet prevalence."
                ),
            },
            "scientific_disclaimer": (
                "All metrics evaluate binary classification of cumulative NASA KOI archival labels "
                "(unverified_cumulative_vs_dr25) at threshold 0.50. Scores represent automated screening "
                "outputs — never scientific confirmation of exoplanets."
            ),
        }
