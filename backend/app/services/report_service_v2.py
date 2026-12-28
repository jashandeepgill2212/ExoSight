"""Zero-dependency Scientific Report Generator (JSON & print-ready HTML/SVG).

Assembles all 13 required scientific report sections dynamically from existing
read-only V2 services and frozen experiment artifacts. Never hardcodes model
metrics, never invents missing values, never exposes absolute filesystem paths,
and escapes all dynamic strings with ``html.escape()`` for safe rendering.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from backend.app.config import API_VERSION, PROJECT_ROOT
from backend.app.services.catalog_service_v2 import CatalogServiceV2, CatalogUnavailableError
from backend.app.services.comparison_service_v2 import ComparisonArtifactError, ComparisonServiceV2
from backend.app.services.quality_monitor_v2 import QualityArtifactError, QualityMonitorServiceV2
from backend.app.services.uncertainty_service_v2 import UncertaintyServiceV2
from backend.app.services.xai_service_v2 import (
    ATTRIBUTION_DISCLAIMER,
    CheckpointUnavailableError,
    XAIServiceV2,
)

MODEL_CONFIG_PATH = PROJECT_ROOT / "ml" / "checkpoints" / "model_config.json"

MANDATORY_DISCLOSURES = [
    "The held-out test set contains 45 independent Track B stars (23 CONFIRMED, 22 FALSE POSITIVE) and 15 independent Track A stars (7 CONFIRMED, 8 FALSE POSITIVE).",
    "Window-level observations from the same host star are correlated and must NOT be interpreted as independent-star test performance.",
    "Track A and Track B evaluate different star cohorts (n=99 vs. n=299 usable) and must NOT be treated as directly interchangeable.",
    "Label provenance uses the mutable cumulative NASA KOI koi_disposition column (snapshot retrieved 2026-12-26); alignment with DR25-specific Robovetter dispositions remains unverified (unverified_cumulative_vs_dr25).",
    "Track B five-seed ensembles (seeds 42, 123, 2024, 3407, 7777) share the same frozen training cohort; cross-seed spread measures initialization variability, NOT calibrated prediction-error probability or planet-existence confidence intervals.",
    ATTRIBUTION_DISCLAIMER,
    "Track A and Track B classification scores do NOT establish independent scientific confirmation or disproof of any exoplanet.",
    "Phase 2 folded diagnostics normalize un-stitched multi-quarter PDCSAP_FLUX using a single global median; quarter-to-quarter baseline offsets can inflate OOT scatter and odd/even depth differences. Do NOT treat those values as definitive physical evidence.",
    "Preprocessing policies (control Policy A, primary Policy B, exploratory HARD Policy B) and the exploratory channel-0-only ablation are labeled distinctly; no model or policy was selected retroactively from test results.",
]


def _esc(val: Any) -> str:
    if val is None:
        return "Unavailable"
    return html.escape(str(val), quote=True)


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def _fmt_int(val: Any) -> str:
    if val is None:
        return "N/A"
    try:
        return f"{int(val):,}"
    except (TypeError, ValueError):
        return "N/A"


def _build_trackb_svg_chart(groups: list[dict[str, Any]]) -> str:
    """Render a crisp zero-dependency inline SVG bar chart for Track B Val vs. Test ROC-AUC."""
    if not groups:
        return '<p class="warn">Track B ROC-AUC chart unavailable (no group metrics loaded).</p>'

    w, h = 680, 235
    pad_l, pad_r, pad_t, pad_b = 46, 16, 20, 62
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    y_min, y_max = 0.60, 1.00

    def y_pos(val: float) -> float:
        clamped = max(y_min, min(y_max, val))
        return pad_t + plot_h * (1.0 - (clamped - y_min) / (y_max - y_min))

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Track B Validation vs Test ROC-AUC" xmlns="http://www.w3.org/2000/svg" style="max-width:680px;display:block;margin:8px 0;font-family:system-ui,-apple-system,sans-serif;">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="0.8"/>',
    ]
    for tick in (0.6, 0.7, 0.8, 0.9, 1.0):
        yt = y_pos(tick)
        parts.append(f'<line x1="{pad_l}" y1="{yt:.1f}" x2="{w - pad_r}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{yt + 3.5:.1f}" font-size="10" fill="#475569" text-anchor="end">{tick:.1f}</text>')

    n = len(groups)
    slot = plot_w / max(n, 1)
    bar_w = min(20.0, slot * 0.34)
    for i, g in enumerate(groups):
        cx = pad_l + (i + 0.5) * slot
        val_auc = (((g.get("validation") or {}).get("target_mean") or {}).get("roc_auc") or {}).get("mean")
        test_auc = ((g.get("test_target_mean") or {}).get("roc_auc") or {}).get("mean")
        if val_auc is not None:
            yv = y_pos(float(val_auc))
            parts.append(f'<rect x="{cx - bar_w - 1:.1f}" y="{yv:.1f}" width="{bar_w:.1f}" height="{pad_t + plot_h - yv:.1f}" fill="#7c3aed" rx="2"/>')
        if test_auc is not None:
            ytst = y_pos(float(test_auc))
            parts.append(f'<rect x="{cx + 1:.1f}" y="{ytst:.1f}" width="{bar_w:.1f}" height="{pad_t + plot_h - ytst:.1f}" fill="#0284c7" rx="2"/>')
            parts.append(f'<text x="{cx + 1 + bar_w / 2:.1f}" y="{ytst - 3:.1f}" font-size="8.5" fill="#0f172a" text-anchor="middle">{float(test_auc):.2f}</text>')
        lbl = _esc(g.get("group_label", g.get("group", "")))
        parts.append(f'<text x="{cx:.1f}" y="{pad_t + plot_h + 14}" font-size="9" fill="#334155" text-anchor="end" transform="rotate(-24 {cx:.1f} {pad_t + plot_h + 14})">{lbl}</text>')

    # Legend
    parts.append('<rect x="46" y="4" width="10" height="10" fill="#7c3aed" rx="2"/><text x="60" y="13" font-size="10" fill="#334155">Validation ROC-AUC (n=45)</text>')
    parts.append('<rect x="220" y="4" width="10" height="10" fill="#0284c7" rx="2"/><text x="234" y="13" font-size="10" fill="#334155">Test ROC-AUC (n=45)</text>')
    parts.append("</svg>")
    return "".join(parts)


class ReportServiceV2:
    """Generates dynamic scientific screening reports in JSON and print-ready HTML/SVG."""

    def __init__(
        self,
        catalog_service: CatalogServiceV2,
        comparison_service: ComparisonServiceV2,
        quality_service: QualityMonitorServiceV2,
        xai_service: XAIServiceV2,
        uncertainty_service: UncertaintyServiceV2,
        model_config_path: Path = MODEL_CONFIG_PATH,
    ) -> None:
        self.catalog_service = catalog_service
        self.comparison_service = comparison_service
        self.quality_service = quality_service
        self.xai_service = xai_service
        self.uncertainty_service = uncertainty_service
        self.model_config_path = model_config_path

    def build_report_data(
        self,
        include_xai_example: bool = True,
        include_uncertainty_example: bool = True,
        sample_index: int = 0,
    ) -> dict[str, Any]:
        warnings: list[str] = []
        generated_at = datetime.now(timezone.utc).isoformat()

        # 1. Catalogue provenance & statistics
        catalogue_block: Optional[dict[str, Any]] = None
        try:
            cat_res = self.catalog_service.query_candidates(page=1, page_size=1)
            catalogue_block = {
                "provenance": cat_res["provenance"],
                "summary": cat_res["catalogue_summary"],
            }
        except CatalogUnavailableError as exc:
            warnings.append(f"Catalogue section unavailable: {exc}")

        # 2. Comparison metrics (Track A & Track B)
        comparison_block: Optional[dict[str, Any]] = None
        try:
            comparison_block = self.comparison_service.get_comparison_payload()
        except ComparisonArtifactError as exc:
            warnings.append(f"Comparison metrics unavailable: {exc}")

        # 3. Quality & conservation reports
        quality_block: Optional[dict[str, Any]] = None
        try:
            quality_block = self.quality_service.get_quality_payload()
        except QualityArtifactError as exc:
            warnings.append(f"Data quality summary unavailable: {exc}")

        # 4. Frozen model config
        model_cfg_block: Optional[dict[str, Any]] = None
        if self.model_config_path.exists():
            try:
                model_cfg_block = json.loads(self.model_config_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                warnings.append("Frozen v1 model_config.json could not be parsed.")
        else:
            warnings.append("Frozen v1 model_config.json is unavailable.")

        # 5. Optional representative XAI & 5-seed uncertainty snapshot
        xai_example: Optional[dict[str, Any]] = None
        uncertainty_example: Optional[dict[str, Any]] = None
        if include_xai_example or include_uncertainty_example:
            try:
                sample = self.uncertainty_service.get_sample_window("default_policyB", sample_index)
                win = sample["window"]
                if include_xai_example:
                    ex = self.xai_service.explain(
                        window=win,
                        model_group="default_policyB",
                        seed=42,
                        method="all",
                        ig_steps=128,
                        occlusion_width=5,
                    )
                    ig = ex["methods"]["integrated_gradients"]
                    occ = ex["methods"]["occlusion"]["perturbation_summary"]
                    xai_example = {
                        "target_label": f"{sample['kepoi_name']} (KIC {sample['kepid']}, ep {sample['epoch_index']}, archive: {sample['koi_disposition']})",
                        "checkpoint_name": ex["checkpoint_name"],
                        "probability_positive": ex["prediction"]["probability_positive"],
                        "ig_steps": ig["steps"],
                        "ig_completeness_abs_error": ig["completeness_abs_error"],
                        "ig_completeness_rel_error": ig["completeness_rel_error"],
                        "ig_half_step_abs_error": ig["convergence_half_steps_abs_error"],
                        "occlusion_window_width": ex["methods"]["occlusion"]["window_width"],
                        "occlusion_max_drop": occ["max_prob_drop"],
                        "occlusion_max_drop_bin": occ["max_drop_bin"],
                        "disclaimer": ex["scientific_interpretation"],
                    }
                if include_uncertainty_example:
                    un = self.uncertainty_service.predict_uncertainty(
                        window=win,
                        ensemble_group="default_policyB",
                    )
                    uncertainty_example = {
                        "target_label": f"{sample['kepoi_name']} (KIC {sample['kepid']}, ep {sample['epoch_index']}, archive: {sample['koi_disposition']})",
                        "ensemble_label": un["ensemble_label"],
                        "seeds": un["seeds"],
                        "summary": un["summary"],
                        "seed42_verification": un["saved_prediction_verification"],
                        "cnn_vs_logreg": un["cnn_vs_logreg_diagnostic"],
                        "distinction": un["scientific_distinction"],
                    }
            except (CheckpointUnavailableError, ValueError, Exception) as exc:
                warnings.append(f"Representative XAI/Uncertainty example unavailable: {type(exc).__name__}.")

        return {
            "report_title": "ExoSight V2 — Scientific Screening Evaluation Report",
            "report_version": "2.0.0",
            "api_version": API_VERSION,
            "protocol_track_b": "ExoSight-TrackB-v2.0.1-FROZEN",
            "generated_at_utc": generated_at,
            "output_format": "zero-dependency print-ready HTML/SVG & JSON",
            "warnings": warnings,
            "mandatory_disclosures": MANDATORY_DISCLOSURES,
            "sections": {
                "overview": {
                    "title": "ExoSight — Kepler Transit Screening & Deep Learning Platform",
                    "objective": (
                        "Automated binary screening of NASA Kepler DR25 transit light-curve windows "
                        "comparing a 1D Convolutional Neural Network (ExoplanetCNN1D, 43,681 parameters) "
                        "against a 28-feature Logistic Regression baseline. All predictions are screening "
                        "scores, never independent exoplanet confirmations."
                    ),
                },
                "catalogue": catalogue_block,
                "model_config": model_cfg_block,
                "comparison": comparison_block,
                "quality": quality_block,
                "xai_example": xai_example,
                "uncertainty_example": uncertainty_example,
            },
            "reproducibility_artifacts": [
                "data/raw/koi_catalog.csv",
                "data/metadata/koi_download_info.json",
                "data/metadata_v2/trackA/koi_provenance_v2.json",
                "data/raw_v2/lightcurves/trackA/extraction_verification_trackA_v2.json",
                "data/raw_v2/lightcurves/trackB/reports/acquisition_verification_trackB_v2.json",
                "data/processed_v2/trackB/trackB_stageB3_summary.json",
                "data/evaluation_v2/trackA/stage4/metrics/stage4_master_metrics.json",
                "data/evaluation_v2/trackB/stageB4/metrics/five_seed_summary.json",
                "data/evaluation_v2/trackB/stageB4/metrics/ch0_ablation_comparison.json",
                "data/evaluation_v2/trackB/stageB4/bootstrap/bootstrap_ci_summary.json",
                "data/evaluation_v2/trackB/stageB4/reports/leakage_and_reproducibility_report.json",
            ],
        }

    def render_html_report(
        self,
        include_xai_example: bool = True,
        include_uncertainty_example: bool = True,
        sample_index: int = 0,
    ) -> str:
        d = self.build_report_data(
            include_xai_example=include_xai_example,
            include_uncertainty_example=include_uncertainty_example,
            sample_index=sample_index,
        )
        sec = d["sections"]
        cat = sec["catalogue"]
        cmp = sec["comparison"]
        qual = sec["quality"]
        mcfg = sec["model_config"]
        xai = sec["xai_example"]
        unc = sec["uncertainty_example"]

        warnings_html = ""
        if d["warnings"]:
            items = "".join(f"<li>{_esc(w)}</li>" for w in d["warnings"])
            warnings_html = f'<div class="warn-box"><strong>Availability Warnings:</strong><ul>{items}</ul></div>'

        # Section 2: Catalogue
        if cat:
            cs = cat["summary"]
            cp = cat["provenance"]
            cat_html = (
                f"<p>{_esc(cp.get('provenance_note'))}</p>"
                f"<table><tr><th>Total KOI Rows</th><th>Unique Host KICs</th><th>CONFIRMED</th><th>CANDIDATE</th><th>FALSE POSITIVE</th><th>Snapshot UTC</th></tr>"
                f"<tr><td>{_fmt_int(cs.get('total_rows'))}</td><td>{_fmt_int(cs.get('unique_kepids'))}</td>"
                f"<td>{_fmt_int(cs.get('disposition_counts', {}).get('CONFIRMED'))}</td>"
                f"<td>{_fmt_int(cs.get('disposition_counts', {}).get('CANDIDATE'))}</td>"
                f"<td>{_fmt_int(cs.get('disposition_counts', {}).get('FALSE POSITIVE'))}</td>"
                f"<td>{_esc(cp.get('snapshot_retrieved_utc'))}</td></tr></table>"
            )
        else:
            cat_html = '<p class="warn">Catalogue statistics unavailable.</p>'

        # Section 5: Model Config
        if mcfg:
            tr = mcfg.get("training", {})
            model_html = (
                f"<table><tr><th>Architecture</th><th>Parameters</th><th>Input Shape</th><th>Optimizer / Loss</th><th>Batch / Max Epochs / Patience</th><th>Threshold</th></tr>"
                f"<tr><td>{_esc(mcfg.get('architecture'))}</td><td>{_fmt_int(mcfg.get('parameter_counts', {}).get('total'))}</td>"
                f"<td>(2, 101) float32</td><td>{_esc(tr.get('optimizer'))} / {_esc(tr.get('loss'))} (pos_weight=1.0)</td>"
                f"<td>{_esc(tr.get('batch_size'))} / {_esc(tr.get('max_epochs'))} / {_esc(tr.get('early_stopping_patience'))}</td>"
                f"<td>{_fmt_num(mcfg.get('classification_threshold'), 2)}</td></tr></table>"
            )
        else:
            model_html = '<p class="warn">Frozen model_config.json unavailable.</p>'

        # Section 7 & 8: Comparison tables + inline SVG
        if cmp:
            tb = cmp["track_b"]
            ta = cmp["track_a"]
            tb_svg = _build_trackb_svg_chart(tb.get("groups", []))
            tb_rows = []
            for g in tb.get("groups", []):
                tm = g.get("test_target_mean") or {}
                wm = g.get("test_window_correlated") or {}
                vm = ((g.get("validation") or {}).get("target_mean") or {})
                ci = (((g.get("seed42_bootstrap_95_ci") or {}).get("target_level_mean_prob") or {}).get("roc_auc") or {}).get("ci_95")
                ci_str = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "N/A"
                tb_rows.append(
                    f"<tr><td>{_esc(g.get('group_label'))}</td><td>{_esc(g.get('role'))}</td>"
                    f"<td>{_fmt_num((vm.get('roc_auc') or {}).get('mean'))}</td>"
                    f"<td>{_fmt_num((tm.get('roc_auc') or {}).get('mean'))} ± {_fmt_num((tm.get('roc_auc') or {}).get('std_ddof1'))}</td>"
                    f"<td>{_fmt_num((tm.get('pr_auc') or {}).get('mean'))}</td>"
                    f"<td>{_fmt_num((tm.get('brier_score') or {}).get('mean'))} / {_fmt_num((g.get('calibration') or {}).get('target_ece_5bins_mean'))}</td>"
                    f"<td>{_fmt_num((wm.get('roc_auc') or {}).get('mean'))}</td>"
                    f"<td>{_esc(ci_str)}</td></tr>"
                )
            ta_rows = []
            for c in ta.get("configurations", []):
                cm = c.get("cnn", {}).get("test_target_mean") or {}
                lm = c.get("logreg", {}).get("test_target_mean") or {}
                c_val = (((c.get("cnn", {}).get("validation") or {}).get("target_mean") or {}).get("roc_auc") or {}).get("mean")
                ta_rows.append(
                    f"<tr><td>{_esc(c.get('config_name'))}</td><td>{_esc(c.get('role'))}</td>"
                    f"<td>{_fmt_num(c_val)}</td>"
                    f"<td>{_fmt_num((cm.get('roc_auc') or {}).get('mean'))} ± {_fmt_num((cm.get('roc_auc') or {}).get('std'))}</td>"
                    f"<td>{_fmt_num(lm.get('roc_auc'))}</td></tr>"
                )
            shift_rows = "".join(
                f"<tr><td>{_esc(s['split'])}</td><td>{_fmt_int(s['n_targets'])} ({s['n_confirmed']}/{s['n_false_positive']})</td>"
                f"<td>{_fmt_num(s['median_depth_confirmed_ppm'], 1)}</td><td>{_fmt_num(s['median_depth_fp_ppm'], 1)}</td>"
                f"<td>{s['multi_koi_confirmed_count']} / {s['multi_koi_fp_count']}</td></tr>"
                for s in tb.get("val_test_fp_depth_shift", {}).get("splits", [])
            )
            cmp_html = (
                f"<h3>Track B (n=45 independent test stars, 299 usable / 300 acquired)</h3>{tb_svg}"
                "<table><tr><th>Model / Policy</th><th>Role</th><th>Val AUC</th><th>Test Target AUC (5-seed)</th><th>PR-AUC</th><th>Brier / ECE(5)</th><th>Window AUC (corr.)</th><th>s42 Boot 95% CI</th></tr>"
                + "".join(tb_rows)
                + "</table>"
                f"<p class='note'>{_esc(tb.get('single_koi_subset_note'))} {_esc(tb.get('eligible_cohort_prevalence_note'))}</p>"
                "<h3>Track B Split Covariate Check (Validation vs. Test FP Depth Shift)</h3>"
                f"<p>{_esc(tb.get('val_test_fp_depth_shift', {}).get('explanation'))}</p>"
                "<table><tr><th>Split</th><th>Targets (C/FP)</th><th>Med Depth C (ppm)</th><th>Med Depth FP (ppm)</th><th>Multi-KOI (C/FP)</th></tr>"
                + shift_rows
                + "</table>"
                "<h3>Track A (n=15 independent test stars, 99 usable / 100 pilot)</h3>"
                f"<p class='note'>{_esc(ta.get('note'))}</p>"
                "<table><tr><th>Config</th><th>Role</th><th>CNN Val AUC</th><th>CNN Test Target AUC</th><th>LogReg Test AUC</th></tr>"
                + "".join(ta_rows)
                + "</table>"
            )
        else:
            cmp_html = '<p class="warn">Comparison metrics unavailable.</p>'

        # Section 3, 4 & 11: Quality & Conservation
        if qual:
            tbd = qual["track_b"]["conservation_default"]
            tbh = qual["track_b"]["conservation_hard"]
            tad = qual["track_a"]["conservation_default"]
            qual_html = (
                f"<p><strong>Verification Scope:</strong> {_esc(qual.get('verification_scope'))}. {_esc(qual.get('verification_disclaimer'))}</p>"
                "<table><tr><th>Stage</th><th>Track B DEFAULT</th><th>Track B HARD</th><th>Track A DEFAULT</th></tr>"
                f"<tr><td>Raw FITS Cadences</td><td>{_fmt_int(tbd.get('raw_cadences'))}</td><td>{_fmt_int(tbh.get('raw_cadences'))}</td><td>{_fmt_int(tad.get('raw_cadences'))}</td></tr>"
                f"<tr><td>− Nonfinite Time</td><td>{_fmt_int(tbd.get('removed_nonfinite_time'))}</td><td>{_fmt_int(tbh.get('removed_nonfinite_time'))}</td><td>{_fmt_int(tad.get('removed_nonfinite_time'))}</td></tr>"
                f"<tr><td>− Nonfinite Flux</td><td>{_fmt_int(tbd.get('removed_nonfinite_flux'))}</td><td>{_fmt_int(tbh.get('removed_nonfinite_flux'))}</td><td>{_fmt_int(tad.get('removed_nonfinite_flux'))}</td></tr>"
                f"<tr><td>− Quality Bitmask</td><td>{_fmt_int(tbd.get('removed_quality_flag'))}</td><td>{_fmt_int(tbh.get('removed_quality_flag'))}</td><td>{_fmt_int(tad.get('removed_quality_flag'))}</td></tr>"
                f"<tr><td>= Clean Retained</td><td><strong>{_fmt_int(tbd.get('clean_cadences'))}</strong></td><td><strong>{_fmt_int(tbh.get('clean_cadences'))}</strong></td><td><strong>{_fmt_int(tad.get('clean_cadences'))}</strong></td></tr></table>"
                f"<p class='note'>{_esc(qual['track_b'].get('nan_time_overlap_explanation'))}</p>"
                f"<p class='note'>{_esc(qual['track_b'].get('b2_to_b3_note'))} {_esc(qual['track_b'].get('multi_koi_fp_note'))}</p>"
            )
        else:
            qual_html = '<p class="warn">Data quality summary unavailable.</p>'

        # Sections 9 & 10: Representative XAI & Uncertainty
        if xai:
            xai_html = (
                f"<p>Representative example (<strong>{_esc(xai['target_label'])}</strong>, checkpoint <code>{_esc(xai['checkpoint_name'])}</code>): "
                f"screening prob = <strong>{_fmt_num(xai['probability_positive'])}</strong>; midpoint-rule IG ({xai['ig_steps']} steps) completeness abs err = "
                f"<code>{_fmt_num(xai['ig_completeness_abs_error'], 6)}</code> (rel <code>{_fmt_num(xai['ig_completeness_rel_error'], 6)}</code>); "
                f"max occlusion prob drop (w={xai['occlusion_window_width']}) = <code>{_fmt_num(xai['occlusion_max_drop'], 6)}</code> at bin #{xai['occlusion_max_drop_bin']}.</p>"
                f"<p class='note'>{_esc(xai['disclaimer'])}</p>"
            )
        else:
            xai_html = '<p class="warn">Representative XAI snapshot omitted or unavailable.</p>'

        if unc:
            us = unc["summary"]
            sv = unc["seed42_verification"]
            lr = unc["cnn_vs_logreg"] or {}
            unc_html = (
                f"<p>Representative example (<strong>{_esc(unc['target_label'])}</strong>, group <code>{_esc(unc['ensemble_label'])}</code>): "
                f"5-seed mean = <strong>{_fmt_num(us['mean_probability'])}</strong> ± {_fmt_num(us['std_probability_ddof1'])} "
                f"(range [{_fmt_num(us['min_probability'])}, {_fmt_num(us['max_probability'])}], votes C:{us['votes_confirmed']}/FP:{us['votes_false_positive']}); "
                f"seed-42 match mode = <code>{_esc(sv.get('match_mode'))}</code> (Δ = <code>{_esc(sv.get('seed42_abs_diff'))}</code>); "
                f"saved LogReg = <code>{_fmt_num(lr.get('saved_logreg_prob'))}</code>.</p>"
                f"<p class='note'>{_esc(unc['distinction'])}</p>"
            )
        else:
            unc_html = '<p class="warn">Representative uncertainty snapshot omitted or unavailable.</p>'

        disclosures_li = "".join(f"<li>{_esc(x)}</li>" for x in d["mandatory_disclosures"])
        art_li = "".join(f"<li><code>{_esc(p)}</code></li>" for p in d["reproducibility_artifacts"])

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{_esc(d['report_title'])}</title>
<style>
  @page {{ size: A4; margin: 14mm; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; color: #0f172a; line-height: 1.45; margin: 0; padding: 20px; max-width: 900px; margin-inline: auto; font-size: 11px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; color: #0f172a; }}
  h2 {{ font-size: 13px; margin: 18px 0 6px; padding-bottom: 3px; border-bottom: 1.5px solid #cbd5e1; color: #0c4a6e; break-after: avoid; }}
  h3 {{ font-size: 11.5px; margin: 12px 0 4px; color: #1e293b; break-after: avoid; }}
  p {{ margin: 5px 0; }}
  ul {{ margin: 4px 0 6px 18px; padding: 0; }}
  li {{ margin-bottom: 2px; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 10px; background: #f1f5f9; padding: 1px 4px; border-radius: 3px; }}
  .meta {{ color: #475569; font-size: 10px; margin-bottom: 12px; }}
  .note {{ background: #f8fafc; border-left: 3px solid #0284c7; padding: 6px 10px; font-size: 10px; color: #334155; break-inside: avoid; }}
  .warn-box {{ background: #fffbeb; border: 1px solid #f59e0b; padding: 8px 10px; border-radius: 4px; margin: 8px 0; break-inside: avoid; }}
  .warn {{ color: #b45309; font-style: italic; }}
  table {{ width: 100%; border-collapse: collapse; margin: 6px 0 10px; font-size: 9.8px; break-inside: avoid; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 4px 6px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #0f172a; }}
  .no-print {{ margin-bottom: 12px; }}
  .print-btn {{ background: #0284c7; color: #fff; border: none; padding: 7px 14px; border-radius: 6px; font-size: 12px; cursor: pointer; font-weight: 600; }}
  @media print {{ body {{ padding: 0; max-width: none; }} .no-print {{ display: none; }} }}
</style>
</head>
<body>
  <div class="no-print"><button class="print-btn" onclick="window.print()">Print / Save as PDF</button></div>
  <h1>{_esc(d['report_title'])}</h1>
  <div class="meta">Version {_esc(d['report_version'])} · API {_esc(d['api_version'])} · Protocol {_esc(d['protocol_track_b'])} · Generated UTC: {_esc(d['generated_at_utc'])}</div>
  {warnings_html}

  <h2>1. Project Overview & Scientific Objective</h2>
  <p>{_esc(sec['overview']['objective'])}</p>

  <h2>2. NASA KOI Catalogue Provenance & Statistics</h2>
  {cat_html}

  <h2>3. Kepler DR25 Acquisition & 4. Preprocessing Methodology</h2>
  <p>Lossless DR25 long-cadence (<code>_llc.fits</code>, <code>BKJD = BJD - 2454833.0</code>) extraction preserves raw <code>TIME</code>, <code>PDCSAP_FLUX</code>, <code>SAP_QUALITY</code>, and quarter arrays. Transit windows are centered using KOI ephemerides (<code>min(max(4×Tdur, 0.20d), 0.48×P)</code>), resampled onto <code>(2, 101)</code> float32 arrays (ch0: shape-normalized relative flux; ch1: signed log relative flux).</p>
  {qual_html}

  <h2>5. Frozen CNN Architecture & Training Configuration</h2>
  {model_html}

  <h2>6–8. Track A / Track B Experimental Design, Metrics, CIs & Calibration</h2>
  {cmp_html}

  <h2>9. Explainable AI (XAI) Methodology & Representative Result</h2>
  {xai_html}

  <h2>10. Five-Seed Prediction Uncertainty & Representative Result</h2>
  {unc_html}

  <h2>11. False-Positive Diagnostic Limitations</h2>
  <p>Phase 2 heuristic indicators (odd/even depth, phase-0.5 dip, V/U morphology, ingress/egress symmetry, OOT scatter, sibling overlap, quality flags) are investigative screening aids only. Pixel-level centroid shifts, radial velocities, AO imaging/Gaia RUWE, and stellar parameters (T<sub>eff</sub>, log g, R<sub>*</sub>) are not computable from local files. Cross-quarter un-stitched global-median normalization can inflate OOT scatter and odd/even differences.</p>

  <h2>12. Reproducibility Identifiers (Relative Project Paths)</h2>
  <ul>{art_li}</ul>

  <h2>13. Mandatory Scientific Disclosures & Responsible Use</h2>
  <div class="warn-box"><ul>{disclosures_li}</ul></div>
</body>
</html>"""
