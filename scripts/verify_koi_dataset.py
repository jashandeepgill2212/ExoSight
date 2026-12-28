"""Verify the authenticity, schema, and quality of data/raw/koi_catalog.csv.

Checks performed:
- File existence and non-zero size
- Successful Pandas CSV loading
- Total row and column counts
- Presence of all required KOI fields
- Missing value counts per column
- Exact duplicate rows and duplicate kepoi_name identifiers
- Unique Kepler target IDs (kepid) and multi-KOI star count
- Unique KOI identifiers (kepoi_name)
- Distribution of koi_disposition classes
- Invalid or missing Kepler target IDs
- Invalid koi_period, koi_time0bk, koi_duration, and koi_depth values

Outputs:
- Human-readable PASS / WARNING / FAIL report to stdout
- Machine-readable JSON report to data/metadata/koi_dataset_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "data" / "metadata" / "koi_dataset_report.json"

REQUIRED_COLUMNS = [
    "kepid",
    "kepoi_name",
    "koi_disposition",
    "koi_period",
    "koi_time0bk",
    "koi_duration",
    "koi_depth",
]

POSITIVE_NUMERIC_COLUMNS = ["koi_period", "koi_duration", "koi_depth"]
EXPECTED_DISPOSITIONS = {"CONFIRMED", "CANDIDATE", "FALSE POSITIVE"}


def record_check(
    checks: list[dict[str, Any]],
    name: str,
    status: str,
    detail: str,
    metrics: dict[str, Any] | None = None,
) -> None:
    """Append a structured verification check result."""
    entry: dict[str, Any] = {
        "name": name,
        "status": status,
        "detail": detail,
    }
    if metrics:
        entry["metrics"] = metrics
    checks.append(entry)


def analyze_positive_column(series: pd.Series) -> dict[str, Any]:
    """Compute missing, non-numeric, infinite, and non-positive counts."""
    total = len(series)
    raw_missing = int(series.isna().sum())
    numeric = pd.to_numeric(series, errors="coerce")
    non_numeric = int(numeric.isna().sum() - raw_missing)
    infinite = int(np.isinf(numeric.dropna()).sum())
    finite_vals = numeric[np.isfinite(numeric)]
    zero_count = int((finite_vals == 0).sum())
    negative_count = int((finite_vals < 0).sum())
    valid_vals = finite_vals[finite_vals > 0]

    stats: dict[str, Any] = {
        "total_rows": total,
        "missing_count": raw_missing,
        "non_numeric_count": non_numeric,
        "infinite_count": infinite,
        "zero_count": zero_count,
        "negative_count": negative_count,
        "invalid_total": raw_missing + non_numeric + infinite + zero_count + negative_count,
        "valid_positive_count": int(len(valid_vals)),
    }
    if len(valid_vals) > 0:
        stats["min"] = float(valid_vals.min())
        stats["median"] = float(valid_vals.median())
        stats["max"] = float(valid_vals.max())
        stats["p99"] = float(valid_vals.quantile(0.99))
    return stats


def verify_koi_dataset(
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Run all dataset verification checks and write a JSON report."""
    checks: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog_path": str(catalog_path),
        "required_columns": REQUIRED_COLUMNS,
        "overall_status": "FAIL",
        "checks": checks,
    }

    # 1. File existence
    if not catalog_path.is_file():
        record_check(
            checks,
            "file_exists",
            "FAIL",
            f"Catalogue file not found at {catalog_path}. "
            "Run scripts/download_koi_catalog.py or download from NASA Exoplanet Archive.",
        )
        _save_report(report, report_path)
        return report

    file_size = catalog_path.stat().st_size
    if file_size == 0:
        record_check(checks, "file_exists", "FAIL", "Catalogue file exists but is empty (0 bytes).")
        _save_report(report, report_path)
        return report

    record_check(
        checks,
        "file_exists",
        "PASS",
        f"Found catalogue file ({file_size / 1024:.1f} KB).",
        {"file_size_bytes": file_size},
    )

    # 2. Load with Pandas
    try:
        df = pd.read_csv(catalog_path, comment="#", low_memory=False)
    except Exception as exc:
        record_check(checks, "pandas_load", "FAIL", f"Failed to load CSV with Pandas: {exc}")
        _save_report(report, report_path)
        return report

    row_count, col_count = df.shape
    report["summary"] = {
        "row_count": int(row_count),
        "column_count": int(col_count),
        "columns": list(df.columns),
    }

    if row_count == 0:
        record_check(checks, "pandas_load", "FAIL", "CSV loaded with Pandas but has 0 rows.")
        _save_report(report, report_path)
        return report

    record_check(
        checks,
        "pandas_load",
        "PASS",
        f"Loaded {row_count:,} rows and {col_count} columns successfully.",
        {"row_count": int(row_count), "column_count": int(col_count)},
    )

    # 3. Required columns
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        record_check(
            checks,
            "required_columns",
            "FAIL",
            f"Missing required columns: {', '.join(missing_cols)}.",
            {"missing_columns": missing_cols},
        )
        _save_report(report, report_path)
        return report

    record_check(
        checks,
        "required_columns",
        "PASS",
        f"All {len(REQUIRED_COLUMNS)} required columns are present.",
        {"present_columns": REQUIRED_COLUMNS},
    )

    # 4. Missing values
    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    missing_pct = {
        col: round((count / row_count) * 100.0, 2) for col, count in missing_counts.items()
    }
    report["missing_values"] = {"counts": missing_counts, "percentages": missing_pct}
    total_missing_required = sum(missing_counts[col] for col in REQUIRED_COLUMNS)
    if total_missing_required == 0:
        record_check(
            checks,
            "missing_values",
            "PASS",
            "No missing values in any required column.",
        )
    else:
        nonzero_cols = {
            col: f"{missing_counts[col]} ({missing_pct[col]}%)"
            for col in REQUIRED_COLUMNS
            if missing_counts[col] > 0
        }
        record_check(
            checks,
            "missing_values",
            "WARNING",
            f"Found missing values in required columns (expected in raw NASA data): {nonzero_cols}.",
            {"required_missing_total": total_missing_required, "by_column": missing_counts},
        )

    # 5. Duplicate records
    exact_duplicates = int(df.duplicated().sum())
    dup_koi_names = int(df["kepoi_name"].dropna().duplicated().sum())
    report["duplicates"] = {
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_kepoi_name": dup_koi_names,
    }
    if exact_duplicates == 0 and dup_koi_names == 0:
        record_check(
            checks,
            "duplicate_records",
            "PASS",
            "No exact duplicate rows or duplicate kepoi_name identifiers found.",
        )
    else:
        record_check(
            checks,
            "duplicate_records",
            "FAIL" if exact_duplicates > 0 else "WARNING",
            f"Exact duplicate rows: {exact_duplicates}; duplicate kepoi_name entries: {dup_koi_names}.",
            report["duplicates"],
        )

    # 6. Unique Kepler target IDs & validity
    kepid_numeric = pd.to_numeric(df["kepid"], errors="coerce")
    kepid_missing = int(df["kepid"].isna().sum())
    kepid_non_numeric = int(kepid_numeric.isna().sum() - kepid_missing)
    kepid_non_positive = int((kepid_numeric.dropna() <= 0).sum())
    kepid_non_integer = int(
        (kepid_numeric.dropna() != np.floor(kepid_numeric.dropna())).sum()
    )
    kepid_invalid_total = kepid_missing + kepid_non_numeric + kepid_non_positive + kepid_non_integer
    valid_kepids = kepid_numeric[
        kepid_numeric.notna() & (kepid_numeric > 0) & (kepid_numeric == np.floor(kepid_numeric))
    ].astype("int64")
    unique_kepids = int(valid_kepids.nunique())
    kois_per_star = valid_kepids.value_counts()
    multi_koi_stars = int((kois_per_star > 1).sum())
    max_kois_on_star = int(kois_per_star.max()) if len(kois_per_star) > 0 else 0

    report["identifiers"] = {
        "unique_kepid": unique_kepids,
        "multi_koi_stars": multi_koi_stars,
        "max_kois_per_star": max_kois_on_star,
        "unique_kepoi_name": int(df["kepoi_name"].dropna().astype(str).str.strip().nunique()),
        "kepid_validation": {
            "missing": kepid_missing,
            "non_numeric": kepid_non_numeric,
            "non_positive": kepid_non_positive,
            "non_integer": kepid_non_integer,
            "invalid_total": kepid_invalid_total,
        },
    }

    if kepid_invalid_total == 0:
        record_check(
            checks,
            "valid_kepid",
            "PASS",
            f"All Kepler target IDs are valid positive integers ({unique_kepids:,} unique targets; "
            f"{multi_koi_stars:,} stars host multiple KOIs, max {max_kois_on_star}).",
            report["identifiers"],
        )
    else:
        record_check(
            checks,
            "valid_kepid",
            "WARNING",
            f"Found {kepid_invalid_total} invalid/missing kepid values.",
            report["identifiers"]["kepid_validation"],
        )

    # 7. Unique KOI identifiers
    kepoi_clean = df["kepoi_name"].dropna().astype(str).str.strip()
    kepoi_missing = int(df["kepoi_name"].isna().sum() + (kepoi_clean == "").sum())
    unique_kepoi = int(kepoi_clean[kepoi_clean != ""].nunique())
    if kepoi_missing == 0 and unique_kepoi == row_count:
        record_check(
            checks,
            "unique_kepoi_name",
            "PASS",
            f"All {unique_kepoi:,} KOI identifiers (kepoi_name) are present and unique.",
        )
    else:
        record_check(
            checks,
            "unique_kepoi_name",
            "WARNING",
            f"Unique kepoi_name count: {unique_kepoi:,} / {row_count:,} rows "
            f"(missing/blank: {kepoi_missing}).",
        )

    # 8. Class distribution (koi_disposition)
    disp_series = df["koi_disposition"].fillna("MISSING").astype(str).str.strip()
    disp_counts = {str(k): int(v) for k, v in disp_series.value_counts().items()}
    disp_pct = {k: round((v / row_count) * 100.0, 2) for k, v in disp_counts.items()}
    unexpected_disps = sorted(set(disp_counts.keys()) - EXPECTED_DISPOSITIONS)
    report["class_distribution"] = {
        "counts": disp_counts,
        "percentages": disp_pct,
        "unexpected_labels": unexpected_disps,
    }
    if not unexpected_disps:
        record_check(
            checks,
            "class_distribution",
            "PASS",
            f"All dispositions match expected NASA classes: {disp_counts}.",
            report["class_distribution"],
        )
    else:
        record_check(
            checks,
            "class_distribution",
            "WARNING",
            f"Unexpected or missing koi_disposition labels found: {unexpected_disps}.",
            report["class_distribution"],
        )

    # 9. Physical parameter validity checks (period, duration, depth, time0bk)
    param_stats: dict[str, Any] = {}
    for col in POSITIVE_NUMERIC_COLUMNS:
        stats = analyze_positive_column(df[col])
        param_stats[col] = stats
        if stats["invalid_total"] == 0:
            record_check(
                checks,
                f"valid_{col}",
                "PASS",
                f"All {stats['valid_positive_count']:,} {col} values are finite and > 0 "
                f"(min={stats['min']:.4g}, median={stats['median']:.4g}, max={stats['max']:.4g}).",
                stats,
            )
        else:
            record_check(
                checks,
                f"valid_{col}",
                "WARNING",
                f"{col} has {stats['invalid_total']} invalid/missing values "
                f"(missing={stats['missing_count']}, non_num={stats['non_numeric_count']}, "
                f"inf={stats['infinite_count']}, zero={stats['zero_count']}, "
                f"neg={stats['negative_count']}). These must be handled in Phase 4 preprocessing.",
                stats,
            )

    # Also check koi_time0bk (epoch can legitimately be positive/negative BJD-2454833, just must be finite)
    t0_missing = int(df["koi_time0bk"].isna().sum())
    t0_num = pd.to_numeric(df["koi_time0bk"], errors="coerce")
    t0_non_num = int(t0_num.isna().sum() - t0_missing)
    t0_inf = int(np.isinf(t0_num.dropna()).sum())
    t0_invalid = t0_missing + t0_non_num + t0_inf
    t0_valid = t0_num[np.isfinite(t0_num)]
    param_stats["koi_time0bk"] = {
        "total_rows": int(row_count),
        "missing_count": t0_missing,
        "non_numeric_count": t0_non_num,
        "infinite_count": t0_inf,
        "invalid_total": t0_invalid,
        "valid_finite_count": int(len(t0_valid)),
        "min": float(t0_valid.min()) if len(t0_valid) else None,
        "median": float(t0_valid.median()) if len(t0_valid) else None,
        "max": float(t0_valid.max()) if len(t0_valid) else None,
    }
    if t0_invalid == 0:
        record_check(
            checks,
            "valid_koi_time0bk",
            "PASS",
            f"All {len(t0_valid):,} koi_time0bk values are finite.",
            param_stats["koi_time0bk"],
        )
    else:
        record_check(
            checks,
            "valid_koi_time0bk",
            "WARNING",
            f"koi_time0bk has {t0_invalid} missing/non-finite values.",
            param_stats["koi_time0bk"],
        )

    report["parameter_stats"] = param_stats

    # Count complete, physically valid rows (useful preview for Phase 3-4)
    valid_mask = (
        df["kepid"].notna()
        & (kepid_numeric > 0)
        & df["kepoi_name"].notna()
        & df["koi_disposition"].isin(EXPECTED_DISPOSITIONS)
        & np.isfinite(pd.to_numeric(df["koi_period"], errors="coerce"))
        & (pd.to_numeric(df["koi_period"], errors="coerce") > 0)
        & np.isfinite(t0_num)
        & np.isfinite(pd.to_numeric(df["koi_duration"], errors="coerce"))
        & (pd.to_numeric(df["koi_duration"], errors="coerce") > 0)
        & np.isfinite(pd.to_numeric(df["koi_depth"], errors="coerce"))
        & (pd.to_numeric(df["koi_depth"], errors="coerce") > 0)
    )
    complete_valid_rows = int(valid_mask.sum())
    complete_by_class = {
        str(k): int(v) for k, v in df.loc[valid_mask, "koi_disposition"].value_counts().items()
    }
    report["summary"]["complete_valid_rows"] = complete_valid_rows
    report["summary"]["complete_valid_by_class"] = complete_by_class

    statuses = {c["status"] for c in checks}
    if "FAIL" in statuses:
        report["overall_status"] = "FAIL"
    elif "WARNING" in statuses:
        report["overall_status"] = "WARNING"
    else:
        report["overall_status"] = "PASS"

    _save_report(report, report_path)
    return report


def _save_report(report: dict[str, Any], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def print_report(report: dict[str, Any], report_path: Path) -> None:
    print("=" * 72)
    print("NASA KOI DATASET VERIFICATION REPORT")
    print("=" * 72)
    print(f"Catalogue File : {report['catalog_path']}")
    print(f"Generated (UTC): {report['generated_at_utc']}")
    print(f"Overall Status : {report['overall_status']}")
    print("-" * 72)
    for chk in report["checks"]:
        tag = f"[{chk['status']}]"
        print(f"{tag:<10} {chk['name']}: {chk['detail']}")

    if "summary" in report and "class_distribution" in report:
        print("-" * 72)
        print("CLASS DISTRIBUTION (koi_disposition):")
        for label, count in report["class_distribution"]["counts"].items():
            pct = report["class_distribution"]["percentages"][label]
            print(f"  {label:<16} {count:>6,}  ({pct:>5.2f}%)")
        print(
            f"\nComplete & physically valid rows (all 7 required fields): "
            f"{report['summary'].get('complete_valid_rows', 0):,} / "
            f"{report['summary']['row_count']:,}"
        )
        print("Complete valid rows by class:")
        for label, count in report["summary"].get("complete_valid_by_class", {}).items():
            print(f"  {label:<16} {count:>6,}")
    print("-" * 72)
    print(f"JSON report saved to: {report_path}")
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify data/raw/koi_catalog.csv.")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = verify_koi_dataset(catalog_path=args.catalog, report_path=args.report)
    print_report(result, args.report)
    raise SystemExit(1 if result["overall_status"] == "FAIL" else 0)
