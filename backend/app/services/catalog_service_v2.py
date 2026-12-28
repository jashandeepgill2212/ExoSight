"""Read-only NASA KOI catalogue service for ExoSight V2 Candidate Explorer.

Loads the frozen local snapshot ``data/raw/koi_catalog.csv`` (9,564 rows) and
joins verifiable Track A / Track B membership metadata without mutating any
source file and without exposing absolute local filesystem paths.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from backend.app.config import PROJECT_ROOT

DEFAULT_CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"
DEFAULT_DOWNLOAD_INFO_PATH = PROJECT_ROOT / "data" / "metadata" / "koi_download_info.json"
DEFAULT_TRACKA_PILOT_PATH = PROJECT_ROOT / "data" / "metadata" / "pilot_targets.csv"
DEFAULT_TRACKA_SPLIT_PATH = (
    PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "trackA_split_reference_v2.json"
)
DEFAULT_TRACKB_LEDGER_B2_PATH = (
    PROJECT_ROOT / "data" / "metadata_v2" / "trackB" / "trackB_selection_ledger_b2.csv"
)
DEFAULT_TRACKB_QUEUE_PATH = (
    PROJECT_ROOT / "data" / "metadata_v2" / "trackB" / "selection_queue_v2.csv"
)
DEFAULT_TRACKB_SPLIT_PATH = (
    PROJECT_ROOT / "data" / "metadata_v2" / "trackB" / "trackB_split_reference_v2.json"
)
DEFAULT_TRACKB_B3_SUMMARY_PATH = (
    PROJECT_ROOT / "data" / "processed_v2" / "trackB" / "trackB_stageB3_summary.json"
)

ALLOWED_DISPOSITIONS = {"CONFIRMED", "CANDIDATE", "FALSE POSITIVE"}
ALLOWED_SORT_FIELDS = {
    "kepid": "kepid",
    "kepoi_name": "kepoi_name",
    "koi_disposition": "koi_disposition",
    "koi_period": "koi_period",
    "koi_depth": "koi_depth",
    "koi_duration": "koi_duration",
    "multiplicity": "multiplicity_on_kepid",
}
ALLOWED_TRACK_FILTERS = {"Track A", "Track B", "Track B Backup", "Unacquired"}
ALLOWED_ACQ_FILTERS = {
    "acquired_and_processed",
    "acquired_rejected_b3",
    "acquired_excluded_geometry",
    "backup_queue",
    "unacquired",
}
KOI_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{2,32}$")


class CatalogUnavailableError(RuntimeError):
    """Raised when the frozen local KOI catalogue cannot be loaded."""


def _clean_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


class CatalogServiceV2:
    """In-memory, read-only index over all 9,564 frozen NASA KOI rows."""

    def __init__(
        self,
        catalog_path: Path = DEFAULT_CATALOG_PATH,
        download_info_path: Path = DEFAULT_DOWNLOAD_INFO_PATH,
        tracka_pilot_path: Path = DEFAULT_TRACKA_PILOT_PATH,
        tracka_split_path: Path = DEFAULT_TRACKA_SPLIT_PATH,
        trackb_ledger_b2_path: Path = DEFAULT_TRACKB_LEDGER_B2_PATH,
        trackb_queue_path: Path = DEFAULT_TRACKB_QUEUE_PATH,
        trackb_split_path: Path = DEFAULT_TRACKB_SPLIT_PATH,
        trackb_b3_summary_path: Path = DEFAULT_TRACKB_B3_SUMMARY_PATH,
    ) -> None:
        self.catalog_path = catalog_path
        self.download_info_path = download_info_path
        self.tracka_pilot_path = tracka_pilot_path
        self.tracka_split_path = tracka_split_path
        self.trackb_ledger_b2_path = trackb_ledger_b2_path
        self.trackb_queue_path = trackb_queue_path
        self.trackb_split_path = trackb_split_path
        self.trackb_b3_summary_path = trackb_b3_summary_path

        self._df: Optional[pd.DataFrame] = None
        self._provenance: dict[str, Any] = {}
        self._summary: dict[str, Any] = {}
        self._load_error: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._df is not None

    def load(self) -> None:
        try:
            if not self.catalog_path.exists():
                raise CatalogUnavailableError("Frozen KOI catalogue file is missing.")
            df = pd.read_csv(self.catalog_path, comment="#", low_memory=False)
            required = {
                "kepid",
                "kepoi_name",
                "koi_disposition",
                "koi_period",
                "koi_time0bk",
                "koi_duration",
                "koi_depth",
            }
            missing = required - set(df.columns)
            if missing:
                raise CatalogUnavailableError(
                    f"KOI catalogue is missing required columns: {sorted(missing)}"
                )

            df["kepid"] = pd.to_numeric(df["kepid"], errors="coerce").astype("Int64")
            df["kepoi_name"] = df["kepoi_name"].astype(str).str.strip()
            df["koi_disposition"] = df["koi_disposition"].astype(str).str.strip().str.upper()
            for col in ("koi_period", "koi_time0bk", "koi_duration", "koi_depth"):
                df[col] = pd.to_numeric(df[col], errors="coerce")

            # Multiplicity on each host KIC across the full frozen catalogue.
            mult_map = df.groupby("kepid")["kepoi_name"].count().to_dict()
            df["multiplicity_on_kepid"] = df["kepid"].map(mult_map).fillna(0).astype(int)

            # Track A membership (read-only).
            trA_rep_kois: set[str] = set()
            trA_split_by_kic: dict[int, str] = {}
            trA_excl_kics: set[int] = set()
            if self.tracka_pilot_path.exists():
                tp = pd.read_csv(self.tracka_pilot_path)
                trA_rep_kois = set(tp["kepoi_name"].astype(str).str.strip())
            if self.tracka_split_path.exists():
                spA = json.loads(self.tracka_split_path.read_text(encoding="utf-8"))
                for sn in ("train", "val", "test"):
                    for k in spA.get(f"{sn}_kepids", []):
                        trA_split_by_kic[int(k)] = sn
                for ex in spA.get("excluded", []):
                    ex_k = ex.get("kepid") if isinstance(ex, dict) else ex
                    if ex_k is not None:
                        trA_excl_kics.add(int(ex_k))
                        trA_split_by_kic[int(ex_k)] = "excluded"

            # Track B membership (read-only).
            trB_rep_kois: set[str] = set()
            trB_acquired_kics: set[int] = set()
            trB_split_by_kic: dict[int, str] = {}
            trB_rejected_b3_kics: set[int] = set()
            trB_backup_kics: set[int] = set()
            if self.trackb_ledger_b2_path.exists():
                led = pd.read_csv(self.trackb_ledger_b2_path)
                inc = led.loc[led["final_inclusion_status"] == "included"]
                trB_acquired_kics = set(inc["kepid"].astype(int).tolist())
                trB_rep_kois = set(inc["representative_kepoi"].astype(str).str.strip().tolist())
            if self.trackb_queue_path.exists():
                qdf = pd.read_csv(self.trackb_queue_path, usecols=["kepid", "queue_role"])
                bk = qdf.loc[qdf["queue_role"] != "primary", "kepid"].astype(int)
                trB_backup_kics = set(bk.tolist())
            if self.trackb_split_path.exists():
                spB = json.loads(self.trackb_split_path.read_text(encoding="utf-8"))
                for sn in ("train", "val", "test"):
                    for k in spB.get(f"{sn}_kepids", []):
                        trB_split_by_kic[int(k)] = sn
            if self.trackb_b3_summary_path.exists():
                b3s = json.loads(self.trackb_b3_summary_path.read_text(encoding="utf-8"))
                run_a = b3s.get("runs", {}).get("default_policyA", {})
                for rt in run_a.get("rejected_targets", []):
                    trB_rejected_b3_kics.add(int(rt["kepid"]))

            cohort_tracks: list[str] = []
            acq_statuses: list[str] = []
            splits: list[Optional[str]] = []
            is_rep: list[bool] = []
            for row in df.itertuples(index=False):
                k_val = int(row.kepid) if pd.notna(row.kepid) else -1
                koi = str(row.kepoi_name)
                if k_val in trA_split_by_kic:
                    cohort_tracks.append("Track A")
                    splits.append(trA_split_by_kic[k_val])
                    is_rep.append(koi in trA_rep_kois)
                    if k_val in trA_excl_kics:
                        acq_statuses.append("acquired_excluded_geometry")
                    else:
                        acq_statuses.append("acquired_and_processed")
                elif k_val in trB_acquired_kics:
                    cohort_tracks.append("Track B")
                    splits.append(trB_split_by_kic.get(k_val))
                    is_rep.append(koi in trB_rep_kois)
                    if k_val in trB_rejected_b3_kics:
                        acq_statuses.append("acquired_rejected_b3")
                    else:
                        acq_statuses.append("acquired_and_processed")
                elif k_val in trB_backup_kics:
                    cohort_tracks.append("Track B Backup")
                    splits.append(None)
                    is_rep.append(False)
                    acq_statuses.append("backup_queue")
                else:
                    cohort_tracks.append("Unacquired")
                    splits.append(None)
                    is_rep.append(False)
                    acq_statuses.append("unacquired")

            df["cohort_track"] = cohort_tracks
            df["acquisition_status"] = acq_statuses
            df["split"] = splits
            df["is_representative_koi"] = is_rep
            df["kepid_str"] = df["kepid"].astype(str)
            df["kepoi_upper"] = df["kepoi_name"].str.upper()

            retrieval_ts = "2026-12-26"
            source_table = "cumulative"
            if self.download_info_path.exists():
                dinfo = json.loads(self.download_info_path.read_text(encoding="utf-8"))
                retrieval_ts = str(dinfo.get("download_timestamp_utc", retrieval_ts))

            disp_counts = df["koi_disposition"].value_counts().to_dict()
            track_counts = df["cohort_track"].value_counts().to_dict()
            acq_counts = df["acquisition_status"].value_counts().to_dict()

            self._df = df
            self._provenance = {
                "source_name": "NASA Exoplanet Archive — Kepler Objects of Interest (KOI) Cumulative Table",
                "source_table": source_table,
                "snapshot_retrieved_utc": retrieval_ts,
                "is_live_feed": False,
                "label_column": "koi_disposition",
                "release_alignment_status": "unverified_cumulative_vs_dr25",
                "provenance_note": (
                    "This is a frozen cumulative NASA KOI snapshot retrieved on 2026-12-26 (not a live feed). "
                    "Cumulative koi_disposition has NOT been verified as equivalent to DR25-specific Robovetter disposition."
                ),
            }
            self._summary = {
                "total_rows": int(len(df)),
                "unique_kepids": int(df["kepid"].nunique(dropna=True)),
                "disposition_counts": {str(k): int(v) for k, v in disp_counts.items()},
                "cohort_track_counts_rows": {str(k): int(v) for k, v in track_counts.items()},
                "acquisition_status_counts_rows": {str(k): int(v) for k, v in acq_counts.items()},
                "missing_value_counts": {
                    col: int(df[col].isna().sum())
                    for col in ("koi_period", "koi_time0bk", "koi_duration", "koi_depth")
                },
            }
            self._load_error = None
        except Exception as exc:
            self._df = None
            self._load_error = str(exc)

    def _ensure_loaded(self) -> pd.DataFrame:
        if self._df is None:
            raise CatalogUnavailableError(self._load_error or "KOI catalogue service is unavailable.")
        return self._df

    def _row_to_dict(self, row: pd.Series) -> dict[str, Any]:
        return {
            "kepid": int(row["kepid"]) if pd.notna(row["kepid"]) else None,
            "kepoi_name": str(row["kepoi_name"]),
            "koi_disposition": str(row["koi_disposition"]),
            "koi_period_days": _clean_float(row["koi_period"]),
            "koi_time0bk_bkjd": _clean_float(row["koi_time0bk"]),
            "koi_duration_hours": _clean_float(row["koi_duration"]),
            "koi_depth_ppm": _clean_float(row["koi_depth"]),
            "multiplicity_on_kepid": int(row["multiplicity_on_kepid"]),
            "cohort_track": str(row["cohort_track"]),
            "acquisition_status": str(row["acquisition_status"]),
            "split": str(row["split"]) if pd.notna(row["split"]) and row["split"] is not None else None,
            "is_representative_koi": bool(row["is_representative_koi"]),
        }

    def query_candidates(
        self,
        q: Optional[str] = None,
        disposition: Optional[str] = None,
        track: Optional[str] = None,
        acquisition_status: Optional[str] = None,
        period_min: Optional[float] = None,
        period_max: Optional[float] = None,
        depth_min: Optional[float] = None,
        depth_max: Optional[float] = None,
        duration_min: Optional[float] = None,
        duration_max: Optional[float] = None,
        sort_by: str = "kepid",
        sort_dir: str = "asc",
        page: int = 1,
        page_size: int = 25,
    ) -> dict[str, Any]:
        df = self._ensure_loaded()
        mask = pd.Series(True, index=df.index)

        if q:
            needle = q.strip()
            if needle:
                nu = needle.upper()
                mask &= df["kepid_str"].str.contains(needle, regex=False) | df["kepoi_upper"].str.contains(nu, regex=False)
        if disposition:
            mask &= df["koi_disposition"] == disposition.strip().upper()
        if track:
            mask &= df["cohort_track"] == track.strip()
        if acquisition_status:
            mask &= df["acquisition_status"] == acquisition_status.strip()
        if period_min is not None:
            mask &= df["koi_period"].notna() & (df["koi_period"] >= period_min)
        if period_max is not None:
            mask &= df["koi_period"].notna() & (df["koi_period"] <= period_max)
        if depth_min is not None:
            mask &= df["koi_depth"].notna() & (df["koi_depth"] >= depth_min)
        if depth_max is not None:
            mask &= df["koi_depth"].notna() & (df["koi_depth"] <= depth_max)
        if duration_min is not None:
            mask &= df["koi_duration"].notna() & (df["koi_duration"] >= duration_min)
        if duration_max is not None:
            mask &= df["koi_duration"].notna() & (df["koi_duration"] <= duration_max)

        filtered = df.loc[mask]
        sort_col = ALLOWED_SORT_FIELDS[sort_by]
        ascending = sort_dir == "asc"
        sorted_df = filtered.sort_values(by=sort_col, ascending=ascending, na_position="last", kind="mergesort")

        total_filtered = int(len(sorted_df))
        total_pages = max(1, math.ceil(total_filtered / page_size))
        start = (page - 1) * page_size
        end = start + page_size
        page_df = sorted_df.iloc[start:end]

        return {
            "provenance": self._provenance,
            "catalogue_summary": self._summary,
            "pagination": {
                "page": page,
                "page_size": page_size,
                "total_matching": total_filtered,
                "total_pages": total_pages,
            },
            "filters_applied": {
                "q": q,
                "disposition": disposition,
                "track": track,
                "acquisition_status": acquisition_status,
                "period_min": period_min,
                "period_max": period_max,
                "depth_min": depth_min,
                "depth_max": depth_max,
                "duration_min": duration_min,
                "duration_max": duration_max,
                "sort_by": sort_by,
                "sort_dir": sort_dir,
            },
            "items": [self._row_to_dict(r) for _, r in page_df.iterrows()],
        }

    def get_candidate(self, koi_id: str) -> Optional[dict[str, Any]]:
        df = self._ensure_loaded()
        key = koi_id.strip().upper()
        hit = df.loc[df["kepoi_upper"] == key]
        if hit.empty:
            return None
        row = hit.iloc[0]
        kepid = int(row["kepid"]) if pd.notna(row["kepid"]) else None
        siblings: list[dict[str, Any]] = []
        if kepid is not None:
            sib_df = df.loc[(df["kepid"] == kepid) & (df["kepoi_upper"] != key)].sort_values("kepoi_name")
            siblings = [self._row_to_dict(sr) for _, sr in sib_df.iterrows()]

        return {
            "provenance": self._provenance,
            "candidate": self._row_to_dict(row),
            "siblings_on_host_star": siblings,
            "unavailable_fields_note": (
                "Fields shown as null are genuinely absent or non-finite in the frozen cumulative KOI CSV; "
                "values are never imputed or fabricated."
            ),
        }
