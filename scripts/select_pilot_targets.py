"""Select a reproducible, leak-free pilot subset of NASA KOI targets.

Selection rules:
- Source: data/raw/koi_catalog.csv (authentic NASA Exoplanet Archive records only).
- Classes: 50 CONFIRMED and 50 FALSE POSITIVE KOIs (CANDIDATE kept separate).
- Validity: valid positive integer kepid, non-blank kepoi_name, finite koi_period > 0,
  finite koi_time0bk, finite koi_duration > 0, and finite koi_depth > 0.
- Uniqueness: strictly one KOI per unique kepid across BOTH classes combined so no
  Kepler target star is duplicated or shared between classes.
- Transparency: retains all 7 KOI columns plus total KOIs on that star in the full
  catalogue (kois_on_target_count), other dispositions on the same star, and seed.
- Safety: refuses to overwrite an existing pilot_targets.csv unless --force is set.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "metadata" / "pilot_targets.csv"

REQUIRED_COLUMNS = [
    "kepid",
    "kepoi_name",
    "koi_disposition",
    "koi_period",
    "koi_time0bk",
    "koi_duration",
    "koi_depth",
]

TARGET_CLASSES = ["CONFIRMED", "FALSE POSITIVE"]


def select_pilot_targets(
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    per_class: int = 50,
    seed: int = 42,
    force: bool = False,
) -> int:
    if not catalog_path.is_file():
        print(f"[FAIL] KOI catalogue not found at {catalog_path}.")
        return 1

    if output_path.exists() and not force:
        existing = pd.read_csv(output_path)
        print(
            f"[SKIP] Pilot target file already exists at {output_path} "
            f"({len(existing)} rows)."
        )
        print("       Refusing to overwrite without --force.")
        return 0

    df = pd.read_csv(catalog_path, comment="#", low_memory=False)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        print(f"[FAIL] Missing required columns: {', '.join(missing_cols)}")
        return 1

    # Compute target-level multiplicity across the ENTIRE authentic catalogue
    # so downstream preprocessing knows if a star hosts multiple KOIs.
    full_kepid = pd.to_numeric(df["kepid"], errors="coerce")
    valid_full = df.loc[full_kepid.notna() & (full_kepid > 0)].copy()
    valid_full["kepid"] = full_kepid.loc[valid_full.index].astype("int64")

    kois_per_target = valid_full.groupby("kepid")["kepoi_name"].count().to_dict()
    disps_per_target = (
        valid_full.groupby("kepid")["koi_disposition"]
        .apply(lambda s: "|".join(sorted(set(s.dropna().astype(str).str.strip()))))
        .to_dict()
    )

    # Filter to valid binary-class records with valid orbital/transit parameters.
    work = df.copy()
    work["kepid_num"] = pd.to_numeric(work["kepid"], errors="coerce")
    work["kepoi_name"] = work["kepoi_name"].astype(str).str.strip()
    work["koi_disposition"] = work["koi_disposition"].astype(str).str.strip()

    for col in ["koi_period", "koi_time0bk", "koi_duration", "koi_depth"]:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    valid_mask = (
        work["koi_disposition"].isin(TARGET_CLASSES)
        & work["kepid_num"].notna()
        & (work["kepid_num"] > 0)
        & (work["kepid_num"] == np.floor(work["kepid_num"]))
        & (work["kepoi_name"] != "")
        & (work["kepoi_name"].str.lower() != "nan")
        & np.isfinite(work["koi_period"])
        & (work["koi_period"] > 0)
        & np.isfinite(work["koi_time0bk"])
        & np.isfinite(work["koi_duration"])
        & (work["koi_duration"] > 0)
        & np.isfinite(work["koi_depth"])
        & (work["koi_depth"] > 0)
    )

    eligible = work.loc[valid_mask].copy()
    eligible["kepid"] = eligible["kepid_num"].astype("int64")
    eligible = eligible.drop(columns=["kepid_num"])

    rng = np.random.default_rng(seed)

    # Report raw eligible pool per class before uniqueness deduplication.
    print("=" * 72)
    print("PILOT TARGET SELECTION (PHASE 3)")
    print("=" * 72)
    print(f"Catalogue source : {catalog_path}")
    print(f"Random seed      : {seed}")
    print(f"Requested/class  : {per_class}")
    for cls in TARGET_CLASSES:
        cls_df = eligible.loc[eligible["koi_disposition"] == cls]
        print(
            f"Eligible {cls:<15}: {len(cls_df):,} KOIs "
            f"({cls_df['kepid'].nunique():,} unique kepid)"
        )

    # Shuffle reproducibly, then pick one KOI per unique kepid globally so no star
    # appears in both classes or twice in the same class.
    # For stars with multiple KOIs, sorting within shuffled order naturally picks
    # one random KOI per star while keeping everything reproducible.
    shuffled_idx = rng.permutation(eligible.index.to_numpy())
    shuffled = eligible.loc[shuffled_idx]

    # Sample CONFIRMED first from unique stars, then FALSE POSITIVE from remaining stars.
    selected_parts: list[pd.DataFrame] = []
    used_kepids: set[int] = set()

    for cls in TARGET_CLASSES:
        cls_pool = shuffled.loc[
            (shuffled["koi_disposition"] == cls) & (~shuffled["kepid"].isin(used_kepids))
        ].drop_duplicates(subset=["kepid"], keep="first")

        available = len(cls_pool)
        take = min(per_class, available)
        if take < per_class:
            print(
                f"[WARN] Only {available} unique {cls} targets available "
                f"(requested {per_class}). Selecting {take}."
            )
        chosen = cls_pool.iloc[:take].copy()
        used_kepids.update(chosen["kepid"].tolist())
        selected_parts.append(chosen)

    selected = pd.concat(selected_parts, ignore_index=True)

    # Add transparent KOI-level / star-level metadata.
    selected["kois_on_target_count"] = selected["kepid"].map(kois_per_target).astype("int64")
    selected["all_dispositions_on_target"] = selected["kepid"].map(disps_per_target)
    selected["selection_seed"] = seed

    # Sort cleanly by disposition then kepid for readability.
    selected = selected.sort_values(
        by=["koi_disposition", "kepid", "kepoi_name"], ascending=[True, True, True]
    ).reset_index(drop=True)

    output_cols = REQUIRED_COLUMNS + [
        "kois_on_target_count",
        "all_dispositions_on_target",
        "selection_seed",
    ]
    selected = selected[output_cols]

    # Final integrity assertions.
    assert selected["kepid"].nunique() == len(selected), "Duplicate kepid found in pilot selection!"
    assert selected["kepoi_name"].nunique() == len(selected), "Duplicate kepoi_name found!"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output_path, index=False)

    print("-" * 72)
    print(f"Selected total   : {len(selected)} KOIs ({selected['kepid'].nunique()} unique kepid)")
    for cls, count in selected["koi_disposition"].value_counts().items():
        multi_cnt = int(
            (selected.loc[selected["koi_disposition"] == cls, "kois_on_target_count"] > 1).sum()
        )
        print(f"  {cls:<15}: {count} (of which {multi_cnt} belong to multi-KOI stars)")
    print(f"Saved to         : {output_path}")
    print("=" * 72)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select pilot KOI targets for Phase 3.")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(
        select_pilot_targets(
            catalog_path=args.catalog,
            output_path=args.output,
            per_class=args.per_class,
            seed=args.seed,
            force=args.force,
        )
    )
