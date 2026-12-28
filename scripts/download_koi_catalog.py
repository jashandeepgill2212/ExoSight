"""Download the official NASA Exoplanet Archive cumulative KOI catalogue.

Endpoint:
    https://exoplanetarchive.ipac.caltech.edu/TAP/sync

Saves the authentic unmodified CSV to:
    data/raw/koi_catalog.csv

Safety checks:
- Refuses to overwrite a valid existing catalogue unless --force is explicitly provided.
- Uses a configurable HTTP timeout and handles network/HTTP errors gracefully.
- Validates HTTP status, non-HTML CSV structure, required columns, and non-empty rows
  in memory before writing to disk.
- Writes download provenance metadata to data/metadata/koi_download_info.json.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"
DOWNLOAD_INFO_PATH = PROJECT_ROOT / "data" / "metadata" / "koi_download_info.json"

KOI_TAP_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    "query=select+kepid%2Ckepoi_name%2Ckoi_disposition%2Ckoi_period%2C"
    "koi_time0bk%2Ckoi_duration%2Ckoi_depth+from+cumulative&format=csv"
)

REQUIRED_COLUMNS = [
    "kepid",
    "kepoi_name",
    "koi_disposition",
    "koi_period",
    "koi_time0bk",
    "koi_duration",
    "koi_depth",
]


def validate_csv_text(text: str) -> tuple[bool, str, list[str], int]:
    """Validate that the downloaded payload is a non-empty KOI CSV."""
    stripped = text.lstrip()
    if not stripped:
        return False, "Downloaded response body is empty.", [], 0

    lower_head = stripped[:200].lower()
    if lower_head.startswith("<!doctype html") or lower_head.startswith("<html"):
        return False, "Server returned HTML instead of CSV data.", [], 0
    if lower_head.startswith("error") or "<votable" in lower_head:
        return False, "Server returned an error or non-CSV TAP response.", [], 0

    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        return False, "CSV contains no header row.", [], 0

    normalized_header = [col.strip() for col in header]
    missing = [col for col in REQUIRED_COLUMNS if col not in normalized_header]
    if missing:
        return (
            False,
            f"CSV is missing required columns: {', '.join(missing)}",
            normalized_header,
            0,
        )

    row_count = sum(1 for row in reader if any(cell.strip() for cell in row))
    if row_count == 0:
        return False, "CSV contains a header row but zero data rows.", normalized_header, 0

    return True, "Valid KOI CSV payload.", normalized_header, row_count


def is_existing_catalog_valid(path: Path) -> tuple[bool, int]:
    """Return (is_valid, row_count) for an existing local CSV file."""
    if not path.is_file() or path.stat().st_size == 0:
        return False, 0
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return False, 0
    valid, _, _, rows = validate_csv_text(text)
    return valid, rows


def download_koi_catalog(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    url: str = KOI_TAP_URL,
    timeout: int = 120,
    force: bool = False,
) -> int:
    """Download and validate the NASA Exoplanet Archive KOI catalogue."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_INFO_PATH.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not force:
        valid, existing_rows = is_existing_catalog_valid(output_path)
        if valid:
            print(
                f"[SKIP] Valid catalogue already exists at {output_path} "
                f"({existing_rows} rows)."
            )
            print("       Refusing to overwrite without --force.")
            return 0
        print(
            f"[WARN] Existing file at {output_path} failed validation; "
            "refusing to overwrite automatically without --force."
        )
        return 1

    print("Downloading official NASA Exoplanet Archive cumulative KOI catalogue...")
    print(f"Source URL : {url}")
    print(f"Destination: {output_path}")
    print(f"Timeout    : {timeout}s")

    try:
        response = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "Exoplanet-Detection-BTech-Project/1.0"},
        )
        response.raise_for_status()
    except requests.exceptions.Timeout:
        print(f"[FAIL] Request timed out after {timeout} seconds.")
        return 1
    except requests.exceptions.ConnectionError as exc:
        print(f"[FAIL] Network connection error: {exc}")
        return 1
    except requests.exceptions.HTTPError as exc:
        print(f"[FAIL] HTTP error from NASA Exoplanet Archive: {exc}")
        return 1
    except requests.exceptions.RequestException as exc:
        print(f"[FAIL] Unexpected request error: {exc}")
        return 1

    content_bytes = response.content
    try:
        csv_text = content_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        print(f"[FAIL] Response could not be decoded as UTF-8 CSV: {exc}")
        return 1

    valid, message, columns, row_count = validate_csv_text(csv_text)
    if not valid:
        print(f"[FAIL] Validation failed before saving: {message}")
        return 1

    # Write atomically via a temporary file in the same directory so partial writes
    # never corrupt data/raw/koi_catalog.csv.
    tmp_path = output_path.with_suffix(".csv.tmp")
    tmp_path.write_bytes(content_bytes)
    tmp_path.replace(output_path)

    metadata = {
        "source_name": "NASA Exoplanet Archive - Kepler Objects of Interest (KOI) Cumulative Table",
        "source_url": url,
        "download_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "http_status": response.status_code,
        "content_type": response.headers.get("Content-Type", ""),
        "file_path": str(output_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "file_size_bytes": len(content_bytes),
        "columns": columns,
        "row_count": row_count,
    }
    DOWNLOAD_INFO_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"[PASS] Downloaded and validated {row_count} rows ({len(columns)} columns).")
    print(f"       File size: {len(content_bytes) / 1024:.1f} KB")
    print(f"       Saved CSV: {output_path}")
    print(f"       Saved provenance: {DOWNLOAD_INFO_PATH}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the official NASA Exoplanet Archive cumulative KOI table."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path for the CSV file (default: data/raw/koi_catalog.csv).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="HTTP request timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing catalogue file (only use if intentionally refreshing).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(
        download_koi_catalog(
            output_path=args.output,
            timeout=args.timeout,
            force=args.force,
        )
    )
