"""Phase 1 environment and project structure verification script.

Checks:
- Python version (expects 3.11.x)
- Required project directory structure
- Required initial configuration files
- Key Python package availability (reports missing astronomy packages clearly)
- PyTorch compute device availability (CPU / CUDA)
- Node.js and npm availability (using npm.cmd fallback on Windows PowerShell)
- Presence status of data/raw/koi_catalog.csv (expected in Phase 2)
"""

from __future__ import annotations

import importlib
import importlib.metadata
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_DIRS = [
    "data/raw",
    "data/raw/lightcurves",
    "data/processed",
    "data/metadata",
    "ml/models",
    "ml/training",
    "ml/evaluation",
    "ml/checkpoints",
    "backend/app/routes",
    "backend/app/services",
    "backend/app/schemas",
    "backend/tests",
    "frontend",
    "notebooks",
    "scripts",
    "docs",
]

REQUIRED_FILES = [
    "requirements.txt",
    ".gitignore",
    "README.md",
]

PYTHON_PACKAGES = [
    ("numpy", "numpy", "Core data"),
    ("pandas", "pandas", "Core data"),
    ("scipy", "scipy", "Core data"),
    ("sklearn", "scikit-learn", "ML evaluation & preprocessing"),
    ("torch", "torch", "Deep learning (1D CNN)"),
    ("matplotlib", "matplotlib", "Static plotting"),
    ("plotly", "plotly", "Interactive charts"),
    ("astropy", "astropy", "Astronomy / FITS handling (needed for Phase 2-3)"),
    ("lightkurve", "lightkurve", "Kepler / MAST download (needed for Phase 3)"),
    ("fastapi", "fastapi", "Backend API"),
    ("uvicorn", "uvicorn", "ASGI server"),
    ("pydantic", "pydantic", "Schema validation"),
    ("pytest", "pytest", "Testing"),
    ("httpx", "httpx", "API test client"),
]


def print_section(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(title)
    print("=" * 70)


def check_python() -> bool:
    print_section("1. Python Environment")
    version_str = sys.version.split()[0]
    print(f"Executable : {sys.executable}")
    print(f"Version    : {version_str}")
    is_supported = sys.version_info.major == 3 and sys.version_info.minor == 11
    if is_supported:
        print("Status     : [OK] Python 3.11 detected.")
    else:
        print("Status     : [WARN] Project targets Python 3.11.")
    return sys.version_info >= (3, 11)


def check_structure() -> bool:
    print_section("2. Project Directory Structure")
    print(f"Project Root: {PROJECT_ROOT}")
    all_ok = True
    for rel_dir in REQUIRED_DIRS:
        path = PROJECT_ROOT / rel_dir
        exists = path.is_dir()
        mark = "[OK]" if exists else "[MISSING]"
        print(f"  {mark:<10} {rel_dir}/")
        if not exists:
            all_ok = False

    print("\nInitial Configuration Files:")
    for rel_file in REQUIRED_FILES:
        path = PROJECT_ROOT / rel_file
        exists = path.is_file()
        mark = "[OK]" if exists else "[MISSING]"
        print(f"  {mark:<10} {rel_file}")
        if not exists:
            all_ok = False

    return all_ok


def check_packages() -> list[str]:
    print_section("3. Python Packages")
    missing: list[str] = []
    for import_name, dist_name, purpose in PYTHON_PACKAGES:
        try:
            importlib.import_module(import_name)
            try:
                ver = importlib.metadata.version(dist_name)
            except importlib.metadata.PackageNotFoundError:
                ver = "installed"
            print(f"  [OK]       {dist_name:<15} {ver:<12} - {purpose}")
        except ImportError:
            print(f"  [MISSING]  {dist_name:<15} {'-':<12} - {purpose}")
            missing.append(dist_name)

    try:
        import torch

        cuda_avail = torch.cuda.is_available()
        device_label = "CUDA GPU" if cuda_avail else "CPU only"
        print(f"\nPyTorch Device: {device_label} (torch {torch.__version__})")
    except ImportError:
        print("\nPyTorch Device: Unavailable (torch not installed)")

    return missing


def run_cli_version(candidates: list[str]) -> tuple[str | None, str | None]:
    for cmd in candidates:
        resolved = shutil.which(cmd)
        if not resolved:
            continue
        try:
            result = subprocess.run(
                [resolved, "--version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if result.returncode == 0:
                return cmd, result.stdout.strip()
        except OSError:
            continue
    return None, None


def check_node() -> bool:
    print_section("4. Node.js & Frontend Tooling")
    node_cmd, node_ver = run_cli_version(["node"])
    if node_cmd and node_ver:
        print(f"  [OK]       node            {node_ver}")
    else:
        print("  [MISSING]  node            Not found on PATH")

    # Prefer npm.cmd on Windows so PowerShell execution policy does not block npm.ps1.
    npm_candidates = ["npm.cmd", "npm"] if sys.platform == "win32" else ["npm"]
    npm_cmd, npm_ver = run_cli_version(npm_candidates)
    if npm_cmd and npm_ver:
        print(f"  [OK]       {npm_cmd:<15} {npm_ver}")
    else:
        print("  [MISSING]  npm             Not found or blocked")

    return bool(node_cmd and npm_cmd)


def check_dataset_status() -> None:
    print_section("5. Dataset Readiness (Phase 2 Preview)")
    koi_path = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"
    if koi_path.is_file():
        size_kb = koi_path.stat().st_size / 1024
        print(f"  [FOUND]    data/raw/koi_catalog.csv ({size_kb:.1f} KB)")
    else:
        print("  [PENDING]  data/raw/koi_catalog.csv not yet downloaded.")
        print("             This is expected in Phase 1. You will download and verify")
        print("             the authentic NASA Exoplanet Archive KOI catalogue in Phase 2.")


def main() -> int:
    python_ok = check_python()
    structure_ok = check_structure()
    missing_pkgs = check_packages()
    node_ok = check_node()
    check_dataset_status()

    print_section("Phase 1 Verification Summary")
    print(f"  Python 3.11+          : {'PASS' if python_ok else 'FAIL'}")
    print(f"  Folder & Config Files : {'PASS' if structure_ok else 'FAIL'}")
    print(f"  Node.js / npm         : {'PASS' if node_ok else 'WARN'}")
    if missing_pkgs:
        print(f"  Missing Python Pkgs   : {', '.join(missing_pkgs)}")
        print("  Next Step             : Create a .venv and run 'pip install -r requirements.txt'")
    else:
        print("  Python Packages       : ALL INSTALLED")

    if python_ok and structure_ok:
        print("\nPhase 1 initialization checks PASSED.")
        return 0

    print("\nPhase 1 initialization checks FAILED. Fix the items marked [MISSING]/FAIL.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
