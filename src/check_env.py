"""Phase 0 environment and Google Earth Engine readiness verification CLI."""

from __future__ import annotations

import argparse
import importlib
import platform
import sys
from pathlib import Path

from src.config import get_gee_project_id, load_project_config

REQUIRED_PACKAGES: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("polars", "polars"),
    ("pyarrow", "pyarrow"),
    ("pyyaml", "yaml"),
    ("scipy", "scipy"),
    ("requests", "requests"),
    ("geopandas", "geopandas"),
    ("shapely", "shapely"),
    ("pyproj", "pyproj"),
    ("earthengine-api", "ee"),
    ("scikit-learn", "sklearn"),
    ("xgboost", "xgboost"),
    ("shap", "shap"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("pytest", "pytest"),
)


def check_packages() -> tuple[list[tuple[str, str]], list[str]]:
    """Verify that all required runtime packages can be imported."""
    installed: list[tuple[str, str]] = []
    missing: list[str] = []
    for dist_name, import_name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", "installed")
            installed.append((dist_name, str(version)))
        except Exception:
            missing.append(dist_name)
    return installed, missing


def check_crs(equal_area_crs: str) -> tuple[bool, str]:
    """Verify the configured equal-area CRS works for Central Kalimantan coordinates."""
    import pyproj

    crs = pyproj.CRS.from_user_input(equal_area_crs)
    if not crs.is_projected:
        return False, f"CRS {equal_area_crs} is not projected."

    transformer = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x_m, y_m = transformer.transform(113.9213, -2.2136)  # Palangka Raya sample point
    unit = crs.axis_info[0].unit_name if crs.axis_info else "unknown"
    return True, f"{crs.to_string()} (unit={unit}, sample_xy=({x_m:.1f}, {y_m:.1f}))"


def check_gee(strict: bool = False) -> tuple[bool, str]:
    """Check Google Earth Engine credentials and optional initialization."""
    cred_path = Path.home() / ".config" / "earthengine" / "credentials"
    project_id = get_gee_project_id()

    if not cred_path.is_file():
        msg = (
            "GEE credentials not found. Run `.venv\\Scripts\\python.exe -c "
            "\"import ee; ee.Authenticate()\"` after registering a noncommercial GEE project, "
            "then set GEE_PROJECT_ID in .env."
        )
        return (not strict), msg

    if not project_id:
        msg = (
            "GEE credentials exist, but GEE_PROJECT_ID is not set in .env or environment. "
            "Set GEE_PROJECT_ID=<your-gcp-project-id> and re-run with --strict-gee."
        )
        return (not strict), msg

    import ee

    try:
        ee.Initialize(project=project_id)
        return True, f"ee.Initialize succeeded for configured project."
    except Exception as exc:
        return False, f"ee.Initialize failed: {exc}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Phase 0 project environment readiness.")
    parser.add_argument(
        "--strict-gee",
        action="store_true",
        help="Fail with non-zero exit code if Google Earth Engine is not authenticated/initialized.",
    )
    args = parser.parse_args(argv)

    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")
    print(f"Executable: {sys.executable}")

    config = load_project_config()
    print(f"Config: OK ({config['project']['name']}, horizons={config['temporal']['horizons']})")

    installed, missing = check_packages()
    print(f"Packages: {len(installed)}/{len(REQUIRED_PACKAGES)} importable")
    for name, version in installed:
        print(f"  - {name}: {version}")
    if missing:
        print(f"Missing packages: {', '.join(missing)}")
        return 1

    crs_ok, crs_msg = check_crs(config["spatial"]["equal_area_crs"])
    print(f"CRS: {'OK' if crs_ok else 'FAIL'} - {crs_msg}")
    if not crs_ok:
        return 1

    gee_ok, gee_msg = check_gee(strict=args.strict_gee)
    gee_status = "OK" if gee_ok and "succeeded" in gee_msg else ("PENDING" if gee_ok else "FAIL")
    print(f"GEE: {gee_status} - {gee_msg}")
    return 0 if gee_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
