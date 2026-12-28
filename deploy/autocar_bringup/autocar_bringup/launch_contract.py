"""Launch argument contract. Kept importable without ROS so g0-unit can run on a bare host."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

BRAINS = ("A", "B", "C", "NONE")
PERC_SOURCES = ("gt", "trt")
DEFAULT_MAP = "figure8_v0"
def _default_maps_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "maps"
        if candidate.is_dir():
            return candidate
    return here.parents[3] / "maps"


MAPS_DIR = _default_maps_dir()

ALWAYS_ON = (
    "autocar_supervisor",
    "autocar_command_gate",
    "autocar_watchdog",
    "autocar_occ",
    "autocar_loc",
    "autocar_mcu_bridge",
    "autocar_vehicle_interface",
    "autocar_ctrl",
)

OVERLAY = {
    "A": "autocar_plan",
    "B": "autocar_autoware_adapter",
    "C": "autocar_alpamayo_adapter",
    "NONE": None,
}


@dataclass(frozen=True, slots=True)
class MapOrigin:
    lat_deg: float
    lon_deg: float
    alt_m: float = 0.0


def _parse_finite_float(raw: str, field: str) -> float:
    text = raw.strip()
    if not text:
        raise ValueError(f"{field} must be a finite number, got empty value")
    lower = text.lower()
    if lower in ("true", "false", "yes", "no", "on", "off", "null", "~"):
        raise ValueError(f"{field} must be a finite number, got {raw!r}")
    if (text[0] == text[-1]) and text[0] in ("'", '"'):
        raise ValueError(f"{field} must be a numeric value, not a string: {raw!r}")
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"{field} must be a finite number, got {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{field} must be finite, got {raw!r}")
    return val


def _parse_origin_yaml(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            continue
        if ":" not in stripped:
            raise ValueError(f"{path}:{lineno}: expected 'key: value'")
        key, val = stripped.split(":", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"{path}:{lineno}: empty key")
        if key in data:
            raise ValueError(f"{path}:{lineno}: duplicate key {key!r}")
        data[key] = val.strip()
    return data


def load_map_origin(map_name: str, maps_dir: Path | None = None) -> MapOrigin:
    """Load and validate maps/<map_name>/origin.yaml without ROS or third-party YAML libs."""
    name = map_name.strip()
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError(f"invalid map name {map_name!r}")
    base = MAPS_DIR if maps_dir is None else Path(maps_dir)
    path = base / name / "origin.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"map origin file not found: {path}")

    raw = _parse_origin_yaml(path)
    for req in ("lat_deg", "lon_deg"):
        if req not in raw:
            raise ValueError(f"{path}: missing required field {req!r}")

    lat_deg = _parse_finite_float(raw["lat_deg"], "lat_deg")
    lon_deg = _parse_finite_float(raw["lon_deg"], "lon_deg")
    alt_m = _parse_finite_float(raw["alt_m"], "alt_m") if "alt_m" in raw else 0.0

    if not (-90.0 <= lat_deg <= 90.0):
        raise ValueError(f"lat_deg out of range [-90, 90]: {lat_deg}")
    if not (-180.0 <= lon_deg <= 180.0):
        raise ValueError(f"lon_deg out of range [-180, 180]: {lon_deg}")
    return MapOrigin(lat_deg=lat_deg, lon_deg=lon_deg, alt_m=alt_m)


def validate_brain(raw: str) -> str:
    brain = raw.strip().upper()
    if brain not in BRAINS:
        raise ValueError(f"active_brain must be A|B|C|NONE, got {raw!r}")
    return brain


def validate_perc_source(raw: str) -> str:
    perc = raw.strip().lower()
    if perc not in PERC_SOURCES:
        raise ValueError("perc_source must be gt|trt")
    return perc


def overlay_package(brain: str) -> str | None:
    return OVERLAY[validate_brain(brain)]


def command_topics(brain: str) -> tuple[str, str]:
    """Shared Stanley remaps. Brains publish Trajectory only."""
    key = validate_brain(brain)
    slug = "none" if key == "NONE" else key.lower()
    return (f"/brains/{slug}/trajectory", f"/brains/{slug}/command")
