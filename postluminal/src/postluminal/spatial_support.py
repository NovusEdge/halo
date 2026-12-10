"""The probe's decision rules for spatial shader features, and readers of its results file."""

import json
import math
from pathlib import Path

from postluminal import PROJECT_DIR

SUPPORT_PATH = PROJECT_DIR / "results" / "spatial_support.json"
REASONS = {
    "compiled": "does not compile here",
    "visible": "has no effect in the Compatibility renderer",
    "deterministic": "does not render reproducibly here",
}
SCREEN_HINTS = ("hint_screen_texture", "hint_depth_texture")
SLOW_REQUEST_S = 5.0
DEFAULT_CREATE_TIMEOUT_S = 20.0
TIMEOUT_FACTOR = 4
TIMEOUT_STEP_S = 5
SHADOW_COST_LIMIT = 2


def feature_verdict(compiled: bool, visible: bool, deterministic: bool) -> tuple[bool, str | None]:
    """(allowed, None), or (False, the reason of the first failing check in the order compiled, visible, deterministic)."""
    for check, passed in zip(REASONS, (compiled, visible, deterministic), strict=True):
        if not passed:
            return False, REASONS[check]
    return True, None


def shadows_allowed(deterministic: bool, seconds_on: float, seconds_off: float) -> bool:
    return deterministic and seconds_on <= SHADOW_COST_LIMIT * seconds_off


def create_timeout_s(slowest_request_s: float) -> float:
    if slowest_request_s <= SLOW_REQUEST_S:
        return DEFAULT_CREATE_TIMEOUT_S
    return float(math.ceil(TIMEOUT_FACTOR * slowest_request_s / TIMEOUT_STEP_S) * TIMEOUT_STEP_S)


def load_support(path: Path = SUPPORT_PATH) -> dict:
    return json.loads(path.read_text())


def refused_names(support: dict) -> list[str]:
    return [f["name"] for f in support["features"] if not f["allowed"]]


def allowed_hints(support: dict) -> list[str]:
    return [f["name"] for f in support["features"] if f["allowed"] and f["name"] in SCREEN_HINTS]
