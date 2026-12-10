"""Measured facts about Godot 4.7.2 that ports depend on, read at import from plan 1's results."""

import json
from pathlib import Path

from postluminal import PROJECT_DIR

ORIGIN_PATH = PROJECT_DIR / "results" / "godot_origin.json"
ORIGINS = ("top", "bottom")


def load_origin(path: Path) -> str:
    """Where Godot's FRAGCOORD.y < 1 lies: 'top' or 'bottom'."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: run test_origin_probe_records_the_result in the render container to measure it"
        )
    value = json.loads(path.read_text())["fragcoord_y_below_1_is"]
    if value not in ORIGINS:
        raise ValueError(f"{path} records FRAGCOORD.y < 1 at {value!r}; expected one of {ORIGINS}")
    return value


FRAGCOORD_Y_BELOW_1_IS = load_origin(ORIGIN_PATH)
