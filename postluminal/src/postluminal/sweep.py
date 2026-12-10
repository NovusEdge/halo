"""Judges positive and negative controls under any thresholds from their stored statistics, and finds the smallest widening that accepts every positive."""

import json
from itertools import product
from pathlib import Path

from postluminal.controls import CONTROL_NAMES
from postluminal.score import ORIGINAL, STRICT, TOLERANCES, passes_thresholds

KNOBS = ("pixel_tolerance", "min_share_within", "max_mean_abs")


CROSS_HOST_KEYS = ("ref_a_port_b_worst", "ref_b_port_a_worst")
# What a negative control that never rendered counts as: a port the rule rejected, whatever the thresholds.
_REJECTED = {"min_share": {str(t): 0.0 for t in TOLERANCES}, "max_mean_abs": float("inf")}


def load_positives(paths: list[Path]) -> list[dict]:
    """Positives from positive-control files (compiled rows) and cross-host files (both directions of each pair), labelled by file."""
    positives = []
    for path in paths:
        data = json.loads(path.read_text())
        if "rows" in data:
            positives += [
                {"label": f"{path.name}:{r['pair']}:{r['variant']}", **r} for r in data["rows"] if r.get("compiled")
            ]
        else:
            positives += [
                {**row[key], "label": f"{path.name}:{slug}:{key}"}
                for slug, row in data.items()
                for key in CROSS_HOST_KEYS
            ]
    return positives


def load_negatives(path: Path) -> list[dict]:
    """Negative controls of the validation file, labelled pair:control: judged ones, plus a control that failed to render as rejected. Void ones are left out."""
    negatives = []
    for row in json.loads(path.read_text())["rows"]:
        for name in CONTROL_NAMES:
            stats = row.get(f"{name}_worst")
            if stats and not stats["void"]:
                negatives.append({"label": f"{row['pair']}:{name}", **stats})
            elif stats is None and row.get(name) is False:
                negatives.append({"label": f"{row['pair']}:{name}", **_REJECTED})
    return negatives


def _failing(stats_list: list[dict], thresholds: tuple) -> list[str]:
    return [s["label"] for s in stats_list if not passes_thresholds(s, *thresholds)]


def _accepted(stats_list: list[dict], thresholds: tuple) -> list[str]:
    return [s["label"] for s in stats_list if passes_thresholds(s, *thresholds)]


def _candidates() -> list[tuple]:
    shares = [round(0.995 - 0.001 * i, 3) for i in range(6)]
    mean_abs = [round(1.0 + 0.1 * i, 1) for i in range(11)]
    return [(t, s, m) for t, s, m in product([t for t in TOLERANCES if 4 <= t <= 8], shares, mean_abs)]


def _cost(thresholds: tuple) -> tuple:
    """Fewest knobs changed from strict, then the smallest move with each knob measured as a share of its allowed range."""
    t, s, m = thresholds
    changed = (t != STRICT[0]) + (s != STRICT[1]) + (m != STRICT[2])
    move = (
        (t - STRICT[0]) / (ORIGINAL[0] - STRICT[0])
        + (STRICT[1] - s) / (STRICT[1] - ORIGINAL[1])
        + (m - STRICT[2]) / (ORIGINAL[2] - STRICT[2])
    )
    return changed, round(move, 9)


def smallest_widening(positives: list[dict]) -> dict | None:
    """The cheapest thresholds in [strict, original] that accept every positive, with the positives that force each changed knob."""
    ok = [c for c in _candidates() if not _failing(positives, c)]
    if not ok:
        return None
    best = min(ok, key=_cost)
    forced = {}
    for i, knob in enumerate(KNOBS):
        if best[i] != STRICT[i]:
            reverted = tuple(STRICT[j] if j == i else best[j] for j in range(3))
            forced[knob] = _failing(positives, reverted)
    return {"thresholds": dict(zip(KNOBS, best, strict=False)), "forced_by": forced}


def summarize(positives: list[dict], negatives: list[dict], thresholds: tuple) -> dict:
    false_passes = _accepted(negatives, thresholds)
    return {
        "thresholds": dict(zip(KNOBS, thresholds, strict=False)),
        "positives": len(positives),
        "false_fails": _failing(positives, thresholds),
        "negatives": len(negatives),
        "false_pass_count": len(false_passes),
        "false_pass_rate": len(false_passes) / len(negatives),
        "false_passes": false_passes,
    }
