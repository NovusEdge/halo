import json

from postluminal.score import STRICT
from postluminal.sweep import KNOBS, load_negatives, load_positives, smallest_widening


def _row(label, share4, mean_abs, share8=1.0):
    return {
        "label": label,
        "min_share": {"4": share4, "5": share4, "6": share4, "8": share8},
        "max_mean_abs": mean_abs,
    }


def test_no_widening_when_every_positive_passes_strict():
    assert smallest_widening([_row("a", 1.0, 0.5)])["thresholds"] == dict(zip(KNOBS, STRICT, strict=False))


def test_widens_the_fewest_knobs_and_names_the_forcing_positive():
    widening = smallest_widening([_row("a", 1.0, 1.4), _row("b", 0.9965, 0.2)])
    assert widening["thresholds"] == {"pixel_tolerance": 4, "min_share_within": 0.995, "max_mean_abs": 1.4}
    assert widening["forced_by"] == {"max_mean_abs": ["a"]}


def test_returns_none_when_original_values_are_not_enough():
    assert smallest_widening([_row("a", 0.5, 0.5, share8=0.5)]) is None


def test_cross_host_files_supply_both_directions_as_positives(tmp_path):
    stats = _row("x", 1.0, 0.1)
    path = tmp_path / "cross_host.json"
    path.write_text(
        json.dumps({"01_a": {"ref_a_port_b_worst": stats, "ref_b_port_a_worst": stats, "verdict_ref_a_port_b": True}})
    )
    assert [p["label"] for p in load_positives([path])] == [
        "cross_host.json:01_a:ref_a_port_b_worst",
        "cross_host.json:01_a:ref_b_port_a_worst",
    ]


def test_a_control_that_failed_to_render_counts_as_a_rejected_negative(tmp_path):
    worst = {"min_share": {"4": 1.0}, "max_mean_abs": 0.0, "void": False}
    row = {
        "pair": "01_a",
        "constant": False,
        "static_worst": worst,
        "static": True,
        "y_flip": None,
        "y_flip_worst": {**worst, "void": True},
    }
    path = tmp_path / "validation.json"
    path.write_text(json.dumps({"rows": [row]}))
    assert {n["label"] for n in load_negatives(path)} == {"01_a:static", "01_a:constant"}
