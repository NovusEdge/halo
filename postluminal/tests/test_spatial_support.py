import json

from postluminal.contract import SPATIAL_HINTS, SPATIAL_REFUSED
from postluminal.spatial_support import (
    allowed_hints,
    create_timeout_s,
    feature_verdict,
    load_support,
    refused_names,
    shadows_allowed,
)


def test_a_feature_is_allowed_only_when_compiled_visible_and_deterministic():
    assert feature_verdict(True, True, True) == (True, None)
    assert feature_verdict(False, False, False) == (False, "does not compile here")
    assert feature_verdict(True, False, True) == (False, "has no effect in the Compatibility renderer")
    assert feature_verdict(True, True, False) == (False, "does not render reproducibly here")


def test_shadows_stay_off_unless_deterministic_and_at_most_twice_as_slow():
    assert shadows_allowed(True, 0.20, 0.10) and not shadows_allowed(True, 0.21, 0.10)
    assert not shadows_allowed(False, 0.10, 0.10)


def test_create_timeout_is_four_times_the_slowest_request_in_steps_of_five():
    assert create_timeout_s(4.9) == 20.0 and create_timeout_s(5.0) == 20.0
    assert create_timeout_s(5.1) == 25.0 and create_timeout_s(7.6) == 35.0


def test_support_file_yields_refused_names_and_allowed_hints_in_probe_order(tmp_path):
    rows = [
        ("VERTEX", True),
        ("hint_depth_texture", True),
        ("light()", False),
        ("hint_screen_texture", True),
        ("hint_normal_roughness_texture", False),
    ]
    path = tmp_path / "support.json"
    path.write_text(json.dumps({"features": [{"name": n, "allowed": a} for n, a in rows]}))
    support = load_support(path)
    assert refused_names(support) == ["light()", "hint_normal_roughness_texture"]
    assert allowed_hints(support) == ["hint_depth_texture", "hint_screen_texture"]


def test_refused_features_match_the_probe_results():
    support = load_support()
    assert list(SPATIAL_REFUSED) == refused_names(support)
    assert list(SPATIAL_HINTS) == allowed_hints(support)
    for name, (_, reason) in SPATIAL_REFUSED.items():
        assert reason == next(f["reason"] for f in support["features"] if f["name"] == name)
