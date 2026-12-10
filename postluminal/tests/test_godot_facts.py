import json

import pytest

from postluminal.godot_facts import FRAGCOORD_Y_BELOW_1_IS, ORIGIN_PATH, load_origin


def test_the_measured_origin_is_loaded():
    assert json.loads(ORIGIN_PATH.read_text())["fragcoord_y_below_1_is"] == FRAGCOORD_Y_BELOW_1_IS


def test_a_missing_result_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError, match="test_origin_probe_records_the_result"):
        load_origin(tmp_path / "godot_origin.json")


def test_an_unmeasured_value_is_refused(tmp_path):
    path = tmp_path / "godot_origin.json"
    path.write_text(json.dumps({"fragcoord_y_below_1_is": "neither"}))
    with pytest.raises(ValueError, match="neither"):
        load_origin(path)
