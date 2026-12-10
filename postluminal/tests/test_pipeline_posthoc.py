import json

import pytest

from postluminal import PROJECT_DIR
from postluminal import pipeline_posthoc as p


def row(set_, item, conv, at):
    return {"set": set_, "item_id": item, "converter_pass": conv, "model_passed_at": at}


def test_counts_union_and_only_columns():
    rows = [row("set3", "a", True, 1), row("set3", "b", True, None), row("set3", "c", False, 1),
            row("set3", "d", False, 3), row("set3", "e", False, None)]
    got = p.summarize(rows, over_budget_set3=["e"])
    assert got["set3"] == {
        "n": 5, "converter": 2, "model_at_1": 2, "model_within_3": 3, "union_at_1": 3, "union_within_3": 4,
        "converter_only_vs_model_at_1": 1, "model_at_1_only_vs_converter": 1,
        "converter_only_vs_model_within_3": 1, "model_within_3_only_vs_converter": 2,
    }
    assert got["set3_within_budget"]["n"] == 4


def test_committed_converter_verdicts_must_match(tmp_path):
    (tmp_path / "converter_set2.verdicts.jsonl").write_text(json.dumps({"item_id": "a", "passed": True}) + "\n")
    (tmp_path / "converter_set3.verdicts.jsonl").write_text("")
    with pytest.raises(ValueError):
        p.check_against_committed([row("set2", "a", False, 1)], tmp_path)


def test_recorded_set3_counts():
    rows = p._jsonl(p.VERDICTS)
    p.check_against_committed(rows, p.VERDICTS.parent)
    got = p.summarize(rows, json.loads(p.BUDGET.read_text())["over_budget"]["set3"])["set3"]
    eval_sftc = json.loads((PROJECT_DIR / "runs" / "eval_sftc.json").read_text())
    assert got["n"] == 27
    assert got["model_at_1"] == round(eval_sftc["pass_at_1"]["set3"] * 27)
    assert got["model_within_3"] == round(eval_sftc["pass_within_3"]["set3"] * 27)
