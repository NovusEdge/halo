import json

import pytest

from postluminal.judge import (
    JUDGE_KINDS,
    collect,
    control_verdict,
    derangement,
    item_scores,
    judge_edit_request,
    judge_request,
    paired,
    parse_verdict,
    reported_kinds,
    retry_request,
    standing_run,
)
from postluminal.llm import read_requests
from postluminal.prompts import JUDGE_RETRY_SUFFIX

BRIEF = {"subject": "a red sun", "look": "warm", "motion": "none", "interaction": "none", "technique": "none"}
GOOD = json.dumps({"subject": True, "look": False, "score": 6, "reason": "sun is there"})
GOOD_EDIT = json.dumps({"applied": True, "kept": True, "score": 9, "reason": "ok"})


def _reply(row_id, raw):
    return {"id": row_id, "raw": raw, "error": None}


def test_control_fails_below_ninety_own_or_above_ten_shuffled():
    def run(own_passes, shuffled_passes):
        return control_verdict(
            [True] * own_passes + [False] * (100 - own_passes),
            [True] * shuffled_passes + [False] * (100 - shuffled_passes),
        )

    assert run(90, 10)["passed"]
    assert not run(89, 10)["passed"]
    assert not run(90, 11)["passed"]
    assert run(89, 11) == {"own_pass": 0.89, "shuffled_pass": 0.11, "passed": False}


def test_shuffle_is_a_derangement_across_themes():
    items = [
        {"id": f"{kind}{i}", "kind": kind, "theme": f"theme{i % 5}"}
        for kind in ("fullscreen", "material")
        for i in range(30)
    ]
    by_id = {item["id"]: item for item in items}
    mapping = derangement(items, seed=0)
    assert mapping == derangement(items, seed=0)
    assert mapping != derangement(items, seed=1)
    assert set(mapping) == set(by_id)
    assert sorted(mapping.values()) == sorted(by_id)
    for own, other in mapping.items():
        assert own != other
        assert by_id[own]["kind"] == by_id[other]["kind"]
        assert by_id[own]["theme"] != by_id[other]["theme"]


def test_shuffle_refuses_a_group_where_one_theme_is_over_half():
    items = [{"id": f"a{i}", "kind": "fullscreen", "theme": "t"} for i in range(3)]
    items.append({"id": "b", "kind": "fullscreen", "theme": "u"})
    with pytest.raises(ValueError, match="theme"):
        derangement(items)


def test_a_failed_material_control_drops_only_material_judge_metrics():
    standing = {
        "fullscreen": {"passed": True},
        "material": {"passed": False},
        "edit": {"passed": True},
    }
    assert JUDGE_KINDS == ("fullscreen", "material", "edit")
    assert reported_kinds(standing) == {"fullscreen", "edit"}
    standing["edit"]["passed"] = False
    assert reported_kinds(standing) == {"fullscreen"}


def test_the_thinking_run_stands_only_when_its_fullscreen_kind_passes():
    def kinds(fullscreen, material):
        return {"fullscreen": {"passed": fullscreen}, "material": {"passed": material}}

    assert standing_run(kinds(True, True), None) == "off"
    assert standing_run(kinds(False, True), None) == "off"
    assert standing_run(kinds(False, True), kinds(True, False)) == "on"
    assert standing_run(kinds(False, True), kinds(False, True)) == "off"


def test_invalid_renders_score_zero_without_a_judge_call():
    verdicts = {"a": {"subject": True, "look": True, "score": 8, "reason": ""}}
    scores = item_scores(["a", "b"], {"a"}, verdicts, edit=False)
    assert scores == {"a": (1, 8), "b": (0, 0)}


def test_judge_errors_leave_the_item_out_of_both_sides():
    good = {"subject": True, "look": True, "score": 7, "reason": ""}
    off = item_scores(["a", "b", "c"], {"a", "b", "c"}, {"a": good, "b": None, "c": good}, edit=False)
    on = item_scores(["a", "b", "c"], {"a", "b", "c"}, {"a": good, "b": good, "c": None}, edit=False)
    assert off["b"] is None
    assert paired(off, on) == (["a"], [1], [1], [7], [7])


def test_a_reply_that_fails_twice_is_a_judge_error(tmp_path):
    requests = [judge_request(row_id, BRIEF, ["/a.png"], [0.5]) for row_id in ("x", "y")]
    retry_path = tmp_path / "retry.requests.jsonl"
    first = [_reply("x", GOOD), _reply("y", "no json here")]

    pending = collect(requests, first, None, edit=False, retry_path=retry_path)
    assert set(pending) == {"x"}
    retries = read_requests(retry_path)
    assert [r.row_id for r in retries] == ["y"]
    assert retries[0].messages[-1]["content"][-1] == {"type": "text", "text": JUDGE_RETRY_SUFFIX}

    healed = collect(requests, first, [_reply("y", GOOD)], edit=False, retry_path=retry_path)
    assert healed["y"]["score"] == 6
    failed = collect(requests, first, [_reply("y", "still nothing")], edit=False, retry_path=retry_path)
    assert failed == {"x": failed["x"], "y": None}
    assert failed["x"]["subject"] is True


def test_a_transport_error_row_is_retried_like_a_parse_failure(tmp_path):
    request = judge_request("x", BRIEF, ["/a.png"], [0.5])
    row = {"id": "x", "raw": None, "error": "boom"}
    retry_path = tmp_path / "retry.requests.jsonl"
    assert collect([request], [row], None, edit=False, retry_path=retry_path) == {}
    assert [r.row_id for r in read_requests(retry_path)] == ["x"]


def test_no_parse_failure_writes_no_retry_file_and_clears_a_stale_one(tmp_path):
    retry_path = tmp_path / "retry.requests.jsonl"
    retry_path.write_text("stale\n")
    request = judge_edit_request("x", "make it blue", ["/b.png"], ["/a.png"], [0.5])
    assert collect([request], [_reply("x", GOOD_EDIT)], None, edit=True, retry_path=retry_path)["x"]["applied"]
    assert not retry_path.exists()


def test_parse_verdict_refuses_a_score_outside_1_to_10():
    for score in (0, 11, 7.5, True, "7"):
        with pytest.raises(ValueError):
            parse_verdict(json.dumps({"subject": True, "look": True, "score": score, "reason": "r"}), edit=False)
    assert parse_verdict(GOOD, edit=False) == {"subject": True, "look": False, "score": 6, "reason": "sun is there"}
    assert parse_verdict(f"<think>x</think>```json\n{GOOD_EDIT}\n```", edit=True)["kept"] is True
    with pytest.raises(ValueError):
        parse_verdict(GOOD, edit=True)
    with pytest.raises(ValueError):
        parse_verdict(json.dumps({"subject": 1, "look": True, "score": 5, "reason": "r"}), edit=False)


def test_requests_use_seed_zero_and_retry_appends_to_the_last_user_turn():
    request = judge_request("x", BRIEF, ["/a.png"], [0.5])
    assert request.seed == 0
    retry = retry_request(request)
    assert retry.row_id == "x" and retry.seed == 0
    assert retry.messages[:-1] == request.messages[:-1]
    assert retry.messages[-1]["content"][:-1] == request.messages[-1]["content"]
