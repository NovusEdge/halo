import json

import pytest

from postluminal.grpo_data import (
    build_groups,
    gate_passes,
    gate_stats,
    length_caps,
    main,
    reward,
    sample_items,
    sample_requests,
    select_groups,
)
from postluminal.records import read_jsonl, write_jsonl

ITEM = {
    "id": "train-7",
    "source": "void mainImage(out vec4 c, in vec2 p) { c = vec4(1.0); }",
    "seed": 7,
    "uses_mouse": False,
    "constructs": ["mod"],
    "parts": ["noise:value"],
}


def _verdict(sample, passed=False, compiled=True, failure="mismatch", blank=False, static=False, share=0.5):
    return {
        "item_id": f"train-7#s{sample}",
        "passed": passed,
        "compiled": compiled,
        "failure": None if passed else failure,
        "blank": blank,
        "static": static,
        "worst_share_within": share,
    }


@pytest.mark.parametrize(
    ("verdict", "expected"),
    [
        (_verdict(0, passed=True, share=1.0), 1.0),
        (_verdict(0, compiled=False, failure="compile", share=None), 0.0),
        (_verdict(0, compiled=False, failure="timeout", share=None), 0.0),
        (_verdict(0, blank=True, share=0.99), 0.05),
        (_verdict(0, static=True, share=0.99), 0.05),
        (_verdict(0, share=1.0), 0.5),
        (_verdict(0, share=0.0), 0.05),
        (_verdict(0, failure="harness", compiled=False), None),
    ],
)
def test_reward_caps_partial_credit_and_never_pays_a_blank_frame(verdict, expected):
    assert reward(verdict) == expected


def test_each_sample_has_its_own_seed_and_scoring_item():
    requests = sample_requests([ITEM], "top", samples=3)
    assert [(r.row_id, r.seed) for r in requests] == [("train-7#s0", 0), ("train-7#s1", 1), ("train-7#s2", 2)]
    assert [i["id"] for i in sample_items([ITEM], 3)] == ["train-7#s0", "train-7#s1", "train-7#s2"]


def test_groups_keep_raw_replies_with_rewards_and_drop_harness_faults():
    rows = [
        {
            "id": f"train-7#s{k}",
            "raw": f"reply {k}",
            "temperature": 0.7,
            "prompt_tokens": 900,
            "completion_tokens": 300 + k,
        }
        for k in range(4)
    ]
    verdicts = [
        _verdict(0, passed=True, share=1.0),
        _verdict(1, compiled=False, failure="compile"),
        _verdict(2, failure="harness", compiled=False),
        _verdict(3, share=0.5),
    ]
    [group], skipped = build_groups([ITEM], rows, verdicts, "top", "org/sft-b", samples=4)
    assert skipped == {"empty_replies": 0, "length_truncated_replies": 0}
    assert group["rewards"] == [1.0, 0.0, 0.275] and group["sample_seeds"] == [0, 1, 3]
    assert group["worst_share_within"] == [1.0, 0.5, 0.5] and group["policy_model"] == "org/sft-b"
    assert group["sample_temperature"] == 0.7 and group["harness_version"]
    assert group["completions"][0] == [{"role": "assistant", "content": "reply 0"}]
    assert group["prompt"][0]["role"] == "system" and group["passes"] == 1 and group["constructs"] == ["mod"]
    assert gate_stats([group])["mixed_share"] == 1.0


def test_a_group_with_fewer_than_two_completions_is_dropped():
    rows = [{"id": "train-7#s0", "raw": "r", "temperature": 1.0}]
    assert build_groups([ITEM], rows, [_verdict(0, passed=True)], "top", "m", samples=1)[0] == []


def test_a_group_records_the_constructs_the_scorer_computes_from_the_source():
    item = ITEM | {"source": "void mainImage(out vec4 c, in vec2 p) { c = vec4(dFdy(p.y)); }"}
    rows = [{"id": f"train-7#s{k}", "raw": f"r{k}", "temperature": 1.0} for k in range(2)]
    verdicts = [_verdict(0, passed=True), _verdict(1)]
    [group], _ = build_groups([item], rows, verdicts, "top", "m", samples=2)
    assert group["constructs"] == ["mod", "derivative"]


def test_empty_and_length_cut_replies_are_left_out_and_counted():
    rows = [
        {"id": "train-7#s0", "raw": "ok 0", "temperature": 1.0, "finish_reason": "stop"},
        {"id": "train-7#s1", "raw": "  \n", "temperature": 1.0, "finish_reason": "stop"},
        {"id": "train-7#s2", "raw": "cut off", "temperature": 1.0, "finish_reason": "length"},
        {"id": "train-7#s3", "raw": "ok 3", "temperature": 1.0, "finish_reason": "stop"},
    ]
    verdicts = [_verdict(0, passed=True), _verdict(1), _verdict(2), _verdict(3)]
    [group], skipped = build_groups([ITEM], rows, verdicts, "top", "m", samples=4)
    assert group["sample_seeds"] == [0, 3] and skipped == {"empty_replies": 1, "length_truncated_replies": 1}


def test_samples_drawn_at_different_temperatures_are_refused():
    rows = [{"id": f"train-7#s{k}", "raw": f"r{k}", "temperature": 0.5 + k} for k in range(2)]
    with pytest.raises(ValueError, match="different temperatures"):
        build_groups([ITEM], rows, [_verdict(0, passed=True), _verdict(1)], "top", "m", samples=2)


def test_a_reply_row_that_records_no_temperature_is_refused():
    rows = [{"id": f"train-7#s{k}", "raw": f"r{k}"} for k in range(2)]
    with pytest.raises(ValueError, match="records no temperature"):
        build_groups([ITEM], rows, [_verdict(0, passed=True), _verdict(1)], "top", "m", samples=2)


def test_a_verdict_file_that_misses_samples_is_refused_with_both_counts(tmp_path):
    write_jsonl(tmp_path / "items.jsonl", [ITEM])
    write_jsonl(
        tmp_path / "replies.jsonl", [{"id": f"train-7#s{k}", "raw": "r", "temperature": 1.0} for k in range(2)]
    )
    write_jsonl(tmp_path / "verdicts.jsonl", [_verdict(0, passed=True)])
    argv = ["groups", "--items", str(tmp_path / "items.jsonl"), "--replies", str(tmp_path / "replies.jsonl")]
    argv += ["--verdicts", str(tmp_path / "verdicts.jsonl"), "--samples", "2", "--policy-model", "m"]
    argv += ["--out", str(tmp_path / "g.jsonl"), "--stats", str(tmp_path / "stats.json")]
    with pytest.raises(ValueError, match=r"verdicts.jsonl holds 1 verdicts for 2 samples; 1 have none"):
        main(argv)
    assert not (tmp_path / "stats.json").exists()


def test_the_gate_needs_headroom_and_mixed_groups():
    assert gate_passes(0.6, 0.4) and not gate_passes(0.9, 0.4) and not gate_passes(0.6, 0.2)


def test_length_caps_sit_above_the_longest_prompt_and_the_longest_kept_reply():
    rows = [
        {"prompt_tokens": 1000, "completion_tokens": 512, "finish_reason": "stop", "error": None, "raw": "a"},
        {"prompt_tokens": 1500, "completion_tokens": 4096, "finish_reason": "length", "error": None, "raw": "b"},
        {"prompt_tokens": 900, "completion_tokens": 3000, "finish_reason": "stop", "error": None, "raw": " "},
        {"prompt_tokens": 0, "completion_tokens": 0, "finish_reason": None, "error": "x", "raw": None},
    ]
    assert length_caps(rows, "replies.jsonl") == {
        "max_prompt_length": 1792,
        "max_completion_length": 1024,
        "truncated_replies": 1,
    }


def test_length_caps_refuse_naming_the_file_when_no_reply_is_kept():
    rows = [
        {"prompt_tokens": 10, "completion_tokens": 4096, "finish_reason": "length", "error": None, "raw": "b"},
        {"prompt_tokens": 10, "completion_tokens": 3, "finish_reason": "stop", "error": None, "raw": " "},
    ]
    with pytest.raises(ValueError, match=r"replies.jsonl holds no reply"):
        length_caps(rows, "replies.jsonl")


def test_training_takes_mixed_groups_first_and_never_equal_rewards():
    def group(name, rewards):
        return {"item_id": name, "rewards": rewards, "passes": sum(r == 1.0 for r in rewards)}

    groups = [
        group("same", [0.0, 0.0]),
        group("partial", [0.1, 0.3]),
        group("m1", [1.0, 0.0]),
        group("m2", [0.0, 1.0]),
    ]
    assert {g["item_id"] for g in select_groups(groups, 2)} == {"m1", "m2"}
    assert [g["item_id"] for g in select_groups(groups, None)][-1] == "partial" and len(
        select_groups(groups, None)
    ) == 3


def test_rounding_fragile_items_get_no_samples(tmp_path, capsys):
    write_jsonl(tmp_path / "items.jsonl", [ITEM, ITEM | {"id": "train-8", "rounding_fragile": True}])
    args = [
        "requests",
        "--items",
        str(tmp_path / "items.jsonl"),
        "--samples",
        "2",
        "--out",
        str(tmp_path / "q.jsonl"),
        "--score-items",
        str(tmp_path / "s.jsonl"),
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == {"items": 1, "rounding_fragile_skipped": 1, "requests": 2}
    assert [i["id"] for i in read_jsonl(tmp_path / "s.jsonl")] == ["train-7#s0", "train-7#s1"]
