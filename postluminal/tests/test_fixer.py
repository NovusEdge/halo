import json

import pytest

from postluminal import fixer
from postluminal.evalcmd import load_model_runs
from postluminal.loop import COMPILE_ATTEMPTS, loop_summary
from postluminal.prompts import FIX_COMPILE_SYSTEM
from postluminal.records import read_jsonl, write_jsonl

MODEL = "mistral-large-2512"
LABEL = "set3"
ITEM_IDS = ["p", "m", "s1", "s2", "t", "h"]
# id -> (the 8B's last failure, how many attempts it made)
EIGHT_B = {
    "p": (None, 1),
    "m": ("mismatch", 1),
    "s1": ("compile", COMPILE_ATTEMPTS),
    "s2": ("no_port", COMPILE_ATTEMPTS),
    "t": ("timeout", COMPILE_ATTEMPTS),
    "h": ("harness", 1),
}


def _verdict(item_id, failure, feedback=None):
    return {
        "item_id": item_id,
        "passed": failure is None,
        "compiled": failure in (None, "mismatch"),
        "failure": failure,
        "feedback": feedback or f"feedback {item_id} {failure}",
    }


def make_set(tmp_path, eight_b=EIGHT_B, *, extended_summary=True):
    """A finished 8B run of ten attempts: the set directory, as `evalcmd extend` leaves it."""
    set_dir = tmp_path / LABEL
    write_jsonl(
        set_dir / "items.jsonl",
        [{"id": i, "source": f"src {i}", "seed": 1, "uses_mouse": False, "constructs": []} for i in ITEM_IDS],
    )
    records = []
    for item_id, (failure, attempts) in eight_b.items():
        verdicts = [_verdict(item_id, "compile", f"compile fb {item_id} {k}") for k in range(1, attempts)]
        verdicts.append(_verdict(item_id, failure, f"last fb {item_id}"))
        records.append({"item_id": item_id, "constructs": [], "passed_at": None, "verdicts": verdicts})
    write_jsonl(set_dir / "model" / "runs.jsonl", records)
    for attempt in range(1, COMPILE_ATTEMPTS + 1):
        rows = [
            {"id": r["item_id"], "raw": f"```glsl\nport {r['item_id']} {attempt}\n```", "error": None}
            for r in records
            if len(r["verdicts"]) >= attempt
        ]
        write_jsonl(set_dir / "model" / f"attempt{attempt}.jsonl", rows)
    runs = load_model_runs(set_dir / "model")
    within = COMPILE_ATTEMPTS if extended_summary else 3
    model = loop_summary(runs, within)
    (tmp_path / "summary.json").write_text(json.dumps({"sets": {LABEL: {"model": model}}}))
    return set_dir


def file_attempt(set_dir, attempt, outcomes, *, model=MODEL, temperature=0.0):
    """What the box and `llm run` leave for a fixer attempt: its requests, items, replies and verdicts."""
    asked = fixer.write_fixer_requests(set_dir, attempt)
    assert [r.row_id for r in asked] == list(outcomes)
    rows = [
        {"id": i, "raw": f"```glsl\nfix {i} {attempt}\n```", "error": None, "model": model, "temperature": temperature}
        for i in outcomes
    ]
    write_jsonl(fixer.attempt_path(set_dir, attempt, "jsonl"), rows)
    verdicts = [_verdict(i, failure, f"fixer fb {i} {attempt}") for i, failure in outcomes.items()]
    write_jsonl(fixer.attempt_path(set_dir, attempt, "verdicts.jsonl"), verdicts)


def test_attempt_one_asks_only_items_the_8b_ended_without_compiling(tmp_path):
    set_dir = make_set(tmp_path)
    requests = fixer.write_fixer_requests(set_dir, 1)
    assert [r.row_id for r in requests] == ["s1", "s2", "t"]
    assert all(r.seed == 0 for r in requests)
    system, user = requests[0].messages
    assert system["content"] == FIX_COMPILE_SYSTEM
    assert "port s1 10" in user["content"] and "last fb s1" in user["content"]
    assert "port s1 9" not in user["content"] and "compile fb s1" not in user["content"]
    assert [i["id"] for i in read_jsonl(fixer.attempt_path(set_dir, 1, "items.jsonl"))] == ["s1", "s2", "t"]
    assert len(read_jsonl(fixer.attempt_path(set_dir, 1, "requests.jsonl"))) == 3


def test_ids_restrict_the_ask_and_an_id_the_8b_compiled_is_refused(tmp_path):
    set_dir = make_set(tmp_path)
    assert [r.row_id for r in fixer.write_fixer_requests(set_dir, 1, ids=["t", "s1"])] == ["s1", "t"]
    with pytest.raises(ValueError, match="p"):
        fixer.write_fixer_requests(set_dir, 1, ids=["p"])


def test_a_run_short_of_the_8bs_final_attempt_is_refused(tmp_path):
    set_dir = make_set(tmp_path, EIGHT_B | {"s1": ("compile", 3)})
    with pytest.raises(ValueError, match=r"s1.*attempt"):
        fixer.write_fixer_requests(set_dir, 1)


def test_a_run_of_three_attempts_is_fixed_only_when_asked_for_after_three_and_says_so(tmp_path):
    set_dir = make_set(tmp_path, {"p": (None, 1), "s1": ("compile", 3)}, extended_summary=False)
    with pytest.raises(ValueError, match="run `evalcmd extend` first"):
        fixer.write_fixer_requests(set_dir, 1)
    assert [r.row_id for r in fixer.write_fixer_requests(set_dir, 1, after=3)] == ["s1"]
    rows = [{"id": "s1", "raw": "```glsl\nfix\n```", "error": None, "model": MODEL, "temperature": 0.0}]
    write_jsonl(fixer.attempt_path(set_dir, 1, "jsonl"), rows)
    write_jsonl(fixer.attempt_path(set_dir, 1, "verdicts.jsonl"), [_verdict("s1", None)])
    block = fixer.summarize(set_dir, MODEL, after=3)
    assert block["after_attempts"] == 3 and block["compiled_with_fixer"] == 1.0


def test_an_8b_item_with_no_reply_to_fix_is_refused(tmp_path):
    set_dir = make_set(tmp_path)
    rows = read_jsonl(set_dir / "model" / "attempt10.jsonl")
    write_jsonl(set_dir / "model" / "attempt10.jsonl", [r | ({"raw": None} if r["id"] == "t" else {}) for r in rows])
    with pytest.raises(ValueError, match="t: "):
        fixer.write_fixer_requests(set_dir, 1)


def test_later_attempts_ask_only_what_the_last_fixer_attempt_left_uncompiled_as_a_retry_turn(tmp_path):
    set_dir = make_set(tmp_path)
    file_attempt(set_dir, 1, {"s1": None, "s2": "compile", "t": "no_port"})
    second = fixer.write_fixer_requests(set_dir, 2)
    assert [r.row_id for r in second] == ["s2", "t"]
    roles = [m["role"] for m in second[0].messages]
    assert roles == ["system", "user", "assistant", "user"]
    assert "port s2 10" in second[0].messages[1]["content"]
    assert second[0].messages[2]["content"] == "```glsl\nfix s2 1\n```"
    assert "fixer fb s2 1" in second[0].messages[3]["content"]
    assert second[0].seed == 0
    file_attempt(set_dir, 2, {"s2": "mismatch", "t": "compile"})
    third = fixer.write_fixer_requests(set_dir, 3)
    assert [r.row_id for r in third] == ["t"]
    assert [m["role"] for m in third[0].messages] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "fixer fb t 2" in third[0].messages[-1]["content"]
    file_attempt(set_dir, 3, {"t": "compile"})
    with pytest.raises(ValueError, match="3"):
        fixer.write_fixer_requests(set_dir, 4)


def test_a_later_attempt_without_verdicts_for_every_request_is_refused(tmp_path):
    set_dir = make_set(tmp_path)
    file_attempt(set_dir, 1, {"s1": "compile", "s2": "compile", "t": "compile"})
    write_jsonl(fixer.attempt_path(set_dir, 1, "verdicts.jsonl"), [_verdict("s1", "compile")])
    with pytest.raises(ValueError, match="have none"):
        fixer.write_fixer_requests(set_dir, 2)


def test_a_fixer_attempt_that_failed_for_the_harness_is_not_retried(tmp_path):
    set_dir = make_set(tmp_path)
    file_attempt(set_dir, 1, {"s1": "harness", "s2": "compile", "t": "compile"})
    with pytest.raises(ValueError, match="s1"):
        fixer.write_fixer_requests(set_dir, 2)


def test_score_attempt_scores_the_asked_items_with_the_harness_scorer(tmp_path):
    set_dir = make_set(tmp_path)
    fixer.write_fixer_requests(set_dir, 1)
    write_jsonl(
        fixer.attempt_path(set_dir, 1, "jsonl"),
        [{"id": i, "raw": f"```glsl\nfix {i}\n```", "error": None} for i in ("s1", "s2", "t")],
    )
    seen = {}

    def scorer(items, rows):
        seen["items"], seen["rows"] = [i["id"] for i in items], [r["id"] for r in rows]
        return [_verdict(i["id"], "compile") for i in items]

    assert len(fixer.score_attempt(set_dir, 1, scorer)) == 3
    assert seen == {"items": ["s1", "s2", "t"], "rows": ["s1", "s2", "t"]}
    assert [v["item_id"] for v in read_jsonl(fixer.attempt_path(set_dir, 1, "verdicts.jsonl"))] == ["s1", "s2", "t"]


def test_score_attempt_refuses_a_row_for_an_item_not_asked_and_an_asked_item_without_a_row(tmp_path):
    set_dir = make_set(tmp_path)
    fixer.write_fixer_requests(set_dir, 1)
    rows_path = fixer.attempt_path(set_dir, 1, "jsonl")
    write_jsonl(rows_path, [{"id": i, "raw": "x", "error": None} for i in ("s1", "s2", "t", "p")])
    with pytest.raises(ValueError, match="p"):
        fixer.score_attempt(set_dir, 1, lambda items, rows: [])
    write_jsonl(rows_path, [{"id": i, "raw": "x", "error": None} for i in ("s1", "s2")])
    with pytest.raises(ValueError, match="t"):
        fixer.score_attempt(set_dir, 1, lambda items, rows: [])


def _three_attempts(set_dir):
    file_attempt(set_dir, 1, {"s1": None, "s2": "compile", "t": "no_port"})
    file_attempt(set_dir, 2, {"s2": "mismatch", "t": "compile"})
    file_attempt(set_dir, 3, {"t": "compile"})


def test_summarize_labels_fixed_by_only_on_a_compiled_attempt_and_leaves_the_8b_numbers(tmp_path):
    set_dir = make_set(tmp_path)
    _three_attempts(set_dir)
    before = json.loads((tmp_path / "summary.json").read_text())["sets"][LABEL]["model"]
    block = fixer.summarize(set_dir, MODEL)
    rows = {r["item_id"]: r for r in read_jsonl(set_dir / "fixer" / "runs.jsonl")}
    assert set(rows) == {"s1", "s2", "t"}
    assert (rows["s1"]["fixed_by"], rows["s1"]["fixed_at"], rows["s1"]["compiled"], rows["s1"]["passed"]) == (
        MODEL,
        1,
        True,
        True,
    )
    assert (rows["s2"]["fixed_by"], rows["s2"]["fixed_at"], rows["s2"]["passed"]) == (MODEL, 2, False)
    assert (rows["t"]["fixed_by"], rows["t"]["fixed_at"], rows["t"]["compiled"]) == (None, None, False)
    assert [v["item_id"] for v in rows["t"]["verdicts"]] == ["t", "t", "t"]
    # the 8B compiled p and m; the fixer s1 and s2; n is 6
    assert block == {
        "model": MODEL,
        "after_attempts": COMPILE_ATTEMPTS,
        "asked": 3,
        "compiled": 2,
        "passed": 1,
        "compiled_with_fixer": round(4 / 6, 4),
    }
    after = json.loads((tmp_path / "summary.json").read_text())["sets"][LABEL]["model"]
    assert after.pop("fixer") == block and after == before
    assert after["compiled_within"][str(COMPILE_ATTEMPTS)] == round(2 / 6, 4)


def test_an_item_the_8b_compiled_once_and_the_fixer_compiled_counts_once(tmp_path):
    set_dir = make_set(tmp_path, EIGHT_B | {"s1": ("compile", COMPILE_ATTEMPTS)})
    records = read_jsonl(set_dir / "model" / "runs.jsonl")
    for record in records:
        if record["item_id"] == "s1":
            record["verdicts"][3] = _verdict("s1", "mismatch")
    write_jsonl(set_dir / "model" / "runs.jsonl", records)
    summary = json.loads((tmp_path / "summary.json").read_text())
    summary["sets"][LABEL]["model"] = loop_summary(load_model_runs(set_dir / "model"), COMPILE_ATTEMPTS)
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    file_attempt(set_dir, 1, {"s1": None, "s2": "compile", "t": "compile"})
    assert fixer.summarize(set_dir, MODEL)["compiled_with_fixer"] == round(3 / 6, 4)


def test_an_attempt_left_with_nothing_to_ask_ends_the_fixers_record(tmp_path):
    set_dir = make_set(tmp_path)
    file_attempt(set_dir, 1, {"s1": None, "s2": None, "t": None})
    assert fixer.write_fixer_requests(set_dir, 2) == []
    assert fixer.summarize(set_dir, MODEL)["compiled"] == 3


def test_a_summary_from_before_compiled_within_is_checked_on_what_it_holds(tmp_path):
    set_dir = make_set(tmp_path, {"p": (None, 1), "s1": ("compile", 3)}, extended_summary=False)
    summary = json.loads((tmp_path / "summary.json").read_text())
    del summary["sets"][LABEL]["model"]["compiled_within"]
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    fixer.write_fixer_requests(set_dir, 1, after=3)
    rows = [{"id": "s1", "raw": "```glsl\nfix\n```", "error": None, "model": MODEL, "temperature": 0.0}]
    write_jsonl(fixer.attempt_path(set_dir, 1, "jsonl"), rows)
    write_jsonl(fixer.attempt_path(set_dir, 1, "verdicts.jsonl"), [_verdict("s1", None)])
    assert fixer.summarize(set_dir, MODEL, after=3)["compiled_with_fixer"] == 1.0


def test_summarize_refuses_what_would_mislabel_or_hide_a_fixer_result(tmp_path):
    set_dir = make_set(tmp_path)
    file_attempt(set_dir, 1, {"s1": None, "s2": "compile", "t": "compile"}, model="someone-else")
    with pytest.raises(ValueError, match="someone-else"):
        fixer.summarize(set_dir, MODEL)
    file_attempt(set_dir, 1, {"s1": None, "s2": "compile", "t": "compile"}, temperature=0.7)
    with pytest.raises(ValueError, match="temperature"):
        fixer.summarize(set_dir, MODEL)
    file_attempt(set_dir, 1, {"s1": None, "s2": "compile", "t": "compile"})
    rows_path = fixer.attempt_path(set_dir, 1, "jsonl")
    write_jsonl(
        rows_path, [*read_jsonl(rows_path), {"id": "p", "raw": "x", "error": None, "model": MODEL, "temperature": 0.0}]
    )
    with pytest.raises(ValueError, match="p"):
        fixer.summarize(set_dir, MODEL)
    write_jsonl(rows_path, read_jsonl(rows_path)[:-1])
    verdicts_path = fixer.attempt_path(set_dir, 1, "verdicts.jsonl")
    write_jsonl(verdicts_path, read_jsonl(verdicts_path)[:2])
    with pytest.raises(ValueError, match="have none"):
        fixer.summarize(set_dir, MODEL)


def test_summarize_refuses_a_summary_that_does_not_hold_the_extended_8b_numbers(tmp_path):
    set_dir = make_set(tmp_path, extended_summary=False)
    file_attempt(set_dir, 1, {"s1": "compile", "s2": "compile", "t": "compile"})
    with pytest.raises(ValueError, match="evalcmd extend"):
        fixer.summarize(set_dir, MODEL)
