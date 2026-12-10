import hashlib
import json

import pytest

from postluminal.evalsets import (
    SET4_SEED_BASE,
    TEACHER_REFERENCES_SENTENCE,
    main,
    manifest_mismatches,
    teacher_candidates,
    teacher_requests,
    write_manifest,
)
from postluminal.records import write_jsonl

REFS = [{"id": f"r-{i}", "source": f"// ref {i}\nvoid mainImage(out vec4 c, in vec2 f) {{}}"} for i in range(4)]
THEMES = ["rain on glass", "lava lamp"]
SET2_INDEX_7_MESSAGES_SHA = "964ef0de6d165860558a513c1cd569840fe3cb8557b2225f3068e5836bec5b12"
CODE = "```glsl\nvoid mainImage(out vec4 c, in vec2 f) { c = vec4(1.0); }\n```"


def _row(index: int) -> dict:
    return {
        "id": f"t-{index:04d}",
        "index": index,
        "raw": CODE,
        "theme": "t",
        "hint": None,
        "mouse": False,
        "reference_ids": [],
        "teacher_model": "x",
    }


def test_set_2_request_is_unchanged_byte_for_byte():
    (request,) = teacher_requests(THEMES, REFS, start=7, n=1, model="teacher-x")
    assert request.row_id == "t-0007" and request.seed == 7
    assert request.meta["reference_ids"] == ["r-3", "r-2"]
    assert hashlib.sha256(json.dumps(request.messages).encode()).hexdigest() == SET2_INDEX_7_MESSAGES_SHA


def test_set_2_candidate_is_unchanged():
    (candidate,) = teacher_candidates([_row(1)])
    assert candidate == {
        "id": "t-0001",
        "set": "2",
        "seed": 200_001,
        "source": "void mainImage(out vec4 c, in vec2 f) { c = vec4(1.0); }\n",
        "uses_mouse": False,
        "constructs": [],
        "parts": [],
        "theme": "t",
        "hint": None,
        "teacher_model": "x",
        "reference_ids": [],
    }


def test_set_4_request_has_its_own_id_rng_key_and_no_reference_text():
    (two,) = teacher_requests(THEMES, REFS, start=7, n=1, model="m")
    (four,) = teacher_requests(THEMES, [], start=7, n=1, model="m", set_name="4")
    assert four.row_id == "s4-0007" and four.meta["reference_ids"] == []
    prompt = four.messages[1]["content"]
    assert TEACHER_REFERENCES_SENTENCE not in prompt and "```" not in prompt.split("Reply with")[0]
    assert "// ref" not in prompt and prompt.endswith("Reply with the shader in one ```glsl code block.")
    # the hint and mouse draws come from the set4 key, so they differ from set 2's for some index
    draws = lambda reqs: [(r.meta["hint"], r.meta["mouse"]) for r in reqs]  # noqa: E731
    assert draws(teacher_requests(THEMES, REFS, 0, 40, "m", set_name="4")) != draws(
        teacher_requests(THEMES, REFS, 0, 40, "m")
    )


def test_set_4_candidate_has_its_set_and_seed_base():
    row = {**_row(5), "id": "s4-0005"}
    (candidate,) = teacher_candidates([row], set_name="4")
    assert SET4_SEED_BASE == 400_000
    assert candidate["set"] == "4" and candidate["seed"] == 400_005


def test_manifest_skips_absent_set_4_lists_a_present_one_and_flags_a_change(tmp_path):
    write_jsonl(tmp_path / "set1.jsonl", [{"id": "a"}])
    assert "set4.jsonl" not in write_manifest(tmp_path, {})["files"]
    write_jsonl(tmp_path / "set4.jsonl", [{"id": "s4-0000"}])
    (tmp_path / "set4_themes.json").write_text('["a"]')
    files = write_manifest(tmp_path, {})["files"]
    assert files["set4.jsonl"]["items"] == 1 and "set4_themes.json" in files
    assert manifest_mismatches(tmp_path) == []
    write_jsonl(tmp_path / "set4.jsonl", [{"id": "edited"}])
    assert manifest_mismatches(tmp_path) == ["set4.jsonl"]


def test_teacher_command_needs_references_unless_no_references(tmp_path):
    base = ["teacher", "--model", "m", "--themes", str(tmp_path / "t.json"), "--n", "1", "--out", str(tmp_path / "o")]
    base += ["--max-usd", "1", "--usd-per-mtok-in", "1", "--usd-per-mtok-out", "1"]
    with pytest.raises(SystemExit):
        main(base)


def test_candidates_refuse_replies_from_another_set():
    with pytest.raises(ValueError, match="s4-0005"):
        teacher_candidates([{**_row(5), "id": "s4-0005"}])
    with pytest.raises(ValueError, match="t-0001"):
        teacher_candidates([_row(1)], set_name="4")
