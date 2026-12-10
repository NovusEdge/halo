import json
import re
from collections import Counter

import pytest

from postluminal.constructs import CONSTRUCTS
from postluminal.evalsets import (
    CONSTRUCT_HINTS,
    EVALSETS_DIR,
    clean_source,
    main,
    manifest_mismatches,
    quick_subset,
    real_candidates,
    teacher_candidates,
    teacher_requests,
    training_blocker,
    write_manifest,
)
from postluminal.gen.compose import compose_item
from postluminal.gen.filter import generate_items
from postluminal.gen.parts import LIBRARY
from postluminal.records import write_jsonl
from postluminal.refcache import RefCache

SET1 = [compose_item(seed, "eval") for seed in range(400)]


def test_hints_cover_every_construct():
    assert tuple(CONSTRUCT_HINTS) == CONSTRUCTS


def test_quick_subset_has_n_items_and_three_of_every_construct():
    quick = quick_subset(SET1, 50, seed=0)
    counts = Counter(c for item in quick for c in item["constructs"])
    assert len(quick) == 50 and len({item["id"] for item in quick}) == 50
    assert all(counts[c] >= 3 for c in CONSTRUCTS)
    assert quick == quick_subset(list(reversed(SET1)), 50, seed=0)


def test_clean_source_drops_what_shadertoy_supplies():
    text = "#version 300 es\nprecision highp float;\nuniform vec3 iResolution;\nuniform float iTime;\nuniform float uOwn;\nvoid mainImage(out vec4 c, in vec2 f) { c = vec4(1.0); }\n"
    assert clean_source(text) == "uniform float uOwn;\nvoid mainImage(out vec4 c, in vec2 f) { c = vec4(1.0); }\n"


def test_teacher_requests_are_deterministic_and_carry_their_provenance():
    refs = [{"id": f"r-{i}", "source": f"// ref {i}\nvoid mainImage(out vec4 c, in vec2 f) {{}}"} for i in range(4)]
    a = teacher_requests(["rain on glass", "lava lamp"], refs, start=10, n=40, model="teacher-x")
    b = teacher_requests(["rain on glass", "lava lamp"], refs, start=10, n=40, model="teacher-x")
    assert (
        a == b
        and a[0].row_id == "t-0010"
        and a[0].meta["theme"] == "rain on glass"
        and a[1].meta["theme"] == "lava lamp"
    )
    assert any(r.meta["hint"] for r in a) and any(r.meta["mouse"] for r in a)
    for request in a:
        prompt = request.messages[1]["content"]
        assert "{" + "theme}" not in prompt and ("iMouse" in prompt) == request.meta["mouse"]
        assert all(f"// ref {ref_id[2:]}" in prompt for ref_id in request.meta["reference_ids"])


def test_teacher_candidates_take_the_code_block_and_skip_failures():
    meta = {"theme": "t", "hint": None, "mouse": False, "reference_ids": ["r-1", "r-2"], "teacher_model": "x"}
    rows = [
        {
            "id": "t-0001",
            "index": 1,
            "raw": "Sure!\n```glsl\nuniform float iTime;\nvoid mainImage(out vec4 c, in vec2 f) { c = vec4(atan(f.y, f.x)); }\n```",
            "error": None,
            **meta,
        },
        {"id": "t-0002", "index": 2, "raw": None, "error": "HTTP 500", **meta},
    ]
    (candidate,) = teacher_candidates(rows)
    assert candidate["id"] == "t-0001" and candidate["seed"] == 200_001 and candidate["constructs"] == ["atan2"]
    assert "uniform float iTime" not in candidate["source"]


def test_real_candidates_refuse_a_non_permissive_licence(tmp_path):
    (tmp_path / "a.glsl").write_text("void mainImage(out vec4 c, in vec2 f) { c = vec4(iMouse.x); }\n")
    entry = {
        "slug": "a",
        "url": "https://example.org/a",
        "author": "A",
        "adaptation": "renamed u_time",
        "license": "MIT",
    }
    (tmp_path / "sources.json").write_text(json.dumps([entry]))
    (item,) = real_candidates(tmp_path)
    assert item["id"] == "r-a" and item["uses_mouse"] and item["license"] == "MIT"
    (tmp_path / "sources.json").write_text(json.dumps([entry | {"license": "CC-BY-NC-SA-3.0"}]))
    with pytest.raises(ValueError, match="licence"):
        real_candidates(tmp_path)


def test_manifest_detects_an_edited_set(tmp_path):
    write_jsonl(tmp_path / "set1.jsonl", SET1[:3])
    manifest = write_manifest(tmp_path, {"set1": "postluminal gen --split eval --seed 1 --count 400"})
    assert manifest["files"]["set1.jsonl"]["items"] == 3 and manifest_mismatches(tmp_path) == []
    write_jsonl(tmp_path / "set1.jsonl", SET1[:2])
    assert manifest_mismatches(tmp_path) == ["set1.jsonl"]
    with pytest.raises(ValueError, match="set1.jsonl"):
        write_manifest(tmp_path, {"set2": "a later freeze must not re-hash an edited set"})


def test_themes_avoid_part_names():
    themes = json.loads((EVALSETS_DIR / "set2_themes.json").read_text())
    part_words = {word.rstrip("0123456789") for kind in LIBRARY.values() for name in kind for word in name.split("_")}
    assert len(themes) == len(set(themes)) == 60
    clashes = [
        (theme, word)
        for theme in themes
        for word in re.findall(r"[a-z]+", theme.lower())
        if word in part_words or word.removesuffix("s") in part_words
    ]
    assert clashes == []


def test_training_waits_for_every_frozen_eval_set(tmp_path):
    assert "missing" in training_blocker(tmp_path)
    for name in ("set1.jsonl", "quick.jsonl", "set2.jsonl"):
        write_jsonl(tmp_path / name, [{"id": name}])
    write_manifest(tmp_path, {})
    assert "set3.jsonl" in training_blocker(tmp_path)
    write_jsonl(tmp_path / "set3.jsonl", [{"id": "r"}])
    write_manifest(tmp_path, {})
    assert training_blocker(tmp_path) is None
    write_jsonl(tmp_path / "set2.jsonl", [{"id": "edited"}])
    assert "set2.jsonl" in training_blocker(tmp_path)


def test_a_deleted_frozen_file_is_reported_as_changed(tmp_path):
    write_jsonl(tmp_path / "set1.jsonl", SET1[:3])
    write_manifest(tmp_path, {})
    (tmp_path / "set1.jsonl").unlink()
    assert manifest_mismatches(tmp_path) == ["set1.jsonl"]


def test_the_filter_command_rejects_a_candidate_that_hangs_the_worker_instead_of_ending_the_run(tmp_path, monkeypatch):
    seen = {}

    def keep_shaders(candidates, **kwargs):
        seen.update(kwargs)
        return [], Counter(), Counter()

    monkeypatch.setattr("postluminal.evalsets.keep_shaders", keep_shaders)
    write_jsonl(tmp_path / "c.jsonl", [])
    main(
        [
            "filter",
            "--candidates",
            str(tmp_path / "c.jsonl"),
            "--out",
            str(tmp_path / "k.jsonl"),
            "--cache",
            str(tmp_path),
        ]
    )
    assert seen["reject_timeouts"] is True


def test_generate_items_hands_its_timeout_to_the_shader_filter(tmp_path, monkeypatch):
    seen = {}

    def keep_shaders(candidates, **kwargs):
        seen.update(kwargs)
        return [{}], Counter(), Counter()

    monkeypatch.setattr("postluminal.gen.filter.keep_shaders", keep_shaders)
    generate_items("eval", 1, 1, workers=1, cache=RefCache(tmp_path), timeout_s=7.5)
    assert seen["timeout_s"] == 7.5
