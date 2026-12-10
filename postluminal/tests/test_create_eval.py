import json

import pytest

from postluminal import create_eval, evalsets
from postluminal.create import (
    MATERIAL_THEMES_PATH,
    collect_briefs,
    content_words,
    host_sidecar_path,
    next_create_requests,
    request_overlaps_theme,
    themes_overlap,
)
from postluminal.create_eval import (
    FreezeError,
    brief_requests,
    collect_stage_briefs,
    core_words,
    critique_ids,
    edit_items,
    freeze,
    fs_items,
    main,
    mat_items,
    take_starts,
)
from postluminal.llm import Request, read_requests, write_requests
from postluminal.prompts import (
    BRIEF_RETRY_TEMPLATE,
    EDIT_KINDS,
    brief_text,
    create_messages,
    planner_messages,
)
from postluminal.records import read_jsonl, write_jsonl

BRIEF = {
    "subject": "lava",
    "look": "red",
    "motion": "slow",
    "interaction": "none",
    "technique": "fbm",
    "kind": "fullscreen",
}
MAT_BRIEF = BRIEF | {"kind": "material"}
MOUSE_BRIEF = BRIEF | {"interaction": "move the mouse to stir"}


def reply(row_id, brief, model="planner-x"):
    return {"id": row_id, "raw": json.dumps(brief), "model": model, "error": None}


def asked(*ids, kind="fullscreen"):
    return [Request(i, planner_messages(f"request {i}", kind), 0) for i in ids]


def test_content_words_drop_stop_words_and_plural_s():
    assert content_words("Animated lava with glowing cracks") == {"lava", "glowing", "crack"}


def test_content_words_keep_short_s_endings_and_letters_only():
    assert content_words("the gas, 3 orbs!") == {"gas", "orb"}


def test_request_overlap_rule_on_a_fixture():
    assert request_overlaps_theme("a slow lava flow", "lava")
    assert not request_overlaps_theme("molten glass", "lava")
    assert not request_overlaps_theme("a slow lava flow", "lava lamp")


def test_themes_overlap_is_symmetric_on_content_words():
    assert themes_overlap("force field", "a glowing force field")
    assert themes_overlap("a glowing force field", "force field")
    assert not themes_overlap("force field", "lava")


def material_themes() -> list[str]:
    return [entry["theme"] for entry in json.loads(MATERIAL_THEMES_PATH.read_text())["themes"]]


def test_material_requests_share_no_theme_with_training():
    mat_path = evalsets.EVALSETS_DIR / "create_mat.jsonl"
    if not (MATERIAL_THEMES_PATH.exists() and mat_path.exists()):
        return
    requests = [item["request"] for item in read_jsonl(mat_path)]
    clashes = [(r, t) for r in requests for t in material_themes() if request_overlaps_theme(r, t)]
    assert clashes == []


def test_material_themes_share_no_theme_with_set4():
    if not MATERIAL_THEMES_PATH.exists():
        return
    set4 = json.loads((evalsets.EVALSETS_DIR / "set4_themes.json").read_text())
    clashes = [(m, s) for m in material_themes() for s in set4 if themes_overlap(m, s)]
    assert clashes == []


def test_every_system_gets_the_frozen_brief():
    items = fs_items(["a lava lamp"], {"cfs-000": BRIEF}, "planner-x")
    [request] = next_create_requests(items, 1)
    assert request.messages == create_messages(items[0]["brief"], "fullscreen")
    assert brief_text(BRIEF) in request.messages[1]["content"]


def test_fs_items_carry_seed_mouse_and_planner():
    briefs = {"cfs-000": BRIEF, "cfs-001": MOUSE_BRIEF}
    items = fs_items(["a lava lamp", "a donut"], briefs, "planner-x")
    assert [item["id"] for item in items] == ["cfs-000", "cfs-001"]
    assert [item["seed"] for item in items] == [500_000, 500_001]
    assert [item["uses_mouse"] for item in items] == [False, True]
    assert items[1] == {
        "id": "cfs-001",
        "kind": "fullscreen",
        "task": "create",
        "request": "a donut",
        "brief": MOUSE_BRIEF,
        "brief_model": "planner-x",
        "seed": 500_001,
        "uses_mouse": True,
    }


def test_mat_items_never_use_the_mouse():
    items = mat_items(["molten glass"], {"cmat-00": MAT_BRIEF | {"interaction": "hover"}}, "planner-x")
    assert items[0]["id"] == "cmat-00"
    assert items[0]["seed"] == 510_000
    assert items[0]["kind"] == "material"
    assert items[0]["uses_mouse"] is False


def test_edit_items_fields_and_seeds():
    starts = [
        {
            "start_id": "s4-0001",
            "kind": "fullscreen",
            "start_shader": "A",
            "start_source": "converter",
            "uses_mouse": True,
        },
        {
            "start_id": "mreq-003-0",
            "kind": "material",
            "start_shader": "B",
            "start_source": "teacher-reserved",
            "uses_mouse": False,
        },
    ]
    items = edit_items(starts, ["make it blue", "slow it down"], ["palette", "speed"], "writer-y")
    assert items[1] == {
        "id": "cedit-001",
        "kind": "material",
        "task": "edit",
        "seed": 520_001,
        "uses_mouse": False,
        "start_id": "mreq-003-0",
        "start_shader": "B",
        "start_source": "teacher-reserved",
        "change_request": "slow it down",
        "edit_kind": "speed",
        "request_model": "writer-y",
    }
    assert items[0]["uses_mouse"] is True


def test_collect_briefs_asks_one_retry_per_brief_error():
    requests = asked("a", "b", "c")
    replies = [reply("a", BRIEF), {"id": "b", "raw": "not json", "model": "m", "error": None}]
    briefs, retries, counts = collect_briefs(
        requests, replies, {"a": "fullscreen", "b": "fullscreen", "c": "fullscreen"}
    )
    assert briefs == {"a": BRIEF}
    by_id = {r.row_id: r for r in retries}
    assert set(by_id) == {"b", "c"}
    assert by_id["b"].messages[:2] == requests[1].messages
    assert by_id["b"].messages[2] == {"role": "assistant", "content": "not json"}
    assert BRIEF_RETRY_TEMPLATE.split("{error}")[0] in by_id["b"].messages[3]["content"]
    assert by_id["c"].messages == requests[2].messages
    assert counts == {"parsed": 1, "brief_errors": 1, "no_reply": 1}


def stage(tmp_path, requests, replies, retry_replies=None):
    write_requests(tmp_path / "requests.jsonl", requests)
    write_jsonl(tmp_path / "replies.jsonl", replies)
    if retry_replies is not None:
        write_jsonl(tmp_path / "retry.replies.jsonl", retry_replies)


def test_a_brief_that_fails_twice_stops_the_freeze(tmp_path):
    bad = {"id": "a", "raw": "nope", "model": "m", "error": None}
    stage(tmp_path, asked("a"), [bad])
    briefs, counts = collect_stage_briefs(tmp_path, "", "fullscreen")
    assert briefs == {} and counts["retry_requests"] == 1
    assert [r["id"] for r in read_jsonl(tmp_path / "retry.requests.jsonl")] == ["a"]
    write_jsonl(tmp_path / "retry.replies.jsonl", [bad])
    with pytest.raises(FreezeError, match="a"):
        collect_stage_briefs(tmp_path, "", "fullscreen")


def test_the_retry_reply_completes_the_stage(tmp_path):
    bad = {"id": "a", "raw": "nope", "model": "m", "error": None}
    stage(tmp_path, asked("a", "b"), [bad, reply("b", BRIEF)], [reply("a", BRIEF)])
    briefs, counts = collect_stage_briefs(tmp_path, "", "fullscreen")
    assert set(briefs) == {"a", "b"}
    assert counts["retry_requests"] == 0


def test_freeze_refuses_a_file_outside_frozen_files(tmp_path, monkeypatch):
    monkeypatch.setattr(evalsets, "EVALSETS_DIR", tmp_path)
    with pytest.raises(ValueError, match="not_frozen.jsonl"):
        freeze({"not_frozen.jsonl": [{"id": "x"}]}, {})
    assert list(tmp_path.iterdir()) == []


def test_freeze_writes_files_and_the_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(evalsets, "EVALSETS_DIR", tmp_path)
    monkeypatch.setattr(evalsets, "FROZEN_FILES", ("create_fs.jsonl", "create_critique.json"))
    manifest = freeze(
        {"create_fs.jsonl": [{"id": "a"}, {"id": "b"}], "create_critique.json": ["a"]}, {"create_fs.jsonl": "note"}
    )
    assert read_jsonl(tmp_path / "create_fs.jsonl") == [{"id": "a"}, {"id": "b"}]
    assert json.loads((tmp_path / "create_critique.json").read_text()) == ["a"]
    assert manifest["files"]["create_fs.jsonl"]["items"] == 2
    assert manifest["provenance"] == {"create_fs.jsonl": "note"}
    assert json.loads((tmp_path / "MANIFEST.json").read_text()) == manifest


def test_freeze_refuses_to_replace_a_different_frozen_file(tmp_path, monkeypatch):
    monkeypatch.setattr(evalsets, "EVALSETS_DIR", tmp_path)
    monkeypatch.setattr(evalsets, "FROZEN_FILES", ("create_fs.jsonl",))
    freeze({"create_fs.jsonl": [{"id": "a"}]}, {})
    freeze({"create_fs.jsonl": [{"id": "a"}]}, {})
    with pytest.raises(FreezeError, match="create_fs.jsonl"):
        freeze({"create_fs.jsonl": [{"id": "b"}]}, {})


def test_critique_ids_are_25_fullscreen_and_15_material_with_seed_0():
    fs = [{"id": f"cfs-{i:03d}"} for i in range(120)]
    mat = [{"id": f"cmat-{i:02d}"} for i in range(60)]
    ids = critique_ids(fs, mat, seed=0)
    assert len(ids) == 40 and len(set(ids)) == 40
    assert sum(i.startswith("cfs-") for i in ids) == 25
    assert sum(i.startswith("cmat-") for i in ids) == 15
    assert ids == critique_ids(fs, mat, seed=0)
    assert ids != critique_ids(fs, mat, seed=1)


def test_brief_requests_ask_the_planner_with_seed_0():
    [request] = brief_requests([("cfs-000", "a lava lamp", "fullscreen")])
    assert request == Request("cfs-000", planner_messages("a lava lamp", "fullscreen"), 0)


def test_take_starts_one_per_theme_skips_empty_themes():
    groups = [[{"id": "a1"}, {"id": "a2"}], [], [{"id": "c1"}], [{"id": "d1"}]]
    assert [s["id"] for s in take_starts(groups, 2, per_group=1, refill=False)] == ["a1", "c1"]
    with pytest.raises(FreezeError):
        take_starts(groups, 4, per_group=1, refill=False)


def test_take_starts_materials_take_two_per_theme_then_refill_from_later_themes():
    groups = [[{"id": "a1"}, {"id": "a2"}, {"id": "a3"}], [{"id": "b1"}], [{"id": "c1"}, {"id": "c2"}]]
    assert [s["id"] for s in take_starts(groups, 5, per_group=2, refill=True)] == ["a1", "a2", "b1", "c1", "c2"]
    assert [s["id"] for s in take_starts(groups, 6, per_group=2, refill=True)][-1] == "a3"


def test_freeze_fs_cli_end_to_end(tmp_path, monkeypatch, capsys):
    evalsets_dir = tmp_path / "evalsets"
    evalsets_dir.mkdir()
    (evalsets_dir / "set4_themes.json").write_text(json.dumps(["a lava lamp", "a donut"]))
    monkeypatch.setattr(evalsets, "EVALSETS_DIR", evalsets_dir)
    monkeypatch.setattr(evalsets, "FROZEN_FILES", ("create_fs.jsonl",))
    monkeypatch.setattr(create_eval, "WORK", tmp_path / "work")
    stage_dir = tmp_path / "work" / "eval-fs"
    assert main(["freeze-fs", "--phase", "requests"]) == 0
    assert json.loads(capsys.readouterr().out) == {"requests": 2}
    requests = read_jsonl(stage_dir / "requests.jsonl")
    assert [r["id"] for r in requests] == ["cfs-000", "cfs-001"]
    write_jsonl(
        stage_dir / "replies.jsonl",
        [reply("cfs-000", BRIEF), {"id": "cfs-001", "raw": "x", "model": "planner-x", "error": None}],
    )
    assert main(["freeze-fs", "--phase", "collect"]) == 0
    assert json.loads(capsys.readouterr().out)["retry_requests"] == 1
    with pytest.raises(FreezeError, match="cfs-001"):
        main(["freeze-fs", "--phase", "write"])
    write_jsonl(stage_dir / "retry.replies.jsonl", [reply("cfs-001", MOUSE_BRIEF)])
    assert main(["freeze-fs", "--phase", "write"]) == 0
    frozen = read_jsonl(evalsets_dir / "create_fs.jsonl")
    assert [(i["request"], i["uses_mouse"], i["brief_model"]) for i in frozen] == [
        ("a lava lamp", False, "planner-x"),
        ("a donut", True, "planner-x"),
    ]


def test_freeze_mat_collect_meaning_and_briefs(tmp_path, monkeypatch, capsys):
    themes_path = tmp_path / "themes.json"
    themes_path.write_text(
        json.dumps({"themes": [{"theme": "lava", "requests": []}, {"theme": "water", "requests": []}]})
    )
    monkeypatch.setattr(create_eval, "MATERIAL_THEMES_PATH", themes_path)
    monkeypatch.setattr(create_eval, "WORK", tmp_path / "work")
    monkeypatch.setattr(create_eval, "MAT_ITEMS", 2)
    stage_dir = tmp_path / "work" / "eval-mat"
    assert main(["freeze-mat", "--phase", "requests"]) == 0
    assert json.loads(capsys.readouterr().out) == {"calls": 6}
    writer = read_jsonl(stage_dir / "writer.requests.jsonl")
    assert [w["seed"] for w in writer] == list(range(6))
    assert "lava, water" in writer[0]["messages"][0]["content"]
    assert main(["freeze-mat", "--phase", "requests", "--more", "2"]) == 0
    assert json.loads(capsys.readouterr().out) == {"calls": 8}
    assert len(read_jsonl(stage_dir / "writer.requests.jsonl")) == 8

    lists = [["a slow lava flow", "molten glass", "Molten Glass", "frosted ice", "a rusty gate"], ["a rusty gate"]]
    write_jsonl(
        stage_dir / "writer.replies.jsonl",
        [{"id": f"wr-{k}", "raw": json.dumps(v), "model": "w", "error": None} for k, v in enumerate(lists)],
    )
    assert main(["freeze-mat", "--phase", "collect"]) == 0
    counts = json.loads(capsys.readouterr().out)
    assert counts == {"candidates": 3, "word_overlaps": 1, "repeats": 2, "unusable_replies": 0}
    assert [c["request"] for c in read_jsonl(stage_dir / "candidates.jsonl")] == [
        "molten glass",
        "frosted ice",
        "a rusty gate",
    ]
    meaning = read_jsonl(stage_dir / "meaning.requests.jsonl")
    assert len(meaning) == 3

    answers = {
        "mc-000": {"same": False, "theme": ""},
        "mc-001": {"same": True, "theme": "water"},
        "mc-002": {"same": False, "theme": ""},
    }
    write_jsonl(
        stage_dir / "meaning.replies.jsonl",
        [{"id": k, "raw": json.dumps(v), "model": "p", "error": None} for k, v in answers.items()],
    )
    assert main(["freeze-mat", "--phase", "meaning"]) == 0
    assert json.loads(capsys.readouterr().out)["survivors"] == 2

    assert main(["freeze-mat", "--phase", "briefs"]) == 0
    assert json.loads(capsys.readouterr().out) == {"requests": 2}
    briefs = read_jsonl(stage_dir / "briefs.requests.jsonl")
    assert [b["id"] for b in briefs] == ["cmat-00", "cmat-01"]
    assert "molten glass" in briefs[0]["messages"][1]["content"]

    write_jsonl(
        stage_dir / "briefs.replies.jsonl",
        [reply("cmat-00", MAT_BRIEF), {"id": "cmat-01", "raw": "x", "model": "p", "error": None}],
    )
    assert main(["freeze-mat", "--phase", "briefs-collect"]) == 0
    assert json.loads(capsys.readouterr().out)["retry_requests"] == 1
    assert [r["id"] for r in read_jsonl(stage_dir / "briefs.retry.requests.jsonl")] == ["cmat-01"]


def meaning_fixture(tmp_path, monkeypatch, pairwise=None):
    """Candidates A-D: A listwise false, B and C flagged with a listed theme, D flagged with an unlisted one."""
    themes_path = tmp_path / "themes.json"
    themes_path.write_text(
        json.dumps({"themes": [{"theme": "Shifting Sand", "requests": []}, {"theme": "Water", "requests": []}]})
    )
    monkeypatch.setattr(create_eval, "MATERIAL_THEMES_PATH", themes_path)
    monkeypatch.setattr(create_eval, "WORK", tmp_path)
    stage_dir = tmp_path / "eval-mat"
    write_jsonl(
        stage_dir / "candidates.jsonl",
        [{"id": f"mc-00{i}", "request": f"request {name}"} for i, name in enumerate("ABCD")],
    )
    listwise = {
        "mc-000": {"same": False, "theme": ""},
        "mc-001": {"same": True, "theme": " shifting sand "},
        "mc-002": {"same": True, "theme": "Water"},
        "mc-003": {"same": True, "theme": "Granite"},
    }
    write_jsonl(
        stage_dir / "meaning.replies.jsonl",
        [{"id": k, "raw": json.dumps(v), "model": "p", "error": None} for k, v in listwise.items()],
    )
    if pairwise is not None:
        write_jsonl(
            stage_dir / "pairwise.replies.jsonl",
            [{"id": k, "raw": json.dumps(v), "model": "p", "error": None} for k, v in pairwise.items()],
        )
    return stage_dir


def test_freeze_mat_pairwise_requests_hold_only_flagged_candidates_with_a_listed_theme(tmp_path, monkeypatch):
    stage_dir = meaning_fixture(tmp_path, monkeypatch)
    assert main(["freeze-mat", "--phase", "meaning"]) == 0
    asked_rows = read_jsonl(stage_dir / "pairwise.requests.jsonl")
    assert [r["id"] for r in asked_rows] == ["mc-001", "mc-002"]
    assert "Theme: Shifting Sand\nRequest: request B\n" in asked_rows[0]["messages"][0]["content"]
    assert "Theme: Water\nRequest: request C\n" in asked_rows[1]["messages"][0]["content"]


def test_freeze_mat_meaning_rescues_candidates_the_pairwise_recheck_rejects(tmp_path, monkeypatch, capsys):
    stage_dir = meaning_fixture(tmp_path, monkeypatch, pairwise={"mc-001": {"same": False}, "mc-002": {"same": True}})
    assert main(["freeze-mat", "--phase", "meaning"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "listwise_same": 3,
        "unanswered": 0,
        "theme_not_listed": 1,
        "pairwise_asked": 2,
        "pairwise_same": 1,
        "pairwise_unanswered": 0,
        "rule1_dropped": 0,
        "rule2_dropped": 0,
        "survivors": 2,
    }
    survivors = read_jsonl(stage_dir / "survivors.jsonl")
    assert [s["id"] for s in survivors] == ["mc-000", "mc-001"]
    assert "matched_theme" not in survivors[0] and survivors[1]["matched_theme"] == "Shifting Sand"


def test_freeze_mat_meaning_drops_flagged_candidates_without_a_pairwise_reply(tmp_path, monkeypatch, capsys):
    stage_dir = meaning_fixture(tmp_path, monkeypatch, pairwise={"mc-001": {"same": False}})
    assert main(["freeze-mat", "--phase", "meaning"]) == 0
    counts = json.loads(capsys.readouterr().out)
    assert counts["pairwise_unanswered"] == 1 and counts["survivors"] == 2
    assert [s["id"] for s in read_jsonl(stage_dir / "survivors.jsonl")] == ["mc-000", "mc-001"]


def test_core_words_drop_motion_and_generic_words_by_their_normalized_form():
    assert core_words("Design seamless loop for woven bamboo mat pattern") == {"woven", "bamboo", "mat"}


def word_rule_fixture(tmp_path, monkeypatch, rows):
    """rows: (request, listwise theme or None for a listwise pass). Every pairwise reply is same=False."""
    themes = ["Brushed Titanium", "Drifting Snow"]
    themes_path = tmp_path / "themes.json"
    themes_path.write_text(json.dumps({"themes": [{"theme": t, "requests": []} for t in themes]}))
    monkeypatch.setattr(create_eval, "MATERIAL_THEMES_PATH", themes_path)
    monkeypatch.setattr(create_eval, "WORK", tmp_path)
    stage_dir = tmp_path / "eval-mat"
    ids = [f"mc-{i:03d}" for i in range(len(rows))]
    write_jsonl(stage_dir / "candidates.jsonl", [{"id": ids[n], "request": r} for n, (r, _) in enumerate(rows)])

    def replies(payloads):
        return [{"id": i, "raw": json.dumps(p), "model": "p", "error": None} for i, p in payloads.items()]

    listwise = {ids[n]: {"same": t is not None, "theme": t or ""} for n, (_, t) in enumerate(rows)}
    write_jsonl(stage_dir / "meaning.replies.jsonl", replies(listwise))
    write_jsonl(stage_dir / "pairwise.replies.jsonl", replies({i: {"same": False} for i in ids}))
    return stage_dir


def run_meaning(stage_dir, capsys):
    assert main(["freeze-mat", "--phase", "meaning"]) == 0
    counts = json.loads(capsys.readouterr().out)
    return counts, [s["request"] for s in read_jsonl(stage_dir / "survivors.jsonl")]


def test_rule1_drops_a_rescue_sharing_a_core_word_with_its_theme_and_keeps_motion_only_overlap(
    tmp_path, monkeypatch, capsys
):
    rows = [
        ("brushed stainless steel", "Brushed Titanium"),
        ("drifting cherry blossom petals", "Drifting Snow"),
    ]
    counts, kept = run_meaning(word_rule_fixture(tmp_path, monkeypatch, rows), capsys)
    assert kept == ["drifting cherry blossom petals"]
    assert (counts["rule1_dropped"], counts["rule2_dropped"], counts["survivors"]) == (1, 0, 1)


def test_rule1_never_checks_a_listwise_pass(tmp_path, monkeypatch, capsys):
    rows = [("brushed stainless steel", None)]
    counts, kept = run_meaning(word_rule_fixture(tmp_path, monkeypatch, rows), capsys)
    assert kept == ["brushed stainless steel"] and counts["rule1_dropped"] == 0


def test_rule2_drops_the_later_of_two_requests_sharing_two_core_words(tmp_path, monkeypatch, capsys):
    rows = [(r, None) for r in ("kelp forest canopy", "swaying kelp forest", "kelp ribbon", "quartz crystal")]
    counts, kept = run_meaning(word_rule_fixture(tmp_path, monkeypatch, rows), capsys)
    assert kept == ["kelp forest canopy", "kelp ribbon", "quartz crystal"]
    assert (counts["rule1_dropped"], counts["rule2_dropped"], counts["survivors"]) == (0, 1, 3)


def test_rule2_ignores_a_request_rule1_dropped(tmp_path, monkeypatch, capsys):
    rows = [("brushed copper plate", "Brushed Titanium"), ("brushed copper plate", None)]
    counts, kept = run_meaning(word_rule_fixture(tmp_path, monkeypatch, rows), capsys)
    assert kept == ["brushed copper plate"]
    assert (counts["rule1_dropped"], counts["rule2_dropped"]) == (1, 0)


def test_freeze_mat_needs_enough_survivors(tmp_path, monkeypatch):
    monkeypatch.setattr(create_eval, "WORK", tmp_path)
    write_jsonl(tmp_path / "eval-mat" / "survivors.jsonl", [{"id": "mc-000", "request": "molten glass"}])
    with pytest.raises(FreezeError, match="60"):
        main(["freeze-mat", "--phase", "briefs"])


def replacement_fixture(tmp_path, monkeypatch, replacements):
    """Five survivors, three slots; mc-003 swaps in for the slot holding mc-001."""
    monkeypatch.setattr(create_eval, "WORK", tmp_path)
    monkeypatch.setattr(create_eval, "MAT_ITEMS", 3)
    stage_dir = tmp_path / "eval-mat"
    write_jsonl(stage_dir / "survivors.jsonl", [{"id": f"mc-00{i}", "request": f"request {i}"} for i in range(5)])
    (stage_dir / "replacements.json").write_text(json.dumps(replacements))
    return stage_dir


SWAP = {"id": "cmat-01", "was": "mc-001", "candidate": "mc-003", "reason": "restates cmat-02"}


def test_mat_survivors_swap_exactly_the_listed_slot(tmp_path, monkeypatch):
    replacement_fixture(tmp_path, monkeypatch, [SWAP])
    assert [s["id"] for s in create_eval._mat_survivors()] == ["mc-000", "mc-003", "mc-002"]
    items = mat_items(
        [s["request"] for s in create_eval._mat_survivors()], {f"cmat-{i:02d}": MAT_BRIEF for i in range(3)}, "p"
    )
    assert [(i["id"], i["seed"], i["request"]) for i in items] == [
        ("cmat-00", 510_000, "request 0"),
        ("cmat-01", 510_001, "request 3"),
        ("cmat-02", 510_002, "request 2"),
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"was": "mc-002"}, "holds mc-001"),
        ({"candidate": "mc-099"}, "not a survivor"),
        ({"candidate": "mc-002"}, "already sits"),
    ],
)
def test_mat_survivors_refuse_a_replacement_that_does_not_fit(tmp_path, monkeypatch, change, message):
    replacement_fixture(tmp_path, monkeypatch, [SWAP | change])
    with pytest.raises(FreezeError, match=message):
        create_eval._mat_survivors()


def test_mat_survivors_without_a_replacements_file_are_the_first_slots(tmp_path, monkeypatch):
    stage_dir = replacement_fixture(tmp_path, monkeypatch, [])
    (stage_dir / "replacements.json").unlink()
    assert [s["id"] for s in create_eval._mat_survivors()] == ["mc-000", "mc-001", "mc-002"]
    assert create_eval._mat_brief_ids() == ["cmat-00", "cmat-01", "cmat-02"]


def test_a_replaced_slot_gets_its_own_brief_request_and_never_the_old_reply(tmp_path, monkeypatch, capsys):
    stage_dir = replacement_fixture(tmp_path, monkeypatch, [SWAP])
    assert main(["freeze-mat", "--phase", "briefs"]) == 0
    capsys.readouterr()
    assert [r["id"] for r in read_jsonl(stage_dir / "briefs.requests.jsonl")] == [
        "cmat-00",
        "cmat-01~mc-003",
        "cmat-02",
    ]

    old = MAT_BRIEF | {"subject": "OLD cmat-01 brief"}
    new = MAT_BRIEF | {"subject": "new brief"}
    replies = [reply("cmat-00", MAT_BRIEF), reply("cmat-01", old), reply("cmat-02", MAT_BRIEF)]
    write_jsonl(stage_dir / "briefs.replies.jsonl", replies)
    assert main(["freeze-mat", "--phase", "briefs-collect"]) == 0
    assert json.loads(capsys.readouterr().out)["retry_requests"] == 1
    with pytest.raises(FreezeError, match="cmat-01~mc-003"):
        create_eval._complete_briefs(stage_dir, "briefs.", "material")

    write_jsonl(stage_dir / "briefs.replies.jsonl", [*replies, reply("cmat-01~mc-003", new)])
    (stage_dir / "meaning.counts.json").write_text(
        json.dumps(
            {"listwise_same": 0, "pairwise_asked": 0, "pairwise_same": 0, "pairwise_unanswered": 0}
            | {"rule1_dropped": 0, "rule2_dropped": 0}
        )
    )
    write_jsonl(stage_dir / "candidates.jsonl", [])
    themes_path = tmp_path / "themes.json"
    themes_path.write_text(json.dumps({"themes": []}))
    monkeypatch.setattr(create_eval, "MATERIAL_THEMES_PATH", themes_path)
    evalsets_dir = tmp_path / "evalsets"
    write_jsonl(evalsets_dir / "create_fs.jsonl", [{"id": f"cfs-{i:03d}"} for i in range(30)])
    monkeypatch.setattr(evalsets, "EVALSETS_DIR", evalsets_dir)
    monkeypatch.setattr(evalsets, "FROZEN_FILES", ("create_mat.jsonl", "create_critique.json"))
    monkeypatch.setattr(create_eval, "CRITIQUE_FS", 2)
    monkeypatch.setattr(create_eval, "CRITIQUE_MAT", 2)
    assert main(["freeze-mat", "--phase", "write", "--note", ""]) == 0

    frozen = {row["id"]: row for row in read_jsonl(evalsets_dir / "create_mat.jsonl")}
    assert frozen["cmat-01"]["brief"]["subject"] == "new brief"
    assert frozen["cmat-01"]["request"] == "request 3"
    assert frozen["cmat-00"]["brief"]["subject"] == "lava"
    note = json.loads((evalsets_dir / "MANIFEST.json").read_text())["provenance"]["create_mat.jsonl"]
    assert "cmat-01 replaced mc-001 with mc-003: restates cmat-02" in note
    assert json.loads((evalsets_dir / "create_critique.json").read_text()) == critique_ids(
        read_jsonl(evalsets_dir / "create_fs.jsonl"), list(frozen.values())
    )


def starts_fixture(tmp_path, monkeypatch):
    """Two set 4 themes with two items each, two reserved material themes with two kept materials each."""
    evalsets_dir = tmp_path / "evalsets"
    evalsets_dir.mkdir()
    set4 = [
        {"id": "s4-0", "theme": "donut", "seed": 1, "uses_mouse": False},
        {"id": "s4-1", "theme": "donut", "seed": 2, "uses_mouse": True},
        {"id": "s4-2", "theme": "burger", "seed": 3, "uses_mouse": False},
    ]
    write_jsonl(evalsets_dir / "set4.jsonl", set4)
    (evalsets_dir / "set4_themes.json").write_text(json.dumps(["donut", "burger"]))
    themes_path = tmp_path / "themes.json"
    themes_path.write_text(
        json.dumps(
            {"themes": [{"theme": "lava", "requests": []}, {"theme": "ice", "requests": []}], "reserved": [1, 0]}
        )
    )
    converter = tmp_path / "staging" / "eval-edit"
    write_jsonl(
        converter / "converter.jsonl",
        [{"id": "s4-0", "raw": "CONV0", "error": None}, {"id": "s4-1", "raw": None, "error": "refused"}],
    )
    write_jsonl(converter / "converter.verdicts.jsonl", [{"item_id": "s4-0", "passed": True}])
    model_dir = tmp_path / "sftb2"
    write_jsonl(
        model_dir / "attempt1.jsonl",
        [
            {"id": "s4-1", "raw": "```glsl\nB2_1\n```", "error": None},
            {"id": "s4-2", "raw": "```glsl\nB2_2\n```", "error": None},
        ],
    )
    write_jsonl(
        model_dir / "runs.jsonl",
        [{"item_id": "s4-1", "verdicts": [{"passed": True}]}, {"item_id": "s4-2", "verdicts": [{"passed": True}]}],
    )
    work = tmp_path / "work"
    write_jsonl(
        work / "mat-reserved" / "kept.jsonl",
        [
            {"id": "mreq-001-0", "shader": "ICE0"},
            {"id": "mreq-001-2", "shader": "ICE2"},
            {"id": "mreq-000-1", "shader": "LAVA1"},
        ],
    )
    monkeypatch.setattr(evalsets, "EVALSETS_DIR", evalsets_dir)
    monkeypatch.setattr(create_eval, "MATERIAL_THEMES_PATH", themes_path)
    monkeypatch.setattr(create_eval, "STAGING", tmp_path / "staging")
    monkeypatch.setattr(create_eval, "WORK", work)
    monkeypatch.setattr(create_eval, "SFT_B2_SET4_DIR", model_dir)
    monkeypatch.setattr(create_eval, "EDIT_FS_STARTS", 2)
    monkeypatch.setattr(create_eval, "EDIT_MAT_STARTS", 3)
    return work / "eval-edit"


def test_freeze_edit_starts_prefer_the_converter_then_sftb2_then_replace_unrendered(tmp_path, monkeypatch, capsys):
    stage_dir = starts_fixture(tmp_path, monkeypatch)
    assert main(["freeze-edit", "--phase", "starts"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["sources"] == {"converter": 1, "sftb2-set4": 1, "teacher-reserved": 3}
    starts = read_jsonl(stage_dir / "starts.jsonl")
    by_id = {s["start_id"]: s for s in starts}
    assert (by_id["s4-0"]["start_source"], by_id["s4-0"]["start_shader"]) == ("converter", "CONV0\n")
    assert (by_id["s4-2"]["start_source"], by_id["s4-2"]["start_shader"]) == ("sftb2-set4", "B2_2\n")
    assert [s["kind"] for s in starts] == ["fullscreen"] * 2 + ["material"] * 3
    assert [s["start_id"] for s in starts[2:]] == ["mreq-001-0", "mreq-001-2", "mreq-000-1"]
    scored = read_jsonl(stage_dir / "items.jsonl")
    assert [i["id"] for i in scored] == [s["start_id"] for s in starts]
    assert all(i["task"] == "edit" for i in scored)
    rows = {r["id"]: r for r in read_jsonl(stage_dir / "attempt1.jsonl")}
    assert rows["s4-0"]["raw"].startswith("```glsl\nCONV0")

    verdicts = [{"item_id": s["start_id"], "valid": s["start_id"] != "s4-0"} for s in starts]
    write_jsonl(tmp_path / "verdicts.jsonl", verdicts)
    assert main(["freeze-edit", "--phase", "starts", "--verdicts", str(tmp_path / "verdicts.jsonl")]) == 0
    second = json.loads(capsys.readouterr().out)
    starts = read_jsonl(stage_dir / "starts.jsonl")
    by_id = {s["start_id"]: s for s in starts}
    assert "s4-0" not in by_id
    assert by_id["s4-1"]["start_source"] == "sftb2-set4"
    assert [s["start_id"] for s in starts if not s["rendered"]] == ["s4-1"]
    assert second["unrendered"] == 1
    with pytest.raises(FreezeError, match="rendered"):
        main(["freeze-edit", "--phase", "write"])


def test_freeze_edit_requests_retry_once_and_write(tmp_path, monkeypatch, capsys):
    stage_dir = starts_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(evalsets, "FROZEN_FILES", ("create_edit.jsonl",))
    main(["freeze-edit", "--phase", "starts"])
    starts = read_jsonl(stage_dir / "starts.jsonl")
    write_jsonl(tmp_path / "verdicts.jsonl", [{"item_id": s["start_id"], "valid": True} for s in starts])
    main(["freeze-edit", "--phase", "starts", "--verdicts", str(tmp_path / "verdicts.jsonl")])
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["unrendered"] == 0

    assert main(["freeze-edit", "--phase", "requests"]) == 0
    requests = read_jsonl(stage_dir / "requests.jsonl")
    assert [r["id"] for r in requests] == [f"cedit-{i:03d}" for i in range(5)]
    assert [r["seed"] for r in requests] == list(range(5))
    assert {r["meta"]["edit_kind"] for r in requests} <= set(EDIT_KINDS)
    assert starts[0]["start_shader"] in requests[0]["messages"][0]["content"]

    def answer(request, text):
        raw = json.dumps({"change_request": text})
        return {"id": request["id"], **request["meta"], "raw": raw, "model": "writer-y", "error": None}

    replies = [answer(r, "make it bluer") for r in requests]
    replies[2] = answer(requests[2], "use `vec3` here")
    write_jsonl(stage_dir / "replies.jsonl", replies)
    assert main(["freeze-edit", "--phase", "requests", "--retry"]) == 0
    retry = read_jsonl(stage_dir / "retry.requests.jsonl")
    assert [r["id"] for r in retry] == ["cedit-002"]
    assert "backtick" in retry[0]["messages"][-1]["content"]

    with pytest.raises(FreezeError, match="cedit-002"):
        main(["freeze-edit", "--phase", "write"])
    write_jsonl(stage_dir / "retry.replies.jsonl", [answer(requests[2], "make the glow warmer")])
    assert main(["freeze-edit", "--phase", "write"]) == 0
    items = read_jsonl(tmp_path / "evalsets" / "create_edit.jsonl")
    assert len(items) == 5
    assert items[2]["change_request"] == "make the glow warmer"
    assert items[2]["edit_kind"] == requests[2]["meta"]["edit_kind"]
    assert {i["request_model"] for i in items} == {"writer-y"}
    assert [i["start_id"] for i in items] == [s["start_id"] for s in starts]


PASS_JSON = json.dumps({"subject": True, "look": True, "score": 8, "reason": "ok"})
FAIL_JSON = json.dumps({"subject": False, "look": True, "score": 3, "reason": "no"})
CONTROL_OK = {"fullscreen": {"passed": True}, "material": {"passed": True}, "edit": {"passed": True}}
CONTROL_NONE = {"fullscreen": {"passed": False}, "material": {"passed": False}, "edit": {"passed": False}}


@pytest.fixture
def layout(tmp_path, monkeypatch):
    monkeypatch.setattr(create_eval, "EVAL_ROOT", tmp_path / "work" / "eval")
    monkeypatch.setattr(create_eval, "EVAL_STAGING", tmp_path / "staging" / "eval")
    monkeypatch.setattr(create_eval, "RUNS_DIR", tmp_path / "runs")
    return tmp_path


def run_item(item_id, kind="fullscreen", **extra):
    return {
        "id": item_id,
        "kind": kind,
        "task": "create",
        "seed": 7,
        "uses_mouse": False,
        "brief": BRIEF | {"kind": kind},
    } | extra


def run_verdict(item_id, attempt=1, *, failure=None, compiled=True, harness="create-1", **extra):
    valid = failure is None
    return {
        "item_id": item_id,
        "attempt": attempt,
        "compiled": compiled,
        "failure": failure,
        "valid": valid,
        "passed": valid,
        "frames": [f"staging/{item_id}/a{attempt}_{k}.png" for k in range(3)] if compiled else [],
        "harness_version": harness,
    } | extra


def write_stage(
    set_name,
    system,
    items,
    outcomes,
    *,
    temperature=0,
    mesa="mesa-24",
    godot="4.4",
    harness="create-1",
    frozen=None,
):
    """A finished run: `outcomes` maps item id to its verdicts, one per attempt, in the layout `create score` leaves."""
    directory = create_eval.EVAL_ROOT / set_name / system
    staging = create_eval.EVAL_STAGING / set_name / system
    write_jsonl(directory / "items.jsonl", items)
    directory.joinpath("frozen.json").write_text(json.dumps(frozen or {"set_sha256": "s", "prompt_sha256": "p"}))
    for attempt in range(1, max(len(v) for v in outcomes.values()) + 1):
        asked = {item_id: v[attempt - 1] for item_id, v in outcomes.items() if len(v) >= attempt}
        write_jsonl(
            directory / f"attempt{attempt}.jsonl",
            [
                {
                    "id": item_id,
                    "raw": f"```glsl\nSHADER {item_id} {attempt}\n```",
                    "model": f"served-{system}",
                    "temperature": temperature,
                    "error": None,
                }
                for item_id in asked
            ],
        )
        path = staging / f"attempt{attempt}.verdicts.jsonl"
        write_jsonl(path, [v | {"harness_version": harness} for v in asked.values()])
        host = {"gl_renderer": "llvmpipe", "gl_version": "4.5", "mesa_version": mesa, "godot_version": godot}
        host_sidecar_path(path).write_text(json.dumps(host))


def write_judge_replies(set_name, system, replies):
    """Judge replies for the requests `judge --phase requests` writes: item id -> raw reply text."""
    directory = create_eval.EVAL_ROOT / set_name / system
    write_requests(directory / "judge.requests.jsonl", create_eval.judge_requests(set_name, system))
    rows = [{"id": item_id, "raw": raw, "error": None} for item_id, raw in replies.items()]
    write_jsonl(directory / "judge.jsonl", rows)


def two_item_run(set_name, system, kind, **conditions):
    items = [run_item(f"{set_name}-{i}", kind) for i in range(2)]
    write_stage(set_name, system, items, {item["id"]: [run_verdict(item["id"])] for item in items}, **conditions)
    return items


@pytest.mark.parametrize(
    ("override", "differing"),
    [
        ({"frozen": {"set_sha256": "other", "prompt_sha256": "p"}}, "set_sha256"),
        ({"frozen": {"set_sha256": "s", "prompt_sha256": "other"}}, "prompt_sha256"),
        ({"temperature": 0.7}, "coder"),
        ({"harness": "create-2"}, "create_harness_version"),
        ({"mesa": "mesa-25"}, "mesa"),
        ({"godot": "4.5"}, "godot"),
    ],
)
def test_compare_refuses_runs_under_different_conditions(layout, override, differing):
    two_item_run("create_fs", "base", "fullscreen")
    two_item_run("create_fs", "winner", "fullscreen", **override)
    with pytest.raises(ValueError, match=f"{differing} differs"):
        create_eval.compare("create_fs", "base", "winner", CONTROL_NONE)
    assert not (create_eval.RUNS_DIR / "compare_create_create_fs_base_vs_winner.json").exists()


def test_compare_reports_second_minus_first_in_a_file_keyed_by_set(layout):
    items = [run_item(f"cfs-{i}") for i in range(4)]
    write_stage(
        "create_fs", "base", items, {i["id"]: [run_verdict(i["id"], failure="compile", compiled=False)] for i in items}
    )
    write_stage("create_fs", "winner", items, {i["id"]: [run_verdict(i["id"])] for i in items})
    report = create_eval.compare("create_fs", "base", "winner", CONTROL_NONE)
    assert report["difference"] == "winner minus base"
    assert (report["compile_at_1"]["first"], report["compile_at_1"]["second"], report["compile_at_1"]["diff"]) == (
        0,
        1,
        1,
    )
    assert report["judge_pass"] == "not measured"
    assert json.loads((create_eval.RUNS_DIR / "compare_create_create_fs_base_vs_winner.json").read_text()) == report


def test_compare_leaves_judge_errors_out_of_both_sides(layout):
    items = [run_item(f"cfs-{i}") for i in range(3)]
    for system in ("base", "winner"):
        write_stage("create_fs", system, items, {i["id"]: [run_verdict(i["id"])] for i in items})
    write_judge_replies("create_fs", "base", {"cfs-0": PASS_JSON, "cfs-1": PASS_JSON, "cfs-2": "junk"})
    write_judge_replies("create_fs", "winner", {"cfs-0": FAIL_JSON, "cfs-1": PASS_JSON, "cfs-2": PASS_JSON})
    for system in ("base", "winner"):
        write_jsonl(
            create_eval.EVAL_ROOT / "create_fs" / system / "judge.retry.jsonl",
            [{"id": "cfs-2", "raw": "junk" if system == "base" else PASS_JSON, "error": None}],
        )
    report = create_eval.compare("create_fs", "base", "winner", CONTROL_OK)
    assert report["judge_pass"]["n"] == 2
    assert report["judge_pass"]["diff"] == -0.5
    assert report["judge_errors_left_out"] == 1


def test_summary_reports_material_judge_metrics_as_not_measured_after_a_failed_control(layout):
    items = two_item_run("create_mat", "winner", "material")
    write_judge_replies("create_mat", "winner", {item["id"]: PASS_JSON for item in items})
    failed = {"fullscreen": {"passed": True}, "material": {"passed": False}, "edit": {"passed": True}}
    block = create_eval.summarize("create_mat", "winner", failed)
    assert block["judge_pass"] == block["judge_score"] == "not measured"
    assert block["create_summary"]["valid"] == 1.0
    assert block["served_model"] == "served-winner"
    assert block["conditions"]["mesa"] == "mesa-24"
    block = create_eval.summarize("create_mat", "winner", CONTROL_OK)
    assert block["judge_pass"]["rate"] == 1.0
    assert block["judge_pass"]["ci95"][1] == 1.0
    assert block["judge_score"] == 8.0
    assert block["judge_errors"] == 0
    record = json.loads((create_eval.RUNS_DIR / "create_eval_winner.json").read_text())
    assert record["create_mat"] == block
    runs = read_jsonl(create_eval.EVAL_ROOT / "create_mat" / "winner" / "runs.jsonl")
    assert [run["item_id"] for run in runs] == [item["id"] for item in items]
    assert runs[0]["passed_at"] == 1 and runs[0]["judge"] == {"pass": 1, "score": 8}


def test_summary_keeps_other_sets_in_the_system_record(layout):
    two_item_run("create_mat", "winner", "material")
    create_eval.RUNS_DIR.mkdir()
    (create_eval.RUNS_DIR / "create_eval_winner.json").write_text(json.dumps({"create_fs": {"n": 1}}))
    create_eval.summarize("create_mat", "winner", CONTROL_NONE)
    record = json.loads((create_eval.RUNS_DIR / "create_eval_winner.json").read_text())
    assert set(record) == {"create_fs", "create_mat"}


def test_judge_requests_skip_invalid_renders_and_use_the_first_mouse_position(layout):
    items = [run_item("cfs-0", uses_mouse=True), run_item("cfs-1")]
    write_stage(
        "create_fs",
        "base",
        items,
        {
            "cfs-0": [run_verdict("cfs-0", frames=[f"f{k}.png" for k in range(6)])],
            "cfs-1": [run_verdict("cfs-1", failure="blank")],
        },
    )
    [request] = create_eval.judge_requests("create_fs", "base")
    assert request.row_id == "cfs-0"
    urls = [part["image_url"]["url"] for part in request.messages[1]["content"] if part["type"] == "image_url"]
    assert urls == [f"file:f{k}.png" for k in range(3)]


def critique_fixture(layout):
    fs = [run_item("cfs-000"), run_item("cfs-001")]
    mat = [run_item("cmat-00", "material")]
    outcomes = {
        "create_fs": {
            "cfs-000": [run_verdict("cfs-000")],
            "cfs-001": [run_verdict("cfs-001", i, failure="compile", compiled=False) for i in (1, 2, 3)],
        },
        "create_mat": {"cmat-00": [run_verdict("cmat-00")]},
    }
    for set_name, items in (("create_fs", fs), ("create_mat", mat)):
        write_stage(set_name, "sftd", items, outcomes[set_name])
        replies = {item["id"]: PASS_JSON if item["id"] != "cfs-000" else FAIL_JSON for item in items}
        write_judge_replies(set_name, "sftd", {i: r for i, r in replies.items() if outcomes[set_name][i][-1]["valid"]})
    evalsets.EVALSETS_DIR.joinpath("create_critique.json").write_text(json.dumps(["cfs-000", "cfs-001", "cmat-00"]))


def test_critique_keeps_before_as_after_when_nothing_compiled(layout, monkeypatch):
    monkeypatch.setattr(evalsets, "EVALSETS_DIR", layout / "evalsets")
    evalsets.EVALSETS_DIR.mkdir()
    critique_fixture(layout)
    requests = create_eval.critique_requests("sftd")
    assert [request.row_id for request in requests] == ["cfs-000", "cmat-00"]
    asked = {"cfs-000": "make the sun brighter", "cmat-00": "```not a change request```"}
    replies = [{"id": i, "raw": json.dumps({"change_request": text}), "error": None} for i, text in asked.items()]
    [item] = create_eval.critique_items("sftd", replies)
    assert item["id"] == "cfs-000"
    assert item["task"] == "edit"
    assert item["start_shader"] == "SHADER cfs-000 1\n"
    assert item["change_request"] == "make the sun brighter"
    assert item["brief"] == BRIEF | {"kind": "fullscreen"}

    write_stage("critique", "sftd", [item], {"cfs-000": [run_verdict("cfs-000")]})
    write_judge_replies("critique", "sftd", {"cfs-000": PASS_JSON})
    gain = create_eval.critique_gain("sftd", CONTROL_OK)
    by_id = {row["id"]: row for row in gain["items"]}
    assert by_id["cfs-000"]["score_gain"] == 8 - 3
    assert by_id["cfs-000"]["pass_gain"] == 1
    assert by_id["cfs-001"] == {
        "id": "cfs-001",
        "critiqued": False,
        "score_before": 0,
        "score_after": 0,
        "score_gain": 0,
        "pass_before": 0,
        "pass_after": 0,
        "pass_gain": 0,
    }
    assert by_id["cmat-00"]["critiqued"] is False
    assert by_id["cmat-00"]["score_gain"] == 0
    assert gain["n"] == 3 and gain["critiqued"] == 1


def test_control_requests_and_collect_apply_the_ninety_ten_rule(layout, monkeypatch):
    monkeypatch.setattr(create_eval, "WORK", layout / "work")
    monkeypatch.setattr(create_eval, "STAGING", layout / "staging")
    monkeypatch.setattr(create_eval, "CONTROL_DIR", layout / "work" / "control")
    monkeypatch.setattr(
        create_eval, "CONTROL_SOURCES", {"fullscreen": (("fs", "items.jsonl"),), "material": (("mat", "items.jsonl"),)}
    )
    monkeypatch.setattr(create_eval, "CONTROL_SIZES", {"fullscreen": 4, "material": 2})
    for stage_name, kind, count in (("fs", "fullscreen", 5), ("mat", "material", 2)):
        items = [run_item(f"{stage_name}-{i}", kind, theme=f"{stage_name}-theme-{i}") for i in range(count)]
        write_jsonl(layout / "work" / stage_name / "items.jsonl", items)
        write_jsonl(layout / "staging" / stage_name / "attempt1.verdicts.jsonl", [run_verdict(i["id"]) for i in items])
    assert create_eval.main(["control", "--kind", "brief", "--phase", "requests"]) == 0
    requests = read_requests(create_eval.CONTROL_DIR / "brief.requests.jsonl")
    assert len(requests) == 2 * (4 + 2)
    own = {r.row_id.split(":", 2)[2] for r in requests if r.row_id.startswith("own:")}
    shuffled = {r.row_id.split(":", 2)[2] for r in requests if r.row_id.startswith("shuffled:")}
    assert own == shuffled and len(own) == 6

    def answer(request):
        raw = PASS_JSON if request.row_id.startswith("own:") else FAIL_JSON
        return {"id": request.row_id, "raw": raw, "error": None}

    write_jsonl(create_eval.CONTROL_DIR / "brief.replies.jsonl", [answer(r) for r in requests])
    assert create_eval.main(["control", "--kind", "brief", "--phase", "collect"]) == 0
    record = json.loads((create_eval.RUNS_DIR / "judge_control.json").read_text())
    assert record["off"]["fullscreen"] == {
        "own_pass": 1.0,
        "shuffled_pass": 0.0,
        "passed": True,
        "n": 4,
        "judge_errors": 0,
    }
    assert record["standing"] == "off"
    assert create_eval.standing_control(record)["edit"] == {"passed": False}


def test_the_edit_control_draws_scored_edit_items_from_every_batch_stage_and_the_pilot(layout, monkeypatch):
    monkeypatch.setattr(create_eval, "WORK", layout / "work")
    monkeypatch.setattr(create_eval, "STAGING", layout / "staging")
    monkeypatch.setattr(create_eval, "CONTROL_SIZES", {"fullscreen": 4, "material": 2, "edit": 5})
    stages = {
        "edits/b1": ["edit-a", "edit-b"],
        "edits/b2": ["edit-c", "edit-d"],
        "edit-pilot/kimi": ["edit-a", "edit-e"],
    }
    for stage_name, ids in stages.items():
        items = [
            run_item(i, task="edit", edit_kind=("palette", "speed")[n % 2], change_request=f"change {i}")
            for n, i in enumerate(ids)
        ]
        write_jsonl(layout / "work" / stage_name / "items.jsonl", items)
        verdicts = [run_verdict(i, edit_ok=i != "edit-d") for i in ids]
        write_jsonl(layout / "staging" / stage_name / "attempt1.verdicts.jsonl", verdicts)
    # An unscored sibling stage and an edit that did not pass are not in the pool.
    write_jsonl(layout / "work" / "edits" / "b3" / "items.jsonl", [run_item("edit-f", task="edit", edit_kind="add")])
    write_jsonl(layout / "work" / "edit-pilot" / "mistral" / "items.jsonl", [run_item("edit-a", task="edit")])
    write_jsonl(
        layout / "staging" / "edit-pilot" / "mistral" / "attempt1.verdicts.jsonl",
        [run_verdict("edit-a", edit_ok=False)],
    )
    pool = create_eval._control_pool("edit")
    assert sorted(item["id"] for item in pool) == ["edit-a", "edit-b", "edit-c", "edit-e"]
    assert all(item["before"][0].endswith(f"{item['id']}/start_0.png") for item in pool)


def passing_gate_inputs():
    porting = {
        "set4_ci95_low_points": -2.0,
        "fresh_diff_points": -1.0,
        "set3_sftd_passes": 20,
        "set3_winner_passes": 21,
        "general_check_passed": True,
    }
    compare = {"set": "create_fs", "a": "winner", "b": "sftd", "judge_pass": {"ci95": [0.001, 0.2]}}
    return porting, compare, CONTROL_OK


def condition(report, number):
    return next(c for c in report["conditions"] if c["id"] == number)


def test_gate_passes_every_condition_at_its_boundary():
    report = create_eval.gate(*passing_gate_inputs())
    assert [c["passed"] for c in report["conditions"]] == [True] * 5
    assert report["all_pass"] is True


@pytest.mark.parametrize(
    ("number", "change"),
    [
        (1, lambda p, c, k: p.update(set4_ci95_low_points=-2.01)),
        (2, lambda p, c, k: p.update(fresh_diff_points=-1.01)),
        (3, lambda p, c, k: p.update(set3_sftd_passes=19)),
        (4, lambda p, c, k: p.update(general_check_passed=False)),
        (5, lambda p, c, k: c["judge_pass"].update(ci95=[0.0, 0.2])),
    ],
)
def test_gate_fails_each_condition_on_its_own(number, change):
    porting, compare, control = passing_gate_inputs()
    change(porting, compare, control)
    report = create_eval.gate(porting, compare, control)
    assert [c["id"] for c in report["conditions"] if not c["passed"]] == [number]
    assert report["all_pass"] is False


def test_gate_reports_each_value_with_its_unit():
    report = create_eval.gate(*passing_gate_inputs())
    assert (condition(report, 1)["value"], condition(report, 1)["unit"]) == (-2.0, "points")
    assert condition(report, 3)["value"] == {"sftd": 20, "winner": 21}
    assert condition(report, 5)["unit"] == "points"
    assert condition(report, 5)["value"] == 0.1


@pytest.mark.parametrize("judge_pass", [{"ci95": [0.3, 0.5]}, "not measured"])
def test_gate_condition_5_fails_without_a_fullscreen_judge_metric(judge_pass):
    porting, compare, control = passing_gate_inputs()
    compare["judge_pass"] = judge_pass
    control = control | {"fullscreen": {"passed": False}}
    assert condition(create_eval.gate(porting, compare, control), 5)["passed"] is False
    if judge_pass != "not measured":
        control = CONTROL_OK
        assert condition(create_eval.gate(porting, compare, control), 5)["passed"] is True


def test_gate_refuses_a_comparison_that_is_not_winner_to_sftd_on_create_fs():
    porting, compare, control = passing_gate_inputs()
    with pytest.raises(ValueError, match="winner"):
        create_eval.gate(porting, compare | {"a": "base"}, control)
    with pytest.raises(ValueError, match="create_fs"):
        create_eval.gate(porting, compare | {"set": "create_mat"}, control)


def test_items_command_records_the_hashes_and_refuses_a_run_under_other_prompts(layout, monkeypatch, capsys):
    monkeypatch.setattr(evalsets, "EVALSETS_DIR", layout / "evalsets")
    monkeypatch.setattr(evalsets, "FROZEN_FILES", ("create_fs.jsonl",))
    items = [run_item("cfs-000")]
    freeze({"create_fs.jsonl": items}, {})
    assert create_eval.main(["items", "--set", "create_fs", "--system", "base"]) == 0
    assert json.loads(capsys.readouterr().out) == {"items": 1}
    directory = create_eval.EVAL_ROOT / "create_fs" / "base"
    frozen = json.loads((directory / "frozen.json").read_text())
    assert (
        frozen["set_sha256"]
        == json.loads((layout / "evalsets" / "MANIFEST.json").read_text())["files"]["create_fs.jsonl"]["sha256"]
    )
    assert read_jsonl(directory / "items.jsonl") == items
    monkeypatch.setattr(create_eval, "create_prompt_sha256", lambda: "other")
    with pytest.raises(FreezeError, match="other prompts"):
        create_eval.main(["items", "--set", "create_fs", "--system", "base"])
