import json
import random

import pytest

from postluminal import create_data, prompts
from postluminal.create import CREATE_HARNESS_VERSION
from postluminal.create_data import (
    EDIT_FS_SHARE,
    EDIT_PILOT_STARTS,
    EDIT_ROWS_TARGET,
    EDIT_TEACHER_MODELS,
    EDIT_TEACHER_SEED_BASE,
    KIMI_MODEL,
    LOOP_MODEL,
    MAT_TEACHER_SEED_BASE,
    MATERIAL_ADDENDUM,
    PILOT_MARGIN,
    add_themes,
    assemble,
    collect_edits,
    collect_fs_briefs,
    create_row,
    edit_rows,
    edit_starts,
    edit_teacher_requests,
    fs_ports,
    imouse_matches,
    leaks,
    main,
    material_keep,
    material_requests,
    pilot_continues,
    pilot_winner,
    split_themes,
)
from postluminal.llm import Request, read_requests
from postluminal.neardup import NearDupIndex
from postluminal.prompts import (
    CREATE_TEACHER_ADDENDA,
    EDIT_KINDS,
    IMOUSE_UNUSED_ERROR,
    IMOUSE_USED_ERROR,
    MATERIAL_THEMES_FIRST_CALL_NOTE,
    create_messages,
    edit_messages,
    edit_teacher_messages,
    planner_messages,
)
from postluminal.records import read_jsonl, write_jsonl
from postluminal.sft_data import ROW_KEYS, fenced

PORT = "shader_type canvas_item;\nvoid fragment() {\n    COLOR = vec4(0.1, 0.2, 0.3, 1.0);\n}\n"
MOUSE_PORT = "shader_type canvas_item;\nuniform vec4 iMouse;\nvoid fragment() {\n    COLOR = vec4(iMouse.x, 0.2, 0.3, 1.0);\n}\n"
SOURCE = "void mainImage(out vec4 c, in vec2 p) {\n    c = vec4(p.x * 0.01, 0.2, 0.3, 1.0);\n}\n"
BRIEF = {
    "subject": "a lava lamp",
    "look": "orange blobs on dark red",
    "motion": "blobs rise in 6 seconds",
    "interaction": "none",
    "technique": "metaballs",
    "kind": "fullscreen",
}
MOUSE_BRIEF = BRIEF | {"interaction": "the mouse pushes the blobs away"}
FIELDS = {"item_id": "gp-1", "seed": 7, "target_source": "teacher", "teacher_model": "m", "attempt": 1}


def _row(row_id="brief-fs-gp-1", **extra):
    fields = FIELDS | {"dataset_source": "create-fullscreen"} | extra
    return create_row(row_id, "create_fullscreen", create_messages(BRIEF, "fullscreen"), PORT, **fields)


def _pass(item_id):
    return {"item_id": item_id, "passed": True, "failure": None, "feedback": "pass"}


def _fail(item_id):
    return {"item_id": item_id, "passed": False, "failure": "mismatch", "feedback": "fb"}


def _attempt(directory, number, outcomes):
    """Writes attempt<number>.jsonl and its verdicts: `outcomes` maps item id to a port, or None for a failed one."""
    rows = [{"id": i, "raw": fenced(port or PORT)} for i, port in outcomes.items()]
    verdicts = [_pass(i) if port else _fail(i) for i, port in outcomes.items()]
    write_jsonl(directory / f"attempt{number}.jsonl", rows)
    write_jsonl(directory / f"attempt{number}.verdicts.jsonl", verdicts)


def test_rows_carry_only_row_keys():
    row = _row()
    assert set(row) == set(ROW_KEYS)
    assert row["harness_version"] == CREATE_HARNESS_VERSION
    assert row["prompt"][-1] == {"role": "assistant", "content": fenced(PORT)}
    with pytest.raises(ValueError, match="keys"):
        assemble([], [row | {"extra": 1}], eval_item_ids=set(), reserved_theme_indexes=set())


def test_imouse_matches_when_the_port_declares_it_exactly_for_an_interactive_brief():
    assert imouse_matches(PORT, BRIEF)
    assert imouse_matches(MOUSE_PORT, MOUSE_BRIEF)
    assert not imouse_matches(MOUSE_PORT, BRIEF)
    assert not imouse_matches(PORT, MOUSE_BRIEF)
    commented = PORT.replace("void", "// uniform vec4 iMouse;\nvoid")
    assert imouse_matches(commented, BRIEF)


def _brief_request(item_id):
    return Request(item_id, planner_messages(item_id, "fullscreen"), 0)


def _reply(item_id, brief):
    return {"id": item_id, "raw": json.dumps(brief), "error": None}


def test_fullscreen_rows_need_interaction_to_match_imouse():
    ports = {"a": PORT, "b": PORT, "c": MOUSE_PORT}
    requests = [_brief_request(i) for i in ports]
    first = [_reply("a", BRIEF), _reply("b", MOUSE_BRIEF), _reply("c", BRIEF)]
    briefs, retries, counts = collect_fs_briefs(requests, first, None, ports)
    assert list(briefs) == ["a"]
    assert [r.row_id for r in retries] == ["b", "c"]
    assert counts["check_failures"] == 2
    asked = {r.row_id: r.messages[-1]["content"] for r in retries}
    assert IMOUSE_UNUSED_ERROR in asked["b"] and IMOUSE_USED_ERROR in asked["c"]
    assert retries[0].messages[-2] == {"role": "assistant", "content": first[1]["raw"]}

    second = [_reply("b", BRIEF), _reply("c", BRIEF)]
    briefs, retries, counts = collect_fs_briefs(requests, first, second, ports)
    assert list(briefs) == ["a", "b"]
    assert retries == [] and counts["dropped"] == 1


def test_a_reply_that_fails_parse_brief_is_retried_then_dropped():
    requests = [_brief_request("a")]
    broken = [{"id": "a", "raw": "not json", "error": None}]
    _, retries, _ = collect_fs_briefs(requests, broken, None, {"a": PORT})
    assert [r.row_id for r in retries] == ["a"]
    briefs, retries, counts = collect_fs_briefs(requests, broken, broken, {"a": PORT})
    assert briefs == {} and retries == [] and counts["dropped"] == 1


def test_no_eval_item_or_reserved_theme_enters_training():
    kwargs = {"eval_item_ids": {"s4-0005", "s4-0009"}, "reserved_theme_indexes": {41}}
    keeper = _row("brief-fs-gp-1")
    assert assemble([], [keeper], **kwargs)[0] == [keeper]
    set4 = _row("brief-fs-s4-0005", item_id="s4-0005")
    reserved = _row("brief-mat-mreq-041-2", item_id="mreq-041-2")
    allowed = _row("brief-mat-mreq-040-2", item_id="mreq-040-2")
    assert leaks([keeper, set4, reserved, allowed], **kwargs) == [set4["id"], reserved["id"]]
    for leak in (set4, reserved):
        with pytest.raises(ValueError, match=leak["id"]):
            assemble([keeper], [leak], **kwargs)
    assert assemble([keeper], [allowed], **kwargs)[0] == [keeper, allowed]


def test_assemble_refuses_a_repeated_id():
    row = _row()
    with pytest.raises(ValueError, match="brief-fs-gp-1"):
        assemble([row], [row | {"seed": 8}], eval_item_ids=set(), reserved_theme_indexes=set())


def test_teacher_addendum_never_enters_a_row():
    name, text = next(iter(CREATE_TEACHER_ADDENDA.items()))
    row = _row(teacher_addendum=name)
    assert row["teacher_addendum"] == name
    assert not any(text in message["content"] for message in row["prompt"])
    asked = create_messages(BRIEF, "fullscreen")
    asked[1] = asked[1] | {"content": f"{asked[1]['content']}\n\n{text}"}
    with pytest.raises(ValueError, match="addendum"):
        create_row("x", "create_fullscreen", asked, PORT, **FIELDS, dataset_source="create-fullscreen")


def test_fs_ports_take_the_first_passing_port_loop_before_kimi(tmp_path):
    loop, kimi = tmp_path / "loop", tmp_path / "kimi"
    loop.mkdir(), kimi.mkdir()
    later = PORT.replace("0.1", "0.9")
    _attempt(loop, 1, {"p1": PORT, "p2": None, "p3": None, "p4": None})
    _attempt(loop, 2, {"p2": later, "p3": None, "p4": None})
    _attempt(kimi, 1, {"p3": MOUSE_PORT, "p2": PORT, "p4": None})
    pool = [{"id": f"p{i}", "source": SOURCE} for i in (1, 2, 3, 4)]
    ports = fs_ports(pool, loop, kimi)
    assert set(ports) == {"p1", "p2", "p3"}
    assert ports["p1"] == {"port": PORT, "target_source": "sftb2-loop", "teacher_model": LOOP_MODEL, "attempt": 1}
    assert ports["p2"] == {"port": later, "target_source": "sftb2-loop", "teacher_model": LOOP_MODEL, "attempt": 2}
    assert ports["p3"] == {"port": MOUSE_PORT, "target_source": "kimi-fix", "teacher_model": KIMI_MODEL, "attempt": 1}


def test_assemble_keeps_tool_call_rows_first_and_counts_per_kind():
    tool = _row("tool") | {"prompt": [{"role": "assistant", "tool_calls": [{"id": "t"}], "content": ""}]}
    base = [_row("brief-fs-gp-1", item_id="gp-1"), tool]
    new = [_row("brief-fs-gp-2", item_id="gp-2") | {"kind": "create_material"}]
    rows, counts = assemble(base, new, eval_item_ids=set(), reserved_theme_indexes=set())
    assert [row["id"] for row in rows] == ["tool", "brief-fs-gp-1", "brief-fs-gp-2"]
    assert counts == {"create_fullscreen": 2, "create_material": 1}


@pytest.fixture
def stage(tmp_path, monkeypatch):
    monkeypatch.setattr(create_data, "WORK", tmp_path / "work")
    monkeypatch.setattr(create_data, "RUNS_FILE", tmp_path / "create_data.json")
    return tmp_path


def test_fs_rows_keep_the_candidates_the_score_command_found_valid(stage, monkeypatch, capsys):
    candidates = [
        {"id": f"gp-{i}", "kind": "fullscreen", "task": "create", "seed": i, "uses_mouse": False, "brief": BRIEF}
        for i in (1, 2)
    ]
    directory = create_data.WORK / "fs-briefs"
    monkeypatch.setattr(create_data, "STAGING", stage / "staging")
    write_jsonl(directory / "check.items.jsonl", candidates)
    write_jsonl(
        create_data.STAGING / "fs-briefs" / "attempt1.verdicts.jsonl",
        [{"item_id": "gp-1", "valid": True}, {"item_id": "gp-2", "valid": False}],
    )
    port = {"port": PORT, "target_source": "kimi-fix", "teacher_model": KIMI_MODEL, "attempt": 2}
    monkeypatch.setattr(create_data, "load_fs_pool", lambda: ([], {"gp-1": port, "gp-2": port}))
    assert main(["fs-rows"]) == 0
    (row,) = read_jsonl(directory / "rows.jsonl")
    assert row["id"] == "brief-fs-gp-1" and row["item_id"] == "gp-1" and row["seed"] == 1
    assert row["kind"] == "create_fullscreen" and row["dataset_source"] == "create-fullscreen"
    assert (row["target_source"], row["teacher_model"], row["attempt"]) == ("kimi-fix", KIMI_MODEL, 2)
    assert row["prompt"][:-1] == create_messages(BRIEF, "fullscreen")
    assert json.loads(capsys.readouterr().out)["kept"] == 1
    assert json.loads((stage / "create_data.json").read_text())["rows_a"]["kept"] == 1


def test_fs_briefs_ask_for_items_with_frames_then_retry_a_mismatch_then_write_the_candidates(
    stage, monkeypatch, capsys
):
    monkeypatch.setattr(create_data, "STAGING", stage / "staging")
    items = [
        {"id": f"gp-{i}", "theme": "a lava lamp", "source": SOURCE, "seed": 7, "uses_mouse": False} for i in (1, 2)
    ]
    ports = {item["id"]: {"port": PORT} for item in items}
    monkeypatch.setattr(create_data, "load_fs_pool", lambda: (items, ports))
    for k in range(3):
        frame = create_data.STAGING / "fs-frames" / "gp-1" / f"{k}.png"
        frame.parent.mkdir(parents=True, exist_ok=True)
        frame.write_bytes(b"")
    directory = create_data.WORK / "fs-briefs"

    assert main(["fs-briefs", "--phase", "requests"]) == 1
    (request,) = read_requests(directory / "requests.jsonl")
    assert request.row_id == "gp-1"
    assert sum(part["type"] == "image_url" for part in request.messages[-1]["content"]) == 3
    capsys.readouterr()

    write_jsonl(directory / "replies.jsonl", [_reply("gp-1", MOUSE_BRIEF)])
    assert main(["fs-briefs", "--phase", "collect"]) == 0
    assert [r.row_id for r in read_requests(directory / "retry.requests.jsonl")] == ["gp-1"]
    assert not (directory / "check.items.jsonl").exists()

    write_jsonl(directory / "retry.replies.jsonl", [_reply("gp-1", BRIEF)])
    assert main(["fs-briefs", "--phase", "collect"]) == 0
    (candidate,) = read_jsonl(directory / "check.items.jsonl")
    assert candidate == {
        "id": "gp-1",
        "kind": "fullscreen",
        "task": "create",
        "seed": 7,
        "uses_mouse": False,
        "theme": BRIEF["subject"],
        "brief": BRIEF,
    }
    assert read_jsonl(directory / "check.rows.jsonl") == [{"id": "gp-1", "raw": fenced(PORT), "error": None}]


def test_rows_command_writes_the_assembly_and_keeps_the_other_blocks(stage, monkeypatch, capsys):
    base = [_row("base-1", item_id="gp-9") | {"kind": "port"}]
    write_jsonl(stage / "base.jsonl", base)
    kept = {
        "fs-briefs": "brief-fs-gp-1",
        "mat-pilot": "brief-mat-mreq-001-0",
        "mat-shaders": "brief-mat-mreq-002-0",
        "mat-topup": "brief-mat-mreq-003-0",
    }
    for name, row_id in kept.items():
        write_jsonl(create_data.WORK / name / "rows.jsonl", [_row(row_id, item_id=row_id.removeprefix("brief-"))])
    write_jsonl(create_data.WORK / "edits" / "rows.jsonl", [_row("edit-1", item_id="gp-3") | {"kind": "create_edit"}])
    evalsets = stage / "evalsets"
    write_jsonl(evalsets / "set4.jsonl", [{"id": "s4-0001"}])
    monkeypatch.setattr(create_data.evalsets, "EVALSETS_DIR", evalsets)
    themes = stage / "themes.json"
    themes.write_text(json.dumps({"reserved": [7]}))
    monkeypatch.setattr(create_data, "MATERIAL_THEMES_PATH", themes)
    (stage / "create_data.json").write_text(json.dumps({"rows_a": {"kept": 1}}))

    assert main(["rows", "--base", str(stage / "base.jsonl"), "--out", str(stage / "train.jsonl")]) == 0
    out = read_jsonl(stage / "train.jsonl")
    assert len(out) == 6 and {row["id"] for row in out} >= {"base-1", "edit-1", "brief-mat-mreq-003-0"}
    recorded = json.loads((stage / "create_data.json").read_text())
    assert recorded["rows_a"] == {"kept": 1}
    assert recorded["assembly"]["rows_by_kind"]["port"] == 1
    assert recorded["assembly"]["rows"] == 6


def test_rows_command_refuses_a_reserved_theme_in_a_stage_file(stage, monkeypatch):
    write_jsonl(stage / "base.jsonl", [])
    for name in create_data.ROW_STAGES:
        write_jsonl(create_data.WORK / name / "rows.jsonl", [])
    write_jsonl(create_data.WORK / "mat-pilot" / "rows.jsonl", [_row("brief-mat-mreq-007-0", item_id="mreq-007-0")])
    evalsets = stage / "evalsets"
    write_jsonl(evalsets / "set4.jsonl", [])
    monkeypatch.setattr(create_data.evalsets, "EVALSETS_DIR", evalsets)
    themes = stage / "themes.json"
    themes.write_text(json.dumps({"reserved": [7]}))
    monkeypatch.setattr(create_data, "MATERIAL_THEMES_PATH", themes)
    with pytest.raises(ValueError, match="brief-mat-mreq-007-0"):
        main(["rows", "--base", str(stage / "base.jsonl"), "--out", str(stage / "train.jsonl")])
    assert not (stage / "train.jsonl").exists()


MATERIAL = (
    "shader_type spatial;\nuniform float speed = 1.0;\nvoid fragment() {\n"
    "    ALBEDO = vec3(sin(TIME * speed), 0.2, 0.3);\n    ROUGHNESS = 0.4;\n}\n"
)
RENAMED_MATERIAL = MATERIAL.replace("speed", "rate")
WAVY = (
    "shader_type spatial;\nvoid vertex() {\n    VERTEX.y += sin(VERTEX.x * 3.0 + TIME) * 0.1;\n}\n"
    "void fragment() {\n    EMISSION = vec3(0.9, 0.4, 0.1) * fract(TIME);\n    METALLIC = 0.8;\n}\n"
)
NOISY = (
    "shader_type spatial;\nuniform vec4 tint : source_color = vec4(0.1, 0.5, 0.9, 1.0);\nvoid fragment() {\n"
    "    float n = fract(sin(dot(UV, vec2(12.9, 78.2))) * 43758.5);\n    ALBEDO = tint.rgb * n;\n}\n"
)
MATERIAL_BRIEF = BRIEF | {"kind": "material", "subject": "a lava slab"}
ADDENDUM_TEXT = CREATE_TEACHER_ADDENDA[MATERIAL_ADDENDUM]


def _themes_file(count=170, reserved=20):
    reserved_indexes, training = split_themes(count, reserved, seed=0)
    return {
        "themes": [{"theme": f"theme {i}", "requests": [f"request {i} {j}" for j in range(8)]} for i in range(count)],
        "reserved": reserved_indexes,
        "training": training,
        "dropped": [],
    }


def test_split_reserves_20_of_170_with_seed_0():
    reserved, training = split_themes(170, 20, seed=0)
    assert len(reserved) == 20 and len(training) == 150
    assert sorted(reserved + training) == list(range(170))
    assert reserved == sorted(random.Random(0).sample(range(170), 20))
    assert split_themes() == (reserved, training)
    assert split_themes(170, 20, seed=1)[0] != reserved


def test_material_requests_take_7_training_and_3_reserved_per_theme_with_running_seeds():
    themes = _themes_file(5, 1)
    themes["reserved"], themes["training"] = [2], [0, 1, 3, 4]
    requests = material_requests(themes)
    assert len(requests) == 4 * 7 + 3
    training, reserved = requests[:28], requests[28:]
    assert [r["id"] for r in training[:8]] == [f"mreq-000-{j}" for j in range(7)] + ["mreq-001-0"]
    assert [r["id"] for r in reserved] == ["mreq-002-0", "mreq-002-1", "mreq-002-2"]
    assert [r["request_seed"] for r in requests] == [MAT_TEACHER_SEED_BASE + i for i in range(31)]
    assert MAT_TEACHER_SEED_BASE == 530_000
    assert training[8] == {
        "id": "mreq-001-1",
        "request": "request 1 1",
        "theme_index": 1,
        "reserved": False,
        "request_seed": 530_008,
    }
    assert all(r["reserved"] for r in reserved) and not any(r["reserved"] for r in training)


def test_add_themes_drops_duplicates_and_set4_overlaps_with_reasons(tmp_path):
    themes_file = tmp_path / "themes.json"

    def entry(theme, count=8):
        return {"theme": theme, "requests": [f"{theme} {i}" for i in range(count)]}

    first = [entry("lava"), entry("rippling water")]
    summary = add_themes(themes_file, json.dumps(first), ["glowing lava cracks"])
    assert [t["theme"] for t in json.loads(themes_file.read_text())["themes"]] == ["rippling water"]
    assert summary["added"] == 1 and summary["need"] == 169

    second = [entry("Rippling Water"), entry("frost"), entry("short list", 7), entry("frost")]
    summary = add_themes(themes_file, json.dumps(second), ["glowing lava cracks"])
    saved = json.loads(themes_file.read_text())
    assert [t["theme"] for t in saved["themes"]] == ["rippling water", "frost"]
    assert saved["dropped"] == [
        {"theme": "lava", "why": "overlaps set 4 theme 'glowing lava cracks'"},
        {"theme": "Rippling Water", "why": "duplicate of an earlier theme"},
        {"theme": "short list", "why": "requests are not 8 non-empty strings"},
        {"theme": "frost", "why": "duplicate of an earlier theme"},
    ]
    assert summary["dropped"] == saved["dropped"][1:] and summary["need"] == 168


def test_add_themes_never_goes_past_the_target(tmp_path):
    themes_file = tmp_path / "themes.json"
    themes_file.write_text(json.dumps(_themes_file(169, 0) | {"reserved": [], "training": []}))
    extra = [{"theme": f"extra {name}", "requests": ["r"] * 8} for name in ("alpha", "beta")]
    summary = add_themes(themes_file, json.dumps(extra), [])
    assert len(json.loads(themes_file.read_text())["themes"]) == 170
    assert summary["need"] == 0 and summary["surplus"] == 1


def test_a_material_over_250_lines_is_not_kept():
    index = NearDupIndex()
    assert material_keep({"valid": True}, "x = 1.0;\n" * 250, index) == (True, None)
    assert material_keep({"valid": True}, "x = 1.0;\n" * 251, index) == (False, "too_long")
    assert material_keep({"valid": False}, MATERIAL, index) == (False, "invalid")


def test_material_keep_rejects_a_near_duplicate_of_an_indexed_material():
    index = NearDupIndex()
    index.add(MATERIAL)
    assert material_keep({"valid": True}, RENAMED_MATERIAL, index) == (False, "near_duplicate")
    assert material_keep({"valid": True}, WAVY, index) == (True, None)


def test_pilot_gate_stops_under_half_kept():
    assert pilot_continues(kept=20, asked=40)
    assert not pilot_continues(kept=19, asked=40)
    assert not pilot_continues(kept=0, asked=0)


@pytest.fixture
def material_stage(stage, monkeypatch):
    monkeypatch.setattr(create_data, "STAGING", stage / "staging")
    monkeypatch.setattr(create_data, "MATERIAL_THEMES_PATH", stage / "themes.json")
    monkeypatch.setattr(create_data, "SPEND_FILE", stage / "spend.json")
    monkeypatch.setattr(create_data, "LOG_DIR", stage / "logs")
    (stage / "spend.json").write_text(json.dumps({"caps": {"mat-themes": 0.5}}))
    evalsets = stage / "evalsets"
    evalsets.mkdir()
    (evalsets / "set4_themes.json").write_text(json.dumps(["glowing lava cracks"]))
    monkeypatch.setattr(create_data.evalsets, "EVALSETS_DIR", evalsets)
    return stage


def _answer_attempts(stage, name, attempts):
    """`attempts` lists per attempt a {item id: (shader, valid)} map; writes the replies and the box's verdicts."""
    for number, outcomes in enumerate(attempts, start=1):
        replies = [{"id": i, "raw": fenced(shader or ""), "error": None} for i, (shader, _) in outcomes.items()]
        verdicts = [{"item_id": i, "valid": valid, "passed": valid} for i, (_, valid) in outcomes.items()]
        write_jsonl(create_data.WORK / name / f"attempt{number}.jsonl", replies)
        write_jsonl(create_data.STAGING / name / f"attempt{number}.verdicts.jsonl", verdicts)


def _items(name, ids):
    write_jsonl(
        create_data.WORK / name / "items.jsonl",
        [
            {
                "id": i,
                "kind": "material",
                "task": "create",
                "seed": 5000 + n,
                "request_seed": 5000 + n,
                "uses_mouse": False,
                "brief": MATERIAL_BRIEF,
            }
            for n, i in enumerate(ids)
        ],
    )


def test_material_rows_drop_near_duplicates_of_reserved_and_earlier_materials(material_stage, capsys):
    _items("mat-reserved", ["mreq-001-0", "mreq-001-1"])
    _answer_attempts(material_stage, "mat-reserved", [{"mreq-001-0": (MATERIAL, True), "mreq-001-1": (WAVY, False)}])
    assert main(["mat-shaders", "--set", "reserved", "--phase", "rows"]) == 0
    kept = read_jsonl(create_data.WORK / "mat-reserved" / "kept.jsonl")
    assert [(row["id"], row["shader"], row["attempt"]) for row in kept] == [("mreq-001-0", MATERIAL, 1)]

    _items("mat-pilot", ["mreq-010-0", "mreq-011-0"])
    _answer_attempts(
        material_stage, "mat-pilot", [{"mreq-010-0": (WAVY, True), "mreq-011-0": (RENAMED_MATERIAL, True)}]
    )
    assert main(["mat-shaders", "--set", "pilot", "--phase", "rows"]) == 0
    (pilot,) = read_jsonl(create_data.WORK / "mat-pilot" / "rows.jsonl")
    assert pilot["id"] == "brief-mat-mreq-010-0"
    recorded = json.loads((material_stage / "create_data.json").read_text())["rows_b"]["pilot"]
    assert recorded["keep_rate"] == 0.5 and recorded["continues"] and recorded["dropped"] == {"near_duplicate": 1}

    _items("mat-shaders", ["mreq-012-0", "mreq-012-1", "mreq-012-2", "mreq-012-3"])
    _answer_attempts(
        material_stage,
        "mat-shaders",
        [
            {
                "mreq-012-0": (WAVY, True),
                "mreq-012-1": (NOISY, True),
                "mreq-012-2": (None, False),
                "mreq-012-3": (RENAMED_MATERIAL.replace("0.4", "0.5"), False),
            },
            {"mreq-012-2": (NOISY.replace("tint", "color"), True)},
        ],
    )
    capsys.readouterr()
    assert main(["mat-shaders", "--set", "training", "--phase", "rows"]) == 0
    rows = read_jsonl(create_data.WORK / "mat-shaders" / "rows.jsonl")
    assert [row["id"] for row in rows] == ["brief-mat-mreq-012-1"]
    (row,) = rows
    assert row["prompt"] == [
        *create_messages(MATERIAL_BRIEF, "material"),
        {"role": "assistant", "content": fenced(NOISY)},
    ]
    assert (row["kind"], row["dataset_source"], row["target_source"], row["teacher_model"]) == (
        "create_material",
        "create-material",
        "teacher",
        KIMI_MODEL,
    )
    assert (row["item_id"], row["seed"], row["attempt"], row["teacher_addendum"]) == (
        "mreq-012-1",
        5001,
        1,
        MATERIAL_ADDENDUM,
    )
    assert not any(ADDENDUM_TEXT in message["content"] for message in row["prompt"])
    assert json.loads(capsys.readouterr().out)["dropped"] == {"invalid": 1, "near_duplicate": 2}


def test_a_later_attempt_supplies_the_row_of_an_item_the_first_attempt_failed(material_stage):
    write_jsonl(create_data.WORK / "mat-reserved" / "kept.jsonl", [])
    write_jsonl(create_data.WORK / "mat-pilot" / "rows.jsonl", [])
    _items("mat-shaders", ["mreq-012-0"])
    _answer_attempts(material_stage, "mat-shaders", [{"mreq-012-0": (None, False)}, {"mreq-012-0": (NOISY, True)}])
    assert main(["mat-shaders", "--set", "training", "--phase", "rows"]) == 0
    (row,) = read_jsonl(create_data.WORK / "mat-shaders" / "rows.jsonl")
    assert row["attempt"] == 2


def test_the_pilot_exits_nonzero_under_half_kept(material_stage, capsys):
    write_jsonl(create_data.WORK / "mat-reserved" / "kept.jsonl", [])
    _items("mat-pilot", ["mreq-010-0", "mreq-011-0", "mreq-012-0"])
    _answer_attempts(
        material_stage,
        "mat-pilot",
        [{"mreq-010-0": (WAVY, True), "mreq-011-0": (None, False), "mreq-012-0": (None, False)}],
    )
    assert main(["mat-shaders", "--set", "pilot", "--phase", "rows"]) == 1
    assert json.loads((material_stage / "create_data.json").read_text())["rows_b"]["pilot"]["continues"] is False


def test_materials_are_not_written_before_the_reserved_ones(material_stage):
    _items("mat-pilot", ["mreq-010-0"])
    _answer_attempts(material_stage, "mat-pilot", [{"mreq-010-0": (WAVY, True)}])
    with pytest.raises(FileNotFoundError, match="kept.jsonl"):
        main(["mat-shaders", "--set", "pilot", "--phase", "rows"])
    assert not (create_data.WORK / "mat-pilot" / "rows.jsonl").exists()


def _material_briefs(themes):
    write_jsonl(
        create_data.WORK / "mat-briefs" / "briefs.jsonl",
        [{"id": r["id"], "brief": MATERIAL_BRIEF} for r in material_requests(themes)],
    )


def test_material_items_split_into_reserved_pilot_and_the_remaining_training_requests(material_stage):
    themes = _themes_file()
    (material_stage / "themes.json").write_text(json.dumps(themes))
    _material_briefs(themes)
    counts = {}
    for name in ("reserved", "pilot", "training"):
        assert main(["mat-shaders", "--set", name, "--phase", "items"]) == 0
        counts[name] = read_jsonl(create_data.WORK / create_data.MATERIAL_STAGES[name] / "items.jsonl")
    assert [len(counts[name]) for name in counts] == [60, 40, 1010]
    ids = [item["id"] for name in counts for item in counts[name]]
    assert len(set(ids)) == 1110
    assert {int(i.split("-")[1]) for i in (x["id"] for x in counts["reserved"])} == set(themes["reserved"])
    pilot_themes = [item["id"].split("-")[1] for item in counts["pilot"]]
    assert len(set(pilot_themes)) == 40 and {int(t) for t in pilot_themes} <= set(themes["training"])
    assert {item["id"].rsplit("-", 1)[1] for item in counts["pilot"]} == {"0"}
    first = counts["reserved"][0]
    assert first == {
        "id": first["id"],
        "kind": "material",
        "task": "create",
        "seed": first["request_seed"],
        "request_seed": first["request_seed"],
        "uses_mouse": False,
        "theme": f"theme {int(first['id'].split('-')[1])}",
        "brief": MATERIAL_BRIEF,
    }
    assert all(item["theme"] == f"theme {int(item['id'].split('-')[1])}" for name in counts for item in counts[name])
    assert first["request_seed"] >= MAT_TEACHER_SEED_BASE + 1050


def test_topup_requests_are_the_training_requests_without_a_good_attempt_1_row(material_stage):
    themes = _themes_file()
    (material_stage / "themes.json").write_text(json.dumps(themes))
    training = create_data._material_requests_of("training")
    ids = [record["id"] for record in training]
    good, errored = ids[0], ids[5]
    write_jsonl(
        create_data.WORK / "mat-shaders" / "attempt1.jsonl",
        [
            {"id": good, "raw": "x", "error": None},
            {"id": errored, "raw": "", "error": "cap"},
            {"id": ids[9], "raw": "x", "error": None},
        ],
    )
    topup = create_data._material_requests_of("topup")
    assert topup == [record for record in training if record["id"] not in {good, ids[9]}]
    assert errored in {record["id"] for record in topup} and good not in {record["id"] for record in topup}
    assert len(topup) == len(training) - 2


def test_topup_items_go_to_mat_topup(material_stage):
    themes = _themes_file()
    (material_stage / "themes.json").write_text(json.dumps(themes))
    _material_briefs(themes)
    write_jsonl(create_data.WORK / "mat-shaders" / "attempt1.jsonl", [])
    assert main(["mat-shaders", "--set", "topup", "--phase", "items"]) == 0
    items = read_jsonl(create_data.WORK / "mat-topup" / "items.jsonl")
    assert [item["id"] for item in items] == [r["id"] for r in create_data._material_requests_of("training")]


def test_topup_needs_the_training_stages_attempt_1_replies(material_stage):
    (material_stage / "themes.json").write_text(json.dumps(_themes_file()))
    with pytest.raises(FileNotFoundError, match="attempt1.jsonl"):
        create_data._material_requests_of("topup")


def test_topup_rows_carry_the_openrouter_model_and_drop_near_duplicates_of_training_rows(material_stage):
    write_jsonl(create_data.WORK / "mat-reserved" / "kept.jsonl", [])
    write_jsonl(create_data.WORK / "mat-pilot" / "rows.jsonl", [])
    training_row = create_row(
        "brief-mat-mreq-012-0",
        "create_material",
        create_messages(MATERIAL_BRIEF, "material"),
        MATERIAL,
        item_id="mreq-012-0",
        seed=1,
        target_source="teacher",
        teacher_model=KIMI_MODEL,
        attempt=1,
        dataset_source="create-material",
        teacher_addendum=MATERIAL_ADDENDUM,
    )
    write_jsonl(create_data.WORK / "mat-shaders" / "rows.jsonl", [training_row])
    _items("mat-topup", ["mreq-013-0", "mreq-013-1"])
    _answer_attempts(
        material_stage, "mat-topup", [{"mreq-013-0": (RENAMED_MATERIAL, True), "mreq-013-1": (NOISY, True)}]
    )
    assert main(["mat-shaders", "--set", "topup", "--phase", "rows"]) == 0
    (row,) = read_jsonl(create_data.WORK / "mat-topup" / "rows.jsonl")
    assert row["id"] == "brief-mat-mreq-013-1"
    assert row["teacher_model"] == create_data.KIMI_OPENROUTER_MODEL != KIMI_MODEL


def test_the_assembly_reads_the_topup_stage():
    assert "mat-topup" in create_data.ROW_STAGES


def test_material_items_skip_requests_without_a_brief(material_stage, capsys):
    themes = _themes_file()
    (material_stage / "themes.json").write_text(json.dumps(themes))
    _material_briefs(themes)
    briefs = read_jsonl(create_data.WORK / "mat-briefs" / "briefs.jsonl")
    missing = briefs[3]["id"]
    write_jsonl(create_data.WORK / "mat-briefs" / "briefs.jsonl", [b for b in briefs if b["id"] != missing])
    assert main(["mat-shaders", "--set", "training", "--phase", "items"]) == 0
    items = read_jsonl(create_data.WORK / "mat-shaders" / "items.jsonl")
    assert missing not in {item["id"] for item in items} and len(items) == 1009
    assert json.loads(capsys.readouterr().out)["without_brief"] == 1


def test_mat_split_needs_exactly_170_themes(material_stage):
    path = material_stage / "themes.json"
    path.write_text(json.dumps(_themes_file(169, 0) | {"reserved": [], "training": []}))
    with pytest.raises(ValueError, match="170"):
        main(["mat-split"])
    path.write_text(json.dumps({"themes": _themes_file()["themes"], "dropped": []}))
    assert main(["mat-split"]) == 0
    saved = json.loads(path.read_text())
    assert (saved["reserved"], saved["training"]) == split_themes()


def test_mat_themes_next_asks_for_new_themes_and_names_every_earlier_one(material_stage, capsys):
    assert main(["mat-themes", "--phase", "next", "--call", "1"]) == 0
    (first,) = read_requests(create_data.WORK / "mat-themes" / "requests_1.jsonl")
    assert MATERIAL_THEMES_FIRST_CALL_NOTE in first.messages[0]["content"] and first.seed == 1
    assert json.loads(capsys.readouterr().out) == {"need": 170}

    (material_stage / "themes.json").write_text(
        json.dumps({"themes": [{"theme": "lava", "requests": ["r"] * 8}], "dropped": [{"theme": "ice", "why": "x"}]})
    )
    assert main(["mat-themes", "--phase", "next", "--call", "2"]) == 0
    (second,) = read_requests(create_data.WORK / "mat-themes" / "requests_2.jsonl")
    text = second.messages[0]["content"]
    assert "lava, ice" in text and MATERIAL_THEMES_FIRST_CALL_NOTE not in text and second.seed == 2
    assert json.loads(capsys.readouterr().out) == {"need": 169}


def test_mat_themes_stops_before_a_call_that_would_cross_the_stage_cap(material_stage):
    for call, spent in ((1, 0.04), (2, 0.05)):
        write_jsonl(create_data.WORK / "mat-themes" / f"replies_{call}.jsonl", [{"id": f"mt-{call}", "raw": "[]"}])
        log = create_data.LOG_DIR / f"mat-themes_replies_{call}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f'starting\n{{"answered": 1, "spent_usd_estimate": {spent}}}\n')
    (material_stage / "spend.json").write_text(json.dumps({"caps": {"mat-themes": 0.12}}))
    with pytest.raises(ValueError, match="mat-themes cap"):
        main(["mat-themes", "--phase", "next", "--call", "3"])
    assert not (create_data.WORK / "mat-themes" / "requests_3.jsonl").exists()
    (material_stage / "spend.json").write_text(json.dumps({"caps": {"mat-themes": 0.2}}))
    assert main(["mat-themes", "--phase", "next", "--call", "3"]) == 0


def test_mat_themes_add_reads_the_calls_reply_and_records_what_it_dropped(material_stage, capsys):
    reply = json.dumps([{"theme": "lava", "requests": ["r"] * 8}, {"theme": "plasma", "requests": ["r"] * 8}])
    write_jsonl(create_data.WORK / "mat-themes" / "replies_1.jsonl", [{"id": "mt-1", "raw": reply}])
    assert main(["mat-themes", "--phase", "add", "--call", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["added"] == 1 and out["need"] == 169
    assert out["dropped"] == [{"theme": "lava", "why": "overlaps set 4 theme 'glowing lava cracks'"}]


def test_mat_briefs_ask_for_every_request_then_retry_once_and_write_the_briefs(material_stage, capsys):
    themes = _themes_file(3, 1) | {"reserved": [1], "training": [0, 2]}
    (material_stage / "themes.json").write_text(json.dumps(themes))
    directory = create_data.WORK / "mat-briefs"
    assert main(["mat-briefs", "--phase", "requests"]) == 0
    requests = read_requests(directory / "requests.jsonl")
    assert [r.row_id for r in requests][:2] == ["mreq-000-0", "mreq-000-1"] and len(requests) == 2 * 7 + 3
    assert requests[0].messages == planner_messages("request 0 0", "material")

    replies = [_reply(r.row_id, MATERIAL_BRIEF) for r in requests[1:]]
    write_jsonl(directory / "replies.jsonl", replies)
    assert main(["mat-briefs", "--phase", "collect"]) == 0
    assert [r.row_id for r in read_requests(directory / "retry.requests.jsonl")] == ["mreq-000-0"]
    assert not (directory / "briefs.jsonl").exists()

    write_jsonl(directory / "retry.replies.jsonl", [_reply("mreq-000-0", MATERIAL_BRIEF)])
    assert main(["mat-briefs", "--phase", "collect"]) == 0
    briefs = read_jsonl(directory / "briefs.jsonl")
    assert len(briefs) == len(requests) and briefs[0] == {"id": "mreq-000-0", "brief": MATERIAL_BRIEF}


EDITED = PORT.replace("0.1", "0.9")


def _start_row(kind, number, brief=None):
    fullscreen = kind == "fullscreen"
    return create_row(
        f"brief-{'fs' if fullscreen else 'mat'}-{number}",
        f"create_{kind}",
        create_messages(brief or (BRIEF if fullscreen else MATERIAL_BRIEF), kind),
        PORT if fullscreen else MATERIAL,
        item_id=f"{'gp' if fullscreen else 'mreq'}-{number}",
        seed=100 + number,
        target_source="teacher",
        teacher_model="m",
        attempt=1,
        dataset_source=f"create-{kind}",
    )


def _edit_reply(start, request="make it warmer", edit_kind="palette", shader=EDITED):
    return {
        "id": start["id"],
        "edit_kind": edit_kind,
        "raw": f"Change request: {request}\n{fenced(shader)}",
        "error": None,
    }


def _edit_items(count=4):
    starts = edit_starts([_start_row("fullscreen", i) for i in range(count)], [], set())
    items, _, _ = collect_edits(starts, [_edit_reply(start) for start in starts])
    return items


def test_edit_rows_never_start_from_an_eval_start_or_reserved_material():
    rows_a = [_start_row("fullscreen", i) for i in range(4)]
    rows_b = [_start_row("material", i) for i in range(4)]
    assert len(edit_starts(rows_a, rows_b, {"gp-9", "mreq-9"})) == 8
    with pytest.raises(ValueError, match="brief-fs-3"):
        edit_starts(rows_a, rows_b, {"gp-3"})
    with pytest.raises(ValueError, match="brief-mat-2"):
        edit_starts(rows_a, rows_b, {"mreq-2"})


def test_edit_starts_keep_60_percent_fullscreen_and_use_each_row_once():
    rows_a = [_start_row("fullscreen", i) for i in range(35)] + [_start_row("fullscreen", 35, MOUSE_BRIEF)]
    rows_b = [_start_row("material", i) for i in range(24)]
    starts = edit_starts(rows_a, rows_b, set())
    assert len(starts) == 60 and len({start["id"] for start in starts}) == 60
    fullscreen = 0
    for taken, start in enumerate(starts, start=1):
        fullscreen += start["kind"] == "fullscreen"
        assert abs(fullscreen - EDIT_FS_SHARE * taken) <= 0.5
    assert edit_starts(rows_a, rows_b, set()) == starts
    assert [start["id"] for start in edit_starts(rows_a, rows_b, set(), seed=1)] != [start["id"] for start in starts]

    by_id = {start["id"]: start for start in starts}
    assert by_id["brief-fs-3"] == {
        "id": "brief-fs-3",
        "item_id": "gp-3",
        "kind": "fullscreen",
        "brief": BRIEF,
        "shader": PORT,
        "seed": 103,
        "uses_mouse": False,
    }
    assert by_id["brief-fs-35"]["uses_mouse"] is True and by_id["brief-fs-35"]["brief"] == MOUSE_BRIEF
    assert by_id["brief-mat-5"]["brief"] == MATERIAL_BRIEF and by_id["brief-mat-5"]["uses_mouse"] is False
    assert by_id["brief-mat-5"]["shader"] == MATERIAL and by_id["brief-mat-5"]["kind"] == "material"


def test_edit_starts_run_on_when_one_kind_is_used_up():
    rows_a = [_start_row("fullscreen", i) for i in range(2)]
    rows_b = [_start_row("material", i) for i in range(6)]
    assert len(edit_starts(rows_a, rows_b, set())) == 8


def test_pilot_picks_mistral_within_ten_points():
    assert PILOT_MARGIN == 0.10
    for mistral in range(41):
        for kimi in range(41):
            expected = "mistral" if kimi - mistral <= 4 else "kimi"
            assert pilot_winner(mistral / 40, kimi / 40) == expected, (mistral, kimi)


def test_edit_teacher_requests_seed_each_start_from_the_running_index():
    assert EDIT_TEACHER_SEED_BASE == 540_000
    starts = edit_starts([_start_row("fullscreen", i) for i in range(8)], [], set())
    requests = edit_teacher_requests(starts[2:], first_index=2)
    assert [request.seed for request in requests] == [540_002 + i for i in range(6)]
    assert [request.row_id for request in requests] == [start["id"] for start in starts[2:]]
    for request, start in zip(requests, starts[2:], strict=True):
        edit_kind = request.meta["edit_kind"]
        assert edit_kind in EDIT_KINDS
        assert request.messages == edit_teacher_messages(start["shader"], start["brief"], start["kind"], edit_kind)
    assert edit_teacher_requests(starts[2:], first_index=2) == requests
    assert len({request.meta["edit_kind"] for request in edit_teacher_requests(starts, 0)}) > 1


def test_an_edit_reply_without_a_change_request_line_is_dropped():
    starts = edit_starts([_start_row("fullscreen", i) for i in range(5)], [], set())
    good, no_line, long_request, no_code, silent = starts
    replies = [
        _edit_reply(good),
        {"id": no_line["id"], "edit_kind": "speed", "raw": fenced(EDITED), "error": None},
        _edit_reply(long_request, request="word " * 61),
        {"id": no_code["id"], "edit_kind": "add", "raw": "Change request: add a moon\nsorry, no code", "error": None},
    ]
    items, reply_rows, counts = collect_edits(starts, replies)
    assert counts == {"asked": 5, "kept": 1, "dropped": 4}
    assert silent["id"] not in {row["id"] for row in reply_rows}
    assert items == [
        {
            "id": f"edit-{good['id']}",
            "kind": "fullscreen",
            "task": "edit",
            "seed": good["seed"],
            "uses_mouse": False,
            "brief": BRIEF,
            "start_shader": PORT,
            "change_request": "make it warmer",
            "edit_kind": "palette",
            "start_item_id": good["item_id"],
            "edited_shader": EDITED,
        }
    ]
    assert reply_rows == [{"id": f"edit-{good['id']}", "raw": fenced(EDITED), "error": None}]


def test_edit_rows_keep_only_edit_ok():
    items = _edit_items()
    flags = [(True, True), (True, False), (False, False), (True, True)]
    verdicts = [
        {"item_id": item["id"], "valid": valid, "edit_ok": edit_ok}
        for item, (valid, edit_ok) in zip(items, flags, strict=True)
    ]
    rows = edit_rows(items, verdicts, "mistral-large-2512")
    assert [row["id"] for row in rows] == [items[0]["id"], items[3]["id"]]
    row = rows[0]
    assert set(row) == set(ROW_KEYS)
    assert (row["kind"], row["dataset_source"], row["target_source"], row["teacher_model"], row["attempt"]) == (
        "edit",
        "create-edit",
        "teacher",
        "mistral-large-2512",
        1,
    )
    assert row["item_id"] == items[0]["start_item_id"] and row["seed"] == items[0]["seed"]
    with pytest.raises(KeyError):
        edit_rows(items, verdicts[:3], "mistral-large-2512")


def test_edit_row_prompt_is_edit_messages_and_never_the_teacher_prompt():
    (start,) = edit_starts([_start_row("fullscreen", 1)], [], set())
    (request,) = edit_teacher_requests([start], 0)
    items, _, _ = collect_edits([start], [_edit_reply(start)])
    (row,) = edit_rows(items, [{"item_id": items[0]["id"], "edit_ok": True}], "m")
    assert row["prompt"] == [
        *edit_messages(PORT, "make it warmer", "fullscreen"),
        {"role": "assistant", "content": fenced(EDITED)},
    ]
    assert request.messages != row["prompt"][:-1]
    assert all("Kind of change:" not in message["content"] for message in row["prompt"])


@pytest.fixture
def edit_stage(stage, monkeypatch):
    monkeypatch.setattr(create_data, "STAGING", stage / "staging")
    evalsets = stage / "evalsets"
    evalsets.mkdir()
    monkeypatch.setattr(create_data.evalsets, "EVALSETS_DIR", evalsets)
    work = create_data.WORK
    write_jsonl(work / "fs-briefs" / "rows.jsonl", [_start_row("fullscreen", i) for i in range(120)])
    write_jsonl(work / "mat-pilot" / "rows.jsonl", [_start_row("material", i) for i in range(30)])
    write_jsonl(work / "mat-shaders" / "rows.jsonl", [_start_row("material", i) for i in range(30, 80)])
    write_jsonl(work / "mat-reserved" / "kept.jsonl", [])
    return stage


def _answer(requests_path, replies_path):
    write_jsonl(
        replies_path,
        [
            {"id": r.row_id, **r.meta, "raw": f"Change request: tweak {r.row_id}\n{fenced(EDITED)}", "error": None}
            for r in read_requests(requests_path)
        ],
    )


def _score(stage_name, edit_ok_count):
    items = read_jsonl(create_data.WORK / stage_name / "items.jsonl")
    verdicts = [{"item_id": item["id"], "valid": True, "edit_ok": n < edit_ok_count} for n, item in enumerate(items)]
    write_jsonl(create_data.STAGING / stage_name / "attempt1.verdicts.jsonl", verdicts)


def test_edit_pilot_asks_both_teachers_the_same_fullscreen_starts_and_the_winners_rows_count(edit_stage, capsys):
    pilot = create_data.WORK / "edit-pilot"
    assert main(["edit-pilot", "--phase", "requests"]) == 0
    mistral, kimi = (read_requests(pilot / f"{teacher}.requests.jsonl") for teacher in ("mistral", "kimi"))
    assert mistral == kimi and len(mistral) == EDIT_PILOT_STARTS
    assert all(request.row_id.startswith("brief-fs-") for request in mistral)
    assert [request.seed for request in mistral] == [EDIT_TEACHER_SEED_BASE + i for i in range(EDIT_PILOT_STARTS)]

    for teacher in EDIT_TEACHER_MODELS:
        _answer(pilot / f"{teacher}.requests.jsonl", pilot / f"{teacher}.replies.jsonl")
    assert main(["edit-pilot", "--phase", "collect"]) == 0
    for teacher in EDIT_TEACHER_MODELS:
        items = read_jsonl(pilot / teacher / "items.jsonl")
        assert len(items) == EDIT_PILOT_STARTS
        assert read_jsonl(pilot / teacher / "attempt1.items.jsonl") == items
        assert [row["id"] for row in read_jsonl(pilot / teacher / "attempt1.jsonl")] == [item["id"] for item in items]

    _score("edit-pilot/mistral", 30)
    _score("edit-pilot/kimi", 36)
    capsys.readouterr()
    assert main(["edit-pilot", "--phase", "rows"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["winner"] == "kimi" and out["keep_rates"] == {"mistral": 0.75, "kimi": 0.9} and out["kept"] == 36
    rows = read_jsonl(create_data.WORK / "edits" / "rows.jsonl")
    assert len(rows) == 36 and {row["teacher_model"] for row in rows} == {EDIT_TEACHER_MODELS["kimi"]}
    assert main(["edit-pilot", "--phase", "rows"]) == 0
    assert len(read_jsonl(create_data.WORK / "edits" / "rows.jsonl")) == 36
    assert json.loads(create_data.RUNS_FILE.read_text())["edit_pilot"]["rows"]["winner"] == "kimi"


def test_edit_batches_draw_unused_starts_in_order_and_their_rows_join_the_pilot_winners(edit_stage, capsys):
    edits = create_data.WORK / "edits"
    with pytest.raises(ValueError, match="pilot"):
        main(["edits", "--phase", "requests", "--batch", "10"])
    assert main(["edit-pilot", "--phase", "requests"]) == 0
    pilot_ids = {r.row_id for r in read_requests(create_data.WORK / "edit-pilot" / "mistral.requests.jsonl")}
    with pytest.raises(ValueError, match="--batch"):
        main(["edits", "--phase", "requests"])
    assert main(["edits", "--phase", "requests", "--batch", "10"]) == 0
    assert main(["edits", "--phase", "requests", "--batch", "5"]) == 0
    first, second = (read_requests(edits / f"requests_{k}.jsonl") for k in (1, 2))
    ids = [request.row_id for request in (*first, *second)]
    assert (len(first), len(second)) == (10, 5) and len(set(ids)) == 15 and not set(ids) & pilot_ids
    assert [r.seed for r in first] == [EDIT_TEACHER_SEED_BASE + EDIT_PILOT_STARTS + i for i in range(10)]
    assert second[0].seed == EDIT_TEACHER_SEED_BASE + EDIT_PILOT_STARTS + 10

    _answer(edits / "requests_1.jsonl", edits / "replies_1.jsonl")
    assert main(["edits", "--phase", "collect"]) == 0
    items = read_jsonl(edits / "b1" / "items.jsonl")
    assert len(items) == 10 and read_jsonl(edits / "b1" / "attempt1.items.jsonl") == items
    assert len(read_jsonl(edits / "b1" / "attempt1.jsonl")) == 10 and not (edits / "b2").exists()

    _score("edits/b1", 7)
    with pytest.raises(ValueError, match="winner"):
        main(["edits", "--phase", "rows"])
    create_data.record_block("edit_pilot", {"rows": {"winner": "mistral"}})
    capsys.readouterr()
    assert main(["edits", "--phase", "rows"]) == 0
    assert json.loads(capsys.readouterr().out) == {"kept": 7, "target": EDIT_ROWS_TARGET}
    rows = read_jsonl(edits / "rows.jsonl")
    assert {row["teacher_model"] for row in rows} == {EDIT_TEACHER_MODELS["mistral"]}
    assert main(["edits", "--phase", "rows"]) == 0
    assert len(read_jsonl(edits / "rows.jsonl")) == 7


def test_edit_requests_stop_once_the_row_target_is_kept(edit_stage, monkeypatch):
    assert main(["edit-pilot", "--phase", "requests"]) == 0
    monkeypatch.setattr(create_data, "EDIT_ROWS_TARGET", 1)
    write_jsonl(create_data.WORK / "edits" / "rows.jsonl", [_row("edit-x")])
    with pytest.raises(ValueError, match="target"):
        main(["edits", "--phase", "requests", "--batch", "5"])


def test_edit_stages_refuse_a_start_that_is_an_eval_start(edit_stage):
    write_jsonl(create_data.evalsets.EVALSETS_DIR / "create_edit.jsonl", [{"start_id": "gp-3"}])
    with pytest.raises(ValueError, match="brief-fs-3"):
        main(["edit-pilot", "--phase", "requests"])


def _g_code(number=0):
    return PORT.replace("0.1", f"0.{number}1").replace("0.2", f"0.{number}2")


def _post(slug="lava-flow", **extra):
    return {
        "url": f"https://godotshaders.com/shader/{slug}/",
        "title": "Lava flow",
        "author": "Ada",
        "author_url": "https://godotshaders.com/author/ada/",
        "license": "CC0-1.0",
        "license_text": "CC0 text",
        "shader_type": "canvas_item",
        "tags": ["lava"],
        "godot_version": [],
        "description": "A slow river of lava.",
        "code": _g_code(),
        "char_length": len(_g_code()),
        "published": "2024-01-01T00:00:00+00:00",
    } | extra


def test_g_guard_drops_shadertoy_markers_anywhere_in_the_post_without_matching_maritime():
    assert create_data.is_shadertoy_port(_post(title="Shadertoy waves"))
    assert create_data.is_shadertoy_port(_post(description="ported from SHADERTOY"))
    assert create_data.is_shadertoy_port(_post(tags=["mainImage"]))
    assert create_data.is_shadertoy_port(_post(code=_g_code() + "float t = iTime;"))
    assert create_data.is_shadertoy_port(_post(code=_g_code() + "vec2 r = iResolution.xy;"))
    assert not create_data.is_shadertoy_port(_post(description="a maritime scene"))


def test_g_guard_keeps_godot_4_and_unset_versions_and_drops_the_rest():
    assert create_data.is_godot4(_post(godot_version=[]))
    assert create_data.is_godot4(_post(godot_version=["godot_version_44", "godot_version_45"]))
    assert create_data.is_godot4(_post(godot_version=["4-7"]))
    assert create_data.is_godot4(_post(godot_version=["godot_version_36", "godot_version_46"]))
    assert not create_data.is_godot4(_post(godot_version=["godot_version_36"]))
    assert not create_data.is_godot4(_post(godot_version=["godot_version_37", "godot_version_36-2"]))


def test_g_word_check_reads_the_title_both_ways_and_the_description_one_way():
    requests = ["a burger being assembled", "molten glass"]
    overlapped = create_data.overlapped_eval_request
    assert overlapped(_post(title="Burger being assembled fast"), requests) == requests[0]
    assert overlapped(_post(title="Glass"), requests) == requests[1]
    assert overlapped(_post(description="Slowly flowing molten glass, orange"), requests) == requests[1]
    assert overlapped(_post(description="Glass"), requests) is None
    assert overlapped(_post(), requests) is None


def test_g_selection_applies_the_guards_in_order_and_counts_each_drop():
    eval_source = _g_code(5)
    posts = [
        _post("clean"),
        _post("toy", title="Shadertoy copy", godot_version=["godot_version_36"]),
        _post("old", godot_version=["godot_version_36"]),
        _post("copy", code=eval_source),
        _post("burger", title="Burger being assembled"),
        _post("rock", title="Rock", shader_type="spatial", description="stone"),
    ]
    items, counts = create_data.select_g_items(posts, [eval_source], ["a burger being assembled"])
    assert [item["id"] for item in items] == ["g-clean", "g-rock"]
    assert counts == {"posts": 6, "shadertoy": 1, "not_godot4": 1, "near_duplicate": 1, "eval_overlap": 1, "kept": 2}


def test_g_items_carry_the_kind_seed_mouse_flag_and_attribution_of_their_post():
    mouse_code = MOUSE_PORT
    posts = [_post("one"), _post("two", shader_type="spatial", code=_g_code(3)), _post("three", code=mouse_code)]
    items, _ = create_data.select_g_items(posts, [], [])
    assert [(item["kind"], item["seed"], item["uses_mouse"]) for item in items] == [
        ("fullscreen", create_data.G_SEED_BASE, False),
        ("material", create_data.G_SEED_BASE + 1, False),
        ("fullscreen", create_data.G_SEED_BASE + 2, True),
    ]
    first = items[0]
    assert first["id"] == "g-one" and first["task"] == "create" and first["theme"] == "Lava flow"
    assert first["code"] == _g_code()
    assert {key: first[key] for key in ("author", "author_url", "url", "license", "license_text")} == {
        "author": "Ada",
        "author_url": "https://godotshaders.com/author/ada/",
        "url": "https://godotshaders.com/shader/one/",
        "license": "CC0-1.0",
        "license_text": "CC0 text",
    }


def test_g_item_ids_stay_unique_when_two_urls_share_a_slug():
    posts = [_post("Fire-Ball"), _post("fire_ball"), _post("%E6%B6%B2"), _post("Fire%20Ball")]
    items, _ = create_data.select_g_items(posts, [], [])
    assert [item["id"] for item in items] == ["g-fire-ball", "g-fire-ball-2", "g-post2", "g-fire-ball-3"]


def test_g_eval_port_sources_read_attempt_ports_and_convert_every_eval_item(tmp_path):
    root, sets = tmp_path / "eval", tmp_path / "evalsets"
    out = root / "run-1" / "label" / "out"
    write_jsonl(
        out / "set4" / "model" / "attempt1.jsonl",
        [{"id": "a", "raw": fenced(PORT)}, {"id": "b", "raw": "no fence here"}, {"id": "c", "raw": None}],
    )
    write_jsonl(out / "set4" / "converter_then_model" / "attempt2.jsonl", [{"id": "a", "raw": fenced(MOUSE_PORT)}])
    write_jsonl(out / "set4" / "model" / "attempt1.verdicts.jsonl", [{"item_id": "a", "raw": fenced("verdict text")}])
    write_jsonl(out / "fresh-s1" / "items.jsonl", [{"id": "f", "source": SOURCE}])
    write_jsonl(sets / "set1.jsonl", [{"id": "s", "source": SOURCE.replace("0.2", "0.9")}])
    write_jsonl(sets / "set2.jsonl", [{"id": "no-main", "source": "float f(){return 1.0;}"}])
    sources = create_data.eval_port_sources(root, sets)
    assert PORT in sources and MOUSE_PORT in sources
    converted = [s for s in sources if s not in (PORT, MOUSE_PORT)]
    assert len(sources) == 4 and all(s.startswith("shader_type canvas_item;") for s in converted)
    assert not any("verdict text" in s or "no fence" in s for s in sources)


def test_g_eval_requests_hold_create_fs_set4_themes_and_the_reserved_themes_with_their_requests(tmp_path, monkeypatch):
    sets = tmp_path / "evalsets"
    monkeypatch.setattr(create_data.evalsets, "EVALSETS_DIR", sets)
    write_jsonl(sets / "create_fs.jsonl", [{"id": "cfs-000", "request": "a burger"}])
    (sets / "set4_themes.json").write_text(json.dumps(["a burger", "a donut"]))
    themes = tmp_path / "themes.json"
    themes.write_text(
        json.dumps(
            {
                "themes": [
                    {"theme": "Ice", "requests": ["ice one"]},
                    {"theme": "Lava", "requests": ["lava one", "lava two"]},
                ],
                "reserved": [1],
                "training": [0],
            }
        )
    )
    monkeypatch.setattr(create_data, "MATERIAL_THEMES_PATH", themes)
    requests, meaning_themes = create_data.eval_requests()
    assert requests == ["a burger", "a donut", "Lava", "lava one", "lava two"]
    assert meaning_themes == ["a burger", "a donut", "Lava"]
    write_jsonl(sets / "create_mat.jsonl", [{"id": "cmat-00", "request": "wet clay"}])
    requests, meaning_themes = create_data.eval_requests()
    assert requests[-1] == "wet clay" and meaning_themes[-1] == "wet clay"


@pytest.fixture
def g_stage(stage, monkeypatch):
    monkeypatch.setattr(create_data, "STAGING", stage / "staging")
    monkeypatch.setattr(create_data, "PROJECT_DIR", stage)
    monkeypatch.setattr(create_data, "GODOTSHADERS_POSTS", stage / "posts.jsonl")
    monkeypatch.setattr(create_data, "eval_port_sources", lambda *_: [_g_code(5)])
    monkeypatch.setattr(
        create_data,
        "eval_requests",
        lambda include_mat=True: (["a burger being assembled"], ["a burger being assembled"]),
    )
    monkeypatch.setattr(create_data, "frozen_mat_requests", lambda: None)
    monkeypatch.setattr(create_data, "GODOTSHADERS_ATTRIBUTION", stage / "attribution.jsonl")
    return stage


def _g_items_stage(count=4):
    posts = [_post(f"post-{i}", title=f"Post {i}", code=_g_code(i)) for i in range(count)]
    posts[1]["shader_type"] = "spatial"
    write_jsonl(create_data.GODOTSHADERS_POSTS, posts)
    assert main(["g-items"]) == 0
    return read_jsonl(create_data.WORK / "g-items" / "items.jsonl")


def test_g_items_command_writes_the_items_and_the_box_check_rows(g_stage, capsys):
    items = _g_items_stage()
    directory = create_data.WORK / "g-items"
    assert [item["id"] for item in items] == [f"g-post-{i}" for i in range(4)]
    rows = read_jsonl(directory / "check.rows.jsonl")
    assert rows[0] == {"id": "g-post-0", "raw": fenced(_g_code(0)), "error": None}
    assert json.loads(capsys.readouterr().out)["kept"] == 4
    assert json.loads((g_stage / "create_data.json").read_text())["rows_g"]["items"]["by_kind"] == {
        "fullscreen": 3,
        "material": 1,
    }


def _verdicts(items, *, invalid=()):
    return [
        {
            "item_id": item["id"],
            "valid": item["id"] not in invalid,
            "failure": "blank" if item["id"] in invalid else None,
            "frames": [f"results/staging/create/g-items/frames/{item['id']}/a1_{k}.png" for k in range(3)],
        }
        for item in items
    ]


def _write_frames(root, verdicts):
    for verdict in verdicts:
        for frame in verdict["frames"]:
            (root / frame).parent.mkdir(parents=True, exist_ok=True)
            (root / frame).write_bytes(b"")


def test_g_briefs_ask_every_valid_item_with_its_three_frames(g_stage, capsys):
    items = _g_items_stage()
    capsys.readouterr()
    verdicts = _verdicts(items, invalid={"g-post-2"})
    write_jsonl(create_data.STAGING / "g-items" / "attempt1.verdicts.jsonl", verdicts)
    _write_frames(g_stage, verdicts)
    assert main(["g-briefs", "--phase", "requests"]) == 0
    requests = read_requests(create_data.WORK / "g-briefs" / "requests.jsonl")
    assert [r.row_id for r in requests] == ["g-post-0", "g-post-1", "g-post-3"]
    content = requests[0].messages[-1]["content"]
    assert sum(part["type"] == "image_url" for part in content) == 3
    assert "Request: Post 0" in content[0]["text"]
    counts = json.loads(capsys.readouterr().out)
    assert counts == {
        "items": 4,
        "valid": 3,
        "invalid": {"blank": 1},
        "requests": 3,
        "by_kind": {"fullscreen": 2, "material": 1},
    }


def test_g_brief_requests_build_a_material_item_from_the_material_prompt(g_stage):
    code = _g_code()
    items = [
        {"id": "g-fs", "kind": "fullscreen", "seed": 7, "uses_mouse": False, "theme": "T", "code": code},
        {"id": "g-mat", "kind": "material", "seed": 8, "uses_mouse": False, "theme": "T", "code": code},
    ]
    verdicts = _verdicts(items)
    _write_frames(g_stage, verdicts)
    requests, _ = create_data._g_brief_requests(items, verdicts)
    fs, mat = requests
    paths = verdicts[0]["frames"]
    times = list(create_data.create_spec_for(7, False).times)
    assert fs.messages == prompts.brief_from_shader_messages("T", code, paths, times)
    assert mat.messages == prompts.brief_from_material_messages(
        "T", code, verdicts[1]["frames"], list(create_data.create_spec_for(8, False).times)
    )
    assert fs.messages != prompts.brief_from_material_messages("T", code, paths, times)


def test_g_material_briefs_parse_as_material_and_skip_the_imouse_check():
    brief = BRIEF | {"kind": "material", "interaction": "speed 0 to 2"}
    requests = [_brief_request("g-mat")]
    briefs, retries, _ = collect_fs_briefs(
        requests, [_reply("g-mat", brief)], None, {"g-mat": PORT}, kinds={"g-mat": "material"}
    )
    assert briefs == {"g-mat": brief} and retries == []
    _, retries, _ = collect_fs_briefs(
        requests, [_reply("g-mat", BRIEF)], None, {"g-mat": PORT}, kinds={"g-mat": "material"}
    )
    assert [r.row_id for r in retries] == ["g-mat"]


def test_g_brief_of_a_mouse_item_shows_its_three_times_at_the_first_mouse_position(g_stage):
    item = {"id": "g-m", "kind": "fullscreen", "seed": 7, "uses_mouse": True, "theme": "Mouse", "code": MOUSE_PORT}
    frames = [f"results/f/g-m/a1_{k}.png" for k in range(6)]
    _write_frames(g_stage, [{"frames": frames}])
    verdict = {"item_id": "g-m", "valid": True, "failure": None, "frames": frames}
    (request,), _ = create_data._g_brief_requests([item], [verdict])
    images = [part["image_url"]["url"] for part in request.messages[-1]["content"] if part["type"] == "image_url"]
    assert [url.rsplit("/", 1)[-1] for url in images] == ["a1_0.png", "a1_1.png", "a1_2.png"]


def test_g_briefs_refuse_a_verdict_file_that_misses_items(g_stage):
    items = _g_items_stage()
    write_jsonl(create_data.STAGING / "g-items" / "attempt1.verdicts.jsonl", _verdicts(items)[:2])
    with pytest.raises(ValueError, match="have none"):
        main(["g-briefs", "--phase", "requests"])


def test_g_briefs_refuse_a_valid_item_whose_frames_are_missing(g_stage):
    items = _g_items_stage()
    write_jsonl(create_data.STAGING / "g-items" / "attempt1.verdicts.jsonl", _verdicts(items))
    with pytest.raises(ValueError, match="frames"):
        main(["g-briefs", "--phase", "requests"])


def test_g_briefs_collect_retries_a_mouse_mismatch_once_then_writes_the_briefs(g_stage, capsys):
    items = _g_items_stage(count=3)
    verdicts = _verdicts(items)
    write_jsonl(create_data.STAGING / "g-items" / "attempt1.verdicts.jsonl", verdicts)
    _write_frames(g_stage, verdicts)
    assert main(["g-briefs", "--phase", "requests"]) == 0
    directory = create_data.WORK / "g-briefs"
    material = BRIEF | {"kind": "material", "interaction": "speed 0 to 2"}
    write_jsonl(
        directory / "replies.jsonl",
        [_reply("g-post-0", MOUSE_BRIEF), _reply("g-post-1", material), _reply("g-post-2", BRIEF)],
    )
    assert main(["g-briefs", "--phase", "collect"]) == 0
    assert sorted(r.row_id for r in read_requests(directory / "retry.requests.jsonl")) == ["g-post-0"]
    assert not (directory / "briefs.jsonl").exists()
    write_jsonl(directory / "retry.replies.jsonl", [_reply("g-post-0", BRIEF)])
    assert main(["g-briefs", "--phase", "collect"]) == 0
    assert [row["id"] for row in read_jsonl(directory / "briefs.jsonl")] == ["g-post-0", "g-post-1", "g-post-2"]


def _write_briefs(ids):
    write_jsonl(create_data.WORK / "g-briefs" / "briefs.jsonl", [{"id": i, "brief": BRIEF} for i in ids])


def test_g_meaning_asks_title_description_and_brief_against_the_eval_themes(g_stage):
    _g_items_stage()
    _write_briefs(["g-post-0", "g-post-3"])
    assert main(["g-meaning", "--phase", "requests"]) == 0
    requests = read_requests(create_data.WORK / "g-meaning" / "requests.jsonl")
    assert [r.row_id for r in requests] == ["g-post-0", "g-post-3"]
    text = requests[0].messages[-1]["content"]
    assert "a burger being assembled" in text
    assert "Post 0" in text and "A slow river of lava." in text and BRIEF["subject"] in text


def test_g_meaning_drops_same_and_unanswered_and_writes_the_final_check_files(g_stage, capsys):
    _g_items_stage()
    _write_briefs(["g-post-0", "g-post-2", "g-post-3"])
    answers = [
        {"id": "g-post-0", "raw": json.dumps({"same": False, "theme": ""}), "error": None},
        {"id": "g-post-2", "raw": json.dumps({"same": True, "theme": "a burger being assembled"}), "error": None},
    ]
    write_jsonl(create_data.WORK / "g-meaning" / "replies.jsonl", answers)
    capsys.readouterr()
    assert main(["g-meaning", "--phase", "collect"]) == 0
    assert json.loads(capsys.readouterr().out) == {"asked": 3, "same": 1, "unanswered": 1, "survivors": 1}
    (candidate,) = read_jsonl(create_data.WORK / "g-rows" / "check.items.jsonl")
    assert candidate["id"] == "g-post-0" and candidate["brief"] == BRIEF and candidate["theme"] == "Post 0"
    assert read_jsonl(create_data.WORK / "g-rows" / "check.rows.jsonl") == [
        {"id": "g-post-0", "raw": fenced(_g_code(0)), "error": None}
    ]


_REAL_EVAL_REQUESTS = create_data.eval_requests
_REAL_FROZEN_MAT_REQUESTS = create_data.frozen_mat_requests


def _freeze_mat(monkeypatch, requests):
    monkeypatch.setattr(create_data, "frozen_mat_requests", lambda: requests)


def _reply_row(row_id, same):
    return {"id": row_id, "raw": json.dumps({"same": same, "theme": ""}), "error": None}


def test_g_meaning_collect_applies_the_create_mat_word_and_listwise_checks(g_stage, capsys, monkeypatch):
    posts = [_post(f"post-{i}", title=f"Post {i}", code=_g_code(i)) for i in range(5)]
    posts[3]["title"] = "Wet clay surface"
    posts[4]["description"] = "Looks like wet clay."
    write_jsonl(create_data.GODOTSHADERS_POSTS, posts)
    assert main(["g-items"]) == 0
    _write_briefs(["g-post-0", "g-post-1", "g-post-2", "g-post-3", "g-post-4"])
    directory = create_data.WORK / "g-meaning"
    write_jsonl(
        directory / "replies.jsonl",
        [_reply_row("g-post-0", False), _reply_row("g-post-1", False), _reply_row("g-post-2", True)]
        + [_reply_row("g-post-3", False), _reply_row("g-post-4", False)],
    )
    _freeze_mat(monkeypatch, ["wet clay"])
    with pytest.raises(ValueError, match="mat-requests"):
        main(["g-meaning", "--phase", "collect"])
    write_jsonl(directory / "mat.replies.jsonl", [_reply_row("g-post-0", False), _reply_row("g-post-1", True)])
    capsys.readouterr()
    assert main(["g-meaning", "--phase", "collect"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "asked": 5,
        "same": 1,
        "unanswered": 0,
        "mat_word_overlaps": 2,
        "mat_same": 1,
        "mat_unanswered": 0,
        "survivors": 1,
    }
    (survivor,) = read_jsonl(create_data.WORK / "g-rows" / "check.items.jsonl")
    assert survivor["id"] == "g-post-0"


def test_g_meaning_requests_phase_leaves_create_mat_out_and_g_items_keeps_it_in(tmp_path, g_stage, monkeypatch):
    sets = tmp_path / "evalsets"
    monkeypatch.setattr(create_data.evalsets, "EVALSETS_DIR", sets)
    write_jsonl(sets / "create_fs.jsonl", [{"id": "cfs-000", "request": "a burger"}])
    write_jsonl(sets / "create_mat.jsonl", [{"id": "cmat-00", "request": "wet clay"}])
    (sets / "set4_themes.json").write_text(json.dumps(["a donut"]))
    themes = tmp_path / "themes.json"
    themes.write_text(json.dumps({"themes": [], "reserved": [], "training": []}))
    monkeypatch.setattr(create_data, "MATERIAL_THEMES_PATH", themes)
    monkeypatch.setattr(create_data, "eval_requests", _REAL_EVAL_REQUESTS)
    monkeypatch.setattr(create_data, "frozen_mat_requests", _REAL_FROZEN_MAT_REQUESTS)
    without_mat, meaning_without_mat = _REAL_EVAL_REQUESTS(include_mat=False)
    with_mat, meaning_with_mat = _REAL_EVAL_REQUESTS()
    assert "wet clay" not in without_mat and "wet clay" not in meaning_without_mat
    assert "wet clay" in with_mat and "wet clay" in meaning_with_mat
    posts = [_post("post-0", title="Wet clay", code=_g_code(0)), _post("post-1", title="Post 1", code=_g_code(1))]
    write_jsonl(create_data.GODOTSHADERS_POSTS, posts)
    assert main(["g-items"]) == 0
    assert [item["id"] for item in read_jsonl(create_data.WORK / "g-items" / "items.jsonl")] == ["g-post-1"]
    _write_briefs(["g-post-1"])
    assert main(["g-meaning", "--phase", "requests"]) == 0
    (request,) = read_requests(create_data.WORK / "g-meaning" / "requests.jsonl")
    assert "wet clay" not in request.messages[-1]["content"] and "a donut" in request.messages[-1]["content"]


def test_g_meaning_mat_requests_ask_every_brief_against_the_create_mat_requests(g_stage, monkeypatch):
    _g_items_stage()
    _write_briefs(["g-post-0", "g-post-3"])
    with pytest.raises(ValueError, match="not frozen"):
        main(["g-meaning", "--phase", "mat-requests"])
    _freeze_mat(monkeypatch, ["wet clay", "brushed steel"])
    assert main(["g-meaning", "--phase", "mat-requests"]) == 0
    requests = read_requests(create_data.WORK / "g-meaning" / "mat.requests.jsonl")
    assert [r.row_id for r in requests] == ["g-post-0", "g-post-3"]
    text = requests[0].messages[-1]["content"]
    assert "wet clay" in text and "brushed steel" in text and "a burger being assembled" not in text
    assert "Post 0" in text and BRIEF["subject"] in text


def test_g_rows_accept_verdicts_covering_more_than_the_candidates(g_stage):
    items = _g_items_stage(count=3)
    write_jsonl(create_data.WORK / "g-rows" / "check.items.jsonl", [items[0] | {"brief": BRIEF}])
    write_jsonl(create_data.STAGING / "g-rows" / "attempt1.verdicts.jsonl", _verdicts(items))
    assert main(["g-rows"]) == 0
    assert [row["item_id"] for row in read_jsonl(create_data.WORK / "g-rows" / "rows.jsonl")] == ["g-post-0"]


def test_g_rows_keep_valid_candidates_as_godotshaders_rows_and_write_the_attribution(g_stage, capsys):
    items = _g_items_stage(count=3)
    candidates = [item | {"brief": BRIEF} for item in items]
    write_jsonl(create_data.WORK / "g-rows" / "check.items.jsonl", candidates)
    write_jsonl(
        create_data.STAGING / "g-rows" / "attempt1.verdicts.jsonl",
        [{"item_id": c["id"], "valid": c["id"] != "g-post-1"} for c in candidates],
    )
    capsys.readouterr()
    assert main(["g-rows"]) == 0
    rows = read_jsonl(create_data.WORK / "g-rows" / "rows.jsonl")
    assert [row["id"] for row in rows] == ["brief-g-post-0", "brief-g-post-2"]
    row = rows[0]
    assert set(row) == set(ROW_KEYS)
    assert (row["kind"], row["dataset_source"], row["item_id"], row["seed"]) == (
        "create_fullscreen",
        "godotshaders",
        "g-post-0",
        create_data.G_SEED_BASE,
    )
    assert (row["target_source"], row["teacher_model"], row["attempt"]) == ("godotshaders", None, 1)
    assert row["prompt"][:-1] == create_messages(BRIEF, "fullscreen")
    assert row["prompt"][-1] == {"role": "assistant", "content": fenced(_g_code(0))}
    assert read_jsonl(create_data.GODOTSHADERS_ATTRIBUTION)[0] == {
        "id": "brief-g-post-0",
        "item_id": "g-post-0",
        "author": "Ada",
        "author_url": "https://godotshaders.com/author/ada/",
        "url": "https://godotshaders.com/shader/post-0/",
        "license": "CC0-1.0",
        "license_text": "CC0 text",
    }
    assert len(read_jsonl(create_data.GODOTSHADERS_ATTRIBUTION)) == 2
    counts = json.loads((g_stage / "create_data.json").read_text())["rows_g"]["rows"]
    assert counts["candidates"] == 3 and counts["kept"] == 2
