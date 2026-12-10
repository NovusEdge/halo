import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from postluminal import PROJECT_DIR
from postluminal.create import (
    CREATE_HARNESS_VERSION,
    CREATE_RETRY_FAILURES,
    NO_SHADER_FEEDBACK,
    STAGING,
    WORK,
    create_summary,
    create_verdict,
    frames_changed,
    is_bounded,
    kept_share,
    main,
    next_create_requests,
    reply_shader,
    run_create_rounds,
    score_items,
    wants_create_retry,
)
from postluminal.feedback import CompileError
from postluminal.godot_renderer import GodotResult
from postluminal.llm import Request
from postluminal.loop import ItemRun
from postluminal.prompts import (
    CREATE_TEACHER_ADDENDA,
    create_messages,
    create_retry_messages,
    edit_messages,
)
from postluminal.records import read_jsonl, write_jsonl
from postluminal.render_spec import create_spec_for

BRIEF = {"subject": "lava", "look": "red", "motion": "slow", "interaction": "none", "technique": "fbm"}
GOOD = "shader_type canvas_item;\nvoid fragment() {\n  COLOR = vec4(1.0);\n}\n"
FENCED = f"```glsl\n{GOOD}```"
SPEC = create_spec_for(7, False)


def item(item_id="a", kind="fullscreen", task="create", **extra):
    base = {"id": item_id, "kind": kind, "task": task, "seed": 7, "uses_mouse": False}
    if task == "create":
        base["brief"] = BRIEF
    else:
        base |= {"start_shader": GOOD, "change_request": "make it blue"}
    return base | extra


def row(item_id="a", raw=FENCED, **extra):
    return {"id": item_id, "raw": raw, "error": None} | extra


def moving_frames():
    """Three frames that differ from each other by several levels, with some colour spread."""
    frames = []
    for i in range(3):
        frame = np.zeros((4, 4, 3), np.uint8)
        frame[:, :2] = 40 * (i + 1)
        frame[:, 2:] = 200
        frames.append(frame)
    return frames


class FakeRenderer:
    """Returns the scripted GodotResult for a shader, or the default; records each call."""

    timeout_s = 20.0

    def __init__(self, results=None, default=None):
        self.results = results or {}
        self.default = default if default is not None else GodotResult(moving_frames(), [], False)
        self.calls = []
        self.closed = False

    def render(self, gd_src, spec, shader_type="canvas_item"):
        self.calls.append((gd_src, spec, shader_type))
        return self.results.get(gd_src, self.default)

    def close(self):
        self.closed = True


def verdict(item_id="a", failure=None, **extra):
    return {"item_id": item_id, "failure": failure, "valid": failure is None, "passed": failure is None,
            "feedback": f"feedback for {failure}"} | extra  # fmt: skip


def test_kept_share_counts_unchanged_starting_lines():
    start = "shader_type canvas_item;\n// note\nvoid fragment() {\n  COLOR = vec4(1.0);\n}\n"
    edited = "shader_type canvas_item;\nvoid fragment() {\n  COLOR = vec4(0.5);\n}\n"
    assert kept_share(start, edited) == pytest.approx(3 / 4)


def test_a_rewrite_is_not_bounded():
    start = "\n".join(f"float a{i} = {i}.0;" for i in range(20))
    assert not is_bounded(start, "\n".join(f"float b{i} = {i}.0;" for i in range(20)))
    assert not is_bounded(start, start + "\n" + "\n".join("x();" for _ in range(31)))  # over 2 x 20 + 10 lines
    assert is_bounded(start, start + "\n" + "\n".join("x();" for _ in range(30)))


def test_identical_text_is_not_an_edit():
    assert not is_bounded("a;\nb;\n", "a;\n\n  b;  // same\n")


def test_changed_needs_one_frame_over_static_mean_abs():
    a = np.zeros((4, 4, 3), np.uint8)
    assert not frames_changed([a, a], [a, a + 1], None)  # mean 1.0 is not over STATIC_MEAN_ABS
    assert frames_changed([a, a], [a, a + 2], None)


def test_material_changed_and_static_use_only_mask_pixels():
    mask = np.zeros((4, 4), bool)
    mask[0, 0] = True
    a, b = np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4, 3), np.uint8)
    b[0, 0] = 9  # 9 levels on the one mesh pixel
    assert frames_changed([a], [b], mask) and not frames_changed([a], [b], None)


def test_a_reply_without_a_code_fence_is_no_shader():
    assert reply_shader({"id": "x", "raw": "I would use fbm noise here.", "error": None}) == (None, "no_shader")
    assert reply_shader({"id": "x", "raw": "```glsl\nshader_type spatial;\n", "error": None})[1] is None
    assert reply_shader(None) == (None, "transport")


def test_reply_failures_are_checked_transport_then_overflow_then_no_shader():
    assert reply_shader({"id": "x", "raw": None, "error": "HTTP 500"}) == (None, "transport")
    overflow = {"id": "x", "raw": None, "status": 400, "error": "maximum context length is 4096"}
    assert reply_shader(overflow) == (None, "overflow")
    assert reply_shader({"id": "x", "raw": None, "error": None}) == (None, "no_shader")
    assert reply_shader(row(raw="think\n```glsl\nvoid x() {}\n```")) == ("void x() {}\n", None)


def test_only_compile_timeout_and_no_shader_get_a_retry():
    failures = [None, "no_shader", "compile", "timeout", "blank", "static", "harness", "transport", "overflow"]
    verdicts = [verdict(f"i{k}", failure) for k, failure in enumerate(failures)]
    assert (
        {v["failure"] for v in verdicts if wants_create_retry(v)}
        == CREATE_RETRY_FAILURES
        == {
            "no_shader",
            "compile",
            "timeout",
        }
    )
    items = [item(f"i{k}") for k in range(len(failures))]
    rows = [row(f"i{k}", raw=f"reply {k}") for k in range(len(failures))]
    requests = next_create_requests(items, 2, last_rows=rows, last_verdicts=verdicts)
    assert [r.row_id for r in requests] == ["i1", "i2", "i3"]
    first = create_messages(BRIEF, "fullscreen")
    for request, k in zip(requests, (1, 2, 3), strict=True):
        assert request.messages == create_retry_messages(first, f"reply {k}", f"feedback for {failures[k]}")


def test_a_retry_of_an_edit_item_shows_the_edit_prompt():
    start = item("e", task="edit", kind="material")
    [request] = next_create_requests(
        [start], 2, last_rows=[row("e", raw="r")], last_verdicts=[verdict("e", "compile")]
    )
    first = edit_messages(GOOD, "make it blue", "material")
    assert request.messages == create_retry_messages(first, "r", "feedback for compile")


def test_a_transport_error_gets_no_retry_and_an_empty_reply_starts_over():
    items = [item("t"), item("e")]
    rows = [{"id": "t", "raw": None, "error": "HTTP 500"}, row("e", raw="")]
    verdicts = [verdict("t", "transport"), verdict("e", "no_shader")]
    requests = next_create_requests(items, 2, last_rows=rows, last_verdicts=verdicts, seed=3)
    assert requests == [Request("e", create_messages(BRIEF, "fullscreen"), 3, {})]


def test_an_item_whose_last_row_is_missing_starts_over():
    requests = next_create_requests(
        [item("m")], 2, last_rows=[row("other")], last_verdicts=[verdict("m", "no_shader"), verdict("other")]
    )
    assert [r.messages for r in requests] == [create_messages(BRIEF, "fullscreen")]


def test_a_verdict_file_cut_short_raises():
    with pytest.raises(ValueError, match="v.jsonl"):
        next_create_requests(
            [item("a"), item("b")],
            2,
            last_rows=[row("a"), row("b")],
            last_verdicts=[verdict("a", "compile")],
            verdicts_path="v.jsonl",
        )


def test_request_seed_of_an_item_wins_over_the_attempt_seed():
    requests = next_create_requests([item("a", request_seed=11), item("b")], 1, seed=5, meta={"run": "x"})
    assert [(r.seed, r.meta) for r in requests] == [(11, {"run": "x"}), (5, {"run": "x"})]


def test_teacher_addendum_goes_only_into_the_first_user_turn():
    name, text = next(iter(CREATE_TEACHER_ADDENDA.items()))
    [first] = next_create_requests([item("a")], 1, addendum=name)
    plain = create_messages(BRIEF, "fullscreen")
    assert first.messages[0] == plain[0]
    assert first.messages[1]["content"] == f"{plain[1]['content']}\n\n{text}"
    assert first.meta == {"teacher_addendum": name}
    [retry] = next_create_requests(
        [item("a")], 2, last_rows=[row("a")], last_verdicts=[verdict("a", "compile")], addendum=name
    )
    contents = [m["content"] for m in retry.messages]
    assert contents[1] == first.messages[1]["content"]
    assert sum(text in content for content in contents) == 1


def test_a_valid_full_screen_verdict_saves_relative_frames(tmp_path):
    renderer = FakeRenderer()
    result = create_verdict(item("v"), 2, row("v"), renderer, None, tmp_path / "frames")
    assert result["valid"] and result["passed"] and result["failure"] is None and result["compiled"]
    assert result["harness_version"] == CREATE_HARNESS_VERSION
    assert (result["item_id"], result["attempt"], result["kind"], result["task"]) == ("v", 2, "fullscreen", "create")
    assert renderer.calls[0][1:] == (SPEC, "canvas_item")
    assert [Path(p).name for p in result["frames"]] == ["a2_0.png", "a2_1.png", "a2_2.png"]
    assert all(not Path(p).is_absolute() for p in result["frames"])
    assert all((PROJECT_DIR / p).is_file() for p in result["frames"])
    assert "changed" not in result


def test_compile_failure_feedback_quotes_the_error_line():
    errors = [CompileError(3, "bad thing", None)]
    renderer = FakeRenderer(default=GodotResult(None, errors, False))
    result = create_verdict(item(), 1, row(), renderer, None, Path("unused"))
    assert (result["failure"], result["compiled"], result["valid"], result["frames"]) == ("compile", False, False, [])
    assert result["feedback"] == "compile: error at line 3: bad thing\n  > COLOR = vec4(1.0);"


def test_a_compile_failure_with_no_message_still_has_feedback():
    renderer = FakeRenderer(default=GodotResult(None, [], False))
    assert create_verdict(item(), 1, row(), renderer, None, Path("unused"))["feedback"] == (
        "compile: the shader did not compile"
    )


def test_timeout_feedback_names_the_renderer_limit():
    renderer = FakeRenderer(default=GodotResult(None, [], True))
    result = create_verdict(item(), 1, row(), renderer, None, Path("unused"))
    assert result["failure"] == "timeout"
    assert result["feedback"].startswith("render: no image within 20 s")


def test_no_shader_never_reaches_the_renderer():
    renderer = FakeRenderer()
    result = create_verdict(item(), 1, row(raw="use fbm"), renderer, None, Path("unused"))
    assert (result["failure"], result["feedback"], renderer.calls) == ("no_shader", NO_SHADER_FEEDBACK, [])


def test_blank_and_static_full_screen_renders_are_not_valid(tmp_path):
    flat = np.full((4, 4, 3), 90, np.uint8)
    blank = create_verdict(item(), 1, row(), FakeRenderer(default=GodotResult([flat] * 3, [], False)), None, tmp_path)
    assert (blank["blank"], blank["static"], blank["failure"], blank["valid"]) == (True, True, "blank", False)
    frame = moving_frames()[0]
    static = create_verdict(
        item(), 1, row(), FakeRenderer(default=GodotResult([frame] * 3, [], False)), None, tmp_path
    )
    assert (static["blank"], static["static"], static["failure"]) == (False, True, "static")


def test_verdicts_of_a_material_use_the_mask_and_spatial_shader_type(tmp_path):
    mask = np.zeros((4, 4), bool)
    mask[0] = True
    frames = []
    for i in range(3):
        frame = np.zeros((4, 4, 3), np.uint8)
        frame[0, 2], frame[0, 3] = 100, 200  # the mesh row has colour spread and never moves
        frame[3, 3] = 60 * i  # only the sky moves
        frames.append(frame)
    renderer = FakeRenderer(default=GodotResult(frames, [], False))
    result = create_verdict(item(kind="material"), 1, row(), renderer, mask, tmp_path)
    assert renderer.calls[0][2] == "spatial"
    assert (result["blank"], result["static"], result["failure"]) == (False, True, "static")


def test_a_material_without_a_mask_raises():
    with pytest.raises(ValueError, match="mask"):
        create_verdict(item(kind="material"), 1, row(), FakeRenderer(), None, Path("unused"))


def edit_verdict(edited, start_frames, tmp_path):
    return create_verdict(
        item("e", task="edit"), 1, row("e", raw=f"```glsl\n{edited}```"), FakeRenderer(), None, tmp_path, start_frames
    )


def test_an_edit_is_ok_when_the_frames_changed_and_the_text_is_bounded(tmp_path):
    start = [frame + 30 for frame in moving_frames()]
    edited = GOOD.replace("1.0", "0.5")
    result = edit_verdict(edited, start, tmp_path)
    assert (result["changed"], result["bounded"], result["edit_ok"]) == (True, True, True)
    assert result["kept_share"] == pytest.approx(kept_share(GOOD, edited))


def test_an_edit_that_changes_nothing_or_rewrites_everything_is_not_ok(tmp_path):
    same = edit_verdict(GOOD, moving_frames(), tmp_path)
    assert (same["changed"], same["bounded"], same["edit_ok"]) == (False, False, False)
    rewrite = edit_verdict("void other() {\n  a();\n  b();\n}\n", [f + 30 for f in moving_frames()], tmp_path)
    assert (rewrite["changed"], rewrite["bounded"], rewrite["edit_ok"]) == (True, False, False)


def test_an_edit_with_no_shader_has_the_edit_keys_unset():
    result = create_verdict(item("e", task="edit"), 1, row("e", raw="no"), FakeRenderer(), None, Path("unused"), [])
    assert (result["changed"], result["kept_share"], result["bounded"], result["edit_ok"]) == (
        False,
        None,
        False,
        False,
    )


def test_run_rounds_retries_only_what_failed_and_stops_when_nothing_is_left():
    items = [item("ok"), item("bad")]
    asked = []

    def generate(attempt, requests):
        asked.append((attempt, [r.row_id for r in requests]))
        return [row(r.row_id) for r in requests]

    def score(attempt, pending, rows):
        return [verdict(p["id"], None if p["id"] == "ok" or attempt == 2 else "compile") for p in pending]

    runs = run_create_rounds(items, generate=generate, score=score)
    assert asked == [(1, ["ok", "bad"]), (2, ["bad"])]
    assert isinstance(runs["ok"], ItemRun) and runs["ok"].constructs == []
    assert (runs["ok"].passed_at, runs["bad"].passed_at) == (1, 2)
    assert [v["failure"] for v in runs["bad"].verdicts] == ["compile", None]


def test_run_rounds_stops_at_the_attempt_limit():
    attempts = []

    def score(attempt, pending, rows):
        attempts.append(attempt)
        return [verdict(p["id"], "compile") for p in pending]

    runs = run_create_rounds(
        [item("x")], generate=lambda attempt, requests: [row("x") for _ in requests], score=score, attempts=2
    )
    assert attempts == [1, 2] and runs["x"].passed_at is None


def test_summary_counts_compile_at_1_within_3_and_valid():
    def run(item_id, *failures, **last):
        out = ItemRun(item_id, [])
        for k, failure in enumerate(failures):
            extra = last if k == len(failures) - 1 else {}
            out.verdicts.append(verdict(item_id, failure, compiled=failure not in ("compile", "transport"), **extra))
            out.rows.append({"id": item_id})
        return out

    runs = {
        "a": run("a", None),
        "b": run("b", "compile", None),
        "c": run("c", "compile", "compile", "compile"),
        "d": run("d", "static"),
        "e": run("e", "transport"),
    }
    items = [item(k) for k in runs]
    assert create_summary(runs, items) == {
        "n": 5,
        "compile_at_1": 0.4,
        "compile_within_3": 0.6,
        "valid": 0.4,
        "failures": {"compile": 1, "static": 1, "transport": 1},
        "request_failures": 1,
    }


def _run(item_id, *failures):
    out = ItemRun(item_id, [])
    for failure in failures:
        out.verdicts.append(verdict(item_id, failure, compiled=failure not in ("compile", "no_shader")))
        out.rows.append({"id": item_id})
    return out


def test_compile_within_3_ignores_a_compile_at_attempt_4_and_within_10_counts_it():
    runs = {"late": _run("late", "compile", "compile", "compile", "static"), "never": _run("never", *["compile"] * 5)}
    summary = create_summary(runs, [item("late"), item("never")])
    assert summary["compile_within_3"] == 0.0
    assert summary["compile_within_10"] == 0.5
    assert summary["valid_within_3"] == 0.0


def test_within_10_fields_appear_only_when_a_run_went_past_3_attempts():
    summary = create_summary({"a": _run("a", "compile", None)}, [item("a")])
    assert "compile_within_10" not in summary and "valid_within_3" not in summary


def test_valid_within_3_excludes_a_pass_at_attempt_5():
    runs = {"a": _run("a", *["compile"] * 4, None), "b": _run("b", "compile", None)}
    summary = create_summary(runs, [item("a"), item("b")])
    assert summary["valid"] == 1.0 and summary["valid_within_3"] == 0.5


def test_attempt_5_asks_only_never_compiled_items_at_the_explore_seed():
    items = [item("stuck"), item("done"), item("static")]
    verdicts = [verdict("stuck", "compile"), verdict("done", None), verdict("static", "static")]
    rows = [row("stuck", raw="r", finish_reason="length"), row("done"), row("static")]
    requests = next_create_requests(items, 5, last_rows=rows, last_verdicts=verdicts, seed=3)
    assert [r.row_id for r in requests] == ["stuck"]
    assert requests[0].seed == 3 + 5 and requests[0].fill_context
    [early] = next_create_requests([item("stuck")], 3, last_rows=rows[:1], last_verdicts=verdicts[:1], seed=3)
    assert early.seed == 3 and not early.fill_context


def test_summary_reports_edit_shares_of_all_items():
    def run(item_id, **flags):
        out = ItemRun(item_id, [])
        out.verdicts.append(verdict(item_id, None, compiled=True, **flags))
        return out

    runs = {
        "a": run("a", changed=True, bounded=True, edit_ok=True),
        "b": run("b", changed=True, bounded=False, edit_ok=False),
    }
    summary = create_summary(runs, [item(k, task="edit") for k in runs])
    assert (summary["changed"], summary["bounded"], summary["edit_ok"]) == (1.0, 0.5, 0.5)


def open_with(renderers):
    def open_renderer(kind):
        renderers.append((kind, FakeRenderer()))
        return renderers[-1][1]

    return open_renderer


def test_score_items_scores_in_item_order_and_opens_one_renderer_per_kind(tmp_path):
    mask_renderers = []
    items = [item("f1"), item("f2"), item("bad")]
    rows = [row("f1"), row("f2"), row("bad", raw="no fence")]
    verdicts = score_items(
        items,
        rows,
        1,
        workers=1,
        work_root=tmp_path,
        frames_dir=tmp_path / "frames",
        timeout_s=5,
        open_renderer=open_with(mask_renderers),
    )
    assert [v["item_id"] for v in verdicts] == ["f1", "f2", "bad"]
    assert [v["failure"] for v in verdicts] == [None, None, "no_shader"]
    assert [kind for kind, _ in mask_renderers] == ["fullscreen"]
    assert all(renderer.closed for _, renderer in mask_renderers)


def test_score_items_renders_an_edit_start_once_and_saves_it(tmp_path):
    renderers = []
    edit = item("e", task="edit")
    kwargs = {"workers": 1, "work_root": tmp_path, "frames_dir": tmp_path / "frames", "timeout_s": 5}
    for attempt in (1, 2):
        score_items([edit], [row("e")], attempt, open_renderer=open_with(renderers), **kwargs)
    start_renders = [call for _, r in renderers for call in r.calls if call[0] == GOOD]
    # The reply is GOOD too, so each attempt renders it once; the start adds one render in attempt 1 only.
    assert len(start_renders) == 3
    saved = sorted(p.name for p in (tmp_path / "frames" / "e").iterdir())
    assert saved == [f"{name}_{k}.png" for name in ("a1", "a2", "start") for k in range(3)]


def test_a_renderer_that_raises_is_a_harness_failure_and_is_replaced(tmp_path):
    opened = []

    class Exploding(FakeRenderer):
        def render(self, *args, **kwargs):
            raise OSError("socket closed")

    def open_renderer(kind):
        opened.append(Exploding() if not opened else FakeRenderer())
        return opened[-1]

    verdicts = score_items(
        [item("x"), item("y")],
        [row("x"), row("y")],
        1,
        workers=1,
        work_root=tmp_path,
        frames_dir=tmp_path,
        timeout_s=5,
        open_renderer=open_renderer,
    )
    assert [v["failure"] for v in verdicts] == ["harness", None]
    assert verdicts[0]["feedback"] == "harness: OSError: socket closed"
    assert opened[0].closed and len(opened) == 2
    assert not wants_create_retry(verdicts[0])


def test_score_items_with_no_items_opens_nothing(tmp_path):
    assert score_items([], [], 1, workers=4, work_root=tmp_path, frames_dir=tmp_path, timeout_s=5) == []


def test_requests_command_writes_requests_and_the_items_it_asks(tmp_path, capsys):
    items = [item("a"), item("b")]
    write_jsonl(tmp_path / "items.jsonl", items)
    write_jsonl(tmp_path / "rows.jsonl", [row("a"), row("b")])
    write_jsonl(tmp_path / "verdicts.jsonl", [verdict("a"), verdict("b", "compile")])
    code = main(
        [
            "requests",
            "--items",
            str(tmp_path / "items.jsonl"),
            "--attempt",
            "2",
            "--rows",
            str(tmp_path / "rows.jsonl"),
            "--verdicts",
            str(tmp_path / "verdicts.jsonl"),
            "--meta",
            '{"run": "r"}',
            "--out",
            str(tmp_path / "requests.jsonl"),
            "--items-out",
            str(tmp_path / "next_items.jsonl"),
        ]
    )
    assert code == 0 and json.loads(capsys.readouterr().out) == {"attempt": 2, "requests": 1}
    [request] = read_jsonl(tmp_path / "requests.jsonl")
    assert request["id"] == "b" and request["meta"] == {"run": "r"}
    assert [i["id"] for i in read_jsonl(tmp_path / "next_items.jsonl")] == ["b"]


def test_work_and_staging_sit_where_the_sync_keeps_them():
    assert WORK == PROJECT_DIR / "work" / "create"
    assert STAGING == PROJECT_DIR / "results" / "staging" / "create"


def test_saved_frames_are_readable_pngs(tmp_path):
    [path] = create_verdict(item(), 1, row(), FakeRenderer(), None, tmp_path)["frames"][:1]
    with Image.open(PROJECT_DIR / path) as image:
        assert image.size == (4, 4)
