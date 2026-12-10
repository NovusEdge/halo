import itertools
import json
import random
import re
import shutil
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_facts import _set, _split_set, _summary

from postluminal import facts, gallery


def _write_run(out, label, rows, settings=None):
    """rows: item id -> (passed_at, first failure, first compiled, constructs)."""
    set_dir = out / label / "model"
    set_dir.mkdir(parents=True, exist_ok=True)
    items, runs, replies = [], [], []
    for item_id, (passed_at, failure, compiled, constructs) in rows.items():
        items.append(
            {
                "id": item_id,
                "source": "void mainImage(out vec4 c, in vec2 p) { c = vec4(1.0); }",
                "constructs": constructs,
                "uses_mouse": False,
                "author": "A",
                "license": "MIT",
                "source_url": "https://example.org/s",
                "adaptation": "none",
            }
        )
        verdict = {"passed": passed_at == 1, "compiled": compiled, "failure": failure, "feedback": failure}
        if failure == "mismatch":
            verdict["worst_share_within"] = 0.5
        if not compiled:
            verdict["compile_messages"] = ["", f"{failure} error\nsecond line"]
        runs.append({"item_id": item_id, "passed_at": passed_at, "verdicts": [verdict]})
        replies.append({"id": item_id, "raw": f"```glsl\n// port of {item_id}\n```"})
    for name, rows_out in (
        (out / label / "items.jsonl", items),
        (set_dir / "runs.jsonl", runs),
        (set_dir / "attempt1.jsonl", replies),
    ):
        name.write_text("".join(json.dumps(row) + "\n" for row in rows_out))
    summary = out / "summary.json"
    sets = json.loads(summary.read_text())["sets"] if summary.exists() else {}
    summary.write_text(json.dumps({"sets": sets | {label: _set(len(rows), 0.5)}} | (settings or {})))


FIXER_MODEL = "mistral-large-2512"


def _write_fixture(tmp_path, tuned_settings=None, both_settings=None):
    fresh = {
        f"f{k:02d}": (1 if k % 3 == 0 else None, None if k % 3 == 0 else "mismatch", True, ["mod"]) for k in range(30)
    }
    fresh["f05"] = (None, "compile", False, ["struct"])
    fresh["f07"] = (None, "harness", True, ["struct"])
    real = {f"r{k}": (1 if k < 2 else None, None if k < 2 else "compile", k < 2, ["int_float"]) for k in range(5)}
    base_fresh = {i: (None, "compile", False, c) for i, (_, _, _, c) in fresh.items()}
    base_fresh["f00"] = (1, None, True, ["mod"])
    base_fresh["f01"] = (1, None, True, ["mod"])
    _write_run(tmp_path / "base", "fresh-s1", base_fresh, both_settings)
    _write_run(
        tmp_path / "base", "set3", {i: (None, "compile", False, c) for i, (_, _, _, c) in real.items()}, both_settings
    )
    _write_run(tmp_path / "tuned", "fresh-s1", fresh, (both_settings or {}) | (tuned_settings or {}))
    _write_run(tmp_path / "tuned", "set3", real, (both_settings or {}) | (tuned_settings or {}))


def _own_frame(item):
    """A frame of noise seeded by the item id: two items never correlate."""
    noise = np.random.default_rng(zlib.crc32(item["id"].encode())).integers(0, 256, (18, 32, 3))
    return noise.astype(np.uint8)


def _select(tmp_path, frame_of=_own_frame):
    return gallery.select(
        [tmp_path / "base"], [tmp_path / "tuned"], {"base": "Base", "tuned": "Tuned"}, frame_of=frame_of
    )


def _fixture(tmp_path):
    _write_fixture(tmp_path)
    return _select(tmp_path)


def test_select_shows_all_of_set_3_and_a_seeded_sample_of_fresh_items(tmp_path):
    selection = _fixture(tmp_path)
    real = [e["id"] for e in selection["entries"] if e["kind"] == "real"]
    fresh = [e["id"] for e in selection["entries"] if e["kind"] == "fresh"]
    assert sorted(real) == [f"r{k}" for k in range(5)]
    assert len(fresh) == gallery.FRESH_SHOWN and fresh == sorted(fresh)
    assert fresh == [e["id"] for e in _select(tmp_path)["entries"] if e["kind"] == "fresh"]
    entry = next(e for e in selection["entries"] if e["id"] == "r0")
    assert entry["credit"]["license"] == "MIT" and entry["tuned"]["pass_at_1"] is True
    assert entry["tuned"]["port"].strip() == "// port of r0"
    assert entry["tuned"]["compiled"] is True


def test_counts_cover_every_item_both_runs_scored(tmp_path):
    counts = _fixture(tmp_path)["counts"]
    assert counts["fresh-s1"] == {"n": 30, "both": 1, "tuned_only": 9, "base_only": 1, "neither": 19}
    assert counts["set3"]["n"] == 5 and counts["set3"]["tuned_only"] == 2


def test_exemplars_are_failures_to_compile_or_to_match(tmp_path):
    entries = _fixture(tmp_path)["entries"]
    exemplars = {e["construct"]: e["id"] for e in entries if e["kind"] == "exemplar"}
    sample = {e["id"] for e in entries if e["kind"] == "fresh"}
    expected = {"mod": min(f"f{k:02d}" for k in range(30) if k % 3 and k != 7 and f"f{k:02d}" not in sample)}
    if "f05" not in sample:
        expected["struct"] = "f05"
    assert exemplars == expected


def test_a_construct_whose_only_failure_did_not_compile_gets_that_exemplar():
    def run(passed_at, compiled, failure):
        return {"passed_at": passed_at, "verdicts": [{"compiled": compiled, "failure": failure}]}

    tuned = {"a": run(1, True, None), "b": run(None, False, "compile"), "c": run(None, True, "harness")}
    items = {i: {"constructs": ["mod"]} for i in tuned}
    assert gallery.exemplars(tuned, items, set()) == {"mod": "b"}


def test_one_item_is_never_the_exemplar_of_two_constructs():
    failing = {"passed_at": None, "verdicts": [{"compiled": False, "failure": "compile"}]}
    tuned = {"a": failing, "b": failing}
    items = {"a": {"constructs": ["mod", "atan2"]}, "b": {"constructs": ["mod", "atan2"]}}
    exemplars = gallery.exemplars(tuned, items, set())
    assert len(set(exemplars.values())) == len(exemplars) == 2


def test_a_port_that_did_not_compile_carries_its_error_line_and_a_labelled_panel(tmp_path):
    entries = {e["id"]: e for e in _fixture(tmp_path)["entries"]}
    assert entries["r3"]["tuned"]["compile_error"] == "compile error"
    assert entries["r0"]["tuned"]["compile_error"] is None
    width, _ = gallery.PANEL
    clip = gallery.compose([None, ("does not compile", entries["r3"]["tuned"]["compile_error"]), None])
    panel = clip[0, :, width + gallery.GAP : 2 * width + gallery.GAP]
    assert (panel.min(axis=-1) > 200).any()
    assert not (panel == gallery.EMPTY_PANEL).all(axis=-1).any()


class _Result:
    def __init__(self, frames, timed_out=False, error=None, compile_errors=()):
        self.frames, self.timed_out, self.error, self.compile_errors = frames, timed_out, error, compile_errors


class _Renderer:
    def __init__(self, result):
        self.result = result

    def render(self, source, spec):
        return self.result


class _Pair:
    def __init__(self, reference, godot):
        self.reference, self.godot = _Renderer(reference), _Renderer(godot)

    def close(self):
        pass


def _entry(base, tuned, item_id="x1"):
    return {"id": item_id, "uses_mouse": False, "source": "src", "base": base, "tuned": tuned}


def _side(compiled, port="p", compile_error=None, passed=True):
    return {
        "pass_at_1": passed,
        "port": port,
        "compiled": compiled,
        "compile_error": compile_error,
        "failure": None if compiled else "compile",
        "final_attempt": 1,
        "final_port": port,
        "final_compiled": compiled,
        "attempts": [{"attempt": 1, "passed": passed, "failure": None if compiled else "compile", "error_line": None}],
    }


def _render(monkeypatch, tmp_path, pair, entry):
    clips = []

    def encode(clip, stem, poster=True):
        clips.append(clip)
        return {"webm": 1, "mp4": 1} | ({"webp": 1} if poster else {})

    monkeypatch.setattr(gallery, "open_pair", lambda *args: pair)
    monkeypatch.setattr(gallery, "encode", encode)
    gallery.render({"entries": [entry]}, tmp_path)
    return clips


def _frames():
    width, height = gallery.PANEL
    return [np.full((height, width, 3), 200, np.uint8)] * gallery.CLIP_FRAMES


def test_render_reports_each_entry_with_its_position_and_seconds_on_stderr(monkeypatch, tmp_path, capsys):
    _render(monkeypatch, tmp_path, _Pair(_Result(_frames()), _Result(_frames())), _entry(_side(True), _side(True)))
    assert re.search(r"^gallery 1/1 x1 done in \d+\.\d s$", capsys.readouterr().err, re.MULTILINE)


def test_render_raises_when_the_reference_returns_no_frames(monkeypatch, tmp_path):
    entry = _entry(_side(True), _side(True))
    with pytest.raises(RuntimeError, match="x1.*reference.*returned no frames"):
        _render(monkeypatch, tmp_path, _Pair(_Result(None), _Result(_frames())), entry)


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (_Result(None, timed_out=True), r"x1: the base render timed out after 300 s; rerun"),
        (_Result(None, error="GL lost"), r"x1: the base render returned no frames: GL lost; rerun"),
        (
            _Result(None, compile_errors=[SimpleNamespace(message="bad token")]),
            r"x1: the base render returned no frames: bad token; rerun",
        ),
    ],
)
def test_render_raises_when_a_side_that_compiled_renders_nothing(monkeypatch, tmp_path, result, message):
    entry = _entry(_side(True), _side(True))
    with pytest.raises(RuntimeError, match=message):
        _render(monkeypatch, tmp_path, _Pair(_Result(_frames()), result), entry)


def test_render_shows_a_port_that_did_not_compile_as_a_labelled_panel(monkeypatch, tmp_path):
    entry = _entry(_side(False, compile_error="bad"), _side(True))
    clip, *_ = _render(monkeypatch, tmp_path, _Pair(_Result(_frames()), _Result(_frames())), entry)
    width, _ = gallery.PANEL
    panel = clip[0, :, width + gallery.GAP : 2 * width + gallery.GAP]
    assert (panel.min(axis=-1) > 200).any()
    assert not (panel == gallery.EMPTY_PANEL).all(axis=-1).any()
    assert (tmp_path / "gallery.json").exists()


@pytest.mark.parametrize(
    ("failure", "label"),
    [("compile", "does not compile"), ("timeout", "timed out"), ("harness", "not scored: harness fault")],
)
def test_a_side_that_was_not_scored_is_labelled_by_its_failure_not_as_a_compile_error(
    monkeypatch, tmp_path, failure, label
):
    labels = []
    real = gallery._not_compiled_panel
    monkeypatch.setattr(gallery, "_not_compiled_panel", lambda text, line: labels.append(text) or real(text, line))
    side = _side(False, compile_error="bad") | {"failure": failure}
    _render(monkeypatch, tmp_path, _Pair(_Result(_frames()), _Result(_frames())), _entry(side, _side(True)))
    assert labels == [label, label]  # the main clip's panel, then the difference clip's


def test_compile_error_line_is_cut():
    verdict = {"compile_messages": ["", "x" * 200]}
    assert len(gallery._compile_error_line(verdict)) == gallery.ERROR_LINE_CHARS


def test_select_refuses_runs_made_under_different_conditions(tmp_path):
    _write_fixture(tmp_path, {"prompt": "other"})
    with pytest.raises(ValueError, match="prompt differs"):
        _select(tmp_path)


def test_compose_places_panels_and_fills_missing_ones():
    width, height = gallery.PANEL
    frames = [np.full((height, width, 3), 200, np.uint8)] * gallery.CLIP_FRAMES
    clip = gallery.compose([frames, None, frames])
    assert clip.shape == (gallery.CLIP_FRAMES, height, 3 * width + 2 * gallery.GAP, 3)
    assert (clip[:, :, :width] == 200).all()
    assert (clip[:, :, width + gallery.GAP : 2 * width + gallery.GAP] == gallery.EMPTY_PANEL).all()
    assert (clip[:, :, width : width + gallery.GAP] == gallery.BACKGROUND).all()


def test_render_writes_the_panel_geometry(monkeypatch, tmp_path):
    entry = _entry(_side(True), _side(True))
    _render(monkeypatch, tmp_path, _Pair(_Result(_frames()), _Result(_frames())), entry)
    written = json.loads((tmp_path / "gallery.json").read_text())
    assert written["panel"] == {"width": 960, "height": 540, "gap": 12, "diff_order": ["base", "tuned"]}


def test_the_panel_size_reaches_the_spec_and_the_clip_shape(monkeypatch, tmp_path):
    specs = []

    class _Recording(_Renderer):
        def render(self, source, spec):
            specs.append(spec)
            return self.result

    pair = _Pair(_Result(_frames()), _Result(_frames()))
    pair.reference = _Recording(_Result(_frames()))
    entry = _entry(_side(False, compile_error="bad"), _side(True))
    clip, *_ = _render(monkeypatch, tmp_path, pair, entry)
    assert specs[0].sizes == ((960, 540),)
    assert clip.shape == (gallery.CLIP_FRAMES, 540, 3 * 960 + 2 * 12, 3)


def test_the_not_compiled_text_scales_with_the_panel():
    panel = gallery._not_compiled_panel("does not compile", "bad")
    rows = np.flatnonzero((panel.min(axis=-1) > 200).any(axis=1))
    assert rows.max() - rows.min() > 30


def _verdict_run(failure, share=None):
    verdict = {"compiled": True, "failure": failure, "worst_share_within": share}
    return {"passed_at": None if failure else 1, "first_reply": "x", "verdicts": [verdict]}


def test_a_mismatch_side_carries_the_judged_frames_share_within():
    assert gallery.model_side(_verdict_run("mismatch", 0.37))["share_within"] == 0.37


@pytest.mark.parametrize("run", [_verdict_run("compile"), _verdict_run(None, 0.99), _verdict_run("timeout")])
def test_other_outcomes_carry_no_share_within(run):
    assert "share_within" not in gallery.model_side(run)


def _heat(*errors):
    return gallery.heat_map(np.array(errors, np.int16))


def test_the_difference_map_is_black_up_to_the_pixel_tolerance_and_lit_above_it():
    assert not _heat(0, 4).any()
    assert _heat(5).any()


def test_the_difference_map_saturates_at_64():
    assert (_heat(64) == _heat(200)).all() and (_heat(64) == _heat(255)).all()


def test_the_difference_map_never_dims_as_the_error_grows():
    ramp = _heat(*range(256)).astype(int)
    assert (np.diff(ramp, axis=0) >= 0).all()
    assert (np.diff(ramp.sum(axis=1)) >= 0).all()


def test_the_difference_uses_the_worst_channel_not_the_mean():
    original = np.zeros((1, 1, 3), np.uint8)
    one_channel = np.array([[[60, 0, 0]]], np.uint8)
    spread = np.array([[[20, 20, 20]]], np.uint8)
    assert (gallery.diff_frame(original, one_channel) == gallery.heat_map(np.array([[60]]))).all()
    assert (gallery.diff_frame(original, spread) == gallery.heat_map(np.array([[20]]))).all()
    assert gallery.diff_frame(original, np.array([[[4, 4, 4]]], np.uint8)).sum() == 0


def _ported(offset):
    return [np.full((540, 960, 3), 200 + offset, np.uint8)] * gallery.CLIP_FRAMES


def test_the_difference_clip_holds_base_then_tuned_with_the_main_clips_geometry(monkeypatch, tmp_path):
    reference = _Result(_frames())
    pair = _Pair(reference, _Result(_frames()))
    ported = {"p1": _ported(0), "p2": _ported(30)}
    pair.godot = SimpleNamespace(render=lambda port, spec: _Result(ported[port]))
    entry = _entry(_side(True, port="p1"), _side(True, port="p2"))
    main, diff, _ = _render(monkeypatch, tmp_path, pair, entry)
    width, _ = gallery.PANEL
    assert diff.shape == (gallery.CLIP_FRAMES, 540, 2 * width + gallery.GAP, 3)
    assert not diff[:, :, :width].any()
    assert (diff[:, :, width + gallery.GAP :] == gallery.heat_map(np.array([[30]]))[0, 0]).all()
    assert (diff[:, :, width : width + gallery.GAP] == gallery.BACKGROUND).all()


def test_the_difference_clip_shows_the_not_compiled_panel_and_the_empty_panel(monkeypatch, tmp_path):
    entry = _entry(_side(False, compile_error="bad"), _side(True, port=None))
    _, diff, *_ = _render(monkeypatch, tmp_path, _Pair(_Result(_frames()), _Result(_frames())), entry)
    width, _ = gallery.PANEL
    assert (diff[0, :, :width].min(axis=-1) > 200).any()
    assert not (diff[0, :, :width] == gallery.EMPTY_PANEL).all(axis=-1).any()
    assert (diff[:, :, width + gallery.GAP :] == gallery.EMPTY_PANEL).all()


def test_a_tile_is_the_tuned_frames_halved_for_an_entry_that_passed_first_time(monkeypatch, tmp_path):
    frames = [np.indices((540, 960, 3)).sum(axis=0).astype(np.uint8)] * gallery.CLIP_FRAMES
    entry = _entry(_side(True), _side(True, passed=True))
    clips = _render(monkeypatch, tmp_path, _Pair(_Result(_frames()), _Result(frames)), entry)
    tile = clips[2]
    assert tile.shape == (gallery.CLIP_FRAMES, 270, 480, 3)
    blocks = frames[0].astype(float).reshape(270, 2, 480, 2, 3).mean(axis=(1, 3))
    assert (tile[0] == blocks.round().astype(np.uint8)).all()


def test_an_entry_whose_tuned_side_failed_has_no_tile(monkeypatch, tmp_path):
    entry = _entry(_side(True), _side(True, passed=False))
    clips = _render(monkeypatch, tmp_path, _Pair(_Result(_frames()), _Result(_frames())), entry)
    assert len(clips) == 2
    written = json.loads((tmp_path / "gallery.json").read_text())["entries"][0]
    assert "tile" not in written["media"] and "tile_bytes" not in written
    assert written["media"]["diff"] == {"webm": "media/x1.diff.webm", "mp4": "media/x1.diff.mp4"}
    assert written["diff_bytes"] == {"webm": 1, "mp4": 1}


def test_a_tile_has_its_paths_and_byte_counts_and_the_totals_are_separate(monkeypatch, tmp_path):
    entry = _entry(_side(True), _side(True))
    monkeypatch.setattr(gallery, "open_pair", lambda *a: _Pair(_Result(_frames()), _Result(_frames())))
    monkeypatch.setattr(
        gallery,
        "encode",
        lambda clip, stem, poster=True: {"webm": 2, "mp4": 3, "webp": 5} if poster else {"webm": 2, "mp4": 3},
    )
    totals = gallery.render({"entries": [entry]}, tmp_path)
    written = json.loads((tmp_path / "gallery.json").read_text())["entries"][0]
    assert written["media"]["tile"] == {"webm": "media/x1.tile.webm", "mp4": "media/x1.tile.mp4"}
    assert totals == {
        "entries": 1,
        "bytes": 10,
        "tile_bytes": 5,
        "diff_bytes": 5,
        "final_bytes": 0,
        "final_diff_bytes": 0,
    }


COMPARE = {"fresh": {"pass_at_1_on_converter_failures": {"n": 220, "first": 0.1091, "second": 0.0}}}


def _headline_sets(tmp_path, with_set4=True):
    def sets(model):
        group = {"fresh-s1": _set(600, model), "set2": _set(40, model), "set3": _split_set(model)}
        return group | ({"set4": _set(50, model)} if with_set4 else {})

    _summary(tmp_path / "b", sets(0.25))
    _summary(tmp_path / "t", sets(0.5))
    return [tmp_path / "b"], [tmp_path / "t"]


def test_the_headline_rows_are_the_writeups_cells_in_order(tmp_path):
    base_outs, tuned_outs = _headline_sets(tmp_path)
    rows = gallery.headline_rows(base_outs, tuned_outs, COMPARE)
    assert [r["label"] for r in rows] == [
        "Generated shaders, first attempt",
        "Generated shaders, within 3 attempts",
        "Converter failures, first attempt",
        "Set 2 (teacher-written), first attempt",
        "Set 2 (teacher-written), within 3 attempts",
        "Set 3 (real shaders, within the output budget), first attempt",
        "Set 3 (real shaders, within the output budget), within 3 attempts",
        "Set 4 (held out, new writer), first attempt",
        "Set 4 (held out, new writer), within 3 attempts",
    ]
    assert rows[2] == {
        "label": "Converter failures, first attempt",
        "base_pass": 24,
        "base_n": 220,
        "tuned_pass": 0,
        "tuned_n": 220,
    }
    assert rows[5] == {
        "label": rows[5]["label"],
        "base_pass": 1,
        "base_n": 4,
        "tuned_pass": 2,
        "tuned_n": 4,
    }


def test_a_gallery_rows_counts_equal_the_writeup_tables_cell(tmp_path):
    base_outs, tuned_outs = _headline_sets(tmp_path)
    base_sets, tuned_sets = facts.load_sets(base_outs), facts.load_sets(tuned_outs)
    table = facts.headline(base_sets, tuned_sets, "T")
    rows = {r["label"]: r for r in gallery.headline_rows(base_outs, tuned_outs, None)}
    for label, system, key in (
        ("Generated shaders, first attempt", "Base model, first attempt", "base"),
        ("Set 2 (teacher-written), first attempt", "T, first attempt", "tuned"),
    ):
        row = next(line for line in table.splitlines() if line.startswith(f"| {system} |"))
        cells = [c.strip() for c in row.strip("|").split("|")]
        cell = cells[1] if label == "Generated shaders, first attempt" else cells[3]
        n = rows[label][f"{key}_n"]
        assert cell.startswith(f"{100 * rows[label][f'{key}_pass'] / n:.1f}%")
    assert "Converter failures, first attempt" not in rows


def test_a_system_pair_with_no_set_4_has_no_set_4_row(tmp_path):
    rows = gallery.headline_rows(*_headline_sets(tmp_path, with_set4=False), None)
    assert not any(r["label"].startswith("Set 4") for r in rows)


def test_set_4_is_a_real_set_of_the_writeup():
    assert dict(facts.REAL_SETS)["set4"] == "Set 4 (held out, new writer)"


def test_select_carries_the_headline_and_render_passes_it_through(monkeypatch, tmp_path):
    _write_fixture(tmp_path)
    monkeypatch.setattr(gallery, "headline_rows", lambda *a: [{"label": "x"}])
    selection = _select(tmp_path)
    assert selection["headline"] == [{"label": "x"}]
    entry = _entry(_side(True), _side(True))
    monkeypatch.setattr(gallery, "open_pair", lambda *a: _Pair(_Result(_frames()), _Result(_frames())))
    monkeypatch.setattr(gallery, "encode", lambda clip, stem, poster=True: {"webm": 1, "mp4": 1})
    gallery.render({"entries": [entry], "headline": selection["headline"]}, tmp_path)
    assert json.loads((tmp_path / "gallery.json").read_text())["headline"] == [{"label": "x"}]


def test_both_video_encoders_carry_the_bitrate_ceiling(monkeypatch, tmp_path):
    commands = []

    def fake_ffmpeg(cmd, **kw):
        commands.append(cmd)
        Path(cmd[-1]).write_bytes(b"x")

    monkeypatch.setattr(gallery.subprocess, "run", fake_ffmpeg)
    gallery.encode(np.zeros((2, 4, 4, 3), np.uint8), tmp_path / "c", poster=False)
    vp9, x264 = commands
    assert vp9[vp9.index("-b:v") + 1] == "6M"
    assert x264[x264.index("-maxrate") : x264.index("-maxrate") + 4] == ["-maxrate", "6M", "-bufsize", "12M"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_the_real_encoders_accept_the_arguments(tmp_path):
    clip = np.random.default_rng(0).integers(0, 256, (4, 36, 64, 3), dtype=np.uint8)
    sizes = gallery.encode(clip, tmp_path / "c", poster=False)
    assert sizes["webm"] > 0 and sizes["mp4"] > 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_named_clip_gets_its_own_files_beside_the_main_clip(tmp_path):
    clip = np.random.default_rng(0).integers(0, 256, (4, 36, 64, 3), dtype=np.uint8)
    main = gallery.encode(clip, tmp_path / "e", poster=True)
    gallery.encode(clip[:2], tmp_path / "e.diff", poster=False)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["e.diff.mp4", "e.diff.webm", "e.mp4", "e.webm", "e.webp"]
    assert (tmp_path / "e.webm").stat().st_size == main["webm"]


def test_the_within_3_rows_are_the_writeups_within_3_cells_after_their_first_attempt_rows(tmp_path):
    base_outs, tuned_outs = _headline_sets(tmp_path)
    base_sets, tuned_sets = facts.load_sets(base_outs), facts.load_sets(tuned_outs)
    path = ("model", "pass_within", "3")
    cells = zip(
        facts.headline_cells(base_sets, path, tuned_sets),
        facts.headline_cells(tuned_sets, path, base_sets),
        strict=True,
    )
    expected = {
        (gallery.HEADLINE_FRESH_LABEL if b.label == "fresh" else b.title) + ", within 3 attempts": {
            "base_pass": b.passes,
            "base_n": b.n,
            "tuned_pass": t.passes,
            "tuned_n": t.n,
        }
        for b, t in cells
    }
    rows = gallery.headline_rows(base_outs, tuned_outs, COMPARE)
    labels = [r["label"] for r in rows]
    for label, counts in expected.items():
        at = labels.index(label)
        assert rows[at] == {"label": label} | counts
        assert rows[at - 1]["label"] == label.replace(", within 3 attempts", ", first attempt")


def _write_retry_run(out, tuned_passes_at):
    """One item: attempt 1 does not compile; attempt 2 is a distinct port that passes or not."""
    model = out / "set3" / "model"
    model.mkdir(parents=True)
    (out / "set3" / "items.jsonl").write_text(
        json.dumps({"id": "r0", "source": "s", "constructs": [], "uses_mouse": False}) + "\n"
    )
    bad = {"passed": False, "compiled": False, "failure": "compile", "compile_messages": ["bad name\nmore"]}
    verdicts = [bad] + ([{"passed": True, "compiled": True, "failure": None}] if tuned_passes_at == 2 else [bad, bad])
    (model / "runs.jsonl").write_text(
        json.dumps({"item_id": "r0", "passed_at": tuned_passes_at, "verdicts": verdicts}) + "\n"
    )
    for k in range(1, len(verdicts) + 1):
        (model / f"attempt{k}.jsonl").write_text(json.dumps({"id": "r0", "raw": f"```glsl\n// try {k}\n```"}) + "\n")


def test_a_side_that_recovered_on_attempt_2_carries_its_attempts_and_final_port(tmp_path):
    _write_retry_run(tmp_path, 2)
    side = gallery.model_side(gallery.load_runs(tmp_path, "set3")["r0"])
    assert side["attempts"] == [
        {"attempt": 1, "passed": False, "failure": "compile", "error_line": "bad name"},
        {"attempt": 2, "passed": True, "failure": None, "error_line": None},
    ]
    assert (
        side["final_attempt"] == 2 and side["port"].strip() == "// try 1" and side["final_port"].strip() == "// try 2"
    )


def test_a_side_that_never_passed_ends_on_its_last_attempt(tmp_path):
    _write_retry_run(tmp_path, None)
    side = gallery.model_side(gallery.load_runs(tmp_path, "set3")["r0"])
    assert len(side["attempts"]) == 3 and side["final_attempt"] == 3 and side["final_port"].strip() == "// try 3"


def _tiny(monkeypatch):
    monkeypatch.setattr(gallery, "PANEL", (8, 4))
    monkeypatch.setattr(gallery, "GAP", 2)
    monkeypatch.setattr(gallery, "CLIP_FRAMES", 2)


def _tiny_frames(value):
    return [np.full((4, 8, 3), value, np.uint8)] * 2


def test_a_final_clip_renders_each_sides_final_port_and_is_encoded_without_a_poster(monkeypatch, tmp_path):
    _tiny(monkeypatch)
    base = _side(True, port="b1") | {"final_attempt": 1}
    tuned = _side(False, port="t1", compile_error="bad name", passed=False) | {
        "final_attempt": 2,
        "final_port": "t2",
        "final_compiled": True,
        "attempts": [
            {"attempt": 1, "passed": False, "failure": "compile", "error_line": "bad name"},
            {"attempt": 2, "passed": True, "failure": None, "error_line": None},
        ],
    }
    ported = {"b1": _tiny_frames(60), "t2": _tiny_frames(120)}
    pair = _Pair(_Result(_tiny_frames(200)), None)
    pair.godot = SimpleNamespace(render=lambda port, spec: _Result(ported[port]))
    posters = []
    clips = []

    def encode(clip, stem, poster=True):
        clips.append((stem.name, clip))
        posters.append(poster)
        return {"webm": 1, "mp4": 1}

    monkeypatch.setattr(gallery, "open_pair", lambda *a: pair)
    monkeypatch.setattr(gallery, "encode", encode)
    totals = gallery.render({"entries": [_entry(base, tuned)]}, tmp_path)
    final = dict(clips)["x1.final"]
    assert posters[-1] is False and final.shape == (2, 4, 3 * 8 + 2 * 2, 3)
    assert (final[:, :, :8] == 200).all() and (final[:, :, 10:18] == 60).all() and (final[:, :, 20:] == 120).all()
    diff = dict(clips)["x1.final_diff"]
    assert diff.shape == (2, 4, 2 * 8 + 2, 3)
    assert (diff[:, :, :8] == gallery.heat_map(np.array([[140]]))[0, 0]).all()
    assert (diff[:, :, 10:] == gallery.heat_map(np.array([[80]]))[0, 0]).all()
    written = json.loads((tmp_path / "gallery.json").read_text())["entries"][0]
    assert written["media"]["final"] == {"webm": "media/x1.final.webm", "mp4": "media/x1.final.mp4"}
    assert written["media"]["final_diff"] == {"webm": "media/x1.final_diff.webm", "mp4": "media/x1.final_diff.mp4"}
    assert totals["final_bytes"] == 2 and totals["final_diff_bytes"] == 2


def test_an_entry_passed_first_time_on_both_sides_has_no_final_clip(monkeypatch, tmp_path):
    _tiny(monkeypatch)
    entry = _entry(_side(True), _side(True))
    pair = _Pair(_Result(_tiny_frames(200)), _Result(_tiny_frames(100)))
    monkeypatch.setattr(gallery, "open_pair", lambda *a: pair)
    names = []
    monkeypatch.setattr(
        gallery, "encode", lambda clip, stem, poster=True: names.append(stem.name) or {"webm": 1, "mp4": 1}
    )
    gallery.render({"entries": [entry]}, tmp_path)
    written = json.loads((tmp_path / "gallery.json").read_text())["entries"][0]
    assert not {"final", "final_diff"} & set(written["media"]) and "final_bytes" not in written
    assert not any(name.endswith(".final") for name in names)


def test_a_mismatch_attempt_says_how_much_of_the_frame_was_within_tolerance():
    verdict = {"failure": "mismatch", "compiled": True, "worst_share_within": 0.9312}
    run = {"passed_at": None, "first_reply": "x", "verdicts": [verdict]}
    assert gallery.model_side(run)["attempts"][0]["error_line"] == (
        "renders differently: 93.1% of pixels within tolerance"
    )


def _long_run(final_failure, attempts=10):
    """attempts-1 compile failures, then one last verdict with final_failure (None: it passed)."""
    bad = {"passed": False, "compiled": False, "failure": "compile", "compile_messages": ["bad name"]}
    last = (
        bad
        if final_failure == "compile"
        else {"passed": final_failure is None, "compiled": True, "failure": final_failure}
    )
    replies = {k: f"```glsl\n// try {k}\n```" for k in range(1, attempts + 1)}
    return {
        "item_id": "r0",
        "passed_at": attempts if final_failure is None else None,
        "verdicts": [bad] * (attempts - 1) + [last],
        "first_reply": replies[1],
        "replies": replies,
    }


def test_a_side_that_took_ten_attempts_lists_all_ten_and_ends_on_the_tenth():
    side = gallery.model_side(_long_run(None))
    assert [a["attempt"] for a in side["attempts"]] == list(range(1, 11))
    assert side["attempts"][9] == {"attempt": 10, "passed": True, "failure": None, "error_line": None}
    assert side["final_attempt"] == 10 and side["final_port"].strip() == "// try 10"


def test_a_side_that_never_compiled_in_ten_attempts_ends_on_a_compile_failure():
    side = gallery.model_side(_long_run("compile"))
    assert len(side["attempts"]) == 10 and side["final_attempt"] == 10 and side["final_compiled"] is False
    assert gallery._final_failure(side) == ("compile", "bad name")


def _extend_tuned_set3(tmp_path):
    """Leaves the tuned set 3 as `evalcmd extend` does: r2 compiles on attempt 5 and mismatches, r3 never compiles in
    10 attempts, r4 compiles on attempt 10 and mismatches."""
    bad = {"passed": False, "compiled": False, "failure": "compile", "compile_messages": ["compile error"]}
    mismatch = {"passed": False, "compiled": True, "failure": "mismatch", "worst_share_within": 0.5}
    verdicts = {"r2": [bad] * 4 + [mismatch], "r3": [bad] * 10, "r4": [bad] * 9 + [mismatch]}
    model = tmp_path / "tuned" / "set3" / "model"
    rows = [json.loads(line) for line in (model / "runs.jsonl").read_text().splitlines()]
    rows = [row | {"verdicts": verdicts.get(row["item_id"], row["verdicts"])} for row in rows]
    (model / "runs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    for attempt in range(2, 11):
        replies = [
            {"id": i, "raw": f"```glsl\n// try {attempt}\n```"} for i, v in verdicts.items() if len(v) >= attempt
        ]
        (model / f"attempt{attempt}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in replies))


def _file_fixer(tmp_path, side, label, outcomes):
    """Leaves `python -m postluminal.fixer` output for one side's set: id -> the attempt that compiled, or None."""
    fixer_dir = tmp_path / side / label / "fixer"
    fixer_dir.mkdir(parents=True)
    runs = [
        {"item_id": i, "fixed_by": FIXER_MODEL if at else None, "fixed_at": at, "compiled": at is not None}
        for i, at in outcomes.items()
    ]
    (fixer_dir / "runs.jsonl").write_text("".join(json.dumps(run) + "\n" for run in runs))
    for attempt in sorted({at for at in outcomes.values() if at}):
        rows = [{"id": i, "raw": f"```glsl\n// fixed {i}\n```"} for i, at in outcomes.items() if at == attempt]
        (fixer_dir / f"attempt{attempt}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_a_side_the_fixer_left_uncompiled_moves_its_entry_to_still_fails(tmp_path):
    _write_fixture(tmp_path, both_settings={"compile_attempts": 10})
    _extend_tuned_set3(tmp_path)
    assert _select(tmp_path)["still_fails"] == []
    _file_fixer(tmp_path, "tuned", "set3", {"r3": None})
    selection = _select(tmp_path)
    shown = {e["id"] for e in selection["entries"]}
    assert {"r2", "r4"} <= shown and "r3" not in shown
    expected = [{"id": "r3", "set": "set3", "side": "tuned", "attempts": 10, "error_line": "compile error"}]
    assert selection["still_fails"] == expected and selection["still_fails_count"] == 1


def test_a_fixed_side_shows_the_fixers_port_and_names_the_fixer_and_the_attempts_it_came_after(tmp_path):
    _write_fixture(tmp_path)
    broken = next(e for e in _select(tmp_path)["entries"] if e["kind"] == "fresh" and not e["base"]["final_compiled"])
    _file_fixer(tmp_path, "base", "fresh-s1", {broken["id"]: 2})
    entry = next(e for e in _select(tmp_path)["entries"] if e["id"] == broken["id"])
    assert entry["base"]["final_port"] == f"// fixed {broken['id']}\n"
    assert entry["base"]["final_compiled"] is True
    assert (entry["base"]["fixed_by"], entry["base"]["fixed_after"]) == (FIXER_MODEL, len(entry["base"]["attempts"]))
    assert "fixed_by" not in entry["tuned"]


def _split_off_set3(tmp_path, side, compile_attempts):
    """Moves a side's set 3 into its own directory `<side>_ext`, as a separately extended run, and returns both."""
    whole, ext = tmp_path / side, tmp_path / f"{side}_ext"
    ext.mkdir()
    shutil.move(whole / "set3", ext / "set3")
    summary = json.loads((whole / "summary.json").read_text())
    set3 = summary["sets"].pop("set3")
    (whole / "summary.json").write_text(json.dumps(summary))
    extra = {"compile_attempts": compile_attempts} if compile_attempts else {}
    (ext / "summary.json").write_text(json.dumps(summary | {"sets": {"set3": set3}} | extra))
    return [whole, ext]


def _select_mixed(tmp_path, base_attempts, tuned_attempts):
    _write_fixture(tmp_path)
    _extend_tuned_set3(tmp_path)
    _file_fixer(tmp_path, "tuned", "set3", {"r3": None})
    base = _split_off_set3(tmp_path, "base", base_attempts)
    tuned = _split_off_set3(tmp_path, "tuned", tuned_attempts)
    return gallery.select(base, tuned, {"base": "Base", "tuned": "Tuned"}, frame_of=_own_frame)


def test_extended_sets_beside_unextended_fresh_runs_select_and_move_only_the_extended_sets_failures(tmp_path):
    selection = _select_mixed(tmp_path, 10, 10)
    assert [f["id"] for f in selection["still_fails"]] == ["r3"]
    assert "f05" in {e["id"] for e in selection["entries"]}


def test_runs_that_disagree_on_a_sets_attempts_are_refused_naming_the_set(tmp_path):
    with pytest.raises(ValueError, match=r"set set3: .*10.*3"):
        _select_mixed(tmp_path, 10, None)


def test_extended_and_unextended_runs_that_differ_in_another_setting_are_refused(tmp_path):
    _write_fixture(tmp_path)
    _extend_tuned_set3(tmp_path)
    base, tuned = _split_off_set3(tmp_path, "base", 10), _split_off_set3(tmp_path, "tuned", 10)
    for extended in (base[1], tuned[1]):
        summary = json.loads((extended / "summary.json").read_text())
        (extended / "summary.json").write_text(json.dumps(summary | {"temperature": 0.7}))
    with pytest.raises(ValueError, match="temperature differs"):
        gallery.select(base, tuned, {"base": "Base", "tuned": "Tuned"}, frame_of=_own_frame)


def test_a_run_that_was_not_extended_moves_nothing_to_still_fails(tmp_path):
    selection = _fixture(tmp_path)
    assert selection["still_fails"] == [] and selection["still_fails_count"] == 0
    assert {"r2", "r3", "r4"} <= {e["id"] for e in selection["entries"]}


def _lookalikes(copies):
    """A frame source where each id in `copies` shows the frame of the id it maps to."""
    return lambda item: _own_frame({"id": copies.get(item["id"], item["id"])})


def _fresh_draw_order(count=30):
    return random.Random(gallery.SAMPLE_SEED).sample([f"f{k:02d}" for k in range(count)], count)


def test_a_fresh_candidate_that_looks_like_an_earlier_pick_is_skipped_and_the_next_is_taken(tmp_path):
    _write_fixture(tmp_path)
    order = _fresh_draw_order()
    selection = _select(tmp_path, _lookalikes({order[0]: "r0"}))
    fresh = [e["id"] for e in selection["entries"] if e["kind"] == "fresh"]
    assert order[0] not in fresh and len(fresh) == gallery.FRESH_SHOWN
    assert fresh == sorted(order[1 : gallery.FRESH_SHOWN + 1])
    assert selection["selection_note"] == "fresh items drawn with seed 0, skipping look-alikes of earlier picks"


def test_a_fresh_candidate_that_looks_like_an_earlier_fresh_pick_is_skipped(tmp_path):
    _write_fixture(tmp_path)
    order = _fresh_draw_order()
    fresh = [e["id"] for e in _select(tmp_path, _lookalikes({order[1]: order[0]}))["entries"] if e["kind"] == "fresh"]
    assert order[0] in fresh and order[1] not in fresh


def test_set_3_is_never_thinned_and_its_look_alike_pairs_are_listed(tmp_path):
    _write_fixture(tmp_path)
    selection = _select(tmp_path, _lookalikes({"r1": "r0"}))
    assert sorted(e["id"] for e in selection["entries"] if e["kind"] == "real") == [f"r{k}" for k in range(5)]
    assert selection["set3_lookalike_pairs"] == [{"a": "r0", "b": "r1", "correlation": 1.0}]
    assert _select(tmp_path)["set3_lookalike_pairs"] == []


def test_an_exemplar_that_looks_like_an_earlier_pick_is_skipped(tmp_path):
    failing = {"passed_at": None, "verdicts": [{"compiled": False, "failure": "compile"}]}
    tuned = {"a": failing, "b": failing}
    items = {i: {"id": i, "constructs": ["mod"]} for i in ("a", "b", "p")}
    picked = gallery.PickedFrames(_lookalikes({"a": "p"}))
    picked.add(items["p"])
    assert gallery.exemplars(tuned, items, set(), picked) == {"mod": "b"}


def test_the_look_alike_threshold_is_strict(monkeypatch):
    picked = gallery.PickedFrames(_own_frame)
    picked.add({"id": "p"})
    for value, expected in ((gallery.LOOKALIKE_CORRELATION, []), (gallery.LOOKALIKE_CORRELATION + 1e-6, ["p"])):
        monkeypatch.setattr(gallery, "correlation", lambda a, b, value=value: value)
        assert [id_ for id_, _ in picked.matches({"id": "q"})] == expected


def test_the_signature_is_a_zero_mean_unit_variance_grey_thumbnail():
    frame = np.random.default_rng(1).integers(0, 256, (540, 960, 3), dtype=np.uint8)
    signature = gallery.signature(frame)
    assert signature.shape == (18, 32)
    assert abs(signature.mean()) < 1e-9 and abs(signature.std() - 1) < 1e-9
    assert gallery.correlation(signature, signature) == pytest.approx(1.0)
    assert gallery.correlation(signature, -signature) == pytest.approx(-1.0)


def test_a_flat_frame_correlates_with_nothing():
    flat = gallery.signature(np.full((18, 32, 3), 90, np.uint8))
    assert gallery.correlation(flat, gallery.signature(_own_frame({"id": "x"}))) == 0.0


def _writing_encode(calls):
    """An encoder that writes each file with a number that grows per call, so a rewritten file differs."""
    written = itertools.count()

    def encode(clip, stem, poster=True):
        calls.append(stem.name)
        paths = {s: stem.parent / f"{stem.name}.{s}" for s in ("webm", "mp4", *(["webp"] if poster else []))}
        for path in paths.values():
            path.write_text(f"{path.name}#{next(written)}")
        return {suffix: path.stat().st_size for suffix, path in paths.items()}

    return encode


def _two_entry_selection():
    return {
        "entries": [_entry(_side(True), _side(True), "a"), _entry(_side(True), _side(True), "b")],
        "headline": [],
        "still_fails": [],
        "still_fails_count": 0,
    }


def _media_bytes(out, item_id):
    return {p.name: p.read_bytes() for p in sorted((out / "media").glob(f"{item_id}.*"))}


@pytest.fixture
def rendered_pair(monkeypatch, tmp_path):
    """Entries a and b rendered into tmp_path with a fake renderer; yields the list of encode calls made after that."""
    calls = []
    _tiny(monkeypatch)
    monkeypatch.setattr(gallery, "open_pair", lambda *a: _Pair(_Result(_tiny_frames(200)), _Result(_tiny_frames(100))))
    monkeypatch.setattr(gallery, "encode", _writing_encode(calls))
    gallery.render(_two_entry_selection(), tmp_path)
    calls.clear()
    return calls


def test_render_only_rerenders_the_named_entries_and_leaves_the_others_untouched(rendered_pair, tmp_path):
    kept_record = json.loads((tmp_path / "gallery.json").read_text())["entries"][1]
    kept_media, old_a = _media_bytes(tmp_path, "b"), _media_bytes(tmp_path, "a")
    selection = _two_entry_selection()
    selection["entries"][0]["tuned"] = _side(True, port="new port")
    totals = gallery.render(selection, tmp_path, only={"a"})
    after = json.loads((tmp_path / "gallery.json").read_text())
    assert [e["id"] for e in after["entries"]] == ["a", "b"]
    assert after["entries"][1] == kept_record and _media_bytes(tmp_path, "b") == kept_media
    assert _media_bytes(tmp_path, "a") != old_a
    assert {name.split(".")[0] for name in rendered_pair} == {"a"}
    assert totals["entries"] == 2 and totals["bytes"] > 0


def test_render_only_into_an_empty_directory_takes_the_other_records_from_the_named_gallery(rendered_pair, tmp_path):
    kept_record = json.loads((tmp_path / "gallery.json").read_text())["entries"][1]
    out = tmp_path / "fresh"
    gallery.render(_two_entry_selection(), out, only={"a"}, records=tmp_path / "gallery.json")
    after = json.loads((out / "gallery.json").read_text())
    assert after["entries"][1] == kept_record
    assert {p.name.split(".")[0] for p in (out / "media").iterdir()} == {"a"}


def test_render_only_drops_an_entry_the_selection_moved_to_still_fails(rendered_pair, tmp_path):
    selection = _two_entry_selection()
    selection["entries"].pop()
    selection["still_fails"] = [{"id": "b", "set": "set3", "attempts": 10, "error_line": "bad"}]
    gallery.render(selection, tmp_path, only={"a"})
    written = json.loads((tmp_path / "gallery.json").read_text())
    assert [e["id"] for e in written["entries"]] == ["a"] and written["still_fails"][0]["id"] == "b"


def test_render_only_refuses_an_id_the_selection_lacks_and_an_entry_the_gallery_lacks(rendered_pair, tmp_path):
    with pytest.raises(ValueError, match="not in the selection: z"):
        gallery.render(_two_entry_selection(), tmp_path, only={"z"})
    selection = _two_entry_selection()
    selection["entries"].append(_entry(_side(True), _side(True), "c"))
    with pytest.raises(ValueError, match="no record in the existing gallery.json: c"):
        gallery.render(selection, tmp_path, only={"a"})
    assert rendered_pair == []


def test_changed_entries_names_entries_whose_side_differs_or_that_are_new():
    old = {"entries": [_entry(_side(True), _side(True), "a"), _entry(_side(True), _side(True), "b")]}
    new = {
        "entries": [
            _entry(_side(True), _side(True, port="other"), "a"),
            _entry(_side(True), _side(True), "b"),
            _entry(_side(True), _side(True), "c"),
        ]
    }
    assert gallery.changed_entries(old, new) == ["a", "c"]


def test_only_needs_into_and_into_excludes_out(tmp_path):
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps(_two_entry_selection()))
    with pytest.raises(SystemExit):
        gallery.main(["render", "--selection", str(selection), "--out", str(tmp_path / "o"), "--only", "a"])
    with pytest.raises(SystemExit):
        gallery.main(["render", "--selection", str(selection), "--out", str(tmp_path), "--into", str(tmp_path)])


def _extended_headline_sets(tmp_path, base_carries=True):
    def sets(model, compiled10):
        return {
            "fresh-s1": _set(600, model, compiled10=compiled10),
            "set2": _set(40, model, compiled10=compiled10),
            "set3": _split_set(model),
        }

    _summary(tmp_path / "b", sets(0.25, 0.5 if base_carries else None))
    _summary(tmp_path / "t", sets(0.5, 0.9))
    return [tmp_path / "b"], [tmp_path / "t"]


def test_the_headline_gains_compiles_within_10_rows_only_when_both_runs_carry_them(tmp_path):
    rows = gallery.headline_rows(*_extended_headline_sets(tmp_path), None)
    labels = [r["label"] for r in rows]
    for set_label in ("Generated shaders", "Set 2 (teacher-written)"):
        at = labels.index(f"{set_label}, within 3 attempts")
        assert labels[at + 1 : at + 3] == [
            f"{set_label}, within 10 attempts",
            f"{set_label}, compiles within 10 attempts",
        ]
    assert not any(label.startswith("Set 3") and "compiles within" in label for label in labels)
    assert rows[labels.index("Generated shaders, compiles within 10 attempts")] == {
        "label": "Generated shaders, compiles within 10 attempts",
        "base_pass": 300,
        "base_n": 600,
        "tuned_pass": 540,
        "tuned_n": 600,
    }


def test_the_headline_skips_the_10_attempt_row_of_a_set_that_was_not_extended(tmp_path):
    base_outs, tuned_outs = _extended_headline_sets(tmp_path)
    for out in (tmp_path / "b", tmp_path / "t"):
        summary = json.loads((out / "summary.json").read_text())
        del summary["sets"]["fresh-s1"]["model"]["compiled_within"]
        (out / "summary.json").write_text(json.dumps(summary))
    labels = [r["label"] for r in gallery.headline_rows(base_outs, tuned_outs, None)]
    assert "Set 2 (teacher-written), compiles within 10 attempts" in labels
    assert "Generated shaders, compiles within 10 attempts" not in labels


def test_the_headline_has_no_10_attempt_row_when_a_run_does_not_carry_it(tmp_path):
    rows = gallery.headline_rows(*_extended_headline_sets(tmp_path, base_carries=False), None)
    assert not any("10 attempts" in r["label"] for r in rows)


def test_the_gallery_and_writeup_headlines_show_the_same_10_attempt_numbers(tmp_path):
    base_outs, tuned_outs = _extended_headline_sets(tmp_path)
    table = facts.headline(facts.load_sets(base_outs), facts.load_sets(tuned_outs), "T")
    rows = {r["label"]: r for r in gallery.headline_rows(base_outs, tuned_outs, None)}
    line = next(line for line in table.splitlines() if line.startswith("| T, compiles within 10 attempts |"))
    cells = [c.strip() for c in line.strip("|").split("|")]
    for cell, label in (
        (cells[1], "Generated shaders, compiles within 10 attempts"),
        (cells[3], "Set 2 (teacher-written), compiles within 10 attempts"),
    ):
        assert cell.startswith(f"{100 * rows[label]['tuned_pass'] / rows[label]['tuned_n']:.1f}%")
