import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from postluminal.feedback import format_feedback
from postluminal.godot_renderer import SPATIAL_SCENE, GodotRenderer, _ServerLog, parse_compile_errors
from postluminal.render_spec import render_spec_for

FIXTURES = Path(__file__).parent / "fixtures"
PROJECT = Path(__file__).parents[1] / "godot"
RESULTS = Path(__file__).parents[1] / "results"

FLAT = "shader_type canvas_item;\nvoid fragment() {\n    COLOR = vec4(0.25, 0.5, 0.75, 1.0);\n}\n"
ORIGIN = "shader_type canvas_item;\nvoid fragment() {\n    COLOR = FRAGCOORD.y < 1.0 ? vec4(1.0, 0.0, 0.0, 1.0) : vec4(0.0, 0.0, 0.0, 1.0);\n}\n"
CLOCK = "shader_type canvas_item;\nvoid fragment() {\n    COLOR = vec4(fract(TIME), 0.0, 0.0, 1.0);\n}\n"
BROKEN = "shader_type canvas_item;\nvoid fragment() {\n    COLOR = vec4(nope, 1.0);\n}\n"
WARNING = (
    "shader_type canvas_item;\nvoid fragment() {\n    float unused = 1.0;\n    COLOR = vec4(0.5, 0.5, 0.5, 1.0);\n}\n"
)
ENDLESS = (
    "shader_type canvas_item;\nvoid fragment() {\n    float x = 0.0;\n"
    "    for (int i = 0; i < 2000000000; i++) { x += sin(float(i) + TIME); }\n"
    "    COLOR = vec4(x, 0.0, 0.0, 1.0);\n}\n"
)


PORTING_SERVER_SHA256 = {
    "render_server.gd": "9e4d1c9c1caeabde94e18006108d86cf1c666d96a026321891975a4de663415a",
    "render_server.tscn": "30a1366793d918e23ea85573654249d65fc4ea6cbde674c463c80f950a3a958c",
    "project.godot": "b186aba383759bc2d915ad65c0c3d4dd2a1500c5cec5e9721f8901b8b94af1bc",
}


def test_porting_server_files_are_unchanged():
    for name, digest in PORTING_SERVER_SHA256.items():
        assert hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() == digest, name


@pytest.mark.render
def test_a_scene_is_passed_last_on_the_godot_command_line(tmp_path, monkeypatch):
    seen, real_popen = [], subprocess.Popen

    def popen(argv, *args, **kwargs):
        seen.append(list(argv))
        return real_popen(["/nonexistent/godot"] if argv[0] == "godot" else argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises(FileNotFoundError):
        GodotRenderer(PROJECT, tmp_path, scene=SPATIAL_SCENE)
    assert next(a for a in seen if a[0] == "godot")[-1] == SPATIAL_SCENE


def test_parse_fixture_error():
    errors = parse_compile_errors((FIXTURES / "godot_shader_error.txt").read_text())
    assert len(errors) >= 1 and errors[0].line == 3 and "nope" in errors[0].message


def test_parse_fixture_warning_is_not_an_error():
    assert parse_compile_errors((FIXTURES / "godot_shader_warning.txt").read_text()) == []


def test_location_is_read_only_from_the_null_location_line():
    log = "SHADER ERROR: bad\n   at: set_code (drivers/gles3/material_storage.cpp:2695)\n          at: (null) (:7)\n"
    assert parse_compile_errors(log)[0].line == 7
    assert (
        parse_compile_errors("SHADER ERROR: bad\n   at: set_code (drivers/gles3/material_storage.cpp:2695)\n")[0].line
        is None
    )


def test_harness_uniform_is_reported_as_time():
    log = "SHADER ERROR: Redefinition of 'postluminal_time'.\n          at: (null) (:2)\n"
    [error] = parse_compile_errors(log)
    assert "'TIME'" in error.message and "postluminal_time" not in error.message


def test_the_server_log_reads_the_gl_renderer_before_ready():
    log = _ServerLog(
        iter(["Godot Engine v4.7.2\n", "PL_RENDERER llvmpipe (LLVM 19.1.1, 256 bits)\n", "PL_READY 4242\n"])
    )
    assert log.ready.wait(5) and (log.port, log.renderer) == (4242, "llvmpipe (LLVM 19.1.1, 256 bits)")


@pytest.fixture(scope="module")
def renderer(tmp_path_factory):
    with GodotRenderer(PROJECT, tmp_path_factory.mktemp("godot"), timeout_s=10.0) as r:
        yield r


@pytest.mark.render
def test_flat_colour_has_no_conversion(renderer):
    result = renderer.render(FLAT, render_spec_for(1, False))
    assert result.compile_errors == [] and not result.timed_out
    assert np.abs(result.frames[0].astype(int) - np.array([64, 128, 191])).max() <= 1


@pytest.mark.render
def test_origin_probe_records_the_result(renderer):
    frame = renderer.render(ORIGIN, render_spec_for(1, False)).frames[0]
    red_row = (
        "top" if tuple(frame[0, 0]) == (255, 0, 0) else "bottom" if tuple(frame[-1, 0]) == (255, 0, 0) else "neither"
    )
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "godot_origin.json").write_text(json.dumps({"fragcoord_y_below_1_is": red_row}, indent=2) + "\n")
    assert red_row in ("top", "bottom")


@pytest.mark.render
def test_time_is_pinned(renderer):
    spec = render_spec_for(4, False)
    result = renderer.render(CLOCK, spec)
    for frame, key in zip(result.frames, spec.frame_keys(), strict=False):
        expected = round((key.t % 1.0) * 255)
        assert abs(int(frame[0, 0, 0]) - expected) <= 1


@pytest.mark.render
def test_compile_error_is_reported(renderer):
    result = renderer.render(BROKEN, render_spec_for(1, False))
    assert result.frames is None and result.compile_errors and result.compile_errors[0].line == 3


@pytest.mark.render
def test_warning_is_not_a_failure(renderer):
    result = renderer.render(WARNING, render_spec_for(1, False))
    assert result.compile_errors == [] and result.frames is not None


@pytest.mark.render
def test_render_mode_line_compiles(renderer):
    src = FLAT.replace("\n", "\nrender_mode unshaded;\n", 1)
    result = renderer.render(src, render_spec_for(1, False))
    assert result.compile_errors == [] and result.frames is not None


@pytest.mark.render
def test_port_declaring_time_gets_feedback_naming_time(renderer):
    port = CLOCK.replace("\n", "\nuniform float TIME;\n", 1)
    result = renderer.render(port, render_spec_for(1, False))
    assert result.compile_errors[0].line == 2 and "TIME" in result.compile_errors[0].message
    text = format_feedback(port, result.compile_errors, None, [], [], None)
    assert "TIME" in text and "uniform float TIME;" in text and "postluminal_time" not in text


@pytest.mark.render
def test_endless_shader_times_out_and_renderer_recovers(renderer):
    spec = render_spec_for(1, False)
    assert renderer.render(ENDLESS, spec).timed_out
    assert renderer.render(FLAT, spec).compile_errors == []


@pytest.mark.render
def test_port_without_shader_type_is_refused_at_line_one(renderer):
    result = renderer.render("void fragment() {\n    COLOR = vec4(1.0);\n}\n", render_spec_for(1, False))
    assert result.frames is None and not result.timed_out
    assert [e.line for e in result.compile_errors] == [1] and "shader_type" in result.compile_errors[0].message


@pytest.mark.render
def test_shader_type_without_semicolon_gets_godots_own_error(renderer):
    result = renderer.render(
        "shader_type canvas_item\nvoid fragment() {\n    COLOR = vec4(1.0);\n}\n", render_spec_for(1, False)
    )
    assert result.frames is None and [e.line for e in result.compile_errors] == [1]
    assert "Expected a ';'" in result.compile_errors[0].message


@pytest.mark.render
def test_port_naming_the_harness_uniform_is_refused_without_a_render(renderer):
    result = renderer.render(CLOCK.replace("fract(TIME)", "fract(postluminal_time)"), render_spec_for(1, False))
    assert result.frames is None
    assert [(e.line, e.message) for e in result.compile_errors] == [(3, "'postluminal_time' is a reserved name")]


@pytest.mark.render
def test_port_with_another_shader_type_is_refused(renderer):
    result = renderer.render(FLAT.replace("canvas_item", "spatial"), render_spec_for(1, False))
    assert [(e.line, e.message) for e in result.compile_errors] == [(1, "shader_type must be canvas_item")]


@pytest.mark.render
def test_shader_type_in_a_header_comment_still_pins_time(renderer):
    spec = render_spec_for(4, False)
    result = renderer.render("// shader_type canvas_item; port of foo\n" + CLOCK, spec)
    assert result.compile_errors == []
    for frame, key in zip(result.frames, spec.frame_keys(), strict=False):
        assert abs(int(frame[0, 0, 0]) - round((key.t % 1.0) * 255)) <= 1


def _cpu_ticks(pid: int) -> int:
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[11]) + int(fields[12])


@pytest.mark.render
def test_dead_server_between_requests_is_restarted(tmp_path):
    spec = render_spec_for(1, False)
    with GodotRenderer(PROJECT, tmp_path, timeout_s=10.0) as r:
        assert r.render(FLAT, spec).frames is not None
        r._proc.kill()
        r._proc.wait()
        second = r.render(FLAT, spec)
        assert not second.timed_out and second.frames is not None


def _spy_on_processes(monkeypatch, replace=None):
    """Records every process the renderer starts; `replace` maps a program name to the argv to run instead."""
    started = []
    real_popen = subprocess.Popen

    def popen(argv, *args, **kwargs):
        if replace and argv[0] in replace:
            argv = replace[argv[0]]
        proc = real_popen(argv, *args, **kwargs)
        started.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", popen)
    return started


def test_a_display_that_never_announces_is_killed_and_named_in_the_error(tmp_path, monkeypatch):
    monkeypatch.setattr("postluminal.godot_renderer.READY_TIMEOUT_S", 0.3)
    started = _spy_on_processes(monkeypatch, replace={"Xvfb": ["sleep", "30"]})
    with pytest.raises(RuntimeError, match=r"Xvfb did not announce a display in 0\.3 s"):
        GodotRenderer(PROJECT, tmp_path)
    assert [proc.poll() is not None for proc in started] == [True]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.render
def test_a_failed_godot_launch_leaves_no_xvfb_behind(tmp_path, monkeypatch):
    started = _spy_on_processes(monkeypatch, replace={"godot": ["/nonexistent/godot"]})
    with pytest.raises(FileNotFoundError):
        GodotRenderer(PROJECT, tmp_path)
    assert len(started) == 1 and started[0].poll() is not None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.render
def test_close_lets_xvfb_remove_its_socket(tmp_path):
    with GodotRenderer(PROJECT, tmp_path, timeout_s=10.0) as r:
        # -displayfd Xvfb writes no /tmp/.X<n>-lock here; its socket is what a SIGKILLed one leaves behind.
        socket_path = Path(f"/tmp/.X11-unix/X{r._display_number}")
        assert socket_path.exists()
    assert not socket_path.exists()


@pytest.mark.render
def test_renderers_on_one_work_dir_keep_their_frames_apart(tmp_path):
    red = FLAT.replace("vec4(0.25, 0.5, 0.75, 1.0)", "vec4(1.0, 0.0, 0.0, 1.0)")
    green = FLAT.replace("vec4(0.25, 0.5, 0.75, 1.0)", "vec4(0.0, 1.0, 0.0, 1.0)")
    spec = render_spec_for(1, False)
    results = {}
    with GodotRenderer(PROJECT, tmp_path) as a, GodotRenderer(PROJECT, tmp_path) as b:
        assert a._frame_dir != b._frame_dir
        for _ in range(3):
            threads = [
                threading.Thread(target=lambda n, r, s: results.__setitem__(n, r.render(s, spec)), args=args)
                for args in (("a", a, red), ("b", b, green))
            ]
            [t.start() for t in threads]
            [t.join() for t in threads]
            assert all(tuple(f[0, 0]) == (255, 0, 0) for f in results["a"].frames)
            assert all(tuple(f[0, 0]) == (0, 255, 0) for f in results["b"].frames)
        assert list(a._frame_dir.iterdir()) == [] and list(b._frame_dir.iterdir()) == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.render
def test_no_frame_files_remain_after_a_failed_or_timed_out_render(tmp_path):
    spec = render_spec_for(1, False)
    with GodotRenderer(PROJECT, tmp_path, timeout_s=5.0) as r:
        r.render(BROKEN, spec)
        r.render(ENDLESS, spec)
        assert list(r._frame_dir.iterdir()) == []


@pytest.mark.render
def test_alpha_composites_on_black(renderer):
    half_red = FLAT.replace("vec4(0.25, 0.5, 0.75, 1.0)", "vec4(1.0, 0.0, 0.0, 0.5)")
    pixel = renderer.render(half_red, render_spec_for(1, False)).frames[0][0, 0]
    assert abs(int(pixel[0]) - 128) <= 1 and pixel[1] == 0 and pixel[2] == 0


@pytest.mark.render
def test_idle_server_does_not_redraw(tmp_path):
    with GodotRenderer(PROJECT, tmp_path) as r:
        assert r.render(FLAT, render_spec_for(1, False)).frames is not None
        time.sleep(1)
        before, start = _cpu_ticks(r._proc.pid), time.time()
        time.sleep(4)
        busy = (_cpu_ticks(r._proc.pid) - before) / os.sysconf("SC_CLK_TCK") / (time.time() - start)
        assert busy < 0.35


@pytest.mark.render
def test_server_exits_when_its_client_disconnects(tmp_path):
    r = GodotRenderer(PROJECT, tmp_path)
    try:
        r._reader.close()
        r._sock.close()
        assert r._proc.wait(timeout=10) == 0
        assert r._xvfb.wait(timeout=10) is not None
    finally:
        r._kill()


@pytest.mark.render
def test_the_server_runs_on_llvmpipe_at_256_bits(renderer):
    assert "llvmpipe" in renderer.gl_renderer and renderer.gl_renderer.endswith(", 256 bits)")


@pytest.mark.render
def test_the_server_pins_256_bits_over_the_callers_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("LP_NATIVE_VECTOR_WIDTH", "128")
    r = GodotRenderer(PROJECT, tmp_path)
    try:
        assert r.gl_renderer.endswith(", 256 bits)")
    finally:
        r.close()
