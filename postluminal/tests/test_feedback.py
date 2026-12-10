import numpy as np
import pytest

from postluminal.feedback import CompileError, _ceil_2dp, compile_text, format_feedback
from postluminal.render_spec import render_spec_for
from postluminal.score import port_verdict

SRC = "shader_type canvas_item;\nvoid fragment() {\n    COLOR = vec4(foo, 1.0);\n}\n"


def test_compile_error_text():
    text = format_feedback(
        SRC, [CompileError(3, "Unknown identifier in expression: 'foo'.", None)], None, [], [], None
    )
    assert text == ("compile: error at line 3: Unknown identifier in expression: 'foo'.\n  > COLOR = vec4(foo, 1.0);")


def test_compile_text_is_public_and_format_feedback_is_unchanged():
    errors = [CompileError(2, "Expected a ';'.", None)]
    assert compile_text("a\nb c\n", errors) == "compile: error at line 2: Expected a ';'.\n  > b c"


def test_mismatch_text_lists_at_most_three_frames():
    keys = render_spec_for(5, False).frame_keys()
    ref = [np.full((k.height, k.width, 3), 120, np.uint8) for k in keys]
    port = [np.full((k.height, k.width, 3), 60, np.uint8) for k in keys]
    verdict = port_verdict(ref, port, compiled=True)
    text = format_feedback(SRC, [], verdict, keys, ref, port)
    lines = text.splitlines()
    assert lines[0] == f"frame 1 (320x180, t={keys[0].t:.2f}): 100.00% of pixels off, mean diff 60.00/255"
    assert lines[1].startswith("  worst regions (4x4 grid, row-col, 1-1 is top left): ")
    assert lines[2] == "  colour: darker; motion: ok"
    assert sum(line.startswith("frame ") for line in lines) == 3


def test_pass_text():
    keys = render_spec_for(5, False).frame_keys()
    frames = [np.full((k.height, k.width, 3), 120, np.uint8) for k in keys]
    assert format_feedback(SRC, [], port_verdict(frames, frames, True), keys, frames, frames) == "pass"


def test_timeout_is_one_line_with_the_renderer_timeout():
    text = format_feedback(SRC, [], None, [], [], None, timed_out=True, timeout_s=20.0)
    assert text == "render: no image within 20 s; a loop may never end, or the shader crashed the renderer"
    assert "12 s" in format_feedback(SRC, [], None, [], [], None, timed_out=True, timeout_s=12.0)


def test_a_timeout_without_its_duration_is_refused():
    with pytest.raises(ValueError, match="timeout_s"):
        format_feedback(SRC, [], None, [], [], None, timed_out=True)


def test_quoted_line_survives_a_form_feed_on_an_earlier_line():
    src = "shader_type canvas_item;\nfloat a = 1.0;\x0c\nCOLOR = nope;\n"
    text = format_feedback(src, [CompileError(3, "bad", None)], None, [], [], None)
    assert text.splitlines()[1] == "  > COLOR = nope;"


def test_mouse_frames_carry_the_mouse_position():
    keys = render_spec_for(5, True).frame_keys()
    ref = [np.full((k.height, k.width, 3), 120, np.uint8) for k in keys]
    port = [np.full((k.height, k.width, 3), 60, np.uint8) for k in keys]
    first = format_feedback(SRC, [], port_verdict(ref, port, True), keys, ref, port).splitlines()[0]
    x, y = keys[0].mouse[:2]
    assert f", mouse {x:.0f},{y:.0f}): " in first


def test_frames_without_a_mouse_have_no_mouse_text():
    keys = render_spec_for(5, False).frame_keys()
    ref = [np.full((k.height, k.width, 3), 120, np.uint8) for k in keys]
    port = [np.full((k.height, k.width, 3), 60, np.uint8) for k in keys]
    assert "mouse" not in format_feedback(SRC, [], port_verdict(ref, port, True), keys, ref, port)


def test_off_share_rounds_up_so_a_failing_frame_never_prints_at_the_threshold():
    keys = render_spec_for(5, False).frame_keys()
    ref = [np.full((k.height, k.width, 3), 120, np.uint8) for k in keys]
    port = [r.copy() for r in ref]
    for p in port:
        p.reshape(-1, 3)[:289] = 0  # 289 of 57,600 pixels off: share 0.0050174
    first = format_feedback(SRC, [], port_verdict(ref, port, True), keys, ref, port).splitlines()[0]
    assert "0.51% of pixels off" in first


def test_mean_difference_rounds_up():
    assert f"{_ceil_2dp(1.004):.2f}" == "1.01"


def test_mean_difference_exactly_at_two_decimals_is_not_pushed_up():
    assert f"{_ceil_2dp(1.01):.2f}" == "1.01"


def test_off_share_exactly_at_two_decimals_is_not_pushed_up():
    assert f"{_ceil_2dp((1 - 0.994) * 100):.2f}%" == "0.60%"


def test_reported_frames_alternate_between_sizes():
    keys = render_spec_for(5, False).frame_keys()
    ref = [np.full((k.height, k.width, 3), 120, np.uint8) for k in keys]
    port = [np.full((k.height, k.width, 3), 60, np.uint8) for k in keys]
    lines = format_feedback(SRC, [], port_verdict(ref, port, True), keys, ref, port).splitlines()
    sizes = [line.split("(")[1].split(",")[0] for line in lines if line.startswith("frame ")]
    assert sizes == ["320x180", "320x180", "192x192"] and [
        line.split()[1] for line in lines if line.startswith("frame ")
    ] == ["1", "2", "4"]
