import numpy as np
import pytest

from postluminal.reference import ReferenceRenderer
from postluminal.render_spec import render_spec_for

pytestmark = pytest.mark.render

FLAT = "void mainImage(out vec4 fragColor, in vec2 fragCoord) { fragColor = vec4(0.25, 0.5, 0.75, 1.0); }"
BOTTOM_ROW_RED = (
    "void mainImage(out vec4 fragColor, in vec2 fragCoord) {\n"
    "    fragColor = fragCoord.y < 1.0 ? vec4(1.0, 0.0, 0.0, 1.0) : vec4(0.0, 0.0, 0.0, 1.0);\n"
    "}\n"
)
BROKEN = "void mainImage(out vec4 fragColor, in vec2 fragCoord) {\n    fragColor = vec4(nope, 1.0);\n}\n"
ENDLESS = (
    "void mainImage(out vec4 fragColor, in vec2 fragCoord) {\n"
    "    float x = 0.0;\n"
    "    for (int i = 0; i < 2000000000; i++) { x += sin(float(i) + iTime); }\n"
    "    fragColor = vec4(x);\n"
    "}\n"
)


@pytest.fixture(scope="module")
def renderer():
    with ReferenceRenderer(timeout_s=5.0) as r:
        yield r


def test_flat_colour_is_exact(renderer):
    spec = render_spec_for(1, False)
    result = renderer.render(FLAT, spec)
    assert result.error is None and len(result.frames) == len(spec.frame_keys())
    # 0.5 * 255 = 127.5 may round either way; a colour conversion would be off by far more than 1.
    assert np.abs(result.frames[0].astype(int) - np.array([64, 128, 191])).max() <= 1


def test_frames_are_top_down(renderer):
    frame = renderer.render(BOTTOM_ROW_RED, render_spec_for(1, False)).frames[0]
    assert tuple(frame[-1, 0]) == (255, 0, 0) and tuple(frame[0, 0]) == (0, 0, 0)


def test_compile_error_reports_the_user_line(renderer):
    result = renderer.render(BROKEN, render_spec_for(1, False))
    assert result.frames is None and result.error_line == 2


def test_endless_shader_times_out_and_renderer_recovers(renderer):
    spec = render_spec_for(1, False)
    assert renderer.render(ENDLESS, spec).timed_out
    assert renderer.render(FLAT, spec).error is None


def test_renderer_recovers_when_the_worker_dies(renderer):
    spec = render_spec_for(1, False)
    renderer._proc.kill()
    renderer._proc.join()
    assert renderer.render(FLAT, spec).error == "reference worker died"
    assert renderer.render(FLAT, spec).error is None


def test_the_worker_runs_on_llvmpipe_at_256_bits(renderer):
    assert "llvmpipe" in renderer.gl_renderer and renderer.gl_renderer.endswith(", 256 bits)")


def test_the_worker_pins_256_bits_over_the_callers_environment(monkeypatch):
    monkeypatch.setenv("LP_NATIVE_VECTOR_WIDTH", "128")
    with ReferenceRenderer(timeout_s=5.0) as r:
        assert r.gl_renderer.endswith(", 256 bits)")
