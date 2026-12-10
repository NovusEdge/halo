from pathlib import Path

import numpy as np
import pytest
from test_contract import FEATURE_EXAMPLES

from postluminal import PROJECT_DIR
from postluminal.contract import SPATIAL_REFUSED
from postluminal.create import render_mask, score_items
from postluminal.godot_renderer import SPATIAL_SCENE, GodotRenderer
from postluminal.render_spec import CREATE_SIZE, RenderSpec, create_spec_for
from postluminal.score import is_blank, is_blank_on, is_static, is_static_on, mean_abs, mean_abs_on

pytestmark = pytest.mark.render
GODOT_PROJECT = Path(__file__).parents[1] / "godot"

SPEC = create_spec_for(510_000, False)
ANIMATED = "shader_type spatial;\nvoid fragment() {\n    ALBEDO = vec3(0.5 + 0.5 * sin(TIME * 3.0 + UV.x * 8.0), UV.y, 0.3);\n}\n"
FLAT_UNSHADED = "shader_type spatial;\nrender_mode unshaded;\nvoid fragment() {\n    ALBEDO = vec3(0.4);\n}\n"
FROZEN = "shader_type spatial;\nvoid fragment() {\n    ALBEDO = vec3(UV, 0.2);\n}\n"
# The sphere centre (0.9, 0.75, -0.4) seen from the camera in test_scene_3d.tscn at 640 x 360: column 410, row 129.
SPHERE_CENTRE_ROW_COL = (129, 410)


@pytest.fixture
def renderer(tmp_path):
    with GodotRenderer(GODOT_PROJECT, tmp_path, scene=SPATIAL_SCENE) as r:
        yield r


def test_spatial_render_is_byte_identical_across_two_servers(tmp_path):
    runs = []
    for _ in range(2):
        with GodotRenderer(GODOT_PROJECT, tmp_path, scene=SPATIAL_SCENE) as r:
            runs.append(r.render(ANIMATED, SPEC, "spatial").frames)
    assert runs[0] is not None and runs[1] is not None
    assert all(a.tobytes() == b.tobytes() for a, b in zip(runs[0], runs[1], strict=True))


def test_spatial_compile_errors_keep_the_model_line_numbers(renderer):
    result = renderer.render(
        "shader_type spatial;\nvoid fragment() {\n    float x = 2;\n    ALBEDO = vec3(x);\n}\n", SPEC, "spatial"
    )
    assert result.frames is None and [e.line for e in result.compile_errors] == [3]


def test_a_refused_feature_reaches_the_coder_as_a_compile_error(renderer):
    name = next(iter(SPATIAL_REFUSED))
    source = f"shader_type spatial;\n{FEATURE_EXAMPLES[name]}\nvoid fragment() {{}}\n"
    result = renderer.render(source, SPEC, "spatial")
    assert result.frames is None and not result.timed_out
    assert [(e.line, e.message.startswith(f"'{name}' is not available")) for e in result.compile_errors] == [(2, True)]


def test_mesh_mask_covers_plane_and_sphere_only(renderer):
    mask = render_mask(renderer, CREATE_SIZE)
    assert 0.15 < mask.mean() < 0.85
    assert not mask[0].any()
    assert mask[SPHERE_CENTRE_ROW_COL]


def test_flat_unshaded_material_is_blank_on_the_mask(renderer):
    mask = render_mask(renderer, CREATE_SIZE)
    frames = renderer.render(FLAT_UNSHADED, SPEC, "spatial").frames
    assert frames is not None
    assert is_blank_on(frames, mask) and not is_blank(frames)


def test_material_with_frozen_time_is_static(renderer):
    mask = render_mask(renderer, CREATE_SIZE)
    frames = renderer.render(FROZEN, SPEC, "spatial").frames
    assert frames is not None and is_static_on(frames, SPEC.frame_keys(), mask)
    assert isinstance(mask, np.ndarray)


def test_slow_material_on_the_mesh_is_not_static(renderer):
    # The sky never moves, so over the whole frame a drift is diluted by the mesh's share: the rate is scaled so that
    # the mesh moves by more than STATIC_MEAN_ABS while the whole frame moves by at most that.
    mask = render_mask(renderer, CREATE_SIZE)
    spec = RenderSpec(sizes=(CREATE_SIZE,), times=(0.5, 1.5), mouse_fracs=())

    def render(rate):
        source = f"shader_type spatial;\nvoid fragment() {{\n    ALBEDO = vec3(0.5 + {rate} * TIME);\n}}\n"
        frames = renderer.render(source, spec, "spatial").frames
        assert frames is not None
        return frames

    probe_rate = 0.02
    probe = render(probe_rate)
    on_mesh_per_rate = mean_abs_on(probe[0], probe[1], mask) / probe_rate
    share = mask.mean()
    frames = render((1 + 1 / share) / 2 / on_mesh_per_rate)
    assert mean_abs(frames[0], frames[1]) <= 1 < mean_abs_on(frames[0], frames[1], mask)
    assert is_static(frames, spec.frame_keys()) and not is_static_on(frames, spec.frame_keys(), mask)


def test_score_items_writes_frames_and_verdicts_for_both_kinds(tmp_path):
    fullscreen = {"id": "f", "kind": "fullscreen", "task": "create", "seed": 510_003, "uses_mouse": False}
    material = fullscreen | {"id": "m", "kind": "material"}
    canvas = (
        "shader_type canvas_item;\n"
        "void fragment() {\n    COLOR = vec4(0.5 + 0.5 * sin(TIME * 3.0 + UV.x * 8.0), UV.y, 0.3, 1.0);\n}\n"
    )
    rows = [
        {"id": "f", "raw": f"```glsl\n{canvas}```", "error": None},
        {"id": "m", "raw": f"```glsl\n{ANIMATED}```", "error": None},
    ]
    verdicts = score_items(
        [fullscreen, material],
        rows,
        1,
        workers=1,
        work_root=tmp_path / "work",
        frames_dir=tmp_path / "frames",
        timeout_s=20,
    )
    assert [(v["item_id"], v["failure"], v["valid"]) for v in verdicts] == [("f", None, True), ("m", None, True)]
    for verdict in verdicts:
        names = [Path(p).name for p in verdict["frames"]]
        assert names == ["a1_0.png", "a1_1.png", "a1_2.png"]
        assert all((PROJECT_DIR / p).is_file() for p in verdict["frames"])
