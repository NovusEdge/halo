import numpy as np
import pytest

from postluminal.create import MASK_BLUE, MASK_RED, MASK_TIME_S, render_mask
from postluminal.godot_renderer import GodotResult
from postluminal.render_spec import RenderSpec


class FakeRenderer:
    """Paints the mesh (left half) in the shader's ALBEDO colour and the sky grey; records each request."""

    def __init__(self, failing: str | None = None):
        self.failing = failing
        self.calls: list[tuple[str, RenderSpec, str]] = []

    def render(self, gd_src, spec, shader_type="canvas_item"):
        self.calls.append((gd_src, spec, shader_type))
        if gd_src == self.failing:
            return GodotResult(None, [], False)
        width, height = spec.sizes[0]
        frame = np.full((height, width, 3), 90, np.uint8)
        frame[:, : width // 2] = (255, 0, 0) if gd_src == MASK_RED else (0, 0, 255)
        return GodotResult([frame], [], False)


def test_render_mask_renders_both_shaders_as_spatial_at_the_mask_time():
    renderer = FakeRenderer()
    mask = render_mask(renderer, (8, 4))
    assert mask.shape == (4, 8) and mask[:, :4].all() and not mask[:, 4:].any()
    assert [(src, kind) for src, _, kind in renderer.calls] == [(MASK_RED, "spatial"), (MASK_BLUE, "spatial")]
    assert all(spec.sizes == ((8, 4),) and spec.times == (MASK_TIME_S,) for _, spec, _ in renderer.calls)


@pytest.mark.parametrize("failing", [MASK_RED, MASK_BLUE])
def test_render_mask_names_the_shader_that_does_not_render(failing):
    name = "MASK_RED" if failing == MASK_RED else "MASK_BLUE"
    with pytest.raises(RuntimeError, match=name):
        render_mask(FakeRenderer(failing), (8, 4))
