import random

import numpy as np
import pytest

from postluminal.gen import parts
from postluminal.reference import ReferenceRenderer
from postluminal.render_spec import RenderSpec

pytestmark = pytest.mark.render


def _warp_frame(name: str, gray: str) -> np.ndarray:
    """A 64x64 frame at time 0 whose gray level is `gray`, an expression of the warp's output `q` and of `p`."""
    snippet = parts.LIBRARY["warp"][name].build(random.Random(3))
    helpers = "\n".join(text for _, text in snippet.helpers)
    main = (
        "void mainImage(out vec4 fragColor, in vec2 fragCoord) {\n"
        "    vec2 p = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;\n"
        f"    vec2 q = {snippet.call('p')};\n"
        f"    fragColor = vec4(vec3({gray}), 1.0);\n"
        "}\n"
    )
    spec = RenderSpec(sizes=((64, 64),), times=(0.0,), mouse_fracs=())
    with ReferenceRenderer() as renderer:
        return renderer.render(helpers + "\n" + main, spec).frames[0].astype(int)


def test_polar_warp_has_no_seam_along_the_negative_x_axis():
    frame = _warp_frame("polar", "0.5 + 0.25 * q.y")
    # Rows 31 and 32 straddle the horizontal axis; on the left half they sit either side of atan's branch cut.
    assert np.abs(frame[31, :24] - frame[32, :24]).max() <= 4


def test_kaleidoscope_warp_has_no_seam_between_sectors():
    frame = _warp_frame("kaleidoscope", "0.5 + 0.5 * q.y / max(length(p), 1e-3)")
    # At time 0 a sector boundary runs along the positive x axis, between rows 31 and 32 on the right half.
    assert np.abs(frame[31, 40:] - frame[32, 40:]).max() <= 4
