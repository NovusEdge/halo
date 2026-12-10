"""The hand-written GLSL/Godot port pairs under handports/, each with the render spec it is judged at."""

from collections.abc import Iterator
from typing import NamedTuple

from postluminal import PROJECT_DIR
from postluminal.render_spec import RenderSpec, render_spec_for

HANDPORTS_DIR = PROJECT_DIR / "handports"


class HandPort(NamedTuple):
    slug: str
    glsl: str
    port: str
    spec: RenderSpec


def iter_hand_ports() -> Iterator[HandPort]:
    """Every pair in slug order; the two digits that open a slug seed its render spec."""
    for glsl_path in sorted(HANDPORTS_DIR.glob("*.glsl")):
        glsl = glsl_path.read_text()
        port = glsl_path.with_suffix(".gdshader").read_text()
        yield HandPort(glsl_path.stem, glsl, port, render_spec_for(int(glsl_path.stem[:2]), "iMouse" in glsl))
