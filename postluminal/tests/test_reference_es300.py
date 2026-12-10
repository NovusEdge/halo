import pytest

from postluminal.reference import ReferenceRenderer
from postluminal.render_spec import render_spec_for

pytestmark = pytest.mark.render

VALID = "void mainImage(out vec4 fragColor, in vec2 fragCoord) {\n    fragColor = vec4(vec3(1, 0, 0), 1.0);\n}\n"
IMPLICIT_INT = (
    "void mainImage(out vec4 fragColor, in vec2 fragCoord) {\n    float x = 1;\n    fragColor = vec4(x);\n}\n"
)


@pytest.fixture(scope="module")
def renderer():
    with ReferenceRenderer(timeout_s=10.0) as r:
        yield r


def test_mesa_version_names_the_mesa_build(renderer):
    assert renderer.mesa_version.startswith("Mesa ") and renderer.mesa_version in renderer.gl_version


def test_valid_es300_passes_and_implicit_int_to_float_fails_on_its_line(renderer):
    assert renderer.es300_errors(VALID) is None
    error = renderer.es300_errors(IMPLICIT_INT)
    assert error is not None and "0:2(" in error


def test_desktop_render_still_accepts_what_es300_refuses(renderer):
    assert renderer.render(IMPLICIT_INT, render_spec_for(1, False)).error is None
