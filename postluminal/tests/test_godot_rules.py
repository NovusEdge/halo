"""What Godot 4.7.2 accepts and refuses, for each porting rule the frozen rulebook prompt states."""

from pathlib import Path

import pytest

from postluminal.godot_renderer import GodotRenderer
from postluminal.render_spec import render_spec_for

pytestmark = pytest.mark.render
PROJECT = Path(__file__).parents[1] / "godot"


def _shader(head: str, body: str) -> str:
    return f"shader_type canvas_item;\n{head}void fragment() {{\n{body}\n}}\n"


ACCEPTED = {
    "braced constant array": _shader(
        "const vec3 K[2] = { vec3(0.25, 0.5, 0.75), vec3(1.0, 0.0, 0.0) };\n", "    COLOR = vec4(K[0], 1.0);"
    ),
    "macro with parameters": _shader(
        "#define SAT(x) clamp(x, 0.0, 1.0)\n", "    COLOR = vec4(SAT(vec3(0.25, 0.5, 1.75)), 1.0);"
    ),
    "struct and constructor": _shader(
        "struct L {\n    vec3 c;\n};\n", "    L l = L(vec3(0.25, 0.5, 0.75));\n    COLOR = vec4(l.c, 1.0);"
    ),
    "inout parameter": _shader(
        "void add(inout float g, float v) {\n    g += v;\n}\n",
        "    float g = 0.25;\n    add(g, 0.5);\n    COLOR = vec4(vec3(g), 1.0);",
    ),
    "run-time loop bound": _shader(
        "",
        "    float a = 0.0;\n    for (int i = 0; i < int(TIME) + 2; i++) {\n        a += 0.125;\n    }\n"
        "    COLOR = vec4(vec3(a), 1.0);",
    ),
    # Measured on 4.7.2: compiles and renders [255, 0, 0], unlike int operands to operators and initializers.
    "int constructor arguments": _shader("", "    COLOR = vec4(vec3(1, 0, 0), 1.0);"),
    "integer division": _shader("", "    int k = 7 / 2;\n    COLOR = vec4(vec3(float(k) * 0.25), 1.0);"),
    "column matrix": _shader(
        "", "    mat2 m = mat2(vec2(0.5, 0.0), vec2(0.0, 0.5));\n    COLOR = vec4(m * vec2(1.0, 1.5), 0.0, 1.0);"
    ),
}
# Each refused shader with the line of the construct under test, where Godot must report its error.
REFUSED = {
    "mutable global": (_shader("float g;\n", "    g = 0.5;\n    COLOR = vec4(vec3(g), 1.0);"), 2),
    "scalar matrix": (
        _shader("", "    mat2 m = mat2(0.5, 0.0, 0.0, 0.5);\n    COLOR = vec4(m * vec2(1.0, 1.5), 0.0, 1.0);"),
        3,
    ),
    "int literal initializing a float": (_shader("", "    float x = 1;\n    COLOR = vec4(vec3(x), 1.0);"), 3),
    "float plus int literal": (_shader("", "    float y = 1.0 + 1;\n    COLOR = vec4(vec3(y), 1.0);"), 3),
    "vector times int literal": (_shader("", "    vec2 v = vec2(1.0) * 2;\n    COLOR = vec4(v, 0.0, 1.0);"), 3),
    "int variable times float": (
        _shader("", "    int i = 2;\n    float f = i * 0.5;\n    COLOR = vec4(vec3(f), 1.0);"),
        4,
    ),
    "float divided by int literal": (_shader("", "    float g = float(2) / 3;\n    COLOR = vec4(vec3(g), 1.0);"), 3),
    "redefined built-in": (
        _shader("", "    vec2 SCREEN_PIXEL_SIZE = vec2(1.0);\n    COLOR = vec4(SCREEN_PIXEL_SIZE, 0.0, 1.0);"),
        3,
    ),
    "Godot 3 name": (_shader("", "    COLOR = vec4(SCREEN_SIZE, 0.0, 1.0);"), 3),
    "function inside fragment": (
        _shader(
            "", "    float halve(float x) {\n        return x * 0.5;\n    }\n    COLOR = vec4(vec3(halve(1.0)), 1.0);"
        ),
        3,
    ),
}


@pytest.fixture(scope="module")
def godot(tmp_path_factory):
    with GodotRenderer(PROJECT, tmp_path_factory.mktemp("rules"), timeout_s=10.0) as renderer:
        yield renderer


@pytest.mark.parametrize("name", ACCEPTED)
def test_godot_accepts(godot, name):
    result = godot.render(ACCEPTED[name], render_spec_for(1, False))
    assert result.compile_errors == [] and result.frames is not None


@pytest.mark.parametrize("name", REFUSED)
def test_godot_refuses(godot, name):
    shader, line = REFUSED[name]
    errors = godot.render(shader, render_spec_for(1, False)).compile_errors
    assert errors and errors[0].line == line, errors


def test_mod_and_atan_behave_as_in_glsl(godot):
    shader = _shader("", "    COLOR = vec4(mod(-0.25, 1.0), atan(1.0, -1.0) / 3.14159265, 0.0, 1.0);")
    pixel = godot.render(shader, render_spec_for(1, False)).frames[0][0, 0]
    assert abs(int(pixel[0]) - 191) <= 1 and abs(int(pixel[1]) - 191) <= 1
