import pytest

from postluminal.converter import ConversionError, convert

SOURCE = (
    "// iTime in a comment stays\n"
    "const vec3 PAL[2] = vec3[2](vec3(1.0, 0.5, 0.0), vec3(0.0, 0.5, 1.0));\n"
    "float wave(float x) { return sin(x + iTime); }\n"
    "void mainImage( out vec4 O,\n                vec2 U )\n"
    "{\n    vec2 uv = U / iResolution.xy;\n    O = vec4(PAL[0] * wave(uv.x + iMouse.x), 1.0);\n}\n"
)


def test_converter_applies_every_rule():
    out = convert(SOURCE, "top")
    assert out.startswith("shader_type canvas_item;\nuniform vec4 iMouse;\n")
    assert "// iTime in a comment stays" in out and "sin(x + TIME)" in out
    assert "const vec3 PAL[2] = { vec3(1.0, 0.5, 0.0), vec3(0.0, 0.5, 1.0) };" in out
    assert "void mainImage(out vec4 O,\n                vec2 U, in vec3 iResolution)" in out
    assert "mainImage(shadertoy_color, vec2(FRAGCOORD.x, res.y - FRAGCOORD.y), vec3(res, 1.0));" in out
    assert out.rstrip().endswith("COLOR = vec4(shadertoy_color.rgb, 1.0);\n}")


def test_bottom_origin_passes_fragcoord_unflipped():
    assert "mainImage(shadertoy_color, FRAGCOORD.xy, vec3(res, 1.0));" in convert(SOURCE, "bottom")


def test_no_mouse_uniform_without_imouse():
    src = SOURCE.replace("iMouse.x", "0.0").replace("iTime", "1.0")
    assert "uniform vec4 iMouse" not in convert(src, "top")


def test_commented_out_mainimage_is_not_the_one_rewritten():
    src = "// void mainImage(out vec4 a, in vec2 b) {}\n" + SOURCE
    out = convert(src, "top")
    assert out.count("in vec3 iResolution") == 1 and "// void mainImage(out vec4 a, in vec2 b) {}" in out


def test_version_and_precision_lines_are_dropped():
    out = convert("#version 300 es\nprecision highp float;\n" + SOURCE, "top")
    assert "#version" not in out and "precision highp" not in out


def test_source_without_mainimage_is_refused():
    with pytest.raises(ConversionError):
        convert("void main() { gl_FragColor = vec4(1.0); }", "top")


def test_integer_literals_in_constructors_are_left_alone():
    src = "void mainImage(out vec4 c, in vec2 f) {\n    c = vec4(vec3(vec2(1, 0), 0) * float(2), -1);\n}\n"
    assert "vec4(vec3(vec2(1, 0), 0) * float(2), -1)" in convert(src, "top")


def test_scalar_matrices_become_column_matrices():
    src = "void mainImage(out vec4 c, in vec2 f) {\n    mat2 r = mat2(cos(iTime), -sin(iTime), sin(iTime), cos(iTime));\n    mat2 i = mat2(1.0);\n    c = vec4(r * i * f, 0.0, 1.0);\n}\n"
    out = convert(src, "top")
    assert "mat2(vec2(cos(TIME), -sin(TIME)), vec2(sin(TIME), cos(TIME)))" in out and "mat2(1.0)" in out


def test_a_float_initialised_with_an_int_is_left_for_godot_to_reject():
    out = convert("void mainImage(out vec4 c, in vec2 f) {\n    float x = 1;\n    c = vec4(x);\n}\n", "top")
    assert "float x = 1;" in out


_DFDY_SOURCE = "void mainImage(out vec4 O, vec2 U)\n{\n%s\n}\n"


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("    O = vec4(1.0 - dFdy(U.y) * 2.0);", "O = vec4(1.0 - (-dFdy(U.y)) * 2.0);"),
        ("    O = vec4(dFdy(f(U.x, U.y)));", "O = vec4((-dFdy(f(U.x, U.y))));"),
        ("    // dFdy(x)\n    O = vec4(0.0);", "// dFdy(x)\n    O = vec4(0.0);"),
        ("    O = vec4(dFdx(U.x) + fwidth(U.y));", "O = vec4(dFdx(U.x) + fwidth(U.y));"),
    ],
)
def test_dfdy_changes_sign_under_the_y_flip(body, expected):
    assert expected in convert(_DFDY_SOURCE % body, "top")


def test_dfdy_is_left_alone_with_a_bottom_origin():
    assert "dFdy(U.y)" in convert(_DFDY_SOURCE % "    O = vec4(dFdy(U.y));", "bottom")
    assert "(-dFdy" not in convert(_DFDY_SOURCE % "    O = vec4(dFdy(U.y));", "bottom")


def test_a_dfdy_inside_another_dfdys_argument_is_negated_too():
    source = "void mainImage(out vec4 O, vec2 U)\n{\n    O = vec4(dFdy(dFdy(U.y)));\n}\n"
    assert "O = vec4((-dFdy((-dFdy(U.y)))));" in convert(source, "top")
