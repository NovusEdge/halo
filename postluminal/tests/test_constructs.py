import pytest

from postluminal.constructs import CONSTRUCTS, REPORT_ONLY, REPORTED_CONSTRUCTS, detect_constructs, report_only_tags

MAIN = "void mainImage(out vec4 fragColor, in vec2 fragCoord) {{\n    vec2 p = fragCoord / iResolution.xy;\n    vec3 col = vec3(p, 0.5);\n{body}\n    fragColor = vec4(col, 1.0);\n}}\n"


def _main(body: str, head: str = "") -> str:
    return head + MAIN.format(body=body)


CASES = {
    "int_float": _main("    ivec2 c = ivec2(fragCoord) / 16;\n    col *= float((c.x + c.y) % 2);"),
    "mod": _main("    col *= mod(p.x - iTime, 0.5);"),
    "atan2": _main("    col *= cos(atan(p.y, max(p.x, 0.1)) * 5.0);"),
    "const_array": _main("    col *= K[1];", "const vec3 K[2] = vec3[2](vec3(1.0), vec3(0.5));\n"),
    "mutable_global": _main("    g = 0.5;\n    col *= g;", "float g;\n"),
    "struct": _main("    L l = L(0.5);\n    col *= l.k;", "struct L {\n    float k;\n};\n"),
    "define_object": _main("    col *= SCALE;", "#define SCALE 0.5\n"),
    "define_function": _main("    col = SAT(col);", "#define SAT(x) clamp(x, 0.0, 1.0)\n"),
    "imouse": _main("    col *= iMouse.x / iResolution.x;"),
    "loop_nonconst": _main(
        "    float t = 0.0;\n    while (t < iTime) {\n        col *= 0.9;\n        t += 1.0;\n    }"
    ),
    "resolution_in_helper": _main(
        "    col *= px(fragCoord);", "float px(vec2 f) {\n    return f.y / iResolution.y;\n}\n"
    ),
    "mat_scalars": _main("    p = mat2(0.8, 0.6, -0.6, 0.8) * p;\n    col.xy = p;"),
}


def test_cases_cover_every_construct():
    assert tuple(CASES) == CONSTRUCTS


@pytest.mark.parametrize("construct", CONSTRUCTS)
def test_each_construct_is_detected_alone(construct):
    assert detect_constructs(CASES[construct]) == [construct]


def test_plain_shader_has_no_constructs():
    src = _main("    for (int i = 0; i < 4; i++) {\n        col *= 0.95;\n    }\n    col *= atan(p.x);")
    assert detect_constructs(src) == []


def test_constant_loop_bounds_from_defines_and_consts_are_constant():
    src = _main(
        "    for (int i = 0; i < STEPS; i++) {\n        col *= 0.99;\n    }\n    for (int j = -1; j <= N; j++) {\n        col *= 0.99;\n    }",
        "#define STEPS 8\nconst int N = 2;\n",
    )
    assert "loop_nonconst" not in detect_constructs(src)


def test_comments_are_ignored():
    src = _main("    // atan(p.y, p.x) and iMouse and mod(x, y)\n    /* float g; struct S { float a; }; */")
    assert detect_constructs(src) == []


def test_uniforms_constants_and_prototypes_are_not_mutable_globals():
    head = "uniform float uScale;\nconst float K = 2.0;\nfloat helper(float x);\nfloat helper(float x) {\n    return x;\n}\n"
    assert "mutable_global" not in detect_constructs(_main("    col *= helper(K);", head))


def test_a_for_loop_bound_computed_at_run_time_is_nonconstant():
    src = _main("    for (int i = 0; i < int(iResolution.y) / 40; i++) {\n        col *= 0.99;\n    }")
    assert detect_constructs(src) == ["int_float", "loop_nonconst"]


def test_column_and_diagonal_matrices_are_not_scalar_matrices():
    src = _main("    p = mat2(vec2(0.8, 0.6), vec2(-0.6, 0.8)) * mat2(1.0) * p;\n    col.xy = p;")
    assert detect_constructs(src) == []


def test_integer_literals_in_float_constructors_are_not_int_float():
    assert detect_constructs(_main("    col = vec3(1, 0, 0);")) == []


@pytest.mark.parametrize("call", ["dFdx(p.x)", "dFdy(p.y)", "fwidth(p.x)"])
def test_a_derivative_call_is_a_report_only_tag(call):
    src = _main(f"    col *= {call};")
    assert report_only_tags(src) == ["derivative"] and detect_constructs(src) == []


def test_a_derivative_in_a_comment_does_not_count():
    assert report_only_tags(_main("    // dFdy(p.y)\n    /* fwidth(p.x) */")) == []


def test_reported_constructs_extend_the_injected_ones():
    assert (*CONSTRUCTS, *REPORT_ONLY) == REPORTED_CONSTRUCTS and REPORT_ONLY == ("derivative",)
