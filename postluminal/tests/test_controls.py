import numpy as np

from postluminal.controls import (
    REWRITE_NAMES,
    ROUNDING_NAMES,
    apply_rewrites,
    classify_hash,
    gamma_shift,
    perturb_constant,
    rewrite_fract,
    rewrite_inversesqrt,
    rewrite_literal,
    rewrite_mix,
    rewrite_mod,
    rewrite_normalize,
    rewrite_pow2,
    rewrite_reassociate,
    rewrite_reciprocal,
    rewrite_uv,
    rewrite_yflip,
    scale_spec,
    shift_spec,
    static_spec,
)
from postluminal.render_spec import render_spec_for

PORT = "shader_type canvas_item;\nvoid fragment() {\n    float a = 0.0;\n    float k = 3.7;\n    COLOR = vec4(k * 0.1, 1.0, 0.5, 1.0);\n}\n"


def test_perturb_constant_changes_the_first_meaningful_literal_by_five_percent():
    out = perturb_constant(PORT)
    assert "float k = 3.885;" in out and "float a = 0.0;" in out


def test_perturb_constant_returns_none_without_a_candidate():
    assert perturb_constant("shader_type canvas_item;\nvoid fragment() { COLOR = vec4(1.0); }\n") is None


def test_time_controls():
    spec = render_spec_for(2, False)
    assert shift_spec(spec, 1 / 30).times == tuple(t + 1 / 30 for t in spec.times)
    assert scale_spec(spec, 0.9).times == tuple(t * 0.9 for t in spec.times)
    assert set(static_spec(spec).times) == {spec.times[0]}


def test_gamma_shift_changes_mid_tones_only_slightly_at_the_ends():
    frame = np.array([[[0, 128, 255]]], dtype=np.uint8)
    shifted = gamma_shift(frame)
    assert shifted[0, 0, 0] == 0 and shifted[0, 0, 2] == 255 and shifted[0, 0, 1] != 128


SRC = "shader_type canvas_item;\nvoid fragment() { vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y); }\n"


def test_mix_rewrite_expands_nested_calls():
    assert (
        rewrite_mix("mix(mix(a, b, f.x), c, t)")
        == "((((a) + ((b) - (a)) * (f.x))) + ((c) - (((a) + ((b) - (a)) * (f.x)))) * (t))"
    )


def test_mix_rewrite_splits_only_top_level_commas():
    assert (
        rewrite_mix("mix(vec3(1.0, 2.0, 3.0), f(a, b)[0], t)")
        == "((vec3(1.0, 2.0, 3.0)) + ((f(a, b)[0]) - (vec3(1.0, 2.0, 3.0))) * (t))"
    )


def test_pow2_rewrite_only_squares():
    assert rewrite_pow2("pow(x + 1.0, 2.0) + pow(x, 3.0)") == "((x + 1.0) * (x + 1.0)) + pow(x, 3.0)"


def test_fract_rewrite_nests():
    assert rewrite_fract("fract(fract(x) * 2.0)") == "((((x) - floor(x)) * 2.0) - floor(((x) - floor(x)) * 2.0))"


def test_mod_rewrite_nests():
    assert (
        rewrite_mod("mod(mod(a, 3.0), b)")
        == "((((a) - (3.0) * floor((a) / (3.0)))) - (b) * floor((((a) - (3.0) * floor((a) / (3.0)))) / (b)))"
    )


def test_normalize_rewrite():
    assert rewrite_normalize("normalize(a - b)") == "((a - b) / length(a - b))"


def test_calls_match_whole_identifiers_and_skip_comments():
    src = "myfract(x); // fract(x)\n/* mix(a, b, t) */ fract(y);"
    assert rewrite_fract(src) == "myfract(x); // fract(x)\n/* mix(a, b, t) */ ((y) - floor(y));"


def test_literal_rewrite_covers_every_float_form():
    out = rewrite_literal("a = 1.5 + .5 + 5. + 1e-3 + 2.5e2 + 0.0 + 1.0 + x1.5y + 7;")
    assert (
        out
        == "a = (1.5 * 3.0 / 3.0) + (.5 * 3.0 / 3.0) + (5. * 3.0 / 3.0) + (1e-3 * 3.0 / 3.0) + (2.5e2 * 3.0 / 3.0) + 0.0 + 1.0 + x1.5y + 7;"
    )


def test_literal_rewrite_is_idempotent_and_skips_comments():
    once = rewrite_literal("float k = 2.5; // 4.5\n")
    assert once == "float k = (2.5 * 3.0 / 3.0); // 4.5\n"
    assert rewrite_literal(once) == once


def test_yflip_rewrite():
    assert "(FRAGCOORD.xy * vec2(1.0, -1.0) + vec2(0.0, res.y))" in rewrite_yflip(SRC)


def test_apply_rewrites_reports_which_changed_the_text():
    out, changed = apply_rewrites("x = fract(a) * 2.5;", REWRITE_NAMES)
    assert changed == ["fract", "literal"] and "floor(a)" in out
    assert apply_rewrites("x = 1.0;", REWRITE_NAMES) == ("x = 1.0;", [])


def test_uv_rewrite_replaces_the_flipped_fragcoord():
    assert rewrite_uv(SRC).count("(vec2(UV.x, 1.0 - UV.y) * res)") == 1
    assert rewrite_uv("// vec2(FRAGCOORD.x, res.y - FRAGCOORD.y)\n") == "// vec2(FRAGCOORD.x, res.y - FRAGCOORD.y)\n"


def test_reciprocal_rewrites_division_by_a_float_operand():
    assert rewrite_reciprocal("a = p / res; b = p / res.y; c = p / scale; d = p / 2.0; e = p / 1e-3;") == (
        "a = p * (1.0 / res); b = p * (1.0 / res.y); c = p * (1.0 / scale); d = p * (1.0 / 2.0); e = p * (1.0 / 1e-3);"
    )


def test_reciprocal_leaves_other_divisions_alone():
    src = "a = p / f(x); b = p / arr[i]; c = p / 2; d = p / (x + 1.0); e = p / -k; f /= k; g = p / res.xy.x;"
    assert rewrite_reciprocal(src) == src


def test_reciprocal_skips_defines_and_comments_and_chains():
    src = "#define K(x) ((x) / scale)\n// a / b\n/* a / b */\n"
    assert rewrite_reciprocal(src) == src
    assert rewrite_reciprocal("a = x * y / z / w;") == "a = x * y * (1.0 / z) * (1.0 / w);"


def test_reassociate_regroups_the_last_two_terms():
    assert rewrite_reassociate("float s = a + b + c;") == "float s = a + (b + c);"
    assert rewrite_reassociate("return a + b + c + d;") == "return a + b + (c + d);"
    assert rewrite_reassociate("x += a + b + c;") == "x += a + (b + c);"


def test_reassociate_covers_parenthesized_and_argument_chains_separately():
    assert rewrite_reassociate("y = f(a + b + c, d) * (p + q + r);") == "y = f(a + (b + c), d) * (p + (q + r));"
    assert rewrite_reassociate("y = (f(a + b + c) + d);") == "y = (f(a + (b + c)) + d);"


def test_reassociate_leaves_mixed_chains_and_short_ones_alone():
    for src in (
        "a = b + c;",
        "a = b + c - d + e;",
        "a = b * c + d + e;",
        "a = b / c + d + e;",
        "a = k ? b + c + d : e;",
        "a = b + c + d < e;",
        "a = +b + c;",
        "i++ + j + k;",
        "a = 1e+3 + b;",
        "a = (b - c) + d + e - f;",
    ):
        assert rewrite_reassociate(src) == src


def test_reassociate_skips_comments_and_defines():
    src = "#define S(a, b, c) a + b + c\n// x = a + b + c;\n/* a + b + c */\nfloat z = 1.0;\n"
    assert rewrite_reassociate(src) == src
    assert (
        rewrite_reassociate("float z = a /* q */ + b + c; // a + b + c")
        == "float z = a /* q */ + (b + c); // a + b + c"
    )


def test_inversesqrt_rewrite_nests_and_skips_comments():
    assert rewrite_inversesqrt("normalize(a - b)") == "((a - b) * inversesqrt(dot((a - b), (a - b))))"
    assert rewrite_inversesqrt("normalize(normalize(a) + b) // normalize(c)") == (
        "((((a) * inversesqrt(dot((a), (a)))) + b) * inversesqrt(dot((((a) * inversesqrt(dot((a), (a)))) + b), "
        "(((a) * inversesqrt(dot((a), (a)))) + b)))) // normalize(c)"
    )


def test_rounding_rewrites_apply_in_order_and_report_what_changed():
    src = "vec2 f = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y); a = f / res + b + c;\nn = normalize(v);"
    out, changed = apply_rewrites(src, ROUNDING_NAMES)
    assert changed == ["uv", "reciprocal", "inversesqrt"] and "UV.x" in out and "inversesqrt" in out
    assert apply_rewrites("x = 1.0;", ROUNDING_NAMES) == ("x = 1.0;", [])
    assert apply_rewrites(src, ("normalize",))[1] == ["normalize"]


def test_classify_hash():
    assert classify_hash("return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);")[0] == "sin_hash"
    assert classify_hash("h = (h ^ (h >> 13u)) * 1274126177u;") == ("int_hash", "h = (h ^ (h >> 13u)) * 1274126177u;")
    assert classify_hash("int v = (x ^ y) & 255; k = i >> 1; r = fract(sin(t) * 2.0);") == ("none", None)
    assert classify_hash("// h ^ (h >> 13u) * 3u\nx = 1.0;") == ("none", None)
