import pytest

from postluminal.contract import SPATIAL_REFUSED, ContractError, MalformedShaderType, check_spatial, rewrite_time
from postluminal.create import MASK_BLUE, MASK_RED

PORT = "shader_type canvas_item;\nvoid fragment() {\n    COLOR = vec4(fract(TIME), 0.0, 0.0, 1.0);\n}\n"


SPATIAL = "shader_type spatial;\nvoid fragment() {\n    ALBEDO = vec3(sin(TIME));\n}\n"


def test_spatial_time_uniform_is_declared_on_the_shader_type_line():
    out = rewrite_time(SPATIAL, "spatial")
    assert out.splitlines()[0] == "shader_type spatial; uniform float postluminal_time;"
    assert "sin(postluminal_time)" in out and out.count("\n") == SPATIAL.count("\n")


def test_canvas_item_is_still_the_default_shader_type():
    with pytest.raises(ContractError, match="shader_type must be canvas_item"):
        rewrite_time(SPATIAL)
    with pytest.raises(ContractError, match="shader_type must be spatial"):
        rewrite_time("shader_type canvas_item;\nvoid fragment() {}\n", "spatial")


def test_a_missing_shader_type_names_the_requested_type():
    with pytest.raises(ContractError, match="shader_type spatial;"):
        rewrite_time("void fragment() {}\n", "spatial")


def test_an_unknown_shader_type_is_a_caller_bug():
    with pytest.raises(ValueError, match="particles"):
        rewrite_time(SPATIAL, "particles")


# One line of code per feature the probe can refuse; a refused feature without an example fails its test with a KeyError.
FEATURE_EXAMPLES = {
    "SSS_STRENGTH": "void fragment() { SSS_STRENGTH = 1.0; }",
    "hint_normal_roughness_texture": "uniform sampler2D nr_tex : hint_normal_roughness_texture;",
    "hint_depth_texture": "uniform sampler2D depth_tex : hint_depth_texture;",
    "light()": "void light() { DIFFUSE_LIGHT += ATTENUATION * ALBEDO; }",
    "instance uniform": "instance uniform vec3 tint = vec3(1.0);",
}


@pytest.mark.parametrize("name", list(SPATIAL_REFUSED))
def test_spatial_contract_refuses_each_refused_feature_at_its_line(name):
    src = f"shader_type spatial;\n// {name} in a comment is fine\n{FEATURE_EXAMPLES[name]}\nvoid fragment() {{}}\n"
    with pytest.raises(ContractError) as caught:
        check_spatial(src)
    assert caught.value.line == 3
    assert str(caught.value).startswith(f"'{name}' is not available in this harness: ")
    assert str(caught.value).endswith("; leave it out")


def test_spatial_contract_reports_the_feature_the_coder_wrote_first():
    src = "shader_type spatial;\nvoid fragment() {\n    SSS_STRENGTH = 1.0;\n}\n"
    src += "uniform sampler2D t : hint_normal_roughness_texture;\n"
    with pytest.raises(ContractError, match="'SSS_STRENGTH'") as caught:
        check_spatial(src)
    assert caught.value.line == 3


def test_spatial_contract_refuses_texture_uniforms(monkeypatch):
    monkeypatch.setattr("postluminal.contract.SPATIAL_REFUSED", {})
    monkeypatch.setattr("postluminal.contract.SPATIAL_HINTS", ("hint_screen_texture",))
    with pytest.raises(ContractError, match="this harness binds no textures; compute the pattern in the shader") as c:
        check_spatial("shader_type spatial;\nuniform sampler2D noise_tex;\nvoid fragment() {}\n")
    assert c.value.line == 2
    with pytest.raises(ContractError, match="binds no textures"):
        check_spatial("shader_type spatial;\nuniform highp sampler2D t : hint_depth_texture;\nvoid fragment() {}\n")
    check_spatial(
        "shader_type spatial;\nuniform sampler2D s : hint_screen_texture, filter_nearest;\nvoid fragment() {}\n"
    )


def test_a_clean_material_and_the_harness_mask_shaders_pass_the_spatial_contract():
    check_spatial("shader_type spatial;\nuniform vec3 tint = vec3(1.0);\nvoid fragment() { ALBEDO = tint; }\n")
    check_spatial(MASK_RED)
    check_spatial(MASK_BLUE)


def test_time_token_is_replaced_and_uniform_added_on_the_same_line():
    out = rewrite_time(PORT)
    assert out.splitlines()[0] == "shader_type canvas_item; uniform float postluminal_time;"
    assert "fract(postluminal_time)" in out
    assert out.count("\n") == PORT.count("\n")


def test_identifiers_containing_time_are_left_alone():
    src = PORT.replace("fract(TIME)", "fract(MYTIME + TIME_SCALE + TIME2 + TIME)")
    out = rewrite_time(src)
    assert "MYTIME + TIME_SCALE + TIME2 + postluminal_time" in out


def test_comments_are_left_alone():
    src = PORT.replace("void fragment() {", "// TIME here\n/* and TIME\n there */ void fragment() {")
    out = rewrite_time(src)
    assert "// TIME here" in out and "/* and TIME\n there */" in out


def test_crlf_and_tabs_keep_line_numbers():
    src = PORT.replace("\n", "\r\n").replace("    ", "\t")
    out = rewrite_time(src)
    assert out.count("\r\n") == src.count("\r\n")
    assert "\tCOLOR = vec4(fract(postluminal_time)" in out


def test_refuses_a_port_that_names_the_uniform_and_reports_its_line():
    with pytest.raises(ContractError, match="'postluminal_time' is a reserved name") as raised:
        rewrite_time(PORT.replace("void", "uniform float postluminal_time;\nvoid"))
    assert raised.value.line == 2


def test_the_reserved_name_in_a_comment_is_harmless():
    assert "// postluminal_time" in rewrite_time(PORT.replace("void", "// postluminal_time\nvoid"))


def test_refuses_another_shader_type_at_its_line():
    with pytest.raises(ContractError, match="shader_type must be canvas_item") as raised:
        rewrite_time("// header\nshader_type spatial;\nvoid fragment() {}\n")
    assert raised.value.line == 2


@pytest.mark.parametrize(
    "header", ["// shader_type canvas_item; a port of foo\n", "/* shader_type canvas_item;\n  a port of foo */\n"]
)
def test_a_shader_type_inside_a_comment_gets_no_uniform(header):
    out = rewrite_time(header + PORT)
    assert out.startswith(header)
    assert out.count("uniform float postluminal_time;") == 1
    assert out[len(header) :].startswith("shader_type canvas_item; uniform float postluminal_time;")


def test_refuses_a_port_without_shader_type():
    with pytest.raises(ContractError, match="shader_type") as raised:
        rewrite_time("void fragment() { COLOR = vec4(1.0); }")
    assert raised.value.line == 1 and not isinstance(raised.value, MalformedShaderType)


def test_a_shader_type_without_its_semicolon_is_left_for_godot_to_report():
    with pytest.raises(MalformedShaderType):
        rewrite_time("shader_type canvas_item\nvoid fragment() {}\n")
