import hashlib
import json
import re
from pathlib import Path

import pytest
from PIL import Image

from postluminal import create, prompts
from postluminal.contract import SPATIAL_REFUSED
from postluminal.prompts import (
    BARE_TEMPLATE,
    BRIEF_FIELDS,
    BRIEF_KIND_NOTES,
    BRIEF_RULES,
    CANVAS_RULES,
    CHANGE_REQUEST_RULES,
    CREATE_KINDS,
    CREATE_SYSTEM_PROMPT,
    EDIT_KINDS,
    GODOT_LANGUAGE_RULES,
    MATERIAL_TEMPLATE,
    ORIGIN_RULES,
    PLANNER_SYSTEM,
    RETRY_TEMPLATE,
    RULEBOOK_TEMPLATE,
    SHADER_TYPE_OF_KIND,
    SHADERTOY_COORD,
    SYSTEM_PROMPT,
    BriefError,
    _material_contract_lines,
    brief_from_shader_messages,
    brief_retry_messages,
    brief_text,
    create_messages,
    create_retry_messages,
    critic_messages,
    edit_messages,
    edit_teacher_messages,
    eval_change_request_messages,
    eval_material_requests_messages,
    extract_port,
    first_messages,
    has_code_block,
    image_part,
    judge_edit_messages,
    judge_messages,
    material_themes_messages,
    parse_brief,
    parse_change_request,
    parse_edit_teacher_reply,
    parse_json_list,
    parse_json_reply,
    planner_follow_up_messages,
    planner_messages,
    retry_messages,
    theme_match_messages,
    user_prompt,
)
from postluminal.spatial_support import load_support

FROZEN_SHA256 = "b5d2062b595a21544f9f4b920f42b55aa087891f146a30bddfef5860985f09ae"
SOURCE = "const vec3 K[2] = vec3[2](vec3(1.0), vec3(0.5));\nvoid mainImage(out vec4 fragColor, in vec2 fragCoord) { fragColor = vec4(K[0], 1.0); }"


def test_prompt_texts_are_frozen():
    texts = json.dumps(
        [SYSTEM_PROMPT, BARE_TEMPLATE, RULEBOOK_TEMPLATE, RETRY_TEMPLATE, SHADERTOY_COORD, ORIGIN_RULES],
        sort_keys=True,
    )
    assert hashlib.sha256(texts.encode()).hexdigest() == FROZEN_SHA256, (
        "prompt text changed; training rows and evals are built on it, so change it only before data generation and record why in docket"
    )


def test_rulebook_carries_the_origin_rule_and_the_source_with_its_braces():
    text = user_prompt(SOURCE, "rulebook", "top")
    assert "res.y - FRAGCOORD.y" in text and "{origin_rule}" not in text and "{source}" not in text
    assert text.endswith("```glsl\n" + SOURCE + "\n```")
    assert "FRAGCOORD.xy;" in user_prompt(SOURCE, "rulebook", "bottom")


def test_bare_prompt_has_no_rules():
    assert user_prompt(SOURCE, "bare", "top") == BARE_TEMPLATE.replace("{source}", SOURCE)


def test_every_request_starts_with_the_system_prompt():
    messages = first_messages(SOURCE, "rulebook", "top")
    assert [m["role"] for m in messages] == ["system", "user"] and messages[0]["content"] == SYSTEM_PROMPT


def test_retry_shows_the_last_reply_and_the_feedback():
    messages = retry_messages(SOURCE, "rulebook", "top", "```glsl\nbad\n```", "FEEDBACK TEXT")
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[2]["content"] == "```glsl\nbad\n```" and "FEEDBACK TEXT" in messages[3]["content"]


def test_unknown_style_is_refused():
    with pytest.raises(ValueError, match="style"):
        user_prompt(SOURCE, "fancy", "top")


@pytest.mark.parametrize(
    ("reply", "port"),
    [
        ("Here it is:\n```glsl\nshader_type canvas_item;\n```\nDone.", "shader_type canvas_item;\n"),
        ("```\nA\n```\nand\n```glsl\nB\n```", "A\n"),
        ("<think>draft ```glsl\nWRONG\n```</think>\n```gdshader\nRIGHT\n```", "RIGHT\n"),
        ("<think>draft ```glsl\nWRONG\n```</think>\nno fence here", "no fence here\n"),
        ("shader_type canvas_item;\nvoid fragment() {}\n", "shader_type canvas_item;\nvoid fragment() {}\n"),
        ("", "\n"),
        ("```glsl\nshader_type canvas_item;\nvoid fragment() {", "shader_type canvas_item;\nvoid fragment() {\n"),
        ("Use ``` fences.\n```glsl\nshader_type canvas_item;\n```", "shader_type canvas_item;\n"),
        (
            "Use ``` fences.\n```glsl\nshader_type canvas_item;\nvoid fragment() {",
            "shader_type canvas_item;\nvoid fragment() {\n",
        ),
        ("<think>plan\n```glsl\nDRAFT\n```\nmore", "\n"),
        ("1. The port:\n   ```glsl\n   shader_type canvas_item;\n   ```\n", "shader_type canvas_item;\n"),
        (
            "```glsl\nshader_type canvas_item;\nvoid fragment() {}```\nDone.",
            "shader_type canvas_item;\nvoid fragment() {}\n",
        ),
        ("No <think> needed.\n```glsl\nshader_type canvas_item;\n```", "shader_type canvas_item;\n"),
    ],
)
def test_extract_port(reply, port):
    assert extract_port(reply) == port


BRIEF = {
    "subject": "a lava lake",
    "look": "deep red and orange, high contrast",
    "motion": "slow waves, one cycle every 4 seconds",
    "interaction": "none",
    "technique": "fbm noise",
    "kind": "fullscreen",
}
FULLSCREEN_CONTRACT_LINES = [
    "Write a Godot 4.7 canvas_item shader for a ColorRect that fills the viewport, from this brief.",
    "Start with `shader_type canvas_item;` and do the work in `void fragment()`. Write the colour to COLOR with alpha 1.0.",
    "Use TIME for time. Do not declare a uniform for time or resolution.",
    "Compute the resolution inside fragment() as `vec2 res = 1.0 / SCREEN_PIXEL_SIZE;`. Never hard-code a size.",
    "If the brief asks for mouse interaction, declare `uniform vec4 iMouse;`: xy is the pixel position with the origin at the bottom-left, as in Shadertoy. The caller sets it. Otherwise do not declare it.",
    "Give every other uniform a default value. The caller sets no other uniform.",
    "No textures: compute everything in the shader. For a 3D look, compute it per pixel, for example by ray marching.",
]
SCREEN_LINE = "You may read the screen behind the mesh with `uniform sampler2D screen_tex : hint_screen_texture;`."
DEPTH_LINE = "You may read the scene depth with `uniform sampler2D depth_tex : hint_depth_texture;`."


def test_create_messages_hold_the_contract_lines_and_the_brief_lines():
    system, user = create_messages(BRIEF, "fullscreen")
    assert system == {"role": "system", "content": CREATE_SYSTEM_PROMPT}
    text = user["content"]
    positions = [text.index(line) for line in FULLSCREEN_CONTRACT_LINES]
    positions += [text.index(GODOT_LANGUAGE_RULES), text.index(CANVAS_RULES), text.index(brief_text(BRIEF))]
    assert positions == sorted(positions)
    material = create_messages({**BRIEF, "kind": "material"}, "material")[1]["content"]
    assert "shader_type spatial;" in material and CANVAS_RULES not in material and GODOT_LANGUAGE_RULES in material
    assert "{brief}" not in text and "{brief}" not in material


def test_material_contract_lines_list_every_refused_feature_and_allowed_hint():
    refused = {"hint_depth_texture": ("a", "b"), "light()": ("c", "d")}
    lines = _material_contract_lines(refused, ("hint_screen_texture",))
    assert "Not available in this renderer; do not use: hint_depth_texture, light()" in lines
    assert SCREEN_LINE in lines and DEPTH_LINE not in lines
    assert not any("Not available" in line for line in _material_contract_lines({}, ()))
    assert DEPTH_LINE in _material_contract_lines({}, ("hint_depth_texture",))
    for name in SPATIAL_REFUSED:
        assert name in MATERIAL_TEMPLATE and name in BRIEF_KIND_NOTES["material"]


def test_planner_messages_fill_the_kind_note_and_the_request():
    system, user = planner_messages("a glowing sword", "material")
    assert system["content"] == PLANNER_SYSTEM
    assert BRIEF_KIND_NOTES["material"] in user["content"] and "a glowing sword" in user["content"]
    assert "{kind_note}" not in user["content"] and "{request}" not in user["content"]
    assert BRIEF_KIND_NOTES["fullscreen"] in planner_messages("x", "fullscreen")[1]["content"]
    follow = planner_follow_up_messages(BRIEF, "make it blue")[1]["content"]
    assert json.dumps(BRIEF) in follow and "make it blue" in follow and BRIEF_KIND_NOTES["fullscreen"] in follow


def test_brief_rules_name_every_brief_field():
    for field in BRIEF_FIELDS:
        assert f"\n{field}: " in BRIEF_RULES


def test_brief_text_renders_five_labelled_lines_in_order():
    lines = brief_text(BRIEF).split("\n")
    prefixes = ["Subject: ", "Look and colours: ", "Motion: ", "Interaction: ", "Technique hints: "]
    assert [line.startswith(p) for line, p in zip(lines, prefixes, strict=True)] == [True] * 5
    assert lines[0] == "Subject: a lava lake"


def _words(n):
    return " ".join(["w"] * n)


@pytest.mark.parametrize(
    ("reply", "kind", "problem"),
    [
        ("not json at all", "fullscreen", "JSON"),
        (json.dumps({k: v for k, v in BRIEF.items() if k != "look"}), "fullscreen", "missing"),
        (json.dumps({**BRIEF, "extra": "x"}), "fullscreen", "extra"),
        (json.dumps({**BRIEF, "motion": "  "}), "fullscreen", "empty"),
        (json.dumps(BRIEF), "material", "kind"),
        (json.dumps({**BRIEF, "subject": _words(171 - 16)}), "fullscreen", "171"),
    ],
)
def test_parse_brief_refuses_bad_briefs(reply, kind, problem):
    with pytest.raises(BriefError, match=problem):
        parse_brief(reply, kind)


def test_parse_brief_accepts_170_words_after_a_think_block():
    brief = {**BRIEF, "subject": _words(170 - 16)}
    assert parse_brief("<think>x</think>" + json.dumps(brief), "fullscreen") == brief


def test_parse_json_reply_reads_an_object_inside_a_json_fence():
    assert parse_json_reply('```json\n{"a": 1}\n```') == {"a": 1}


def test_parse_json_reply_skips_a_think_block_and_trailing_prose():
    assert parse_json_reply('<think>{"x": 0}</think> {"a": 1} done') == {"a": 1}
    with pytest.raises(ValueError, match="JSON object"):
        parse_json_reply("no object [1]")


def test_parse_json_list_reads_the_first_array():
    assert parse_json_list('<think>[0]</think>```json\n[{"theme": "a"}, 2]\n``` ok') == [{"theme": "a"}, 2]
    with pytest.raises(ValueError, match="JSON array"):
        parse_json_list('{"a": 1}')


def test_parse_change_request_refuses_over_sixty_words_or_a_backtick():
    assert parse_change_request(" " + _words(60) + "\n") == _words(60)
    with pytest.raises(ValueError, match="60"):
        parse_change_request(_words(61))
    with pytest.raises(ValueError, match="backtick"):
        parse_change_request("Rename `foo`.")


def test_a_reply_cut_inside_its_block_has_a_code_block():
    assert has_code_block("```glsl\nshader_type spatial;\nvoid fr")
    assert not has_code_block("Here is the idea: use noise.")
    assert not has_code_block("<think>```glsl\nx\n```</think>no code")


def test_edit_messages_carry_the_shader_type_and_the_shader_in_a_glsl_block():
    system, user = edit_messages("shader_type spatial;\n", "Make it blue.", "material")
    assert system["content"] == CREATE_SYSTEM_PROMPT
    assert "Godot 4.7 spatial shader" in user["content"] and "Make it blue." in user["content"]
    assert user["content"].endswith("```glsl\nshader_type spatial;\n```")
    assert "canvas_item shader" in edit_messages("s", "c", "fullscreen")[1]["content"]


def test_retry_messages_show_the_last_reply_and_the_feedback():
    first = create_messages(BRIEF, "fullscreen")
    messages = create_retry_messages(first, "```glsl\nbad\n```", "FEEDBACK")
    assert messages[:2] == first and messages[2] == {"role": "assistant", "content": "```glsl\nbad\n```"}
    assert "FEEDBACK" in messages[3]["content"] and "{feedback}" not in messages[3]["content"]
    planner = planner_messages("r", "fullscreen")
    assert "oops" in brief_retry_messages(planner, "{}", "oops")[3]["content"]


def _image_urls(message):
    return [p["image_url"]["url"] for p in message["content"] if p["type"] == "image_url"]


def test_image_parts_use_file_urls_and_frames_are_labelled_with_two_decimals():
    assert image_part(Path("/x/a.png")) == {"type": "image_url", "image_url": {"url": "file:/x/a.png"}}
    for build in (critic_messages, judge_messages):
        user = build(BRIEF, ["/a.png", "/b.png"], [0.84, 1.5])[1]
        kinds = [p["type"] for p in user["content"]]
        assert _image_urls(user) == ["file:/a.png", "file:/b.png"]
        texts = [p["text"] for p in user["content"] if p["type"] == "text"]
        assert "Frame 1: t = 0.84 s" in texts and "Frame 2: t = 1.50 s" in texts
        first_image = kinds.index("image_url")
        assert user["content"][first_image - 1]["text"] == "Frame 1: t = 0.84 s"
        assert brief_text(BRIEF) in texts[0]
    with pytest.raises(ValueError):
        critic_messages(BRIEF, ["/a.png"], [0.1, 0.2])


def test_judge_edit_messages_pair_before_and_after_frames_at_the_same_times():
    user = judge_edit_messages("Make it blue.", ["/b1.png", "/b2.png"], ["/a1.png", "/a2.png"], [0.5, 1.0])[1]
    assert _image_urls(user) == ["file:/b1.png", "file:/b2.png", "file:/a1.png", "file:/a2.png"]
    labels = [p["text"] for p in user["content"] if p["type"] == "text" and ", frame " in p["text"]]
    assert labels == [
        "Before, frame 1: t = 0.50 s",
        "Before, frame 2: t = 1.00 s",
        "After, frame 1: t = 0.50 s",
        "After, frame 2: t = 1.00 s",
    ]
    assert any("Make it blue." in p["text"] for p in user["content"] if p["type"] == "text")


def test_brief_from_shader_messages_hold_the_theme_source_and_frames():
    user = brief_from_shader_messages("neon rain", "void fragment() {}", ["/a.png"], [0.2])[1]
    text = "\n".join(p["text"] for p in user["content"] if p["type"] == "text")
    assert "neon rain" in text and "void fragment() {}" in text and BRIEF_KIND_NOTES["fullscreen"] in text
    assert _image_urls(user) == ["file:/a.png"] and "{" + "theme}" not in text


def test_parse_edit_teacher_reply_splits_request_and_shader():
    reply = "<think>x</think>\n\nChange request: Make it red.\n```glsl\nshader_type spatial;\n```\n"
    assert parse_edit_teacher_reply(reply) == ("Make it red.", "shader_type spatial;\n")
    for bad in ("Make it red.\n```glsl\nx\n```", "Change request: Make it red.\nno code"):
        with pytest.raises(ValueError):
            parse_edit_teacher_reply(bad)


def test_teacher_and_eval_writer_messages_fill_every_slot():
    teacher = edit_teacher_messages("SHADER", BRIEF, "fullscreen", "palette")[-1]["content"]
    assert "SHADER" in teacher and brief_text(BRIEF) in teacher and EDIT_KINDS["palette"] in teacher
    assert CHANGE_REQUEST_RULES in teacher
    first = material_themes_messages(["water", "lava"], True)[-1]["content"]
    assert "water, lava" in first and "Include water, lava, frost and force field." in first
    assert "Include water" not in material_themes_messages(["water"], False)[-1]["content"]
    assert "ice, fire" in eval_material_requests_messages(["ice", "fire"])[-1]["content"]
    change = eval_change_request_messages("SHADER", "neon rain", "speed")[-1]["content"]
    assert "neon rain" in change and EDIT_KINDS["speed"] in change and "SHADER" in change
    match = theme_match_messages("a red sea", ["lava", "ice"])[-1]["content"]
    assert "a red sea" in match and "- lava\n- ice" in match


def test_every_create_text_is_free_of_unfilled_slots_after_building():
    for kind in CREATE_KINDS:
        brief = {**BRIEF, "kind": kind}
        for messages in (create_messages(brief, kind), planner_messages("r", kind)):
            assert not re.search(r"\{(brief|kind_note|kind|request)\}", messages[-1]["content"])
    assert SHADER_TYPE_OF_KIND == {"fullscreen": "canvas_item", "material": "spatial"}


def test_the_probe_allows_what_the_texts_rely_on():
    features = {f["name"]: f["allowed"] for f in load_support()["features"]}
    assert features["unshaded"]
    assert not {"ROUGHNESS", "METALLIC", "EMISSION", "NORMAL_MAP"} & set(SPATIAL_REFUSED)


def test_the_feedback_texts_live_in_prompts_and_create_reads_them_from_there():
    assert prompts.NO_SHADER_FEEDBACK == "no shader: the reply has no ```glsl code block"
    assert prompts.COMPILE_FALLBACK_FEEDBACK == "compile: the shader did not compile"
    assert create.NO_SHADER_FEEDBACK is prompts.NO_SHADER_FEEDBACK
    source = Path(create.__file__).read_text()
    assert prompts.COMPILE_FALLBACK_FEEDBACK not in source and "the reply has no ```glsl" not in source


def test_imouse_errors_name_which_way_the_brief_is_wrong():
    assert prompts.IMOUSE_USED_ERROR == (
        'the shader reads iMouse, so interaction must say what the mouse does, not "none"'
    )
    assert prompts.IMOUSE_UNUSED_ERROR == 'the shader never reads iMouse, so interaction must be exactly "none"'


def test_brief_text_labels_and_the_frame_labels_are_constants_the_builders_use():
    assert prompts.BRIEF_TEXT_LABELS == (
        "Subject: ",
        "Look and colours: ",
        "Motion: ",
        "Interaction: ",
        "Technique hints: ",
    )
    assert brief_text(BRIEF).split("\n") == [
        label + BRIEF[field] for label, field in zip(prompts.BRIEF_TEXT_LABELS, prompts.BRIEF_TEXT_FIELDS, strict=True)
    ]
    assert prompts.FRAME_LABEL.format(number=2, time=1.5) == "Frame 2: t = 1.50 s"
    assert prompts.EDIT_FRAME_LABEL.format(side="After", number=1, time=0.5) == "After, frame 1: t = 0.50 s"


def test_edit_teacher_asks_for_one_line_request_and_the_complete_shader():
    assert (
        "Write one change request of this kind that a user might make, then apply it. Keep everything the request "
        "does not mention, and keep the contract the shader already follows.\n"
        "Reply in exactly this format, with nothing before it:\n"
        "Change request: <the change request, on this one line>\n"
        "```glsl\n"
        "<the complete edited shader>\n"
        "```"
    ) in prompts.EDIT_TEACHER_TEMPLATE
    assert prompts.EDIT_TEACHER_TEMPLATE.endswith("```")


def test_edit_judge_has_its_own_system_turn_and_a_defined_score():
    assert prompts.JUDGE_EDIT_SYSTEM == (
        "You grade an edit of a shader: renders before and after it, against its change request. "
        "Reply with only one JSON object."
    )
    assert judge_edit_messages("c", ["/b.png"], ["/a.png"], [0.5])[0]["content"] == prompts.JUDGE_EDIT_SYSTEM
    assert judge_messages(BRIEF, ["/a.png"], [0.5])[0]["content"] == prompts.JUDGE_SYSTEM
    assert prompts.JUDGE_EDIT_TEMPLATE.endswith(
        "score: how well the after frames make the requested change and keep the rest, a whole number from 1 to 10, "
        "10 is best."
    )


def test_judge_score_is_a_whole_number():
    assert prompts.JUDGE_TEMPLATE.endswith("score: overall match, a whole number from 1 to 10, 10 is best.")


def test_brief_rules_demand_an_exact_none_and_string_values():
    assert (
        'interaction: exactly "none" when nothing is interactive; otherwise, for a full-screen shader, how the mouse '
        "changes the image, and for a material, which uniforms a user can tune, each with its range; "
        "at most 25 words\n"
    ) in BRIEF_RULES
    reply = planner_messages("r", "material")[1]["content"]
    assert reply.endswith('. Every value is one string. The value of "kind" is "material".')


def test_brief_from_shader_ties_interaction_to_imouse():
    sentence = 'If the shader reads iMouse, interaction says what the mouse does; if it never reads iMouse, interaction is exactly "none".'
    assert sentence in prompts.BRIEF_FROM_SHADER_TEMPLATE
    assert prompts.BRIEF_FROM_SHADER_TEMPLATE.index("as technique hints.") < prompts.BRIEF_FROM_SHADER_TEMPLATE.index(
        sentence
    )


def test_follow_up_template_states_the_task_and_the_brief_shape():
    template = prompts.PLANNER_FOLLOW_UP_TEMPLATE
    assert template.endswith(
        "Turn the follow-up into one change request for the shader writer, and update the brief so it describes the "
        "shader after the change.\n"
        "\n"
        'Reply with only one JSON object: {"change_request": "...", "brief": {...}}, where brief is the full updated '
        "brief with the same six keys in the same order and the same kind. Every value in it is one string."
    )


def test_eval_change_request_template_asks_for_a_change_request():
    template = prompts.EVAL_CHANGE_REQUEST_TEMPLATE
    assert template.endswith(
        "Write one change request of this kind that a user might make for this shader.\n\n"
        'Reply with only one JSON object: {"change_request": "..."}'
    )


def test_first_call_note_asks_for_frost_not_ice():
    assert prompts.MATERIAL_THEMES_FIRST_CALL_NOTE == " Include water, lava, frost and force field."


def test_godot_rules_forbid_redeclaring_built_ins_in_the_imperative():
    assert (
        "- Never declare or redefine a Godot built-in, such as TIME, UV or COLOR, as a uniform, variable, constant or "
        "parameter."
    ) in GODOT_LANGUAGE_RULES


def test_no_create_text_names_a_refused_feature_outside_the_refused_lines():
    refused_list = ", ".join(SPATIAL_REFUSED)
    for name in prompts.CREATE_FROZEN_NAMES:
        text = json.dumps(getattr(prompts, name)).replace(refused_list, "")
        assert not [feature for feature in SPATIAL_REFUSED if feature in text], name


@pytest.mark.parametrize(
    ("reply", "object_"),
    [
        ('<think>{"x": 0}</think>{"a": 1}', {"a": 1}),
        ('draft {"x": 0}\n</think>\n{"a": 1}', {"a": 1}),
        ('</think>```json\n{"a": 1}\n```', {"a": 1}),
    ],
)
def test_reasoning_is_stripped_with_or_without_its_opening_tag(reply, object_):
    assert parse_json_reply(reply) == object_


def test_reasoning_without_an_opening_tag_does_not_hide_a_code_block():
    assert extract_port("```glsl\nDRAFT\n```\nok</think>\n```glsl\nRIGHT\n```") == "RIGHT\n"
    assert not has_code_block("```glsl\nx\n```</think>no code")
    assert extract_port("<think>a</think>b</think>\n```glsl\nS\n```") == "S\n"


def test_every_frozen_name_exists_once_and_every_create_constant_is_frozen():
    names = prompts.CREATE_FROZEN_NAMES
    assert len(set(names)) == len(names) and all(hasattr(prompts, name) for name in names)
    porting_or_parsing = {
        "PROMPT_STYLES",
        "SHADERTOY_COORD",
        "ORIGIN_RULES",
        "SYSTEM_PROMPT",
        "BARE_TEMPLATE",
        "RULEBOOK_TEMPLATE",
        "RETRY_TEMPLATE",
        "CREATE_KINDS",
        "BRIEF_TEXT_FIELDS",
        "BRIEF_MAX_WORDS",
        "CHANGE_REQUEST_MAX_WORDS",
        "CREATE_FROZEN_NAMES",
        "FIX_FROZEN_NAMES",
        *prompts.FIX_FROZEN_NAMES,
        "MATERIAL_BRIEF_FROZEN_NAMES",
        *prompts.MATERIAL_BRIEF_FROZEN_NAMES,
        "THEME_PAIR_FROZEN_NAMES",
        *prompts.THEME_PAIR_FROZEN_NAMES,
    }
    constants = {name for name in vars(prompts) if name.isupper() and not name.startswith("_")}
    assert constants - porting_or_parsing == set(names)


def test_every_fixer_constant_is_frozen_once():
    names = prompts.FIX_FROZEN_NAMES
    assert len(set(names)) == len(names) and all(hasattr(prompts, name) for name in names)
    assert {name for name in vars(prompts) if name.startswith("FIX_") and name != "FIX_FROZEN_NAMES"} == set(names)


def test_the_create_hash_is_deterministic_and_moves_with_a_text_or_a_label(monkeypatch):
    before = prompts.create_prompt_sha256()
    assert prompts.create_prompt_sha256() == before
    monkeypatch.setattr(prompts, "FRAME_LABEL", "Frame {number} at {time:.2f} s")
    assert prompts.create_prompt_sha256() != before
    monkeypatch.undo()
    monkeypatch.setattr(prompts, "BRIEF_TEXT_LABELS", ("A: ", *prompts.BRIEF_TEXT_LABELS[1:]))
    assert prompts.create_prompt_sha256() != before


CREATE_FROZEN_SHA256 = "62551623a94204cf68ee6915f34301aac452d87a3699c4af9f5ac232c06fa911"


def test_create_prompt_texts_are_frozen():
    assert prompts.create_prompt_sha256() == CREATE_FROZEN_SHA256, (
        "Create prompt text changed; rows, eval sets and judge results are built on it: change it only with a "
        "docket ruling, and every result made with the old text is void"
    )


FIX_FROZEN_SHA256 = "6cbc51233476b35651b4029e2afcded1c09e0510889945b0029ac2a0b8d44b1c"


def test_fix_prompt_texts_are_frozen():
    assert prompts.fix_prompt_sha256() == FIX_FROZEN_SHA256, (
        "Fixer prompt text changed; every fixed shader made with the old text is void: change it only with a "
        "docket ruling"
    )


def test_the_fix_hash_moves_with_a_text_and_apart_from_the_create_hash(monkeypatch):
    before, create_before = prompts.fix_prompt_sha256(), prompts.create_prompt_sha256()
    monkeypatch.setattr(prompts, "FIX_COMPILE_RETRY_TEMPLATE", prompts.FIX_COMPILE_RETRY_TEMPLATE + " ")
    assert prompts.fix_prompt_sha256() != before
    assert prompts.create_prompt_sha256() == create_before


MATERIAL_BRIEF_FROZEN_SHA256 = "299f6bd32bb4ea01bf3861f7426a646c045f0c31a780a62628023e7e48a5d3e4"


def test_material_brief_prompt_texts_are_frozen():
    assert prompts.material_brief_prompt_sha256() == MATERIAL_BRIEF_FROZEN_SHA256, (
        "Material brief prompt text changed; every brief made with the old text is void: change it only with a "
        "docket ruling"
    )


def test_the_material_brief_hash_moves_with_its_text_and_apart_from_the_create_hash(monkeypatch):
    before, create_before = prompts.material_brief_prompt_sha256(), prompts.create_prompt_sha256()
    monkeypatch.setattr(prompts, "BRIEF_FROM_MATERIAL_TEMPLATE", prompts.BRIEF_FROM_MATERIAL_TEMPLATE + " ")
    assert prompts.material_brief_prompt_sha256() != before
    assert prompts.create_prompt_sha256() == create_before


THEME_PAIR_FROZEN_SHA256 = "6ef329c22efa4e6a3f443be26cc724046147fa100672855fa4eb41876b0a8a73"


def test_theme_pair_prompt_text_is_frozen():
    assert prompts.theme_pair_prompt_sha256() == THEME_PAIR_FROZEN_SHA256, (
        "Pairwise theme prompt text changed; the create_mat set was rechecked with the old text: change it only "
        "with a docket ruling"
    )


def test_the_theme_pair_hash_moves_with_its_text_and_apart_from_the_create_hash(monkeypatch):
    before, create_before = prompts.theme_pair_prompt_sha256(), prompts.create_prompt_sha256()
    monkeypatch.setattr(prompts, "THEME_PAIR_TEMPLATE", prompts.THEME_PAIR_TEMPLATE + " ")
    assert prompts.theme_pair_prompt_sha256() != before
    assert prompts.create_prompt_sha256() == create_before


def test_a_theme_pair_request_names_the_theme_and_the_request():
    (message,) = prompts.theme_pair_messages("molten glass", "Lava")
    assert message["role"] == "user" and "Theme: Lava\nRequest: molten glass\n" in message["content"]


def test_a_material_brief_request_asks_for_a_material_and_its_uniforms_not_the_mouse(tmp_path):
    frame = tmp_path / "f.png"
    Image.new("RGB", (4, 4)).save(frame)
    system, user = prompts.brief_from_material_messages("lava", "shader_type spatial;", [str(frame)], [1.0])
    text = "".join(part["text"] for part in user["content"] if part["type"] == "text")
    assert system["content"] == prompts.PLANNER_SYSTEM
    assert '"kind" is "material"' in text and "uniform" in text and "iMouse" not in text
    assert "```glsl\nshader_type spatial;\n```" in text


def test_fix_messages_carry_the_shader_and_the_feedback_with_their_braces():
    shader, feedback = "void fragment() { COLOR = vec4(K); }", "line 3: 'K' is not declared"
    system, user = prompts.fix_compile_messages(f"  {shader}\n", feedback)
    assert (system["role"], system["content"]) == ("system", prompts.FIX_COMPILE_SYSTEM)
    assert user["role"] == "user" and feedback in user["content"]
    assert user["content"].endswith("```glsl\n" + shader + "\n```")
    assert "{feedback}" not in user["content"]


def test_fix_retry_appends_the_reply_and_the_new_feedback():
    first = prompts.fix_compile_messages("S", "F1")
    messages = prompts.fix_compile_retry_messages(first, "```glsl\nbad\n```", "F2")
    assert messages[:2] == first and [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[2]["content"] == "```glsl\nbad\n```" and "F2" in messages[3]["content"]
