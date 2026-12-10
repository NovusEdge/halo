"""Prompt text and message builders: the frozen porting prompts (system, bare and rulebook turns, retry turn) and the
Create prompts for the planner, coder, critic, judge, teachers and eval writer, with the brief parsers; and the compile fixer's."""

import hashlib
import json
import re
from pathlib import Path

from postluminal import contract, llm

PROMPT_STYLES = ("bare", "rulebook")
SYSTEM_PROMPT = (
    "You port Shadertoy GLSL fragment shaders to Godot 4 canvas_item shaders. "
    "Reply with only the complete .gdshader source in one ```glsl code block."
)
# Shadertoy's fragCoord in Godot terms, keyed by where Godot's FRAGCOORD.y < 1 lies; `res` is the resolution.
SHADERTOY_COORD = {
    "top": "vec2(FRAGCOORD.x, res.y - FRAGCOORD.y)",
    "bottom": "FRAGCOORD.xy",
}
ORIGIN_RULES = {
    "top": (
        "Shadertoy's fragCoord has its origin at the bottom-left; Godot's FRAGCOORD has it at the top-left. "
        f"Use `vec2 fragCoord = {SHADERTOY_COORD['top']};`."
    ),
    "bottom": (
        "Shadertoy's fragCoord and Godot's FRAGCOORD both have their origin at the bottom-left. "
        f"Use `vec2 fragCoord = {SHADERTOY_COORD['bottom']};`."
    ),
}
BARE_TEMPLATE = "Port this Shadertoy shader to a Godot 4 canvas_item shader.\n\n```glsl\n{source}\n```"
RULEBOOK_TEMPLATE = (
    "Port this Shadertoy shader to a Godot 4.7 canvas_item shader for a ColorRect that fills the viewport.\n"
    "\n"
    "Port contract:\n"
    "- Start with `shader_type canvas_item;` and do the work of mainImage in `void fragment()`. "
    "Write the colour to COLOR with alpha 1.0.\n"
    "- Use TIME wherever the shader uses iTime. Do not declare a uniform for time or resolution.\n"
    "- Compute the resolution inside fragment() as `vec2 res = 1.0 / SCREEN_PIXEL_SIZE;`. Never hard-code a size.\n"
    "- {origin_rule}\n"
    "- If the shader uses iMouse, declare `uniform vec4 iMouse;` and keep Shadertoy's meaning "
    "(pixels, bottom-left origin). The caller sets it.\n"
    "\n"
    "Porting rules:\n"
    "- TIME, FRAGCOORD, COLOR, UV, SCREEN_UV and SCREEN_PIXEL_SIZE are Godot built-ins. Never declare or redefine "
    "them as uniforms, variables, constants or parameters.\n"
    "- Use Godot 4 names only. Godot 3 names such as SCREEN_SIZE do not exist.\n"
    "- Keep helper functions, structs and constants at the top level, outside fragment(). A function cannot be "
    "defined inside another function.\n"
    "- SCREEN_PIXEL_SIZE and FRAGCOORD exist only inside fragment(). "
    "Pass res, or values made from it, to any helper function that needs iResolution.\n"
    "- Types are strict: write float literals with a decimal point (2.0, not 2), and never mix int and float "
    "in an assignment or an operator. Convert with float(i) and int(x).\n"
    "- Build matrices from column vectors: mat2(vec2(a, b), vec2(c, d)), not mat2(a, b, c, d). mat2(1.0) is the identity.\n"
    "- Integer division truncates as in GLSL. Do not mix int and float operands.\n"
    "- mod(x, y) is x - y * floor(x / y), as in GLSL, also for negative x. atan(y, x) takes y first, as in GLSL.\n"
    "- Constant arrays use braces: `const vec3 COLORS[2] = { vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0) };`.\n"
    "- Godot has no global variables except uniforms, varyings and constants. Turn a mutable global into a "
    "local variable in fragment() and pass it to helper functions as an inout parameter.\n"
    "- Structs work as in GLSL; declare them before use.\n"
    "- #define works as in GLSL, including macros with parameters.\n"
    "- Loops may have bounds computed at run time.\n"
    "- Keep the maths of the shader unchanged; change only what Godot needs.\n"
    "\n"
    "```glsl\n{source}\n```"
)
RETRY_TEMPLATE = (
    "Your port did not pass. The check reported:\n"
    "\n"
    "{feedback}\n"
    "\n"
    "Reply with the corrected complete port in one ```glsl code block."
)
# A reply cut off inside <think> has no closing tag; whatever follows the opening tag is thinking. Only at the start:
# prose such as "No <think> needed." before the code block is not a thinking block. A server that strips the opening
# tag returns the reasoning with a lone closing tag: everything up to it is thinking.
_THINK = re.compile(r"<think>.*?</think>|\A\s*<think>.*\Z|\A(?:(?!<think>).)*?</think>", re.DOTALL)
# An opening fence starts a line, up to three spaces in (CommonMark), so prose that mentions ``` before the code block
# is not read as the block. The closing fence is not anchored: a model may glue it to the last code line.
_FENCE = re.compile(r"^ {0,3}```[^\n`]*\n(.*?)```", re.DOTALL | re.MULTILINE)
_OPEN_FENCE = re.compile(r"^ {0,3}```[^\n`]*\n(.*)", re.DOTALL | re.MULTILINE)


def _fill(template: str, **values: str) -> str:
    # str.format would read the braces of GLSL examples in the templates as fields.
    for name, value in values.items():
        template = template.replace("{" + name + "}", value)
    return template


def user_prompt(source: str, style: str, origin: str) -> str:
    if style == "bare":
        return _fill(BARE_TEMPLATE, source=source.strip())
    if style == "rulebook":
        return _fill(RULEBOOK_TEMPLATE, origin_rule=ORIGIN_RULES[origin], source=source.strip())
    raise ValueError(f"unknown prompt style {style!r}; expected one of {PROMPT_STYLES}")


def first_messages(source: str, style: str, origin: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(source, style, origin)},
    ]


def retry_messages(source: str, style: str, origin: str, last_reply: str, feedback: str) -> list[dict[str, str]]:
    """The first turn, the model's last reply, and the harness feedback on it."""
    return [
        *first_messages(source, style, origin),
        {"role": "assistant", "content": last_reply},
        {"role": "user", "content": _fill(RETRY_TEMPLATE, feedback=feedback)},
    ]


def extract_port(reply: str) -> str:
    """The first fenced code block of a reply after any <think> block, the rest of a reply cut off inside that block,
    or the whole reply when it has no fence."""
    text = _THINK.sub("", reply)
    match = _FENCE.search(text) or _OPEN_FENCE.search(text)
    return (match.group(1) if match else text).strip() + "\n"


CREATE_KINDS = ("fullscreen", "material")
SHADER_TYPE_OF_KIND = {"fullscreen": "canvas_item", "material": "spatial"}
BRIEF_FIELDS = ("subject", "look", "motion", "interaction", "technique", "kind")
BRIEF_TEXT_FIELDS = BRIEF_FIELDS[:5]
BRIEF_MAX_WORDS = 170
CHANGE_REQUEST_MAX_WORDS = 60
JUDGE_RETRY_SUFFIX = "Reply with only the JSON object."
BRIEF_TEXT_LABELS = ("Subject: ", "Look and colours: ", "Motion: ", "Interaction: ", "Technique hints: ")
FRAME_LABEL = "Frame {number}: t = {time:.2f} s"
EDIT_FRAME_LABEL = "{side}, frame {number}: t = {time:.2f} s"
# The two feedback texts the coder reads at a retry when the check has no text of its own.
NO_SHADER_FEEDBACK = "no shader: the reply has no ```glsl code block"
COMPILE_FALLBACK_FEEDBACK = "compile: the shader did not compile"
IMOUSE_USED_ERROR = 'the shader reads iMouse, so interaction must say what the mouse does, not "none"'
IMOUSE_UNUSED_ERROR = 'the shader never reads iMouse, so interaction must be exactly "none"'

CREATE_SYSTEM_PROMPT = (
    "You write Godot 4 shaders. Reply with only the complete .gdshader source in one ```glsl code block."
)
GODOT_LANGUAGE_RULES = "\n".join(
    [
        "Godot shader language rules:",
        "- Never declare or redefine a Godot built-in, such as TIME, UV or COLOR, as a uniform, variable, constant or "
        "parameter.",
        "- Use Godot 4 names only. Godot 3 names such as SCREEN_SIZE do not exist.",
        "- Keep helper functions, structs and constants at the top level, outside fragment() and vertex(). "
        "A function cannot be defined inside another function.",
        "- Types are strict: write float literals with a decimal point (2.0, not 2), and never mix int and float "
        "in an assignment or an operator. Convert with float(i) and int(x).",
        "- Build matrices from column vectors: mat2(vec2(a, b), vec2(c, d)), not mat2(a, b, c, d). "
        "mat2(1.0) is the identity.",
        "- mod(x, y) is x - y * floor(x / y), as in GLSL, also for negative x. atan(y, x) takes y first, as in GLSL.",
        "- Constant arrays use braces: `const vec3 COLORS[2] = { vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0) };`.",
        "- Godot has no global variables except uniforms, varyings and constants. Turn a mutable global into a "
        "local variable and pass it to helper functions as an inout parameter.",
        "- Structs work as in GLSL; declare them before use.",
        "- #define works as in GLSL, including macros with parameters.",
        "- Loops may have bounds computed at run time.",
    ]
)
CANVAS_RULES = (
    "SCREEN_PIXEL_SIZE and FRAGCOORD exist only inside fragment(). "
    "Pass res, or values made from it, to any helper that needs the resolution."
)
_FULLSCREEN_CONTRACT_LINES = [
    "Write a Godot 4.7 canvas_item shader for a ColorRect that fills the viewport, from this brief.",
    "Start with `shader_type canvas_item;` and do the work in `void fragment()`. Write the colour to COLOR with alpha 1.0.",
    "Use TIME for time. Do not declare a uniform for time or resolution.",
    "Compute the resolution inside fragment() as `vec2 res = 1.0 / SCREEN_PIXEL_SIZE;`. Never hard-code a size.",
    "If the brief asks for mouse interaction, declare `uniform vec4 iMouse;`: xy is the pixel position with the origin "
    "at the bottom-left, as in Shadertoy. The caller sets it. Otherwise do not declare it.",
    "Give every other uniform a default value. The caller sets no other uniform.",
    "No textures: compute everything in the shader. For a 3D look, compute it per pixel, for example by ray marching.",
]
_MATERIAL_CONTRACT_LINES = [
    "Write a Godot 4.7 spatial shader for a ShaderMaterial on a mesh, from this brief. The test scene has a "
    "subdivided 4 x 4 plane and a sphere, one directional light and a procedural sky.",
    "Start with `shader_type spatial;`. Write the surface in `void fragment()`. Use `void vertex()` to move vertices.",
    "Use TIME for time. Do not declare a uniform for time. The material must change over time.",
    "Give every uniform a default value. The caller sets none.",
    "No textures: compute noise and patterns in the shader.",
]
# Keyed by the screen hints the box probe can allow (contract.SPATIAL_HINTS).
_SCREEN_HINT_LINES = {
    "hint_screen_texture": "You may read the screen behind the mesh with "
    "`uniform sampler2D screen_tex : hint_screen_texture;`.",
    "hint_depth_texture": "You may read the scene depth with `uniform sampler2D depth_tex : hint_depth_texture;`.",
}


def _material_contract_lines(refused: dict[str, tuple[str, str]], hints: tuple[str, ...]) -> list[str]:
    """The material contract: the fixed lines, then what the box probe refused and allowed. Raises KeyError for a hint
    with no line."""
    lines = list(_MATERIAL_CONTRACT_LINES)
    if refused:
        lines.append("Not available in this renderer; do not use: " + ", ".join(refused))
    return lines + [_SCREEN_HINT_LINES[hint] for hint in hints]


def _material_note(refused: dict[str, tuple[str, str]]) -> str:
    note = (
        "One spatial shader on a mesh: vertex displacement and surface outputs, lit by the scene's light and sky. "
        "No textures."
    )
    return note + (" Not available in this renderer: " + ", ".join(refused) + "." if refused else "")


FULLSCREEN_TEMPLATE = (
    "\n".join(_FULLSCREEN_CONTRACT_LINES)
    + "\n\n"
    + GODOT_LANGUAGE_RULES
    + "\n\n"
    + CANVAS_RULES
    + "\n\nBrief:\n{brief}"
)
MATERIAL_TEMPLATE = (
    "\n".join(_material_contract_lines(contract.SPATIAL_REFUSED, contract.SPATIAL_HINTS))
    + "\n\n"
    + GODOT_LANGUAGE_RULES
    + "\n\nBrief:\n{brief}"
)
EDIT_TEMPLATE = (
    "Change this Godot 4.7 {shader_type} shader as the change request says. Keep everything the request does not "
    "mention, and keep the contract the shader already follows.\n"
    "\n"
    "Change request:\n"
    "{change_request}\n"
    "\n"
    "```glsl\n{shader}\n```"
)
CREATE_RETRY_TEMPLATE = (
    "Your shader did not pass. The check reported:\n"
    "\n"
    "{feedback}\n"
    "\n"
    "Reply with the corrected complete shader in one ```glsl code block."
)
BRIEF_RETRY_TEMPLATE = "Your brief did not pass the check: {error}\nReply with only the corrected JSON object."

CHANGE_REQUEST_RULES = (
    "One change request: at most 60 words, in the imperative. Ask for one change, or one closely related group of "
    "changes. Say what to change and what to keep. Name colours, sizes and speeds concretely. "
    "No code, no backticks, no uniform or function names."
)
BRIEF_KIND_NOTES = {
    "fullscreen": "One fragment shader on a full-screen quad. Any 3D look is computed per pixel. "
    "The mouse is the only input. No textures.",
    "material": _material_note(contract.SPATIAL_REFUSED),
}
BRIEF_RULES = (
    "A brief has these fields:\n"
    "subject: what the image or material shows, at most 30 words\n"
    "look: look and colours: palette, contrast, lighting, style; name colours; at most 40 words\n"
    "motion: how it moves over time, with speeds in seconds; it must move; at most 30 words\n"
    'interaction: exactly "none" when nothing is interactive; otherwise, for a full-screen shader, how the mouse '
    "changes the image, and for a material, which uniforms a user can tune, each with its range; at most 25 words\n"
    "technique: technique hints: methods to use, for example ray marching, fbm noise, Fresnel, vertex displacement; "
    "at most 40 words\n"
    'kind: "fullscreen" or "material", equal to the kind the user picked\n'
    "The shader must move over time. Be concrete: name colours, scales and speeds in seconds.\n"
    "What the writer can do: {kind_note}"
)
_BRIEF_REPLY = (
    "Reply with only one JSON object with exactly these keys, in this order: "
    + ", ".join(BRIEF_FIELDS)
    + '. Every value is one string. The value of "kind" is "{kind}".'
)

PLANNER_SYSTEM = "You turn a request into a brief for a shader writer. Reply with only one JSON object."
PLANNER_TEMPLATE = "Request: {request}\nKind: {kind}\n\n" + BRIEF_RULES + "\n\n" + _BRIEF_REPLY
PLANNER_FOLLOW_UP_TEMPLATE = (
    "Current brief:\n{brief_json}\n"
    "\n"
    "The user's follow-up: {follow_up}\n"
    "\n" + CHANGE_REQUEST_RULES + "\n"
    "\n" + BRIEF_RULES + "\n"
    "\n"
    "Turn the follow-up into one change request for the shader writer, and update the brief so it describes the "
    "shader after the change.\n"
    "\n"
    'Reply with only one JSON object: {"change_request": "...", "brief": {...}}, where brief is the full updated '
    "brief with the same six keys in the same order and the same kind. Every value in it is one string."
)
CRITIC_SYSTEM = "You review renders of a shader against its brief. Reply with only one JSON object."
CRITIC_TEMPLATE = (
    "Brief:\n{brief}\n"
    "\n"
    "{frames}\n"
    "\n"
    "Find the single most important way the frames fall short of the brief: subject, look and colours, motion "
    "between frames, or composition. Write one change request that fixes it.\n"
    "\n" + CHANGE_REQUEST_RULES + "\n"
    "\n"
    'Reply with only one JSON object: {"change_request": "..."}'
)
JUDGE_SYSTEM = "You grade renders of a shader against its brief. Reply with only one JSON object."
JUDGE_TEMPLATE = (
    "Brief:\n{brief}\n"
    "\n"
    "{frames}\n"
    "\n"
    'Reply with only one JSON object: {"subject": true|false, "look": true|false, "score": 1-10, '
    '"reason": "at most 30 words"}\n'
    "subject: the frames clearly show the brief's subject.\n"
    "look: the colours and look match the brief.\n"
    "score: overall match, a whole number from 1 to 10, 10 is best."
)
JUDGE_EDIT_SYSTEM = (
    "You grade an edit of a shader: renders before and after it, against its change request. "
    "Reply with only one JSON object."
)
JUDGE_EDIT_TEMPLATE = (
    "Change request: {change_request}\n"
    "\n"
    "Before frames:\n"
    "{before_frames}\n"
    "\n"
    "After frames, at the same times:\n"
    "{after_frames}\n"
    "\n"
    'Reply with only one JSON object: {"applied": true|false, "kept": true|false, "score": 1-10, '
    '"reason": "at most 30 words"}\n'
    "applied: the after frames show the requested change.\n"
    "kept: what the request did not mention is still recognisably the same.\n"
    "score: how well the after frames make the requested change and keep the rest, a whole number from 1 to 10, "
    "10 is best."
)
BRIEF_FROM_SHADER_TEMPLATE = (
    "Request: {theme}\n"
    "\n"
    "Shader:\n"
    "```glsl\n{source}\n```\n"
    "\n"
    "{frames}\n"
    "\n" + BRIEF_RULES + "\n"
    "\n"
    "Write the brief the planner would write for this request, so that a writer who follows it produces this "
    "shader. Describe this shader's actual subject, look and colours, motion and interaction. Name the methods it "
    "uses as technique hints. If the shader reads iMouse, interaction says what the mouse does; if it never reads "
    'iMouse, interaction is exactly "none".\n'
    "\n" + _BRIEF_REPLY
)
BRIEF_FROM_MATERIAL_TEMPLATE = (
    "Request: {theme}\n"
    "\n"
    "Shader:\n"
    "```glsl\n{source}\n```\n"
    "\n"
    "{frames}\n"
    "\n" + BRIEF_RULES + "\n"
    "\n"
    "Write the brief the planner would write for this request, so that a writer who follows it produces this "
    "material. Describe this material's actual subject, look and colours, motion and interaction. Name the methods "
    "it uses as technique hints. If the shader declares uniforms a user can tune, interaction names them with their "
    'ranges; if it declares none, interaction is exactly "none".\n'
    "\n" + _BRIEF_REPLY
)
MATERIAL_THEMES_TEMPLATE = (
    "List 10 material themes for real-time 3D that are not in this list: {earlier_themes}\n"
    "For each theme, write 8 short requests (5 to 20 words) that ask for that material in different variations. "
    "Every material must move over time.{first_call_note}\n"
    "\n"
    'Reply with only a JSON array of objects: {"theme": "...", "requests": [8 strings]}'
)
MATERIAL_THEMES_FIRST_CALL_NOTE = " Include water, lava, frost and force field."
CREATE_TEACHER_ADDENDA = {
    "material-quality-v1": "Make it look good in a lit scene. Use ROUGHNESS, METALLIC, EMISSION or NORMAL_MAP where "
    "they fit. Keep detail visible at 640 x 360 pixels, and keep the motion smooth."
}
EDIT_KINDS = {
    "palette": "change the colours",
    "speed": "change how fast or how something moves",
    "add": "add one element",
    "remove": "remove or simplify one element",
    "scale": "change the size, density or count of something",
    "mood": "change the lighting, contrast or mood",
}
EDIT_TEACHER_TEMPLATE = (
    "Starting shader ({kind}):\n"
    "```glsl\n{shader}\n```\n"
    "\n"
    "Its brief:\n"
    "{brief}\n"
    "\n"
    "Kind of change: {edit_kind}\n"
    "\n" + CHANGE_REQUEST_RULES + "\n"
    "\n"
    "Write one change request of this kind that a user might make, then apply it. Keep everything the request does not "
    "mention, and keep the contract the shader already follows.\n"
    "Reply in exactly this format, with nothing before it:\n"
    "Change request: <the change request, on this one line>\n"
    "```glsl\n"
    "<the complete edited shader>\n"
    "```"
)
EVAL_MATERIAL_REQUESTS_TEMPLATE = (
    "Write 15 short requests (5 to 20 words) that a game developer might type to get an animated material for a 3D "
    "mesh. Each asks for a different material. Do not use any material in this list: {themes}\n"
    "\n"
    "Reply with only a JSON array of strings."
)
EVAL_CHANGE_REQUEST_TEMPLATE = (
    "Starting shader (theme: {theme}):\n"
    "```glsl\n{shader}\n```\n"
    "\n"
    "Kind of change: {edit_kind}\n"
    "\n" + CHANGE_REQUEST_RULES + "\n"
    "\n"
    "Write one change request of this kind that a user might make for this shader.\n"
    "\n"
    'Reply with only one JSON object: {"change_request": "..."}'
)
THEME_MATCH_TEMPLATE = (
    "Does this request ask for the same material as any theme in this list? Request: {request}\n"
    "Themes:\n"
    "{themes}\n"
    'Reply with only one JSON object: {"same": true or false, "theme": "the matching theme, or an empty string"}'
)
CREATE_FROZEN_NAMES = (
    "CREATE_SYSTEM_PROMPT",
    "GODOT_LANGUAGE_RULES",
    "CANVAS_RULES",
    "FULLSCREEN_TEMPLATE",
    "MATERIAL_TEMPLATE",
    "EDIT_TEMPLATE",
    "CREATE_RETRY_TEMPLATE",
    "NO_SHADER_FEEDBACK",
    "COMPILE_FALLBACK_FEEDBACK",
    "CHANGE_REQUEST_RULES",
    "BRIEF_RULES",
    "BRIEF_KIND_NOTES",
    "PLANNER_SYSTEM",
    "PLANNER_TEMPLATE",
    "PLANNER_FOLLOW_UP_TEMPLATE",
    "CRITIC_SYSTEM",
    "CRITIC_TEMPLATE",
    "JUDGE_SYSTEM",
    "JUDGE_EDIT_SYSTEM",
    "JUDGE_TEMPLATE",
    "JUDGE_EDIT_TEMPLATE",
    "JUDGE_RETRY_SUFFIX",
    "BRIEF_FROM_SHADER_TEMPLATE",
    "BRIEF_RETRY_TEMPLATE",
    "IMOUSE_USED_ERROR",
    "IMOUSE_UNUSED_ERROR",
    "THEME_MATCH_TEMPLATE",
    "MATERIAL_THEMES_TEMPLATE",
    "MATERIAL_THEMES_FIRST_CALL_NOTE",
    "CREATE_TEACHER_ADDENDA",
    "EDIT_KINDS",
    "EDIT_TEACHER_TEMPLATE",
    "EVAL_MATERIAL_REQUESTS_TEMPLATE",
    "EVAL_CHANGE_REQUEST_TEMPLATE",
    "SHADER_TYPE_OF_KIND",
    "BRIEF_FIELDS",
    "BRIEF_TEXT_LABELS",
    "FRAME_LABEL",
    "EDIT_FRAME_LABEL",
)

FIX_COMPILE_SYSTEM = (
    "You fix compile errors in Godot 4 shaders. Reply with only the complete fixed .gdshader source in one "
    "```glsl code block."
)
FIX_COMPILE_TEMPLATE = (
    "This Godot 4 shader does not compile. The compiler reported:\n"
    "\n"
    "{feedback}\n"
    "\n"
    "Fix only what the compiler reports. Keep every other line, the `shader_type` line and every uniform exactly "
    "as they are. Do not add features, change the look or restructure the code.\n"
    "\n"
    "Reply with the complete fixed shader in one ```glsl code block and nothing else.\n"
    "\n"
    "```glsl\n{shader}\n```"
)
FIX_COMPILE_RETRY_TEMPLATE = (
    "The shader still does not compile. The compiler reported:\n"
    "\n"
    "{feedback}\n"
    "\n"
    "Fix only what the compiler reports and keep everything else as it was. "
    "Reply with the complete fixed shader in one ```glsl code block and nothing else."
)
FIX_FROZEN_NAMES = ("FIX_COMPILE_SYSTEM", "FIX_COMPILE_TEMPLATE", "FIX_COMPILE_RETRY_TEMPLATE")
# Frozen apart from the Create set, so adding it left CREATE_FROZEN_NAMES and its hash as they were.
MATERIAL_BRIEF_FROZEN_NAMES = ("BRIEF_FROM_MATERIAL_TEMPLATE",)
THEME_PAIR_TEMPLATE = (
    "Would a shader written for this theme satisfy this request?\n"
    "Theme: {theme}\n"
    "Request: {request}\n"
    'Reply with only one JSON object: {"same": true if it would, false if it would not}'
)
THEME_PAIR_FROZEN_NAMES = ("THEME_PAIR_TEMPLATE",)


class BriefError(ValueError):
    """A planner reply is not a usable brief; the message is what the retry turn shows the planner."""


def has_code_block(reply: str) -> bool:
    """True exactly when `extract_port` reads a fenced block, closed or cut off, outside any <think> block."""
    text = _THINK.sub("", reply)
    return bool(_FENCE.search(text) or _OPEN_FENCE.search(text))


def image_part(path: str | Path) -> dict:
    return {"type": "image_url", "image_url": {"url": llm.FILE_URL_PREFIX + str(path)}}


def _first_json(reply: str, opener: str, kind: type, name: str):
    text = _THINK.sub("", reply)
    decoder = json.JSONDecoder()
    for match in re.finditer(re.escape(opener), text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if isinstance(value, kind):
            return value
    raise ValueError(f"the reply holds no JSON {name}")


def parse_json_reply(reply: str) -> dict:
    """The first JSON object after any <think> block, also inside a fence, ignoring trailing text."""
    return _first_json(reply, "{", dict, "object")


def parse_json_list(reply: str) -> list:
    """The first JSON array after any <think> block, also inside a fence, ignoring trailing text."""
    return _first_json(reply, "[", list, "array")


def brief_text(brief: dict) -> str:
    return "\n".join(label + brief[field] for label, field in zip(BRIEF_TEXT_LABELS, BRIEF_TEXT_FIELDS, strict=True))


def _require_kind(kind: str) -> None:
    if kind not in CREATE_KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {CREATE_KINDS}")


def parse_brief(reply: str, kind: str) -> dict:
    """The brief in `reply`, keys in BRIEF_FIELDS order. Raises BriefError for a reply that is not JSON, a missing or
    extra key, an empty field, a kind other than `kind`, or more than BRIEF_MAX_WORDS words in the text fields."""
    _require_kind(kind)
    try:
        brief = parse_json_reply(reply)
    except ValueError as error:
        raise BriefError(f"the reply is not a JSON object: {error}") from error
    missing = [key for key in BRIEF_FIELDS if key not in brief]
    extra = [key for key in brief if key not in BRIEF_FIELDS]
    if missing:
        raise BriefError(f"missing keys: {', '.join(missing)}")
    if extra:
        raise BriefError(f"extra keys: {', '.join(extra)}")
    empty = [key for key in BRIEF_FIELDS if not isinstance(brief[key], str) or not brief[key].strip()]
    if empty:
        raise BriefError(f"empty fields (each needs a non-empty string): {', '.join(empty)}")
    if brief["kind"] != kind:
        raise BriefError(f'kind is {brief["kind"]!r}; it must be "{kind}"')
    words = sum(len(brief[key].split()) for key in BRIEF_TEXT_FIELDS)
    if words > BRIEF_MAX_WORDS:
        raise BriefError(f"the five text fields hold {words} words; the limit is {BRIEF_MAX_WORDS}")
    return {key: brief[key] for key in BRIEF_FIELDS}


def parse_change_request(text: str) -> str:
    """The stripped change request. Raises ValueError when it is empty, has a backtick or runs over
    CHANGE_REQUEST_MAX_WORDS words."""
    request = text.strip()
    if not request:
        raise ValueError("the change request is empty")
    if "`" in request:
        raise ValueError("the change request has a backtick; it must name no code")
    words = len(request.split())
    if words > CHANGE_REQUEST_MAX_WORDS:
        raise ValueError(f"the change request has {words} words; the limit is {CHANGE_REQUEST_MAX_WORDS}")
    return request


_CHANGE_REQUEST_LABEL = "Change request: "


def parse_edit_teacher_reply(reply: str) -> tuple[str, str]:
    """(change request, shader) of an edit teacher's reply. The request is not length-checked; see
    `parse_change_request`. Raises ValueError when the first non-empty line lacks the label or no code block follows."""
    text = _THINK.sub("", reply).lstrip()
    first_line, _, rest = text.partition("\n")
    if not first_line.startswith(_CHANGE_REQUEST_LABEL):
        raise ValueError(f"the first line of the reply must start with {_CHANGE_REQUEST_LABEL!r}")
    if not has_code_block(rest):
        raise ValueError("no code block follows the change request")
    return first_line.removeprefix(_CHANGE_REQUEST_LABEL).strip(), extract_port(rest)


def _text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def _frame_parts(paths: list[str], times: list[float], side: str | None = None) -> list[dict]:
    """Labelled image parts; `side` ("Before" or "After") switches to the label of an edit judge's two blocks."""
    label = FRAME_LABEL if side is None else EDIT_FRAME_LABEL
    parts = []
    for number, (path, time) in enumerate(zip(paths, times, strict=True), start=1):
        parts += [_text_part(label.format(side=side, number=number, time=time)), image_part(path)]
    return parts


def _content_with_frames(template: str, texts: dict[str, str], **frames: list[dict]) -> list[dict]:
    """The template as content parts: each `{name}` slot of `frames` becomes its image parts and the text between
    slots has `texts` filled in."""
    slots = {"{" + name + "}": parts_of_slot for name, parts_of_slot in frames.items()}
    parts = []
    for chunk in re.split("(" + "|".join(map(re.escape, slots)) + ")", template):
        if chunk in slots:
            parts += slots[chunk]
        elif chunk.strip():
            parts.append(_text_part(_fill(chunk, **texts).strip("\n")))
    return parts


def create_messages(brief: dict, kind: str) -> list[dict]:
    _require_kind(kind)
    template = FULLSCREEN_TEMPLATE if kind == "fullscreen" else MATERIAL_TEMPLATE
    return [
        {"role": "system", "content": CREATE_SYSTEM_PROMPT},
        {"role": "user", "content": _fill(template, brief=brief_text(brief))},
    ]


def edit_messages(shader: str, change_request: str, kind: str) -> list[dict]:
    _require_kind(kind)
    user = _fill(
        EDIT_TEMPLATE, shader_type=SHADER_TYPE_OF_KIND[kind], change_request=change_request, shader=shader.strip()
    )
    return [{"role": "system", "content": CREATE_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _retry_messages(first: list[dict], last_reply: str, user_turn: str) -> list[dict]:
    return [*first, {"role": "assistant", "content": last_reply}, {"role": "user", "content": user_turn}]


def create_retry_messages(first_messages: list[dict], last_reply: str, feedback: str) -> list[dict]:
    return _retry_messages(first_messages, last_reply, _fill(CREATE_RETRY_TEMPLATE, feedback=feedback))


def brief_retry_messages(first_messages: list[dict], last_reply: str, error: str) -> list[dict]:
    return _retry_messages(first_messages, last_reply, _fill(BRIEF_RETRY_TEMPLATE, error=error))


def planner_messages(request: str, kind: str) -> list[dict]:
    _require_kind(kind)
    user = _fill(PLANNER_TEMPLATE, kind_note=BRIEF_KIND_NOTES[kind], kind=kind, request=request)
    return [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": user}]


def planner_follow_up_messages(brief: dict, follow_up: str) -> list[dict]:
    user = _fill(
        PLANNER_FOLLOW_UP_TEMPLATE,
        kind_note=BRIEF_KIND_NOTES[brief["kind"]],
        brief_json=json.dumps(brief),
        follow_up=follow_up,
    )
    return [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": user}]


def critic_messages(brief: dict, frame_paths: list[str], times: list[float]) -> list[dict]:
    content = _content_with_frames(
        CRITIC_TEMPLATE, {"brief": brief_text(brief)}, frames=_frame_parts(frame_paths, times)
    )
    return [{"role": "system", "content": CRITIC_SYSTEM}, {"role": "user", "content": content}]


def judge_messages(brief: dict, frame_paths: list[str], times: list[float]) -> list[dict]:
    content = _content_with_frames(
        JUDGE_TEMPLATE, {"brief": brief_text(brief)}, frames=_frame_parts(frame_paths, times)
    )
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": content}]


def judge_edit_messages(
    change_request: str, before_paths: list[str], after_paths: list[str], times: list[float]
) -> list[dict]:
    content = _content_with_frames(
        JUDGE_EDIT_TEMPLATE,
        {"change_request": change_request},
        before_frames=_frame_parts(before_paths, times, "Before"),
        after_frames=_frame_parts(after_paths, times, "After"),
    )
    return [{"role": "system", "content": JUDGE_EDIT_SYSTEM}, {"role": "user", "content": content}]


def brief_from_shader_messages(theme: str, source: str, frame_paths: list[str], times: list[float]) -> list[dict]:
    texts = {
        "kind_note": BRIEF_KIND_NOTES["fullscreen"],
        "kind": "fullscreen",
        "theme": theme,
        "source": source.strip(),
    }
    content = _content_with_frames(BRIEF_FROM_SHADER_TEMPLATE, texts, frames=_frame_parts(frame_paths, times))
    return [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": content}]


def brief_from_material_messages(theme: str, source: str, frame_paths: list[str], times: list[float]) -> list[dict]:
    texts = {"kind": "material", "theme": theme, "source": source.strip()}
    content = _content_with_frames(BRIEF_FROM_MATERIAL_TEMPLATE, texts, frames=_frame_parts(frame_paths, times))
    return [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": content}]


def material_themes_messages(earlier_themes: list[str], first_call: bool) -> list[dict]:
    user = _fill(
        MATERIAL_THEMES_TEMPLATE,
        first_call_note=MATERIAL_THEMES_FIRST_CALL_NOTE if first_call else "",
        earlier_themes=", ".join(earlier_themes) or "(none)",
    )
    return [{"role": "user", "content": user}]


def edit_teacher_messages(shader: str, brief: dict, kind: str, edit_kind: str) -> list[dict]:
    _require_kind(kind)
    user = _fill(
        EDIT_TEACHER_TEMPLATE,
        kind=kind,
        edit_kind=EDIT_KINDS[edit_kind],
        brief=brief_text(brief),
        shader=shader.strip(),
    )
    return [{"role": "user", "content": user}]


def eval_material_requests_messages(themes: list[str]) -> list[dict]:
    return [{"role": "user", "content": _fill(EVAL_MATERIAL_REQUESTS_TEMPLATE, themes=", ".join(themes))}]


def eval_change_request_messages(shader: str, theme: str, edit_kind: str) -> list[dict]:
    user = _fill(EVAL_CHANGE_REQUEST_TEMPLATE, theme=theme, edit_kind=EDIT_KINDS[edit_kind], shader=shader.strip())
    return [{"role": "user", "content": user}]


def theme_match_messages(request: str, themes: list[str]) -> list[dict]:
    user = _fill(THEME_MATCH_TEMPLATE, themes="\n".join(f"- {theme}" for theme in themes), request=request)
    return [{"role": "user", "content": user}]


def theme_pair_messages(request: str, theme: str) -> list[dict]:
    return [{"role": "user", "content": _fill(THEME_PAIR_TEMPLATE, theme=theme, request=request)}]


def fix_compile_messages(shader: str, feedback: str) -> list[dict]:
    user = _fill(FIX_COMPILE_TEMPLATE, feedback=feedback, shader=shader.strip())
    return [{"role": "system", "content": FIX_COMPILE_SYSTEM}, {"role": "user", "content": user}]


def fix_compile_retry_messages(first_messages: list[dict], reply: str, feedback: str) -> list[dict]:
    return _retry_messages(first_messages, reply, _fill(FIX_COMPILE_RETRY_TEMPLATE, feedback=feedback))


def _frozen_sha256(names: tuple[str, ...], sent: list[list[dict]]) -> str:
    texts = [globals()[name] for name in names]
    return hashlib.sha256(json.dumps([texts, sent], sort_keys=True).encode()).hexdigest()


def fix_prompt_sha256() -> str:
    """sha256 over the frozen fixer texts and the messages both fixer builders send for one fixed input."""
    first = fix_compile_messages("S", "F")
    return _frozen_sha256(FIX_FROZEN_NAMES, [first, fix_compile_retry_messages(first, "R", "G")])


def material_brief_prompt_sha256() -> str:
    """sha256 over the frozen material brief text and the messages its builder sends for one fixed input."""
    sent = brief_from_material_messages("T", "S", ["frame.png"], [1.0])
    return _frozen_sha256(MATERIAL_BRIEF_FROZEN_NAMES, [sent])


def theme_pair_prompt_sha256() -> str:
    """sha256 over the frozen pairwise theme text and the messages its builder sends for one fixed input."""
    return _frozen_sha256(THEME_PAIR_FROZEN_NAMES, [theme_pair_messages("R", "T")])


def create_prompt_sha256() -> str:
    """sha256 over every frozen Create text and over the messages each Create builder sends for one fixed input, so
    text assembled inside a builder (joins, labels, which turn is the system turn, where image parts sit) is covered."""
    brief = {"subject": "s", "look": "l", "motion": "m", "interaction": "none", "technique": "t", "kind": "fullscreen"}
    material = brief | {"kind": "material"}
    after, before, times = ["a1.png", "a2.png"], ["b1.png", "b2.png"], [0.5, 1.25]
    sent = [
        create_messages(brief, "fullscreen"),
        create_messages(material, "material"),
        edit_messages("S", "C", "fullscreen"),
        edit_messages("S", "C", "material"),
        create_retry_messages([], "R", "F"),
        brief_retry_messages([], "R", "E"),
        planner_messages("Q", "fullscreen"),
        planner_messages("Q", "material"),
        planner_follow_up_messages(brief, "U"),
        planner_follow_up_messages(material, "U"),
        critic_messages(brief, after, times),
        judge_messages(brief, after, times),
        judge_edit_messages("C", before, after, times),
        brief_from_shader_messages("T", "S", after, times),
        material_themes_messages([], True),
        material_themes_messages(["a", "b"], False),
        edit_teacher_messages("S", brief, "fullscreen", "palette"),
        edit_teacher_messages("S", material, "material", "palette"),
        eval_material_requests_messages(["a", "b"]),
        eval_change_request_messages("S", "T", "palette"),
        theme_match_messages("Q", ["a", "b"]),
    ]
    return _frozen_sha256(CREATE_FROZEN_NAMES, sent)
