"""The rule-based baseline: deterministic textual rules that port a Shadertoy shader to a Godot canvas_item shader.

It does not restructure code. Mutable globals and iResolution inside helper functions are left for Godot to reject.
"""

import re
from collections.abc import Callable

from postluminal.glsl_text import call_arguments, replace_identifiers, strip_comments
from postluminal.prompts import SHADERTOY_COORD

_VERSION_LINE = re.compile(r"^[ \t]*#[ \t]*version\b.*$", re.M)
_PRECISION_LINE = re.compile(r"^[ \t]*precision\s+\w+\s+\w+\s*;[ \t]*$", re.M)
_MAIN_IMAGE = re.compile(r"\bvoid\s+mainImage\s*\(([^)]*)\)")
_ARRAY_INITIALIZER = re.compile(r"=\s*\w+\s*\[\s*\d*\s*\]\s*\(")
_MATRIX = re.compile(r"\bmat([234])\s*\(")
_DFDY = re.compile(r"\bdFdy\s*\(")
_FRAGMENT = (
    "void fragment() {{\n"
    "    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;\n"
    "    vec4 shadertoy_color = vec4(0.0, 0.0, 0.0, 1.0);\n"
    "    mainImage(shadertoy_color, {coord}, vec3(res, 1.0));\n"
    "    COLOR = vec4(shadertoy_color.rgb, 1.0);\n"
    "}}\n"
)
Rewrite = Callable[[re.Match, list[str]], str | None]


class ConversionError(ValueError):
    """The source has no mainImage, so no rule applies."""


def _rewrite_calls_once(src: str, pattern: re.Pattern, rewrite: Rewrite) -> tuple[str, bool]:
    """One pass: each outermost call `pattern` finds (the match ends at its '(') replaced by rewrite(match, args), and
    whether any was.

    Calls are found on comment-blanked text, which keeps offsets, so commented-out code is never edited.
    """
    code = strip_comments(src)
    out, last = [], 0
    for match in pattern.finditer(code):
        found = call_arguments(code, match.end() - 1) if match.start() >= last else None
        new = found and rewrite(match, [src[a:b] for a, b in found[0]])
        if new:
            out.append(src[last : match.start()] + new)
            last = found[1]
    return "".join(out) + src[last:], bool(out)


def _rewrite_calls(src: str, pattern: re.Pattern, rewrite: Rewrite) -> str:
    """Rewrite calls until nothing changes, so a call inside another one's arguments is rewritten too."""
    changed = True
    while changed:
        src, changed = _rewrite_calls_once(src, pattern, rewrite)
    return src


def _braced_array(match: re.Match, args: list[str]) -> str:
    return "= { " + ", ".join(args) + " }"


def _column_matrix(match: re.Match, args: list[str]) -> str | None:
    size = int(match.group(1))
    if len(args) != size * size:
        return None
    columns = [f"vec{size}({', '.join(args[i : i + size])})" for i in range(0, len(args), size)]
    return f"mat{size}({', '.join(columns)})"


def _negate_dfdy(src: str) -> str:
    """Negate every dFdy call, nested ones included; the flipped y runs against Godot's screen-y derivative."""

    def negate(match: re.Match, args: list[str]) -> str:
        return f"(-dFdy({', '.join(_negate_dfdy(arg) for arg in args)}))"

    return _rewrite_calls_once(src, _DFDY, negate)[0]


def convert(glsl: str, origin: str) -> str:
    """The Godot port of a Shadertoy shader by textual rules; `origin` is godot_facts.FRAGCOORD_Y_BELOW_1_IS."""
    main = _MAIN_IMAGE.search(strip_comments(glsl))
    if main is None:
        raise ConversionError("no mainImage function")
    body = glsl[: main.start()] + f"void mainImage({main.group(1).strip()}, in vec3 iResolution)" + glsl[main.end() :]
    body = _PRECISION_LINE.sub("", _VERSION_LINE.sub("", body))
    body = replace_identifiers(body, {"iTime": "TIME"})
    body = _rewrite_calls(body, _ARRAY_INITIALIZER, _braced_array)
    body = _rewrite_calls(body, _MATRIX, _column_matrix)
    if origin == "top":
        body = _negate_dfdy(body)
    head = "shader_type canvas_item;\n"
    if re.search(r"\biMouse\b", strip_comments(glsl)):
        head += "uniform vec4 iMouse;\n"
    return head + body.rstrip() + "\n\n" + _FRAGMENT.format(coord=SHADERTOY_COORD[origin])
