"""The port contract's harness side: pinning Godot's TIME through a uniform the harness sets."""

import re

from postluminal.glsl_text import replace_identifiers, strip_comments

TIME_UNIFORM = "postluminal_time"
SHADER_TYPES = ("canvas_item", "spatial")

# Features the probe refused and screen hints it allowed, in probe order (results/spatial_support.json); tests keep them equal.
SPATIAL_REFUSED: dict[str, tuple[str, str]] = {
    "SSS_STRENGTH": (r"\bSSS_STRENGTH\b", "has no effect in the Compatibility renderer"),
    "hint_normal_roughness_texture": (r"\bhint_normal_roughness_texture\b", "does not compile here"),
}
SPATIAL_HINTS: tuple[str, ...] = ("hint_screen_texture", "hint_depth_texture")

_SHADER_TYPE = re.compile(r"shader_type\s+([A-Za-z_]+)\s*;")
_SHADER_TYPE_WORD = re.compile(r"\bshader_type\b")
_RESERVED = re.compile(rf"\b{TIME_UNIFORM}\b")
# Group 1 is what follows the uniform's name up to `;` or `=`: its hint list.
_SAMPLER_UNIFORM = re.compile(r"\buniform\s+(?:(?:lowp|mediump|highp)\s+)?[iu]?sampler\w+\s+\w+([^;=]*)")


class ContractError(ValueError):
    """A port breaks the port contract in a way the harness cannot render; `line` is where, if it has one."""

    def __init__(self, message: str, line: int | None = None):
        super().__init__(message)
        self.line = line


class MalformedShaderType(ContractError):
    """`shader_type` appears but not as a complete statement; Godot's own parse error is the better feedback."""


def _line_of(src: str, offset: int) -> int:
    return src.count("\n", 0, offset) + 1


def rewrite_time(gd_src: str, shader_type: str = "canvas_item") -> str:
    """Return the shader with TIME replaced by the harness uniform, declared on the shader_type line.

    Declaring it on that line keeps every line number, so Godot's errors point at the model's lines.
    Raises ValueError for a `shader_type` outside SHADER_TYPES.
    """
    if shader_type not in SHADER_TYPES:
        raise ValueError(f"shader_type {shader_type!r} is not one of {SHADER_TYPES}")
    code = strip_comments(gd_src)
    reserved = _RESERVED.search(code)
    if reserved:
        raise ContractError(f"'{TIME_UNIFORM}' is a reserved name", _line_of(code, reserved.start()))
    head = _SHADER_TYPE.search(code)
    if head is None:
        # With no shader_type at all Godot reports no line (and draws the placeholder colour), so the harness names it.
        if _SHADER_TYPE_WORD.search(code):
            raise MalformedShaderType("the port has a malformed shader_type statement")
        raise ContractError(f"the port has no shader_type statement; start with 'shader_type {shader_type};'", 1)
    if head.group(1) != shader_type:
        raise ContractError(f"shader_type must be {shader_type}", _line_of(code, head.start()))
    declared = gd_src[: head.end()] + f" uniform float {TIME_UNIFORM};" + gd_src[head.end() :]
    return replace_identifiers(declared, {"TIME": TIME_UNIFORM})


def check_spatial(gd_src: str) -> None:
    """Raise ContractError, at the line of the first refused feature in the code, for a spatial material the harness cannot render.

    A sampler uniform with no hint from SPATIAL_HINTS is refused after the features: the harness binds no textures.
    """
    code = strip_comments(gd_src)
    found = [
        (match.start(), name, reason)
        for name, (pattern, reason) in SPATIAL_REFUSED.items()
        if (match := re.search(pattern, code))
    ]
    if found:
        offset, name, reason = min(found)
        raise ContractError(
            f"'{name}' is not available in this harness: {reason}; leave it out", _line_of(code, offset)
        )
    for sampler in _SAMPLER_UNIFORM.finditer(code):
        if not any(re.search(rf"\b{hint}\b", sampler.group(1)) for hint in SPATIAL_HINTS):
            raise ContractError(
                "this harness binds no textures; compute the pattern in the shader", _line_of(code, sampler.start())
            )
