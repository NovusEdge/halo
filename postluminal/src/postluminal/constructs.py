"""Detects the porting constructs of spec section 3 in Shadertoy GLSL, so every result can be split by them."""

import re

from postluminal.glsl_text import call_arguments, strip_comments

CONSTRUCTS = (
    "int_float",
    "mod",
    "atan2",
    "const_array",
    "mutable_global",
    "struct",
    "define_object",
    "define_function",
    "imouse",
    "loop_nonconst",
    "resolution_in_helper",
    "mat_scalars",
)
# Reported at scoring time only: the frozen eval sets do not list them and the generator does not inject them.
REPORT_ONLY = ("derivative",)
REPORTED_CONSTRUCTS = (*CONSTRUCTS, *REPORT_ONLY)
_TYPE_WORDS = frozenset(
    {"float", "int", "uint", "bool", "vec2", "vec3", "vec4", "ivec2", "ivec3", "ivec4", "uvec2", "uvec3", "uvec4"}
    | {"bvec2", "bvec3", "bvec4", "mat2", "mat3", "mat4"}
)
_NOT_DECLARATIONS = frozenset({"const", "uniform", "in", "out", "varying", "precision", "layout"})
_PREPROCESSOR_LINE = re.compile(r"^[ \t]*#.*$", re.M)
_LOOP_COUNTER = re.compile(r"\bfor\s*\(\s*int\s+\w+\s*=\s*-?\d+\s*;")
_INT_TYPE = re.compile(r"\b(?:int|uint|[iu]vec[234])\b")
_DERIVATIVE = re.compile(r"\b(?:dFdx|dFdy|fwidth)\s*\(")
_MOD = re.compile(r"\bmod\s*\(")
_ATAN = re.compile(r"\batan\s*\(")
_MATRIX = re.compile(r"\bmat([234])\s*\(")
_CONST_ARRAY = re.compile(r"\bconst\s+(?:(?:lowp|mediump|highp)\s+)?\w+\s+\w+\s*\[")
_STRUCT = re.compile(r"\bstruct\s+(\w+)\s*\{")
_DEFINE_FUNCTION = re.compile(r"^[ \t]*#[ \t]*define[ \t]+\w+\(", re.M)
_DEFINE_OBJECT = re.compile(r"^[ \t]*#[ \t]*define[ \t]+\w+(?![\w(])", re.M)
_IMOUSE = re.compile(r"\biMouse\b")
_FOR_BOUND = re.compile(r"\bfor\s*\([^;]*;\s*\w+\s*(?:<=?|>=?|!=)\s*([^;]+?)\s*;")
_WHILE = re.compile(r"\bwhile\s*\(")
_NUMBER = re.compile(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[uU]?")
_CONSTANT_NAME = re.compile(
    r"^[ \t]*#[ \t]*define[ \t]+(\w+)[ \t]+-?[\d.]+[uU]?[ \t]*$|\bconst\s+(?:int|uint|float)\s+(\w+)\s*=\s*-?[\d.]+[uU]?\s*;",
    re.M,
)
_DECLARATION = re.compile(r"^(?:(?:lowp|mediump|highp)\s+)?(\w+)\s+\w+\s*(?:\[[^\]]*\])?\s*(?:=|,|$)", re.S)
_FUNCTION_NAME = re.compile(r"(\w+)\s*\([^()]*\)\s*$")


def _top_level(code: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Top-level statements that end in ';', and (header, body) for each top-level braced block."""
    code = _PREPROCESSOR_LINE.sub("", code)
    statements, blocks = [], []
    depth, last, body_start, head = 0, 0, 0, ""
    for i, ch in enumerate(code):
        if ch == "{":
            if depth == 0:
                head, body_start = code[last:i].strip(), i + 1
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                blocks.append((head, code[body_start:i]))
                last = i + 1
        elif ch == ";" and depth == 0:
            statements.append(code[last:i].strip())
            last = i + 1
    return [s for s in statements if s], blocks


def _arguments(code: str, pattern: re.Pattern) -> list[tuple[re.Match, list[str]]]:
    calls = []
    for match in pattern.finditer(code):
        found = call_arguments(code, match.end() - 1)
        if found is not None:
            calls.append((match, [code[a:b] for a, b in found[0]]))
    return calls


def _has_atan2(code: str) -> bool:
    return any(len(args) == 2 for _, args in _arguments(code, _ATAN))


def _has_scalar_matrix(code: str) -> bool:
    """A matrix built from anything but column vectors or one diagonal value, which Godot refuses."""
    return any(len(args) not in (1, int(match.group(1))) for match, args in _arguments(code, _MATRIX))


def _has_mutable_global(statements: list[str], struct_names: set[str]) -> bool:
    for statement in statements:
        if statement.split()[0] in _NOT_DECLARATIONS:
            continue
        match = _DECLARATION.match(statement)
        if match and (match.group(1) in _TYPE_WORDS or match.group(1) in struct_names):
            return True
    return False


def _has_nonconst_loop(code: str) -> bool:
    if _WHILE.search(code):
        return True
    constants = {a or b for a, b in _CONSTANT_NAME.findall(code)}
    return any(not _NUMBER.fullmatch(bound) and bound not in constants for bound in _FOR_BOUND.findall(code))


def _has_resolution_in_helper(blocks: list[tuple[str, str]]) -> bool:
    for head, body in blocks:
        name = _FUNCTION_NAME.search(head)
        if name and name.group(1) != "mainImage" and re.search(r"\biResolution\b", body):
            return True
    return False


def detect_constructs(glsl: str) -> list[str]:
    """The constructs present in a Shadertoy shader, in CONSTRUCTS order."""
    code = strip_comments(glsl)
    statements, blocks = _top_level(code)
    found = {
        "int_float": bool(_INT_TYPE.search(_LOOP_COUNTER.sub("", code))),
        "mod": bool(_MOD.search(code)),
        "atan2": _has_atan2(code),
        "const_array": bool(_CONST_ARRAY.search(code)),
        "mutable_global": _has_mutable_global(statements, set(_STRUCT.findall(code))),
        "struct": bool(_STRUCT.search(code)),
        "define_object": bool(_DEFINE_OBJECT.search(code)),
        "define_function": bool(_DEFINE_FUNCTION.search(code)),
        "imouse": bool(_IMOUSE.search(code)),
        "loop_nonconst": _has_nonconst_loop(code),
        "resolution_in_helper": _has_resolution_in_helper(blocks),
        "mat_scalars": _has_scalar_matrix(code),
    }
    return [name for name in CONSTRUCTS if found[name]]


def report_only_tags(glsl: str) -> list[str]:
    return ["derivative"] if _DERIVATIVE.search(strip_comments(glsl)) else []
