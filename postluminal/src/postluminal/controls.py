"""Controls for the pass rule: negative ones (deliberately wrong ports it must reject) and positive ones
(arithmetically different but equivalent ports it must accept)."""

import re
from dataclasses import replace

import numpy as np

from postluminal.glsl_text import COMMENT, call_arguments, strip_comments
from postluminal.render_spec import RenderSpec

CONTROL_NAMES = ("y_flip", "time_shift", "time_scale", "gamma", "constant", "static")
_FLOAT = re.compile(r"(?<![\w.])(\d+\.\d+)(?![\w.])")
_TRIVIAL = {0.0, 1.0}
REWRITE_NAMES = ("mix", "pow2", "fract", "mod", "normalize", "literal", "yflip")
_CALL_OPEN = {name: re.compile(rf"(?<![\w.]){name}\s*\(") for name in ("mix", "pow", "fract", "mod", "normalize")}
# A float literal needs a dot or an exponent; digits of an identifier or an int never match.
_FLOAT_LITERAL = r"(?<![\w.])(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?(?![\w.])|(?<![\w.])\d+[eE][+-]?\d+(?![\w.])"
# The first alternative matches a literal this rewrite already wrapped, so applying it twice changes nothing.
_WRAPPED_OR_FLOAT = re.compile(rf"\(\s*(?:{_FLOAT_LITERAL})\s*\*\s*3\.0\s*/\s*3\.0\s*\)|{_FLOAT_LITERAL}")
_YFLIP = re.compile(r"vec2\(\s*FRAGCOORD\.x\s*,\s*res\.y\s*-\s*FRAGCOORD\.y\s*\)")
# Rewrites that change how a correct port rounds without changing what it computes.
ROUNDING_NAMES = ("uv", "reciprocal", "reassociate", "inversesqrt")
_PREPROCESSOR = re.compile(r"^[ \t]*#[^\n]*(?:\\\n[^\n]*)*", re.MULTILINE)
# `/ y` where y is a float literal or an identifier with optional swizzle, and not the head of a call, an index or a longer swizzle.
_DIVISION = re.compile(
    rf"(?<![/*])/(?![/=*])\s*((?:{_FLOAT_LITERAL})|[A-Za-z_]\w*(?:\.[xyzwrgbastpq]+)?)(?!\s*[(\[\w.])"
)
_BRACKET_OPEN = re.compile(r"[(\[{]")
_EXPONENT_SIGN = re.compile(r"(?<=[\d.])[eE][+-](?=\d)")
_NOT_A_SUM = re.compile(r"[-*/?:<>=!&|^%~]")
# A piece of an expression ends at `;`, `,`, or a plain or compound assignment (`==`, `<=`, `>=`, `!=` are comparisons).
_STATEMENT_BREAK = re.compile(r"[;,]|(?<![=!<>])=(?!=)")
# A 1-ulp change in a coordinate can flip a hash that amplifies it (sin times a large constant) or one that mixes bits.
_SIN_HASH = re.compile(r"fract\s*\(\s*sin\s*\([^;\n]*\)\s*\*\s*\d{4,}(?:\.\d*)?")
_INT_HASH = re.compile(r"^[^\n]*\b\d+u\b[^\n]*(?:>>|\^)[^\n]*$|^[^\n]*(?:>>|\^)[^\n]*\b\d+u\b[^\n]*$", re.MULTILINE)


def perturb_constant(gd_src: str) -> str | None:
    """The port with its first float literal other than 0.0 and 1.0 scaled by 1.05, or None if it has none."""
    for match in _FLOAT.finditer(gd_src):
        value = float(match.group(1))
        if value in _TRIVIAL:
            continue
        return gd_src[: match.start()] + f"{value * 1.05:.6g}" + gd_src[match.end() :]
    return None


def gamma_shift(frame: np.ndarray) -> np.ndarray:
    return np.round(255.0 * (frame / 255.0) ** (1 / 1.1)).astype(np.uint8)


def shift_spec(spec: RenderSpec, dt: float) -> RenderSpec:
    return replace(spec, times=tuple(t + dt for t in spec.times))


def scale_spec(spec: RenderSpec, factor: float) -> RenderSpec:
    return replace(spec, times=tuple(t * factor for t in spec.times))


def static_spec(spec: RenderSpec) -> RenderSpec:
    return replace(spec, times=(spec.times[0],) * len(spec.times))


def _rewrite_calls(src: str, name: str, arity: int, build) -> str:
    """Replaces every call of `name` having `arity` arguments with build(args); arguments are rewritten first, so nested calls are covered."""
    code = strip_comments(src)
    out, pos = [], 0
    while match := _CALL_OPEN[name].search(code, pos):
        found = call_arguments(code, match.end() - 1)
        if found is None:
            raise ValueError("unbalanced parentheses")
        spans, after = found
        out.append(src[pos : match.start()])
        if len(spans) == arity:
            args = [
                _rewrite_calls(src[a:b], name, arity, build) for a, b in _untrimmed(code, match.end(), spans, after)
            ]
            out.append(build(args))
        else:
            out.append(_rewrite_between(src, match.start(), after, spans, name, arity, build))
        pos = after
    out.append(src[pos:])
    return "".join(out)


def _untrimmed(code: str, first: int, spans, after: int) -> list[tuple[int, int]]:
    """The argument spans including their surrounding whitespace, as the text between the commas."""
    starts = [first, *(code.index(",", end) + 1 for _, end in spans[:-1])]
    ends = [*(code.index(",", end) for _, end in spans[:-1]), after - 1]
    return list(zip(starts, ends, strict=True))


def _rewrite_between(src: str, start: int, end: int, spans, name: str, arity: int, build) -> str:
    """The call text with only its arguments rewritten, the text between them kept as written."""
    out, pos = [], start
    for a, b in spans:
        out.append(src[pos:a])
        out.append(_rewrite_calls(src[a:b], name, arity, build))
        pos = b
    out.append(src[pos:end])
    return "".join(out)


def _outside_comments(src: str, rewrite) -> str:
    out, pos = [], 0
    for m in COMMENT.finditer(src):
        out.append(rewrite(src[pos : m.start()]))
        out.append(m.group())
        pos = m.end()
    out.append(rewrite(src[pos:]))
    return "".join(out)


def rewrite_mix(src: str) -> str:
    return _rewrite_calls(
        src, "mix", 3, lambda a: f"(({a[0].strip()}) + (({a[1].strip()}) - ({a[0].strip()})) * ({a[2].strip()}))"
    )


def rewrite_pow2(src: str) -> str:
    # ponytail: only a literal exponent of 2.0 is squared; other forms of the same exponent (2, 2.00) stay as pow.
    def build(a):
        return f"(({a[0].strip()}) * ({a[0].strip()}))" if a[1].strip() == "2.0" else f"pow({','.join(a)})"

    return _rewrite_calls(src, "pow", 2, build)


def rewrite_fract(src: str) -> str:
    return _rewrite_calls(src, "fract", 1, lambda a: f"(({a[0].strip()}) - floor({a[0].strip()}))")


def rewrite_mod(src: str) -> str:
    return _rewrite_calls(
        src, "mod", 2, lambda a: f"(({a[0].strip()}) - ({a[1].strip()}) * floor(({a[0].strip()}) / ({a[1].strip()})))"
    )


def rewrite_normalize(src: str) -> str:
    return _rewrite_calls(src, "normalize", 1, lambda a: f"(({a[0].strip()}) / length({a[0].strip()}))")


def rewrite_literal(src: str) -> str:
    def wrap(match: re.Match) -> str:
        text = match.group()
        return text if text.startswith("(") or float(text) in _TRIVIAL else f"({text} * 3.0 / 3.0)"

    return _outside_comments(src, lambda code: _WRAPPED_OR_FLOAT.sub(wrap, code))


def rewrite_yflip(src: str) -> str:
    return _outside_comments(src, lambda code: _YFLIP.sub("(FRAGCOORD.xy * vec2(1.0, -1.0) + vec2(0.0, res.y))", code))


def _shielded(src: str, rewrite) -> str:
    """Applies rewrite to the source with comments and preprocessor lines swapped for opaque tokens, then restores them."""
    hidden: list[str] = []

    def hide(match: re.Match) -> str:
        hidden.append(match.group())
        return f"\x00{len(hidden) - 1}\x00"

    out = rewrite(_PREPROCESSOR.sub(hide, COMMENT.sub(hide, src)))
    for i in reversed(range(len(hidden))):
        out = out.replace(f"\x00{i}\x00", hidden[i])
    return out


def rewrite_uv(src: str) -> str:
    return _shielded(src, lambda code: _YFLIP.sub("(vec2(UV.x, 1.0 - UV.y) * res)", code))


def rewrite_reciprocal(src: str) -> str:
    return _shielded(src, lambda code: _DIVISION.sub(r"* (1.0 / \1)", code))


def _mask_groups(text: str) -> tuple[str, str]:
    """The text with each bracket group's content reassociated, and a same-length copy with those contents blanked to `_`."""
    real, masked, pos = [], [], 0
    while match := _BRACKET_OPEN.search(text, pos):
        close = _closing_bracket(text, match.start())
        inner = _reassociate(text[match.end() : close])
        real.append(text[pos : match.end()] + inner + text[close])
        masked.append(text[pos : match.end()] + "_" * len(inner) + text[close])
        pos = close + 1
    real.append(text[pos:])
    masked.append(text[pos:])
    return "".join(real), "".join(masked)


def _closing_bracket(src: str, open_index: int) -> int:
    depth = 0
    for i in range(open_index, len(src)):
        depth += (src[i] in "([{") - (src[i] in ")]}")
        if depth == 0:
            return i
    raise ValueError("unbalanced brackets")


def _regroup_chain(piece: str, masked: str) -> str:
    """a + b + c -> a + (b + c) when the piece is nothing but three or more terms joined by `+`."""
    flat = _EXPONENT_SIGN.sub("e_", masked)
    pluses = [m.start() for m in re.finditer(r"\+", flat)]
    if len(pluses) < 2 or _NOT_A_SUM.search(flat):
        return piece
    bounds = [-1, *pluses, len(flat)]
    if any(not flat[bounds[i] + 1 : bounds[i + 1]].strip() for i in range(len(bounds) - 1)):
        return piece
    tail = piece[pluses[-2] + 1 :]
    return f"{piece[: pluses[-2] + 1]}{tail[: len(tail) - len(tail.lstrip())]}({tail.strip()}){tail[len(tail.rstrip()) :]}"


def _reassociate(text: str) -> str:
    real, masked = _mask_groups(text)
    out, pos = [], 0
    for delimiter in (*_STATEMENT_BREAK.finditer(masked), None):
        end = delimiter.start() if delimiter else len(masked)
        out.append(_regroup_chain(real[pos:end], masked[pos:end]))
        if delimiter:
            out.append(delimiter.group())
            pos = delimiter.end()
    return "".join(out)


def rewrite_reassociate(src: str) -> str:
    return _shielded(src, _reassociate)


def classify_hash(glsl: str) -> tuple[str, str | None]:
    """('sin_hash' | 'int_hash' | 'none', the matched snippet) of a GLSL source, comments ignored."""
    code = COMMENT.sub("", glsl)
    if match := _SIN_HASH.search(code):
        return "sin_hash", match.group()
    if match := _INT_HASH.search(code):
        return "int_hash", match.group().strip()
    return "none", None


def rewrite_inversesqrt(src: str) -> str:
    return _shielded(
        src,
        lambda code: _rewrite_calls(
            code,
            "normalize",
            1,
            lambda a: f"(({a[0].strip()}) * inversesqrt(dot(({a[0].strip()}), ({a[0].strip()}))))",
        ),
    )


_REWRITES = {
    "mix": rewrite_mix,
    "pow2": rewrite_pow2,
    "fract": rewrite_fract,
    "mod": rewrite_mod,
    "normalize": rewrite_normalize,
    "literal": rewrite_literal,
    "yflip": rewrite_yflip,
    "uv": rewrite_uv,
    "reciprocal": rewrite_reciprocal,
    "reassociate": rewrite_reassociate,
    "inversesqrt": rewrite_inversesqrt,
}


def apply_rewrites(src: str, names) -> tuple[str, list[str]]:
    """The source with the named rewrites applied in REWRITE_NAMES then ROUNDING_NAMES order, and the names whose rewrite changed the text."""
    changed = []
    for name in (n for n in (*REWRITE_NAMES, *ROUNDING_NAMES) if n in names):
        rewritten = _REWRITES[name](src)
        if rewritten != src:
            changed.append(name)
        src = rewritten
    return src, changed
