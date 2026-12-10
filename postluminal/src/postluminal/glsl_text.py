"""Comment-aware lexing of GLSL text: comment stripping, tokens, and whole-identifier replacement."""

import re

_NUMBER = r"0[xX][0-9a-fA-F]+[uU]?|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fFuU]?"
_IDENTIFIER = r"[A-Za-z_]\w*"
_OPERATOR = r"<<=|>>=|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||\^\^|[-+*/%&|^]=|\S"
COMMENT = re.compile(r"//[^\r\n]*|/\*.*?\*/", re.DOTALL)
_TOKEN = re.compile(rf"{_NUMBER}|{_IDENTIFIER}|{_OPERATOR}")
# Comments and numbers are matched first so that `iTime` in a comment and `e5` in `1e5` are never identifiers.
_REPLACEABLE = re.compile(rf"{COMMENT.pattern}|{_NUMBER}|{_IDENTIFIER}", re.DOTALL)


def strip_comments(src: str) -> str:
    """The text with every comment character except newlines turned into a space, so offsets and lines hold."""
    return COMMENT.sub(lambda m: re.sub(r"[^\r\n]", " ", m.group(0)), src)


def tokens(src: str) -> list[str]:
    return _TOKEN.findall(strip_comments(src))


def replace_identifiers(src: str, mapping: dict[str, str]) -> str:
    """Replace whole identifiers outside comments; an identifier that only contains a key is left alone."""
    return _REPLACEABLE.sub(lambda m: mapping.get(m.group(0), m.group(0)), src)


def call_arguments(code: str, open_paren: int) -> tuple[list[tuple[int, int]], int] | None:
    """(start, end) spans of the top-level arguments of the call whose '(' is at open_paren, and the index after
    its ')'; None when the parentheses do not close. Pass comment-free text."""
    depth, start, spans = 0, open_paren + 1, []
    for i in range(open_paren, len(code)):
        ch = code[i]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
            if depth == 0:
                spans.append((start, i))
                return [_trimmed(code, s, e) for s, e in spans if code[s:e].strip()], i + 1
        elif ch == "," and depth == 1:
            spans.append((start, i))
            start = i + 1
    return None


def _trimmed(code: str, start: int, end: int) -> tuple[int, int]:
    while start < end and code[start].isspace():
        start += 1
    while end > start and code[end - 1].isspace():
        end -= 1
    return start, end
