from postluminal.glsl_text import call_arguments, replace_identifiers, strip_comments, tokens


def test_strip_comments_keeps_offsets_and_lines():
    src = "a // x\n/* b\n c */ d\n"
    out = strip_comments(src)
    assert len(out) == len(src) and out.count("\n") == src.count("\n")
    assert "x" not in out and "b" not in out and out.index("d") == src.index("d")


def test_tokens_split_numbers_operators_and_swizzles():
    assert tokens("p.xy += 1.5e-2 * vec2(3u, 0x1F); // c") == [
        "p",
        ".",
        "xy",
        "+=",
        "1.5e-2",
        "*",
        "vec2",
        "(",
        "3u",
        ",",
        "0x1F",
        ")",
        ";",
    ]


def test_replace_identifiers_is_whole_word_and_skips_comments_and_numbers():
    src = "float t = iTime + iTimeDelta + myiTime; // iTime\nfloat e = 1e5;"
    out = replace_identifiers(src, {"iTime": "TIME", "e5": "X"})
    assert out == "float t = TIME + iTimeDelta + myiTime; // iTime\nfloat e = 1e5;"


def test_call_arguments_splits_top_level_commas_only():
    code = "x = mix(a, g(b, c), d[i, 1] ) + 1.0;"
    spans, after = call_arguments(code, code.index("("))
    assert [code[s:e] for s, e in spans] == ["a", "g(b, c)", "d[i, 1]"] and code[after:] == " + 1.0;"
    assert call_arguments("f(a, (b)", 1) is None
    assert call_arguments("f( )", 1) == ([], 4)
