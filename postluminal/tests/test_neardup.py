from postluminal.neardup import NearDupIndex, canonical_tokens, jaccard, shingles

WAVE = (
    "float wave(float x) {\n    return sin(x * 3.0);\n}\n"
    "void mainImage(out vec4 fragColor, in vec2 fragCoord) {\n"
    "    vec2 uv = fragCoord / iResolution.xy;\n"
    "    fragColor = vec4(vec3(wave(uv.x + iTime)), 1.0);\n"
    "}\n"
)
CIRCLE = (
    "void mainImage(out vec4 fragColor, in vec2 fragCoord) {\n"
    "    vec2 p = (2.0 * fragCoord - iResolution.xy) / iResolution.y;\n"
    "    float d = length(p) - 0.5 + 0.1 * sin(iTime);\n"
    "    vec3 col = mix(vec3(0.1, 0.2, 0.3), vec3(1.0, 0.8, 0.2), step(d, 0.0));\n"
    "    fragColor = vec4(col, 1.0);\n"
    "}\n"
)


def test_canonical_tokens_keep_keywords_builtins_and_uniforms():
    assert canonical_tokens("float a = sin(iTime) + b; // a") == [
        "float",
        "v0",
        "=",
        "sin",
        "(",
        "iTime",
        ")",
        "+",
        "v1",
        ";",
    ]


def test_a_renamed_reformatted_copy_is_a_near_duplicate():
    copy = WAVE.replace("wave", "ripple").replace("uv", "st").replace("fragColor", "O").replace("fragCoord", "U")
    copy = "// my version\n" + copy.replace("    ", "\t")
    index = NearDupIndex()
    index.add(WAVE)
    assert jaccard(shingles(WAVE), shingles(copy)) == 1.0
    assert index.is_near_dup(copy)


def test_a_different_shader_is_not_a_near_duplicate():
    index = NearDupIndex()
    index.add(WAVE)
    assert not index.is_near_dup(CIRCLE)
    index.add(CIRCLE)
    assert len(index) == 2


def test_changed_constants_throughout_break_near_duplication():
    changed = (
        CIRCLE.replace("0.5", "0.42")
        .replace("0.1", "0.15")
        .replace("0.2", "0.25")
        .replace("0.8", "0.7")
        .replace("2.0", "1.5")
    )
    assert jaccard(shingles(CIRCLE), shingles(changed)) < 0.8
