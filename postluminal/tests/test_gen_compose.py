import json
import os
import random
import re
import subprocess
import sys
from collections import Counter

import pytest

from postluminal.constructs import CONSTRUCTS, detect_constructs
from postluminal.gen import parts
from postluminal.gen.compose import (
    EVAL_ANCHORS,
    HELD_OUT_PAIRS,
    HELD_OUT_PARTS,
    INJECTORS,
    TEMPLATES,
    Program,
    compose_item,
)

TRAIN = [compose_item(seed, "train") for seed in range(1500)]
EVAL = [compose_item(seed, "eval") for seed in range(800)]
_SMOOTHSTEP_LITERALS = re.compile(r"smoothstep\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,")


def test_injectors_cover_every_construct():
    assert tuple(INJECTORS) == CONSTRUCTS


@pytest.mark.parametrize("construct", CONSTRUCTS)
def test_each_injector_plants_its_construct(construct):
    for seed in range(6):
        program = Program(body=["vec3 col = vec3(uv, 0.5);"])
        INJECTORS[construct](random.Random(seed), program)
        assert construct in detect_constructs(program.source())


def test_same_seed_same_item_in_another_process():
    code = "import json; from postluminal.gen.compose import compose_item; print(json.dumps([compose_item(s, 'eval') for s in range(20)]))"
    env = {**os.environ, "PYTHONHASHSEED": "12345"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True).stdout
    assert json.loads(out) == EVAL[:20]


def test_train_never_holds_held_out_content():
    for item in TRAIN:
        assert item["held_out"] == []
        assert not set(item["parts"]) & set(HELD_OUT_PARTS)
        assert not any(set(pair) <= set(item["constructs"]) for pair in HELD_OUT_PAIRS)


def test_every_eval_item_holds_held_out_content_and_every_anchor_appears():
    seen = Counter(label for item in EVAL for label in item["held_out"])
    assert all(item["held_out"] for item in EVAL)
    for anchor in EVAL_ANCHORS:
        assert seen[anchor if isinstance(anchor, str) else "+".join(anchor)] >= 20


def test_train_covers_every_construct_template_and_train_part():
    constructs = Counter(c for item in TRAIN for c in item["constructs"])
    labels = Counter(label for item in TRAIN for label in item["parts"])
    assert all(constructs[c] >= 50 for c in CONSTRUCTS)
    assert {item["template"] for item in TRAIN} == set(TEMPLATES)
    train_parts = {p.label for kind in parts.LIBRARY.values() for p in kind.values()} - set(HELD_OUT_PARTS)
    assert all(labels[label] >= 20 for label in train_parts)


def test_records_are_consistent_and_avoid_unsupported_inputs():
    for item in TRAIN[:300] + EVAL[:300]:
        src = item["source"]
        assert "void mainImage(out vec4 fragColor, in vec2 fragCoord)" in src
        assert item["uses_mouse"] == ("iMouse" in src) == ("imouse" in item["constructs"])
        assert item["constructs"] == detect_constructs(src)
        assert not re.search(r"\b(texture|iChannel\d|iFrame|iDate|dFdx|dFdy|fwidth)\b", src)
        for low, high in _SMOOTHSTEP_LITERALS.findall(src):
            assert float(low) < float(high), "smoothstep with edge0 >= edge1 is undefined in GLSL"


def test_unknown_split_is_refused():
    with pytest.raises(ValueError, match="split"):
        compose_item(1, "test")
