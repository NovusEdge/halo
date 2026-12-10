import pytest

from postluminal.gen import parts
from postluminal.gen.compose import SPLITS, compose_item
from postluminal.gen.filter import generate_items, keep_shaders
from postluminal.handports import iter_hand_ports
from postluminal.refcache import RefCache
from postluminal.reference import ReferenceRenderer
from postluminal.score import port_verdict, worst_stats

pytestmark = pytest.mark.render

MAIN = "void mainImage(out vec4 fragColor, in vec2 fragCoord) {{ {body} }}"
GRAIN = "fragColor = vec4(vec3(fract(sin(dot(fragCoord + iTime, vec2(12.9898, 78.233))) * 43758.5453)), 1.0);"


def _candidate(name, body):
    return {"id": name, "seed": 1, "uses_mouse": False, "source": MAIN.format(body=body)}


@pytest.mark.parametrize("variant", parts.HASH_VARIANTS)
def test_generator_output_is_strict_es300_with_either_hash(monkeypatch, variant):
    monkeypatch.setattr(parts, "HASH_VARIANT", variant)
    with ReferenceRenderer() as renderer:
        for split in SPLITS:
            for seed in range(100):
                assert renderer.es300_errors(compose_item(seed, split)["source"]) is None, (variant, split, seed)


def test_generate_items_is_deterministic_and_every_item_holds_out(tmp_path):
    first, reasons, _ = generate_items("eval", 9, 12, workers=2, cache=RefCache(tmp_path))
    again, _, _ = generate_items("eval", 9, 12, workers=1, cache=RefCache(tmp_path))
    assert len(first) == 12 and [i["id"] for i in first] == [i["id"] for i in again]
    assert all(item["held_out"] for item in first)
    # Plan 3 reads the tag on every item; an eval item that is fragile never survives.
    assert all(item["rounding_fragile"] is False for item in first)
    assert set(reasons) <= {"es300", "render", "blank", "static", "fragile", "near_dup"}


def test_each_filter_rejects_its_case(tmp_path):
    kept = compose_item(5, "eval")
    candidates = [
        _candidate("es300", "float x = 1; fragColor = vec4(x);"),
        _candidate("blank", "fragColor = vec4(0.2, 0.2, 0.2, 1.0);"),
        _candidate("static", "fragColor = vec4(fragCoord.x / iResolution.x, 0.3, 0.5, 1.0);"),
        _candidate("fragile", GRAIN),
    ]
    survivors, reasons, fragile = keep_shaders(
        [*candidates, kept], count=None, workers=1, cache=RefCache(tmp_path), prior_sources=[kept["source"]]
    )
    assert survivors == []
    assert reasons == {"es300": 1, "blank": 1, "static": 1, "fragile": 1, "near_dup": 1}
    assert sum(fragile.values()) >= 1


def test_train_keeps_a_fragile_candidate_and_tags_it(tmp_path):
    grain = _candidate("fragile", GRAIN)
    survivors, reasons, fragile = keep_shaders(
        [grain], count=None, workers=1, cache=RefCache(tmp_path), tag_fragile=True
    )
    assert survivors == [{**grain, "rounding_fragile": True}] and not reasons and sum(fragile.values()) == 1


def test_hand_ports_hold_under_their_own_perturbed_render(tmp_path):
    cache, failures = RefCache(tmp_path), {}
    with ReferenceRenderer() as renderer:
        for hand in iter_hand_ports():
            normal = cache.frames(renderer, hand.glsl, hand.spec)
            shifted = cache.frames(renderer, hand.glsl, hand.spec, perturbed=True)
            verdict = port_verdict(normal, shifted, compiled=True)
            if not verdict.passed:
                failures[hand.slug] = worst_stats(verdict.diffs)
    assert not failures, failures
