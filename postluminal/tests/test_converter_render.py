import json

import pytest

from postluminal.batch import PortJob, open_pair, score_job
from postluminal.converter import convert
from postluminal.evalsets import EVALSETS_DIR
from postluminal.godot_facts import FRAGCOORD_Y_BELOW_1_IS
from postluminal.handports import HANDPORTS_DIR
from postluminal.refcache import RefCache
from postluminal.render_spec import render_spec_for

pytestmark = pytest.mark.render
CONVERTIBLE = ("01_gradient_time", "03_rings_mouse_array", "13_cosine_palette", "16_struct_material", "26_mouse_click")


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    renderers = open_pair(0, tmp_path_factory.mktemp("convert"), 10.0)
    yield renderers
    renderers.close()


def _verdict(pair, cache_dir, slug):
    glsl = (HANDPORTS_DIR / f"{slug}.glsl").read_text()
    job = PortJob(slug, glsl, convert(glsl, FRAGCOORD_Y_BELOW_1_IS), int(slug[:2]), "iMouse" in glsl)
    return score_job(pair, RefCache(cache_dir), job)


@pytest.mark.parametrize("slug", CONVERTIBLE)
def test_converter_ports_plain_hand_ports(pair, tmp_path, slug):
    verdict = _verdict(pair, tmp_path, slug)
    assert verdict.passed, verdict.feedback


def test_converter_turns_scalar_matrices_into_columns_that_godot_accepts(pair, tmp_path):
    verdict = _verdict(pair, tmp_path, "17_define_macros")
    assert verdict.passed, verdict.feedback


def test_converter_leaves_a_mutable_global_for_godot_to_reject(pair):
    port = convert((HANDPORTS_DIR / "18_global_mutable.glsl").read_text(), FRAGCOORD_Y_BELOW_1_IS)
    errors = pair.godot.render(port, render_spec_for(18, False)).compile_errors
    assert errors and errors[0].line == port.splitlines().index("float gPulse;") + 1, errors


def test_converter_ports_a_shader_whose_dfdy_flips_under_the_y_flip(pair, tmp_path):
    rows = (EVALSETS_DIR / "set2.jsonl").read_text().splitlines()
    item = next(row for row in map(json.loads, rows) if row["id"] == "t-0227")
    job = PortJob(
        item["id"],
        item["source"],
        convert(item["source"], FRAGCOORD_Y_BELOW_1_IS),
        item["seed"],
        item["uses_mouse"],
    )
    verdict = score_job(pair, RefCache(tmp_path), job)
    assert verdict.passed, verdict.feedback
