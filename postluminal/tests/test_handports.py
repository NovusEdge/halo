import pytest

from postluminal.godot_renderer import GodotRenderer
from postluminal.handports import HANDPORTS_DIR, iter_hand_ports
from postluminal.reference import ReferenceRenderer
from postluminal.score import PIXEL_TOLERANCE, is_static, port_verdict

PORTS = list(iter_hand_ports())


@pytest.fixture(scope="module")
def renderers(tmp_path_factory):
    with (
        ReferenceRenderer() as ref,
        GodotRenderer(HANDPORTS_DIR.parent / "godot", tmp_path_factory.mktemp("hp")) as godot,
    ):
        yield ref, godot


def test_there_are_thirty_pairs():
    assert len(PORTS) == 30
    assert len({p.slug for p in PORTS}) == 30
    assert all(p.spec.mouse_fracs == () or "iMouse" in p.glsl for p in PORTS)


@pytest.mark.render
@pytest.mark.parametrize("hand_port", PORTS, ids=lambda p: p.slug)
def test_hand_port_passes_and_animates(renderers, hand_port):
    ref_r, godot_r = renderers
    ref = ref_r.render(hand_port.glsl, hand_port.spec)
    assert ref.error is None, ref.error
    assert not is_static(ref.frames, hand_port.spec.frame_keys())
    got = godot_r.render(hand_port.port, hand_port.spec)
    assert got.compile_errors == [], got.compile_errors
    verdict = port_verdict(ref.frames, got.frames, compiled=True)
    worst = min(verdict.diffs, key=lambda d: d.shares[PIXEL_TOLERANCE])
    assert verdict.passed, (worst.shares[PIXEL_TOLERANCE], worst.mean_abs)
