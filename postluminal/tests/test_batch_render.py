import functools
from pathlib import Path

import numpy as np
import pytest

from postluminal.batch import PortJob, open_pair, score_jobs
from postluminal.constructs import detect_constructs
from postluminal.godot_renderer import GodotRenderer
from postluminal.handports import HandPort, iter_hand_ports
from postluminal.refcache import RefCache
from postluminal.reference import ReferenceRenderer
from postluminal.render_spec import render_spec_for

pytestmark = pytest.mark.render
ROOT = Path(__file__).parents[1]
HAND_PORTS = {hand_port.slug: hand_port for hand_port in iter_hand_ports()}
ENDLESS = (
    "shader_type canvas_item;\nvoid fragment() {\n    float x = 0.0;\n"
    "    for (int i = 0; i < 2000000000; i++) { x += sin(float(i) + TIME); }\n"
    "    COLOR = vec4(x, 0.0, 0.0, 1.0);\n}\n"
)


def _job(hand_port: HandPort, port: str | None = None) -> PortJob:
    constructs = tuple(detect_constructs(hand_port.glsl))
    port = hand_port.port if port is None else port
    return PortJob(
        hand_port.slug, hand_port.glsl, port, int(hand_port.slug[:2]), "iMouse" in hand_port.glsl, constructs
    )


def test_the_pool_passes_every_hand_port_and_survives_a_hang(tmp_path):
    hand_ports = list(HAND_PORTS.values())
    jobs = [_job(h) for h in hand_ports[:10]] + [_job(hand_ports[0], ENDLESS)] + [_job(h) for h in hand_ports[10:]]
    factory = functools.partial(open_pair, work_root=tmp_path / "work", timeout_s=10.0)
    verdicts = list(score_jobs(jobs, workers=3, cache=RefCache(tmp_path / "cache"), open_pair=factory))
    assert [v.item_id for v in verdicts] == [j.item_id for j in jobs]
    assert verdicts[10].failure == "timeout"
    assert [(v.item_id, v.failure, v.error) for i, v in enumerate(verdicts) if i != 10 and not v.passed] == []


def test_llvmpipe_thread_count_does_not_move_pixels(tmp_path, monkeypatch):
    job = _job(HAND_PORTS["14_raymarch_sphere"])
    spec = render_spec_for(job.seed, job.uses_mouse)
    frames = {}
    for threads in ("1", "4"):
        monkeypatch.setenv("LP_NUM_THREADS", threads)
        (tmp_path / threads).mkdir()
        with ReferenceRenderer() as ref, GodotRenderer(ROOT / "godot", tmp_path / threads) as godot:
            frames[threads] = ref.render(job.source, spec).frames + godot.render(job.port, spec).frames
    assert all(np.array_equal(a, b) for a, b in zip(frames["1"], frames["4"], strict=True))
