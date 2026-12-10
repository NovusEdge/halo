import numpy as np
import pytest

from postluminal.refcache import RefCache, SourceRenderError, cache_key
from postluminal.reference import _FRAGMENT, _FRAGMENT_PERTURBED, ReferenceResult
from postluminal.render_spec import render_spec_for


class CountingRenderer:
    mesa_version = "Mesa test"

    def __init__(self, frames):
        self.frames, self.calls = frames, 0

    def render(self, glsl_src, spec, *, perturbed=False):
        self.calls += 1
        return ReferenceResult(self.frames, None if self.frames else "0:1(1): error: nope", None, False)


def test_second_lookup_reads_the_disk_cache(tmp_path):
    spec = render_spec_for(3, False)
    frames = [np.full((4, 5, 3), i, np.uint8) for i in range(len(spec.frame_keys()))]
    renderer = CountingRenderer(frames)
    cache = RefCache(tmp_path)
    first = cache.frames(renderer, "src", spec)
    second = RefCache(tmp_path).frames(renderer, "src", spec)
    assert renderer.calls == 1 and all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))
    assert [f[0, 0, 0] for f in second] == list(range(len(frames)))


def test_key_changes_with_source_spec_mesa_build_and_perturbation():
    spec = render_spec_for(3, False)
    keys = {
        cache_key("a", spec, "Mesa 25.2.8"),
        cache_key("b", spec, "Mesa 25.2.8"),
        cache_key("b", render_spec_for(4, False), "Mesa 25.2.8"),
        cache_key("b", render_spec_for(4, False), "Mesa 26.2.6"),
        cache_key("b", render_spec_for(4, False), "Mesa 26.2.6", perturbed=True),
    }
    assert len(keys) == 5 and cache_key("a", spec, "M") == cache_key("a", render_spec_for(3, False), "M")


def test_perturbed_and_normal_frames_do_not_share_an_entry(tmp_path):
    spec = render_spec_for(3, False)
    frames = [np.zeros((4, 5, 3), np.uint8)] * len(spec.frame_keys())
    renderer, cache = CountingRenderer(frames), RefCache(tmp_path)
    cache.frames(renderer, "src", spec)
    cache.frames(renderer, "src", spec, perturbed=True)
    assert renderer.calls == 2


def test_perturbed_template_differs_from_the_normal_one():
    assert _FRAGMENT_PERTURBED != _FRAGMENT and "1.0 / 8192.0" in _FRAGMENT_PERTURBED


def test_a_failing_source_raises_and_is_not_cached(tmp_path):
    cache = RefCache(tmp_path)
    with pytest.raises(SourceRenderError, match="nope"):
        cache.frames(CountingRenderer(None), "bad", render_spec_for(1, False))
    assert list(tmp_path.iterdir()) == []
