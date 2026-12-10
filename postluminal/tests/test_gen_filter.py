import pytest

from postluminal.constructs import detect_constructs
from postluminal.gen import filter as gen_filter
from postluminal.gen.compose import compose_item
from postluminal.gen.filter import keep_shaders, reject_reason
from postluminal.refcache import RefCache, SourceRenderError, SourceRenderTimeout
from postluminal.reference import ReferenceLost, ReferenceResult


class _Renderer:
    mesa_version = "Mesa test"

    def __init__(self, *, es300=None, result=None):
        self.es300, self.result = es300, result

    def close(self):
        pass

    def es300_errors(self, source):
        if isinstance(self.es300, Exception):
            raise self.es300
        return self.es300

    def render(self, source, spec, *, perturbed=False):
        return self.result


def _item():
    return compose_item(5, "eval")


def test_a_reference_worker_timeout_in_the_es300_check_raises_instead_of_rejecting(tmp_path):
    with pytest.raises(ReferenceLost):
        reject_reason(_Renderer(es300=ReferenceLost("es300 check timed out")), RefCache(tmp_path), _item())


def test_a_reference_render_timeout_raises_but_a_render_error_rejects(tmp_path):
    with pytest.raises(SourceRenderTimeout):
        reject_reason(_Renderer(result=ReferenceResult(None, "timed out", None, True)), RefCache(tmp_path), _item())
    error = ReferenceResult(None, "0:1(1): error: syntax", 1, False)
    assert reject_reason(_Renderer(result=error), RefCache(tmp_path), _item()).startswith("render: ")


def test_a_candidate_whose_own_code_hangs_the_worker_is_rejected_when_the_caller_says_so(tmp_path):
    timed_out = ReferenceResult(None, "timed out", None, True)
    reason = reject_reason(_Renderer(result=timed_out), RefCache(tmp_path), _item(), reject_timeouts=True)
    assert reason == "render: timed out"
    reason = reject_reason(
        _Renderer(es300=ReferenceLost("es300 check timed out")), RefCache(tmp_path), _item(), reject_timeouts=True
    )
    assert reason == "es300: timed out"


def test_a_timeout_is_still_a_source_render_error_for_the_scorer():
    assert issubclass(SourceRenderTimeout, SourceRenderError)


def test_a_fragile_candidate_dropped_as_a_near_duplicate_is_not_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(gen_filter, "reject_reason", lambda renderer, cache, item, **_: "fragile")
    monkeypatch.setattr(gen_filter, "ReferenceRenderer", lambda timeout_s: _Renderer())
    source = _item()["source"]
    twins = [{"id": "a", "source": source}, {"id": "b", "source": source}]
    kept, reasons, fragile = keep_shaders(twins, count=None, workers=1, cache=RefCache(tmp_path), tag_fragile=True)
    assert (
        [k["id"] for k in kept] == ["a"]
        and reasons == {"near_dup": 1}
        and sum(fragile.values()) == len(detect_constructs(source))
    )


def test_renderers_already_open_are_closed_when_a_later_one_fails_to_start(tmp_path, monkeypatch):
    opened = []

    class Closing(_Renderer):
        closed = False

        def close(self):
            self.closed = True

    def start(timeout_s):
        if len(opened) == 2:
            raise RuntimeError("no worker")
        opened.append(Closing())
        return opened[-1]

    monkeypatch.setattr(gen_filter, "ReferenceRenderer", start)
    with pytest.raises(RuntimeError, match="no worker"):
        keep_shaders([_item()], count=None, workers=3, cache=RefCache(tmp_path))
    assert [r.closed for r in opened] == [True, True]
