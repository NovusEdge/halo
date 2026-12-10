import numpy as np
import pytest

from postluminal.batch import (
    PortJob,
    RendererPair,
    jobs_from_rows,
    paired_bootstrap,
    score_job,
    score_jobs,
    summarize,
    wilson_interval,
)
from postluminal.feedback import CompileError, format_feedback
from postluminal.godot_renderer import GodotResult
from postluminal.refcache import RefCache, SourceRenderError
from postluminal.reference import ReferenceResult
from postluminal.render_spec import render_spec_for
from postluminal.score import port_verdict


def _frames(spec, value):
    return [np.full((k.height, k.width, 3), value, np.uint8) for k in spec.frame_keys()]


def _moving(spec):
    return [np.full((k.height, k.width, 3), 40 + 30 * (i % 3), np.uint8) for i, k in enumerate(spec.frame_keys())]


NO_SHADER_TYPE = CompileError(1, "the port has no shader_type statement", None)
UNKNOWN_NAME = CompileError(2, "Unknown identifier in expression: 'nope'.", None)


class FakeReference:
    mesa_version = "Mesa test"

    def render(self, glsl_src, spec, *, perturbed=False):
        if glsl_src == "BROKEN SOURCE":
            return ReferenceResult(None, "0:1(1): error: syntax", 1, False)
        return ReferenceResult(_moving(spec), None, None, False)

    def close(self):
        pass


class FakeGodot:
    """Behaves by port text: PASS matches the reference, DIFF is darker, BAD fails to compile, LOOP hangs, CRASH raises.

    The real renderer turns a dead server into a restart and `timed_out=True`, so a real crash scores `timeout`;
    `harness` happens only when the restart itself raises. CRASH raises here to cover the pool's replacement path.
    """

    timeout_s = 20.0

    def __init__(self):
        self.closed = False

    def render(self, gd_src, spec):
        if self.closed:
            raise RuntimeError("closed")
        if "shader_type" not in gd_src:
            return GodotResult(None, [NO_SHADER_TYPE], False)
        if "CRASH" in gd_src:
            raise BrokenPipeError("server gone")
        if "LOOP" in gd_src:
            return GodotResult(None, [], True)
        if "BAD" in gd_src:
            return GodotResult(None, [UNKNOWN_NAME], False)
        if "DIFF" in gd_src:
            return GodotResult([f // 2 for f in _moving(spec)], [], False)
        return GodotResult(_moving(spec), [], False)

    def close(self):
        self.closed = True


def _pair(index=0):
    return RendererPair(FakeReference(), FakeGodot())


def _job(port, item_id="i", source="SRC", constructs=("mod",)):
    return PortJob(item_id, source, port, seed=5, uses_mouse=False, constructs=constructs)


SPEC = render_spec_for(5, False)
REF = _moving(SPEC)
PASS, DIFF = "shader_type canvas_item; PASS\n", "shader_type canvas_item; DIFF\n"
BAD, LOOP, NO_TYPE = "shader_type canvas_item;\nBAD\n", "shader_type canvas_item; LOOP\n", "void fragment() {}\n"


def _feedback(port, errors=(), port_frames=None, timed_out=False):
    """Plan 1's feedback text for these inputs; plan 2 tests never spell feedback out, since plan 1 may reword it."""
    verdict = None if port_frames is None else port_verdict(REF, port_frames, compiled=True)
    keys = SPEC.frame_keys()
    return format_feedback(port, list(errors), verdict, keys, REF, port_frames, timed_out=timed_out, timeout_s=20.0)


@pytest.mark.parametrize(
    ("port", "passed", "failure", "expected"),
    [
        (PASS, True, None, _feedback(PASS, port_frames=REF)),
        (DIFF, False, "mismatch", _feedback(DIFF, port_frames=[f // 2 for f in REF])),
        (BAD, False, "compile", _feedback(BAD, errors=[UNKNOWN_NAME])),
        (LOOP, False, "timeout", _feedback(LOOP, timed_out=True)),
        (NO_TYPE, False, "compile", _feedback(NO_TYPE, errors=[NO_SHADER_TYPE])),
    ],
)
def test_each_outcome_carries_plan_1s_feedback(tmp_path, port, passed, failure, expected):
    verdict = score_job(_pair(), RefCache(tmp_path), _job(port))
    assert (verdict.passed, verdict.failure, verdict.feedback) == (passed, failure, expected)
    if failure in ("compile", "timeout"):
        assert verdict.error == expected.splitlines()[0] and not verdict.compiled
    compile_errors = {BAD: [UNKNOWN_NAME.message], NO_TYPE: [NO_SHADER_TYPE.message]}
    assert verdict.compile_messages == compile_errors.get(port, [])
    if failure == "mismatch":
        assert verdict.compiled and verdict.worst_mean_abs > 10


def test_a_missing_port_is_a_no_port_failure(tmp_path):
    job = PortJob("i", "SRC", None, seed=5, uses_mouse=False, error="no fenced block")
    verdict = score_job(_pair(), RefCache(tmp_path), job)
    assert (verdict.passed, verdict.failure, verdict.compiled, verdict.error) == (
        False,
        "no_port",
        False,
        "no fenced block",
    )


def test_a_broken_source_raises(tmp_path):
    with pytest.raises(SourceRenderError):
        score_job(_pair(), RefCache(tmp_path), _job("shader_type canvas_item; PASS", source="BROKEN SOURCE"))


def test_pool_keeps_order_replaces_a_crashed_pair_and_marks_sources(tmp_path):
    opened = []

    def open_fake(index):
        opened.append(index)
        return _pair(index)

    ports = [
        "shader_type canvas_item; PASS",
        "shader_type canvas_item; CRASH",
        "shader_type canvas_item; DIFF",
        "shader_type canvas_item; PASS",
    ]
    jobs = [_job(p, item_id=f"j{i}") for i, p in enumerate(ports)] + [
        _job("shader_type canvas_item; PASS", "j4", "BROKEN SOURCE")
    ]
    verdicts = list(score_jobs(jobs, workers=2, cache=RefCache(tmp_path), open_pair=open_fake))
    assert [v.item_id for v in verdicts] == ["j0", "j1", "j2", "j3", "j4"]
    assert [v.failure for v in verdicts] == [None, "harness", "mismatch", None, "source"]
    assert len(opened) == 3


def test_jobs_take_the_last_row_and_missing_rows_have_no_port():
    items = [
        {"id": "a", "source": "S", "seed": 1, "uses_mouse": False, "constructs": ["mod"]},
        {"id": "b", "source": "S", "seed": 2, "uses_mouse": True, "constructs": []},
        {"id": "c", "source": "S", "seed": 3, "uses_mouse": False, "constructs": []},
    ]
    rows = [
        {"id": "a", "raw": "```glsl\nOLD\n```", "error": None},
        {"id": "a", "raw": "```glsl\nNEW\n```", "error": None},
        {"id": "b", "raw": None, "error": "HTTP 400"},
    ]
    jobs = jobs_from_rows(items, rows)
    assert jobs[0].port == "NEW\n" and jobs[0].constructs == ("mod",)
    assert (jobs[1].port, jobs[1].error) == (None, "HTTP 400")
    assert (jobs[2].port, jobs[2].error) == (None, "no port row")


def test_a_source_calling_a_derivative_carries_the_report_only_tag():
    item = {"id": "a", "source": "x = dFdy(y);", "seed": 1, "uses_mouse": False, "constructs": ["mod"]}
    assert item["constructs"] == ["mod"]
    assert jobs_from_rows([item], [])[0].constructs == ("mod", "derivative")


def test_summary_rates_and_construct_split(tmp_path):
    cache = RefCache(tmp_path)
    jobs = [
        _job("shader_type canvas_item; PASS", "a", constructs=("mod",)),
        _job("shader_type canvas_item; DIFF", "b", constructs=("mod", "struct")),
        _job(None, "c", constructs=()),
    ]
    summary = summarize([score_job(_pair(), cache, job) for job in jobs])
    assert summary["n"] == 3 and summary["pass_rate"] == round(1 / 3, 4) and summary["compile_rate"] == round(2 / 3, 4)
    assert summary["pass_rate_by_construct"] == {
        "mod": {"n": 2, "pass_rate": 0.5},
        "struct": {"n": 1, "pass_rate": 0.0},
    }
    assert summary["failures"]["mismatch"] == 1 and summary["failures"]["no_port"] == 1


def test_summary_reports_the_derivative_tag(tmp_path):
    jobs = [_job("shader_type canvas_item; PASS", "a", constructs=("derivative",)), _job(None, "b", constructs=())]
    summary = summarize([score_job(_pair(), RefCache(tmp_path), job) for job in jobs])
    assert summary["pass_rate_by_construct"] == {"derivative": {"n": 1, "pass_rate": 1.0}}


def test_wilson_interval_brackets_the_rate():
    low, high = wilson_interval(50, 100)
    assert low < 0.5 < high and round(high - low, 2) == 0.19
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_a_replacement_pair_that_fails_to_open_is_retried_on_the_next_job(tmp_path):
    attempts = []

    def open_flaky(index):
        attempts.append(index)
        if len(attempts) == 2:
            raise RuntimeError("Godot render server did not print PL_READY within 60 s")
        return _pair(index)

    ports = ["shader_type canvas_item; CRASH", "shader_type canvas_item; PASS", "shader_type canvas_item; PASS"]
    jobs = [_job(p, item_id=f"j{i}") for i, p in enumerate(ports)]
    verdicts = list(score_jobs(jobs, workers=1, cache=RefCache(tmp_path), open_pair=open_flaky))
    assert [v.failure for v in verdicts] == ["harness", "harness", None] and len(attempts) == 3


def test_a_mismatch_keeps_per_tolerance_stats(tmp_path):
    verdict = score_job(_pair(), RefCache(tmp_path), _job("shader_type canvas_item; DIFF\n"))
    assert (
        set(verdict.tolerance_stats) == {"min_share", "max_mean_abs"} and verdict.tolerance_stats["max_mean_abs"] > 10
    )


def test_a_verdict_reports_worst_psnr_and_ssim_beside_the_rule(tmp_path):
    cache = RefCache(tmp_path)
    exact = score_job(_pair(), cache, _job("shader_type canvas_item; PASS\n"))
    darker = score_job(_pair(), cache, _job("shader_type canvas_item; DIFF\n"))
    assert exact.worst_psnr == 100.0 and exact.worst_ssim == 1.0
    assert darker.worst_psnr < 40 and darker.worst_ssim < 1.0
    assert score_job(_pair(), cache, _job("shader_type canvas_item; BAD\n")).worst_psnr is None


def test_paired_bootstrap_centres_on_the_mean_difference_and_brackets_it():
    first = [0.0] * 50 + [1.0] * 50
    second = [1.0] * 70 + [0.0] * 30
    result = paired_bootstrap(first, second, resamples=2000)
    assert result["n"] == 100 and result["first"] == 0.5 and result["second"] == 0.7 and result["diff"] == 0.2
    low, high = result["ci95"]
    assert low < 0.2 < high and high - low < 0.4


def test_paired_bootstrap_refuses_unpaired_lists():
    with pytest.raises(ValueError, match="equal"):
        paired_bootstrap([1.0], [1.0, 0.0])


def test_a_missing_port_is_no_port_even_when_the_source_does_not_render(tmp_path):
    job = PortJob("i", "BROKEN SOURCE", None, seed=5, uses_mouse=False, error="no fenced block")
    assert score_job(_pair(), RefCache(tmp_path), job).failure == "no_port"


def test_pairs_already_open_are_closed_when_a_later_one_fails_to_open(tmp_path):
    opened = []

    def open_fake(index):
        if index == 2:
            raise RuntimeError("no display")
        opened.append(_pair(index))
        return opened[-1]

    with pytest.raises(RuntimeError, match="no display"):
        list(
            score_jobs(
                [_job("shader_type canvas_item; PASS")], workers=3, cache=RefCache(tmp_path), open_pair=open_fake
            )
        )
    assert [pair.godot.closed for pair in opened] == [True, True]
