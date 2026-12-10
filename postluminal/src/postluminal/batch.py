"""Scores ports against cached reference frames on a pool of renderer pairs shared by threads."""

import contextlib
import math
import os
import queue
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from postluminal import PROJECT_DIR
from postluminal.constructs import REPORTED_CONSTRUCTS, report_only_tags
from postluminal.feedback import format_feedback
from postluminal.godot_renderer import GodotRenderer
from postluminal.llm import is_overflow, is_transport_error
from postluminal.prompts import extract_port
from postluminal.refcache import RefCache, SourceRenderError
from postluminal.reference import ReferenceRenderer
from postluminal.render_spec import render_spec_for
from postluminal.score import PIXEL_TOLERANCE, is_blank, is_static, port_verdict, psnr, worst_stats

# The eval command points this at a copy, so Godot never writes its .godot cache into the checkout.
GODOT_PROJECT = Path(os.environ.get("POSTLUMINAL_GODOT_PROJECT") or PROJECT_DIR / "godot")
# A contract violation (no or wrong shader_type, the reserved uniform name) comes back from the renderer as a
# compile error with its line, so it counts as "compile". `overflow` is a request over the server's context window, the
# item's own outcome; `transport` is a request that got no usable answer, which says nothing about the model.
FAILURES = ("no_port", "compile", "timeout", "mismatch", "source", "harness", "overflow", "transport")


@dataclass(frozen=True)
class PortJob:
    item_id: str
    source: str
    port: str | None
    seed: int
    uses_mouse: bool
    constructs: tuple[str, ...] = ()
    error: str | None = None
    # The failure kind of a job with no port.
    no_port_failure: str = "no_port"


@dataclass(frozen=True)
class ItemVerdict:
    item_id: str
    passed: bool
    compiled: bool
    failure: str | None
    error: str | None
    feedback: str
    constructs: list[str] = field(default_factory=list)
    blank: bool = False
    static: bool = False
    worst_share_within: float | None = None
    worst_mean_abs: float | None = None
    worst_psnr: float | None = None
    worst_ssim: float | None = None
    # score.worst_stats of the frames, so a later threshold change can be judged again without rendering.
    tolerance_stats: dict | None = None
    # Godot's own messages, without plan 1's feedback wording around them, so reports can group failures.
    compile_messages: list[str] = field(default_factory=list)


@dataclass
class RendererPair:
    reference: ReferenceRenderer
    godot: GodotRenderer

    def close(self) -> None:
        for renderer in (self.reference, self.godot):
            # A renderer whose process already died can raise on close; the pair is being discarded either way.
            with contextlib.suppress(Exception):
                renderer.close()


def open_pair(index: int, work_root: Path, timeout_s: float = 20.0) -> RendererPair:
    work_dir = Path(work_root) / f"pair{index}"
    work_dir.mkdir(parents=True, exist_ok=True)
    reference = ReferenceRenderer(timeout_s)
    try:
        return RendererPair(reference, GodotRenderer(GODOT_PROJECT, work_dir, timeout_s))
    except BaseException:
        reference.close()
        raise


def renderer_names(work_root: Path, timeout_s: float = 20.0) -> dict[str, str]:
    """The GL renderer each side runs on; opening the pair refuses anything but Mesa llvmpipe."""
    pair = open_pair(0, Path(work_root) / "renderer-check", timeout_s)
    try:
        return {"reference": pair.reference.gl_renderer, "godot": pair.godot.gl_renderer}
    finally:
        pair.close()


def require_covering_verdicts(verdicts: list[dict], expected_ids: list[str], path: Path | str, what: str) -> None:
    """Raises ValueError when `path` holds no verdict for some of the `what` it was meant to score: a short file is a
    scoring run that stopped early (or was copied while it ran), and its missing items would read as passes or
    failures that never happened."""
    have = {verdict["item_id"] for verdict in verdicts}
    missing = [item_id for item_id in expected_ids if item_id not in have]
    if missing:
        raise ValueError(
            f"{path} holds {len(verdicts)} verdicts for {len(expected_ids)} {what}; {len(missing)} have none, such as "
            f"{missing[0]}. Score that attempt again."
        )


def failed_verdict(job: PortJob, failure: str, message: str, compiled: bool = False) -> ItemVerdict:
    return ItemVerdict(job.item_id, False, compiled, failure, message, message, list(job.constructs))


def score_job(pair: RendererPair, cache: RefCache, job: PortJob) -> ItemVerdict:
    """The verdict on one port; raises SourceRenderError when the source shader itself does not render."""
    spec = render_spec_for(job.seed, job.uses_mouse)
    keys = spec.frame_keys()
    if job.port is None:
        return failed_verdict(job, job.no_port_failure, job.error or "no port")
    ref_frames = cache.frames(pair.reference, job.source, spec)
    result = pair.godot.render(job.port, spec)
    if result.timed_out:
        text = format_feedback(
            job.port, [], None, keys, ref_frames, None, timed_out=True, timeout_s=pair.godot.timeout_s
        )
        return failed_verdict(job, "timeout", text)
    if result.frames is None:
        text = format_feedback(job.port, result.compile_errors, None, keys, ref_frames, None)
        messages = [error.message for error in result.compile_errors]
        return ItemVerdict(
            job.item_id,
            False,
            False,
            "compile",
            text.splitlines()[0],
            text,
            list(job.constructs),
            compile_messages=messages,
        )
    verdict = port_verdict(ref_frames, result.frames, compiled=True)
    return ItemVerdict(
        item_id=job.item_id,
        passed=verdict.passed,
        compiled=True,
        failure=None if verdict.passed else "mismatch",
        error=None,
        feedback=format_feedback(job.port, [], verdict, keys, ref_frames, result.frames),
        constructs=list(job.constructs),
        blank=is_blank(result.frames),
        static=is_static(result.frames, keys),
        worst_share_within=min(d.shares[PIXEL_TOLERANCE] for d in verdict.diffs),
        worst_mean_abs=max(d.mean_abs for d in verdict.diffs),
        worst_psnr=min(psnr(d.mse) for d in verdict.diffs),
        worst_ssim=min(d.ssim for d in verdict.diffs),
        tolerance_stats=worst_stats(verdict.diffs),
    )


def score_jobs(
    jobs: list[PortJob], *, workers: int, cache: RefCache, open_pair: Callable[[int], RendererPair]
) -> Iterator[ItemVerdict]:
    """Verdicts in job order. A pair that raises is replaced before its next job, and its job counts as a harness
    failure; a replacement that fails to open is tried again on the next job instead of ending the batch."""
    pairs: list[RendererPair | None] = []
    idle: queue.Queue[int] = queue.Queue()

    def score(job: PortJob) -> ItemVerdict:
        index = idle.get()
        try:
            if pairs[index] is None:
                pairs[index] = open_pair(index)
            return score_job(pairs[index], cache, job)
        except SourceRenderError as error:
            return failed_verdict(job, "source", f"source: {error}")
        except Exception as error:  # one broken renderer must not end a batch of thousands of ports
            if pairs[index] is not None:
                pairs[index].close()
                pairs[index] = None
            return failed_verdict(job, "harness", f"harness: {type(error).__name__}: {error}")
        finally:
            idle.put(index)

    try:
        for i in range(workers):
            pairs.append(open_pair(i))
            idle.put(i)
        with ThreadPoolExecutor(workers) as pool:
            yield from pool.map(score, jobs)
    finally:
        for pair in pairs:
            if pair is not None:
                pair.close()


def jobs_from_rows(items: list[dict], port_rows: list[dict]) -> list[PortJob]:
    """One job per item from the last row with its id; an item with no row, or a row without a reply, has no port."""
    last = {row["id"]: row for row in port_rows}
    jobs = []
    for item in items:
        row = last.get(item["id"], {})
        raw = row.get("raw")
        error = row.get("error") or (None if raw is not None else "no port row")
        port = extract_port(raw) if raw is not None else None
        constructs = (*item["constructs"], *report_only_tags(item["source"]))
        no_port = "overflow" if is_overflow(row) else "transport" if is_transport_error(row) else "no_port"
        jobs.append(
            PortJob(item["id"], item["source"], port, item["seed"], item["uses_mouse"], constructs, error, no_port)
        )
    return jobs


def wilson_interval(passes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = passes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4))


def paired_bootstrap(first: list[float], second: list[float], *, resamples: int = 10_000, seed: int = 0) -> dict:
    """The mean of second minus first over paired items, and its percentile 95% interval over resampled items."""
    if len(first) != len(second) or not first:
        raise ValueError(
            f"paired_bootstrap needs two equal, non-empty score lists, got {len(first)} and {len(second)}"
        )
    diff = np.asarray(second, dtype=float) - np.asarray(first, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(diff), size=(resamples, len(diff)))
    means = diff[picks].mean(axis=1)
    return {
        "n": len(diff),
        "first": round(float(np.mean(first)), 4),
        "second": round(float(np.mean(second)), 4),
        "diff": round(float(diff.mean()), 4),
        "ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
    }


def summarize(verdicts: list[ItemVerdict]) -> dict:
    n = len(verdicts)
    passes = sum(v.passed for v in verdicts)
    by_construct = {}
    for construct in REPORTED_CONSTRUCTS:
        group = [v for v in verdicts if construct in v.constructs]
        if group:
            by_construct[construct] = {
                "n": len(group),
                "pass_rate": round(sum(v.passed for v in group) / len(group), 4),
            }
    return {
        "n": n,
        "pass_rate": round(passes / n, 4) if n else 0.0,
        "pass_ci95": wilson_interval(passes, n),
        # Compiled and rendered every frame within the timeout.
        "compile_rate": round(sum(v.compiled for v in verdicts) / n, 4) if n else 0.0,
        "failures": {f: sum(v.failure == f for v in verdicts) for f in FAILURES},
        "compiled_blank_or_static": sum(v.compiled and (v.blank or v.static) for v in verdicts),
        "pass_rate_by_construct": by_construct,
    }
