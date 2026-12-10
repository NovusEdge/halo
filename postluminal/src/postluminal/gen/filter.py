"""Keeps shaders that are valid Shadertoy code, render, are not blank, move over time, hold under a sub-pixel shift
and are not near-duplicates."""

import itertools
import queue
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

from postluminal.constructs import detect_constructs
from postluminal.gen.compose import compose_item
from postluminal.neardup import NearDupIndex
from postluminal.refcache import RefCache, SourceRenderError, SourceRenderTimeout
from postluminal.reference import ReferenceLost, ReferenceRenderer
from postluminal.render_spec import render_spec_for
from postluminal.score import is_blank, is_static, port_verdict

CANDIDATES_PER_ITEM = 5
# Candidate seeds of one gen run sit in their own block of a million, so runs with different --seed never share one.
SEED_BLOCK = 1_000_000


def reject_reason(
    renderer: ReferenceRenderer, cache: RefCache, item: dict, *, reject_timeouts: bool = False
) -> str | None:
    """Why a shader is rejected ('es300: ...', 'render: ...', 'blank', 'static', 'fragile'), or None when it is kept.

    A timed-out reference worker says nothing about the shader when the host is loaded, so it raises ReferenceLost or
    SourceRenderTimeout; with `reject_timeouts` it rejects instead, for candidates whose own code may be what hangs.

    'fragile' means the render moves under the pass rule when fragCoord shifts by 1/8192 px, so a correct port that
    rounds differently could fail it.
    """
    try:
        error = renderer.es300_errors(item["source"])
    except ReferenceLost:
        if not reject_timeouts:
            raise
        error = "timed out"
    if error is not None:
        return f"es300: {error.strip().splitlines()[-1]}"
    spec = render_spec_for(item["seed"], item["uses_mouse"])
    try:
        frames = cache.frames(renderer, item["source"], spec)
        if is_blank(frames):
            return "blank"
        if is_static(frames, spec.frame_keys()):
            return "static"
        shifted = cache.frames(renderer, item["source"], spec, perturbed=True)
    except SourceRenderTimeout as failure:
        if not reject_timeouts:
            raise
        return f"render: {failure}"
    except SourceRenderError as failure:
        return f"render: {failure}"
    if not port_verdict(frames, shifted, compiled=True).passed:
        return "fragile"
    return None


def keep_shaders(
    candidates: Iterable[dict],
    *,
    count: int | None,
    workers: int,
    cache: RefCache,
    prior_sources: Iterable[str] = (),
    timeout_s: float = 20.0,
    tag_fragile: bool = False,
    reject_timeouts: bool = False,
) -> tuple[list[dict], Counter, Counter]:
    """Candidates that pass every filter, in input order, up to `count`, each with a boolean `rounding_fragile`; the
    reasons for each rejection; and the fragile candidates (dropped, or kept with `tag_fragile`) by detected construct.
    A reference timeout raises unless `reject_timeouts` rejects the candidate for it.
    """
    index = NearDupIndex()
    for source in prior_sources:
        index.add(source)
    renderers: list[ReferenceRenderer] = []
    idle: queue.Queue[ReferenceRenderer] = queue.Queue()

    def check(item: dict) -> str | None:
        renderer = idle.get()
        try:
            return reject_reason(renderer, cache, item, reject_timeouts=reject_timeouts)
        finally:
            idle.put(renderer)

    kept: list[dict] = []
    reasons: Counter = Counter()
    fragile_by_construct: Counter = Counter()
    try:
        for _ in range(workers):
            renderers.append(ReferenceRenderer(timeout_s))
            idle.put(renderers[-1])
        with ThreadPoolExecutor(workers) as pool:
            for chunk in itertools.batched(candidates, 4 * workers):
                for item, reason in zip(chunk, pool.map(check, chunk), strict=True):
                    fragile = reason == "fragile"
                    if fragile and tag_fragile:
                        reason = None
                    if reason is None and index.is_near_dup(item["source"]):
                        reason = "near_dup"
                    elif fragile:
                        fragile_by_construct.update(detect_constructs(item["source"]) or ["none"])
                    if reason is not None:
                        reasons[reason.split(":")[0]] += 1
                        continue
                    index.add(item["source"])
                    kept.append({**item, "rounding_fragile": fragile})
                    if len(kept) == count:
                        return kept, reasons, fragile_by_construct
    finally:
        for renderer in renderers:
            renderer.close()
    return kept, reasons, fragile_by_construct


def generate_items(
    split: str, seed: int, count: int, *, workers: int, cache: RefCache, timeout_s: float = 20.0
) -> tuple[list[dict], Counter, Counter]:
    """`count` filtered generator items; the same split, seed and count give the same items. Train items that are
    rounding-fragile are kept and tagged; eval items that are, are dropped."""
    candidates = (compose_item(seed * SEED_BLOCK + j, split) for j in range(count * CANDIDATES_PER_ITEM))
    kept, reasons, fragile_by_construct = keep_shaders(
        candidates, count=count, workers=workers, cache=cache, timeout_s=timeout_s, tag_fragile=split == "train"
    )
    if len(kept) < count:
        raise RuntimeError(
            f"only {len(kept)} of {count} items survived {count * CANDIDATES_PER_ITEM} candidates ({dict(reasons)}); "
            "a generator part keeps failing the filters"
        )
    return kept, reasons, fragile_by_construct
