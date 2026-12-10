"""The fixed feedback text the model gets after a failed attempt. Multi-turn training rows freeze it."""

import math
from dataclasses import dataclass
from itertools import zip_longest

import numpy as np

from postluminal.render_spec import FrameKey
from postluminal.score import PIXEL_TOLERANCE, Verdict, frame_passes, is_static

MAX_FRAMES_REPORTED = 3
COLOUR_SHIFT = 6.0
_LUMA = np.array([0.2126, 0.7152, 0.0722])


@dataclass(frozen=True)
class CompileError:
    line: int | None
    message: str
    source_line: str | None


def compile_text(gd_src: str, errors: list[CompileError]) -> str:
    lines = gd_src.split("\n")
    out = []
    for error in errors:
        where = f"line {error.line}" if error.line is not None else "unknown line"
        out.append(f"compile: error at {where}: {error.message}")
        source = error.source_line
        if source is None and error.line is not None and 0 < error.line <= len(lines):
            source = lines[error.line - 1].strip()
        if source:
            out.append(f"  > {source}")
    return "\n".join(out)


def _ceil_2dp(value: float) -> float:
    # A frame's mean moves in steps of 1/(3*pixels) and its off share in steps of 1/pixels, at least ~6e-6 at the
    # render sizes, far above the 1e-9 slack: a failing value still rounds up, while one that is exactly at 2
    # decimals is not pushed a step up by representation error.
    return math.ceil(value * 100 - 1e-9) / 100


def _colour_word(ref_rgb: np.ndarray, port_rgb: np.ndarray) -> str:
    luma = float((port_rgb - ref_rgb) @ _LUMA)
    if luma < -COLOUR_SHIFT:
        return "darker"
    if luma > COLOUR_SHIFT:
        return "brighter"
    if np.abs(port_rgb - ref_rgb).max() > COLOUR_SHIFT:
        return "hue shifted"
    return "ok"


def _pick_failing_frames(failing: list[int], keys: list[FrameKey]) -> list[int]:
    """Up to MAX_FRAMES_REPORTED failing frames, the first of each size, then the second of each, in frame order."""
    by_size: dict[tuple[int, int], list[int]] = {}
    for i in failing:
        by_size.setdefault((keys[i].width, keys[i].height), []).append(i)
    rounds = zip_longest(*by_size.values())
    picked = [i for round_ in rounds for i in round_ if i is not None]
    return sorted(picked[:MAX_FRAMES_REPORTED])


def format_feedback(
    gd_src: str,
    compile_errors: list[CompileError],
    verdict: Verdict | None,
    keys: list[FrameKey],
    ref_frames: list,
    port_frames: list | None,
    *,
    timed_out: bool = False,
    timeout_s: float | None = None,
) -> str:
    if timed_out:
        if timeout_s is None:
            raise ValueError("format_feedback with timed_out=True needs timeout_s")
        return f"render: no image within {int(timeout_s)} s; a loop may never end, or the shader crashed the renderer"
    if compile_errors or verdict is None or not verdict.compiled:
        return compile_text(gd_src, compile_errors) or "compile: the port did not compile"
    if verdict.passed:
        return "pass"
    motion = "ok"
    if not is_static(ref_frames, keys) and is_static(port_frames, keys):
        motion = "static while source moves"
    out = []
    failing = [i for i, d in enumerate(verdict.diffs) if not frame_passes(d)]
    for i in _pick_failing_frames(failing, keys):
        diff, key = verdict.diffs[i], keys[i]
        worst = np.argsort(diff.region_means, axis=None)[::-1][:2]
        regions = ", ".join(f"{r + 1}-{c + 1}" for r, c in (np.unravel_index(w, (4, 4)) for w in worst))
        mouse = f", mouse {key.mouse[0]:.0f},{key.mouse[1]:.0f}" if any(key.mouse) else ""
        out.append(
            f"frame {i + 1} ({key.width}x{key.height}, t={key.t:.2f}{mouse}): "
            f"{_ceil_2dp((1 - diff.shares[PIXEL_TOLERANCE]) * 100):.2f}% of pixels off, "
            f"mean diff {_ceil_2dp(diff.mean_abs):.2f}/255"
        )
        out.append(f"  worst regions (4x4 grid, row-col, 1-1 is top left): {regions}")
        out.append(f"  colour: {_colour_word(diff.ref_mean_rgb, diff.port_mean_rgb)}; motion: {motion}")
    return "\n".join(out)
