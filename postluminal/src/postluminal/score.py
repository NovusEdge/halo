"""The pass rule: per-frame pixel comparison of a port's render against the reference render."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from postluminal.render_spec import FrameKey

PIXEL_TOLERANCE = 4
MIN_SHARE_WITHIN = 0.995
MAX_MEAN_ABS = 1.0
STATIC_MEAN_ABS = 1.0
BLANK_LEVELS = 8
BLANK_SHARE = 0.02
MASK_LEVELS = 64
TOLERANCES = (2, 3, 4, 5, 6, 8, 12, 16)
STRICT = (PIXEL_TOLERANCE, MIN_SHARE_WITHIN, MAX_MEAN_ABS)
# Reported beside the pass rule, never part of it (spec 8's secondary metrics).
PSNR_CAP_DB = 100.0
SSIM_WINDOW = 7
SSIM_C1 = (0.01 * 255) ** 2
SSIM_C2 = (0.03 * 255) ** 2
LUMA = np.array([0.299, 0.587, 0.114])
ORIGINAL = (8, 0.99, 2.0)


@dataclass(frozen=True)
class FrameDiff:
    mean_abs: float
    region_means: np.ndarray
    ref_mean_rgb: np.ndarray
    port_mean_rgb: np.ndarray
    shares: dict[int, float]
    mse: float
    ssim: float


@dataclass(frozen=True)
class Verdict:
    compiled: bool
    passed: bool
    diffs: list[FrameDiff]


def psnr(mse: float) -> float:
    return PSNR_CAP_DB if mse == 0 else min(PSNR_CAP_DB, float(10 * np.log10(255.0**2 / mse)))


def _window_sums(image: np.ndarray, size: int) -> np.ndarray:
    """Sums over every size x size window that fits, from an integral image."""
    integral = np.pad(image, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    return integral[size:, size:] - integral[:-size, size:] - integral[size:, :-size] + integral[:-size, :-size]


def ssim(ref: np.ndarray, port: np.ndarray) -> float:
    """Mean SSIM on luma over uniform 7 x 7 windows with sample covariances (scikit-image's non-Gaussian default)."""
    a, b = ref.astype(np.float64) @ LUMA, port.astype(np.float64) @ LUMA
    size = min(SSIM_WINDOW, *a.shape)
    n = size * size
    mean_a, mean_b = _window_sums(a, size) / n, _window_sums(b, size) / n
    unbiased = n / (n - 1) if n > 1 else 1.0
    var_a = (_window_sums(a * a, size) / n - mean_a**2) * unbiased
    var_b = (_window_sums(b * b, size) / n - mean_b**2) * unbiased
    cov = (_window_sums(a * b, size) / n - mean_a * mean_b) * unbiased
    numerator = (2 * mean_a * mean_b + SSIM_C1) * (2 * cov + SSIM_C2)
    denominator = (mean_a**2 + mean_b**2 + SSIM_C1) * (var_a + var_b + SSIM_C2)
    return float((numerator / denominator).mean())


def frame_diff(ref: np.ndarray, port: np.ndarray) -> FrameDiff:
    diff = np.abs(ref.astype(np.int16) - port.astype(np.int16))
    per_pixel_max = diff.max(axis=2)
    per_pixel_mean = diff.mean(axis=2)
    rows = np.array_split(np.arange(ref.shape[0]), 4)
    cols = np.array_split(np.arange(ref.shape[1]), 4)
    regions = np.array([[per_pixel_mean[np.ix_(r, c)].mean() for c in cols] for r in rows])
    return FrameDiff(
        mean_abs=float(diff.mean()),
        region_means=regions,
        ref_mean_rgb=ref.reshape(-1, 3).mean(axis=0),
        port_mean_rgb=port.reshape(-1, 3).mean(axis=0),
        shares={t: float((per_pixel_max <= t).mean()) for t in TOLERANCES},
        mse=float((diff.astype(np.float32) ** 2).mean()),
        ssim=ssim(ref, port),
    )


def frame_passes(diff: FrameDiff) -> bool:
    return diff.shares[PIXEL_TOLERANCE] >= MIN_SHARE_WITHIN and diff.mean_abs <= MAX_MEAN_ABS


def worst_stats(diffs: list[FrameDiff]) -> dict:
    """Worst case over frames, JSON-ready: the lowest share within each tolerance and the highest mean difference."""
    return {
        "min_share": {str(t): min(d.shares[t] for d in diffs) for t in diffs[0].shares},
        "max_mean_abs": max(d.mean_abs for d in diffs),
    }


def passes_thresholds(stats: dict, tolerance: int, min_share: float, max_mean_abs: float) -> bool:
    """Whether stored worst_stats pass the rule at the given thresholds, as port_verdict would have judged them."""
    return stats["min_share"][str(tolerance)] >= min_share and stats["max_mean_abs"] <= max_mean_abs


def port_verdict(ref_frames: list[np.ndarray], port_frames: list[np.ndarray] | None, compiled: bool) -> Verdict:
    if not compiled or port_frames is None:
        return Verdict(compiled=False, passed=False, diffs=[])
    diffs = [frame_diff(r, p) for r, p in zip(ref_frames, port_frames, strict=True)]
    return Verdict(compiled=True, passed=all(frame_passes(d) for d in diffs), diffs=diffs)


def mean_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def mean_abs_on(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        raise ValueError("the mesh mask has no pixels; the material scene rendered no mesh")
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16))[mask].mean())


def _is_static_by(frames: list[np.ndarray], keys: list[FrameKey], difference: Callable) -> bool:
    groups: dict[tuple, list[np.ndarray]] = {}
    for frame, key in zip(frames, keys, strict=True):
        groups.setdefault((key.width, key.height, key.mouse), []).append(frame)
    return not any(difference(a, b) > STATIC_MEAN_ABS for group in groups.values() for a, b in combinations(group, 2))


def is_static(frames: list[np.ndarray], keys: list[FrameKey]) -> bool:
    return _is_static_by(frames, keys, mean_abs)


def is_static_on(frames: list[np.ndarray], keys: list[FrameKey], mask: np.ndarray) -> bool:
    return _is_static_by(frames, keys, lambda a, b: mean_abs_on(a, b, mask))


def mesh_mask(red_frame: np.ndarray, blue_frame: np.ndarray) -> np.ndarray:
    """Pixels where the scene lit red and lit blue render differently: the mesh, not the sky behind it."""
    return np.abs(red_frame.astype(np.int16) - blue_frame.astype(np.int16)).max(axis=2) > MASK_LEVELS


def _pixels_are_blank(pixel_sets: list[np.ndarray]) -> bool:
    """True when in every (N, 3) set fewer than BLANK_SHARE of pixels differ from the set's median colour by more than
    BLANK_LEVELS."""
    for pixels in pixel_sets:
        median = np.median(pixels, axis=0).astype(np.int16)
        if (np.abs(pixels.astype(np.int16) - median).max(axis=1) > BLANK_LEVELS).mean() >= BLANK_SHARE:
            return False
    return True


def is_blank(frames: list[np.ndarray]) -> bool:
    return _pixels_are_blank([frame.reshape(-1, 3) for frame in frames])


def is_blank_on(frames: list[np.ndarray], mask: np.ndarray) -> bool:
    return _pixels_are_blank([frame[mask] for frame in frames])
