import numpy as np
import pytest

from postluminal.render_spec import FrameKey, render_spec_for
from postluminal.score import (
    LUMA,
    PIXEL_TOLERANCE,
    SSIM_C1,
    SSIM_C2,
    frame_diff,
    frame_passes,
    is_blank,
    is_blank_on,
    is_static,
    is_static_on,
    mean_abs_on,
    mesh_mask,
    passes_thresholds,
    port_verdict,
    psnr,
    ssim,
    worst_stats,
)


def _frame(value=100, h=18, w=32):
    return np.full((h, w, 3), value, dtype=np.uint8)


def test_identical_frames_pass():
    d = frame_diff(_frame(), _frame())
    assert d.shares[PIXEL_TOLERANCE] == 1.0 and d.mean_abs == 0.0 and frame_passes(d)


def test_uniform_offset_of_one_passes_and_two_fails():
    assert frame_passes(frame_diff(_frame(100), _frame(101)))
    assert not frame_passes(frame_diff(_frame(100), _frame(102)))


def test_few_large_outliers_fail_on_share():
    port = _frame(100)
    port[0, :12] = 200  # 12 of 576 pixels, 2.1%, far off
    d = frame_diff(_frame(100), port)
    assert d.shares[PIXEL_TOLERANCE] < 0.99 and not frame_passes(d)


def test_worst_region_is_found():
    port = _frame(100)
    port[:4, :8] = 160  # top-left cell of the 4x4 grid
    d = frame_diff(_frame(100), port)
    assert np.unravel_index(np.argmax(d.region_means), (4, 4)) == (0, 0)


def test_verdict_needs_compile_and_every_frame():
    ref = [_frame(), _frame()]
    assert port_verdict(ref, [_frame(), _frame()], compiled=True).passed
    assert not port_verdict(ref, [_frame(), _frame(150)], compiled=True).passed
    assert not port_verdict(ref, None, compiled=False).passed


def test_static_detection():
    spec = render_spec_for(1, False)
    keys = spec.frame_keys()
    assert is_static([_frame()] * len(keys), keys)
    moving = [_frame(10 * (i % 3)) for i in range(len(keys))]
    assert not is_static(moving, keys)


def test_worst_stats_judge_any_threshold_triple_like_the_rule():
    ref = _frame(100)
    near, far = _frame(106), _frame(100)
    far[:1] = 130
    stats = worst_stats([frame_diff(ref, near), frame_diff(ref, far)])
    assert stats["min_share"]["4"] == 0.0 and stats["min_share"]["8"] == 17 / 18 == stats["min_share"]["16"]
    assert not passes_thresholds(stats, 8, 0.995, 6.0)
    only_near = worst_stats([frame_diff(ref, near)])
    assert passes_thresholds(only_near, 8, 0.995, 6.0) and not passes_thresholds(only_near, 8, 0.995, 5.9)
    assert not passes_thresholds(only_near, 4, 0.995, 6.0)


def test_psnr_is_capped_for_identical_frames_and_falls_with_error():
    assert psnr(0.0) == 100.0 and round(psnr(255.0**2 / 100), 6) == 20.0
    same = frame_diff(_frame(100), _frame(100))
    assert same.mse == 0.0 and same.ssim == 1.0


def test_ssim_of_flat_frames_has_the_closed_form():
    expected = (2 * 100 * 110 + SSIM_C1) / (100**2 + 110**2 + SSIM_C1)
    assert abs(ssim(_frame(100), _frame(110)) - expected) < 1e-9


def test_ssim_matches_a_window_by_window_computation():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 256, (9, 10, 3), np.uint8), rng.integers(0, 256, (9, 10, 3), np.uint8)
    ya, yb = a.astype(np.float64) @ LUMA, b.astype(np.float64) @ LUMA
    values = []
    for i in range(9 - 6):
        for j in range(10 - 6):
            wa, wb = ya[i : i + 7, j : j + 7].ravel(), yb[i : i + 7, j : j + 7].ravel()
            cov = np.cov(wa, wb)
            values.append(
                (2 * wa.mean() * wb.mean() + SSIM_C1)
                * (2 * cov[0, 1] + SSIM_C2)
                / ((wa.mean() ** 2 + wb.mean() ** 2 + SSIM_C1) * (cov[0, 0] + cov[1, 1] + SSIM_C2))
            )
    assert abs(ssim(a, b) - float(np.mean(values))) < 1e-9


def _mask(share_on: float) -> np.ndarray:
    mask = np.zeros((36, 64), dtype=bool)
    mask[: round(36 * share_on), :] = True
    return mask


def test_mesh_mask_marks_pixels_where_red_and_blue_differ_by_more_than_64():
    red, blue = np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4, 3), np.uint8)
    red[:2, :, 0], blue[:2, :, 2] = 200, 200  # the mesh
    red[2:, :, 0], blue[2:, :, 2] = 60, 0  # sky: differs by 60, not over 64
    assert mesh_mask(red, blue).tolist() == [[True] * 4] * 2 + [[False] * 4] * 2


def test_static_on_ignores_pixels_off_the_mask():
    mask, keys = _mask(0.1), [FrameKey(64, 36, t, (0.0,) * 4) for t in (0.5, 2.0)]
    a = np.zeros((36, 64, 3), np.uint8)
    moved_on_mesh = a.copy()
    moved_on_mesh[mask] = 4  # 4 levels on 10% of pixels: whole-frame mean 0.4
    assert is_static([a, moved_on_mesh], keys)
    assert not is_static_on([a, moved_on_mesh], keys, mask)
    moved_off_mesh = a.copy()
    moved_off_mesh[~mask] = 50
    assert is_static_on([a, moved_off_mesh], keys, mask)


def test_mean_abs_on_an_empty_mask_raises():
    with pytest.raises(ValueError):
        mean_abs_on(np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2), bool))


def test_is_blank_on_looks_only_at_mask_pixels():
    mask = _mask(0.5)
    frame = np.zeros((36, 64, 3), np.uint8)
    frame[~mask] = np.random.default_rng(0).integers(0, 255, ((~mask).sum(), 3))  # busy sky
    assert is_blank_on([frame], mask) and not is_blank([frame])
