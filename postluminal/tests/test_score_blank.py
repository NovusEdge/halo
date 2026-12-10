import numpy as np

from postluminal.score import is_blank


def test_uniform_frames_are_blank_and_a_small_shape_is_not():
    flat = np.full((90, 160, 3), 40, np.uint8)
    assert is_blank([flat, flat])
    dot = flat.copy()
    dot[40:50, 70:90] = 220  # 200 of 14,400 pixels: 1.4%, under the 2% floor
    assert is_blank([dot])
    shape = flat.copy()
    shape[30:60, 60:100] = 220  # 8.3%
    assert not is_blank([flat, shape])
