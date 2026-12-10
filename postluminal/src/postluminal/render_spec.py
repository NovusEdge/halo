"""Seeded render settings: which sizes, times and mouse positions every item is rendered at."""

import random
from dataclasses import dataclass, replace

SIZES = ((320, 180), (192, 192))
CREATE_SIZE = (640, 360)


@dataclass(frozen=True)
class FrameKey:
    width: int
    height: int
    t: float
    mouse: tuple[float, float, float, float]


@dataclass(frozen=True)
class RenderSpec:
    sizes: tuple[tuple[int, int], ...]
    times: tuple[float, ...]
    mouse_fracs: tuple[tuple[float, float], ...]

    def frame_keys(self) -> list[FrameKey]:
        keys = []
        for width, height in self.sizes:
            for frac in self.mouse_fracs or (None,):
                if frac is None:
                    mouse = (0.0, 0.0, 0.0, 0.0)
                else:
                    x, y = float(round(frac[0] * width)), float(round(frac[1] * height))
                    mouse = (x, y, x, y)
                keys.extend(FrameKey(width, height, t, mouse) for t in self.times)
        return keys


def _non_round(rng: random.Random, low: float, high: float) -> float:
    while True:
        t = round(rng.uniform(low, high), 3)
        # Rounding to 3 decimals can land exactly on `high`, which belongs to the next band.
        if low <= t < high and t != round(t):
            return t


def render_spec_for(seed: int, uses_mouse: bool) -> RenderSpec:
    rng = random.Random(seed)
    times = (_non_round(rng, 0.3, 1.5), _non_round(rng, 1.5, 4.0), _non_round(rng, 4.0, 9.0))
    mouse_fracs = ()
    if uses_mouse:
        mouse_fracs = tuple((round(rng.uniform(0.15, 0.85), 3), round(rng.uniform(0.15, 0.85), 3)) for _ in range(2))
    return RenderSpec(sizes=SIZES, times=times, mouse_fracs=mouse_fracs)


def create_spec_for(seed: int, uses_mouse: bool) -> RenderSpec:
    return replace(render_spec_for(seed, uses_mouse), sizes=(CREATE_SIZE,))
