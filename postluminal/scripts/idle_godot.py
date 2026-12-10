"""Holds three Godot render servers idle after one render each, so `top` on the host can read their idle CPU.

Usage: python scripts/idle_godot.py [seconds]. Run it in the render image; it exits 1 if a render fails.
"""

import sys
import tempfile
import time
from pathlib import Path

from postluminal.godot_renderer import GodotRenderer
from postluminal.handports import iter_hand_ports

GODOT_PROJECT = Path(__file__).parents[1] / "godot"
SERVERS = 3


def main() -> int:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0
    hand_port = next(iter_hand_ports())
    work_dir = Path(tempfile.mkdtemp())
    renderers = [GodotRenderer(GODOT_PROJECT, work_dir) for _ in range(SERVERS)]
    try:
        for renderer in renderers:
            if renderer.render(hand_port.port, hand_port.spec).frames is None:
                print(f"render of {hand_port.slug} failed")
                return 1
        print(f"{SERVERS} servers rendered {hand_port.slug}; idle for {seconds:.0f} s", flush=True)
        time.sleep(seconds)
    finally:
        for renderer in renderers:
            renderer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
