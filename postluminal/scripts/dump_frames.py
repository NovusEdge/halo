"""Render every hand-port pair with both renderers and dump the frames and their hashes, to compare hosts.

Usage: dump_frames.py OUT_NPZ OUT_JSON
"""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from postluminal.godot_renderer import GodotRenderer
from postluminal.handports import iter_hand_ports
from postluminal.host import cpu_model
from postluminal.reference import ReferenceRenderer

ROOT = Path(__file__).parents[1]


def shell(command: str) -> str:
    return subprocess.run(["bash", "-c", command], capture_output=True, text=True).stdout.strip()


def frame_record(frame: np.ndarray) -> dict:
    return {
        "sha256": hashlib.sha256(np.ascontiguousarray(frame, dtype=np.uint8).tobytes()).hexdigest(),
        "mean_rgb": [round(float(v), 4) for v in frame.reshape(-1, 3).mean(axis=0)],
    }


def main(out_npz: Path, out_json: Path) -> None:
    arrays, pairs = {}, {}
    with ReferenceRenderer() as ref_r, GodotRenderer(ROOT / "godot", Path(tempfile.mkdtemp())) as godot:
        for slug, glsl, port, spec in iter_hand_ports():
            frames = {"ref": ref_r.render(glsl, spec).frames, "port": godot.render(port, spec).frames}
            pairs[slug] = {}
            for renderer, rendered in frames.items():
                for i, frame in enumerate(rendered):
                    arrays[f"{slug}/{renderer}/{i}"] = frame
                pairs[slug][renderer] = [frame_record(f) for f in rendered]
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **arrays)
    header = {
        "cpu_model": cpu_model(),
        "cpuinfo": shell("grep -E '^(vendor_id|cpu family|model|model name)[[:space:]]*:' /proc/cpuinfo | head -4"),
        "nproc": shell("nproc"),
        "mesa": shell("dpkg-query -W libgl1-mesa-dri"),
    }
    out_json.write_text(json.dumps({"header": header, "pairs": pairs}, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
