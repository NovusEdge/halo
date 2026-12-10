"""Seconds per frame for both renderers on every hand port, and what that means for GRPO sampling."""

import json
import statistics
import sys
import time
from pathlib import Path

from postluminal.godot_renderer import GodotRenderer
from postluminal.handports import iter_hand_ports
from postluminal.host import container_vcpus, cpu_model
from postluminal.reference import ReferenceRenderer

ROOT = Path(__file__).parents[1]
GRPO_SHADERS = 2000
GRPO_SAMPLES = 8


def main(out_path: Path, work_dir: Path) -> None:
    rows = []
    with ReferenceRenderer() as ref_r, GodotRenderer(ROOT / "godot", work_dir) as godot:
        for slug, glsl, port, spec in iter_hand_ports():
            n = len(spec.frame_keys())
            start = time.perf_counter()
            ref = ref_r.render(glsl, spec)
            ref_s = (time.perf_counter() - start) / n
            start = time.perf_counter()
            got = godot.render(port, spec)
            godot_s = (time.perf_counter() - start) / n
            if ref.frames is None or got.frames is None:
                raise RuntimeError(
                    f"{slug}: a render failed ({ref.error or got.compile_errors or 'timed out'}); its timing would mean nothing"
                )
            rows.append({"pair": slug, "frames": n, "reference_s_per_frame": ref_s, "godot_s_per_frame": godot_s})
    median_godot = statistics.median(r["godot_s_per_frame"] for r in rows)
    median_frames = statistics.median(r["frames"] for r in rows)
    report = {
        "rows": rows,
        "median_godot_s_per_frame": median_godot,
        "median_reference_s_per_frame": statistics.median(r["reference_s_per_frame"] for r in rows),
        # One container rendering every sample in sequence; divide by the containers running in parallel.
        "grpo_render_hours_one_container": GRPO_SHADERS * GRPO_SAMPLES * median_frames * median_godot / 3600,
        "cpu_model": cpu_model(),
        "container_vcpus": container_vcpus(),
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
