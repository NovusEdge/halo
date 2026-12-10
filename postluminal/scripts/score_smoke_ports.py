"""Render the raw Ministral ports in results/smoke_vllm_ports against the hand-port references and summarise."""

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from postluminal.godot_renderer import GodotRenderer
from postluminal.handports import iter_hand_ports
from postluminal.reference import ReferenceRenderer
from postluminal.score import (
    MAX_MEAN_ABS,
    MIN_SHARE_WITHIN,
    PIXEL_TOLERANCE,
    passes_thresholds,
    port_verdict,
    worst_stats,
)

ROOT = Path(__file__).parents[1]
# A strict failure this close to the thresholds gets a picture, to judge whether it is a real port error.
NARROW_MIN_SHARE = 0.98
NARROW_MAX_MEAN_ABS = 3.0
FENCE = re.compile(r"```[a-zA-Z]*\n(.*?)```", re.DOTALL)


def _save_comparison(path: Path, ref: np.ndarray, port: np.ndarray, label: str) -> None:
    """Reference | port | absolute difference x4, with the label drawn on top."""
    diff = np.clip(np.abs(ref.astype(np.int16) - port.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
    image = Image.fromarray(np.concatenate([ref, port, diff], axis=1))
    ImageDraw.Draw(image).text((4, 4), label, fill=(255, 255, 0))
    path.parent.mkdir(exist_ok=True)
    image.save(path, optimize=True)


def main() -> None:
    rows, stats_rows = [], []
    hand_ports = {hand_port.slug: hand_port for hand_port in iter_hand_ports()}
    # The reference renderer spawns a worker process, which re-imports this module: the work must sit behind the __main__ guard.
    with ReferenceRenderer() as ref_r, GodotRenderer(ROOT / "godot", Path("/tmp")) as godot:
        for out in sorted((ROOT / "results" / "smoke_vllm_ports").glob("*.txt")):
            glsl, spec = hand_ports[out.stem].glsl, hand_ports[out.stem].spec
            match = FENCE.search(out.read_text())
            port = match.group(1) if match else out.read_text()
            ref = ref_r.render(glsl, spec).frames
            got = godot.render(port, spec)
            verdict = port_verdict(ref, got.frames, compiled=got.frames is not None)
            rows.append(
                {
                    "pair": out.stem,
                    "passed": verdict.passed,
                    "error": got.compile_errors[0].message if got.compile_errors else None,
                }
            )
            if got.frames is None:
                stats_rows.append({"pair": out.stem, "variant": "smoke", "compiled": False})
                continue
            stats = worst_stats(verdict.diffs)
            stats_rows.append({"pair": out.stem, "variant": "smoke", "compiled": True, **stats})
            is_narrow = (
                stats["min_share"][str(PIXEL_TOLERANCE)] >= NARROW_MIN_SHARE
                or stats["max_mean_abs"] <= NARROW_MAX_MEAN_ABS
            )
            if is_narrow and not passes_thresholds(stats, PIXEL_TOLERANCE, MIN_SHARE_WITHIN, MAX_MEAN_ABS):
                worst = min(range(len(verdict.diffs)), key=lambda i: verdict.diffs[i].shares[PIXEL_TOLERANCE])
                key = spec.frame_keys()[worst]
                _save_comparison(
                    ROOT / "results" / "smoke_narrow" / f"{out.stem}.png",
                    ref[worst],
                    got.frames[worst],
                    f"{out.stem} {key}",
                )
    summary = {
        "passed": sum(r["passed"] for r in rows),
        "total": len(rows),
        "common_errors": Counter(r["error"] for r in rows if r["error"]).most_common(5),
        "rows": rows,
    }
    (ROOT / "results" / "smoke_vllm_scores.json").write_text(json.dumps(summary, indent=2) + "\n")
    (ROOT / "results" / "smoke_vllm_stats.json").write_text(json.dumps({"rows": stats_rows}, indent=2) + "\n")
    print(summary["passed"], "of", summary["total"])


if __name__ == "__main__":
    main()
