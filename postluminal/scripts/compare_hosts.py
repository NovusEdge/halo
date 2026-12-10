"""Compare two dump_frames npz files: byte identity, largest pixel difference, and the pass rule across hosts.

Usage: compare_hosts.py A_NPZ B_NPZ OUT_JSON
"""

import json
import sys
from pathlib import Path

import numpy as np

from postluminal.score import PIXEL_TOLERANCE, frame_diff, port_verdict, worst_stats


def frames_of(npz, slug: str, renderer: str) -> list[np.ndarray]:
    keys = sorted(
        (k for k in npz.files if k.startswith(f"{slug}/{renderer}/")), key=lambda k: int(k.rsplit("/", 1)[1])
    )
    return [npz[k] for k in keys]


def compare_renderer(a: list[np.ndarray], b: list[np.ndarray]) -> dict:
    diffs = [frame_diff(x, y) for x, y in zip(a, b, strict=True)]
    return {
        "identical_frames": sum(np.array_equal(x, y) for x, y in zip(a, b, strict=True)),
        "frames": len(a),
        "max_channel_diff": max(
            int(np.abs(x.astype(np.int16) - y.astype(np.int16)).max()) for x, y in zip(a, b, strict=True)
        ),
        "worst_share_within": min(d.shares[PIXEL_TOLERANCE] for d in diffs),
        "worst_mean_abs": max(d.mean_abs for d in diffs),
    }


def main(path_a: Path, path_b: Path, out: Path) -> None:
    a, b = np.load(path_a), np.load(path_b)
    slugs = sorted({k.split("/")[0] for k in a.files})
    pairs = {}
    for slug in slugs:
        row = {r: compare_renderer(frames_of(a, slug, r), frames_of(b, slug, r)) for r in ("ref", "port")}
        for name, ref_npz, port_npz in (("ref_a_port_b", a, b), ("ref_b_port_a", b, a)):
            verdict = port_verdict(frames_of(ref_npz, slug, "ref"), frames_of(port_npz, slug, "port"), compiled=True)
            row[f"verdict_{name}"] = verdict.passed
            row[f"{name}_worst"] = worst_stats(verdict.diffs)
        row["same_host_a"] = port_verdict(frames_of(a, slug, "ref"), frames_of(a, slug, "port"), compiled=True).passed
        row["same_host_b"] = port_verdict(frames_of(b, slug, "ref"), frames_of(b, slug, "port"), compiled=True).passed
        pairs[slug] = row
    out.write_text(json.dumps(pairs, indent=2) + "\n")
    for slug, row in pairs.items():
        ref, port = row["ref"], row["port"]
        print(
            f"{slug:28s} ref {ref['identical_frames']}/{ref['frames']} max{ref['max_channel_diff']:3d}"
            f" | port {port['identical_frames']}/{port['frames']} max{port['max_channel_diff']:3d}"
            f" | A>B {row['verdict_ref_a_port_b']} B>A {row['verdict_ref_b_port_a']}"
        )
    failed = [s for s, r in pairs.items() if not (r["verdict_ref_a_port_b"] and r["verdict_ref_b_port_a"])]
    print("cross-host verdict failures:", failed or "none")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
