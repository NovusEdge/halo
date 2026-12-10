"""Renders each hand port with rounding-changing rewrites (one alone, and all that match) against the reference.

Usage: rounding_controls.py OUT_JSON WORK_DIR [PAIR_PREFIX...]
Pairs are named by slug prefix (09 23 25); with none given every pair runs. The threshold sweep over the `none`-class
positives is applied to whatever pairs ran, against results/pass_rule_validation.json.
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from postluminal.controls import ROUNDING_NAMES, apply_rewrites, classify_hash
from postluminal.godot_renderer import GodotRenderer
from postluminal.handports import iter_hand_ports
from postluminal.reference import ReferenceRenderer
from postluminal.render_spec import render_spec_for
from postluminal.score import ORIGINAL, STRICT, passes_thresholds, port_verdict, worst_stats
from postluminal.sweep import KNOBS, load_negatives, smallest_widening, summarize

ROOT = Path(__file__).parents[1]
HASH_CLASSES = ("sin_hash", "int_hash", "none")

UV_GLSL = "void mainImage(out vec4 fragColor, in vec2 fragCoord) {\n    fragColor = vec4(fract(fragCoord / 16.0), 0.0, 1.0);\n}\n"
UV_PORT = (
    "shader_type canvas_item;\nvoid fragment() {\n    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;\n"
    "    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);\n"
    "    COLOR = vec4(fract(fragCoord / 16.0), 0.0, 1.0);\n}\n"
)


def uv_check(ref_r: ReferenceRenderer, godot: GodotRenderer) -> dict:
    """Whether the `uv` form of the full-viewport coordinate matches the reference as well as FRAGCOORD does, at both sizes."""
    spec = render_spec_for(1, False)
    ref = ref_r.render(UV_GLSL, spec)
    source, _ = apply_rewrites(UV_PORT, ("uv",))
    result = godot.render(source, spec)
    if ref.frames is None or result.frames is None:
        return {"rendered": False, "passes_strict": False}
    stats = worst_stats(port_verdict(ref.frames, result.frames, True).diffs)
    return {"rendered": True, **stats, "passes_strict": passes_thresholds(stats, *STRICT)}


def frames_identical(a: list[np.ndarray], b: list[np.ndarray]) -> bool:
    return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def render_variant(godot: GodotRenderer, source: str, spec, ref_frames, base_frames, row: dict) -> dict:
    result = godot.render(source, spec)
    if result.frames is None:
        return {
            **row,
            "compiled": False,
            "timed_out": result.timed_out,
            "compile_errors": [asdict(e) for e in result.compile_errors],
        }
    stats = worst_stats(port_verdict(ref_frames, result.frames, True).diffs)
    return {
        **row,
        "compiled": True,
        "pixel_changed": not frames_identical(result.frames, base_frames),
        **stats,
        "passes_strict": passes_thresholds(stats, *STRICT),
        "passes_original": passes_thresholds(stats, *ORIGINAL),
    }


def class_totals(rows: list[dict]) -> dict:
    totals = {}
    for name in HASH_CLASSES:
        mine = [r for r in rows if r["hash_class"] == name and r["text_changed"]]
        compiled = [r for r in mine if r["compiled"]]
        totals[name] = {
            "pairs": len({r["pair"] for r in rows if r["hash_class"] == name}),
            "variants_changed_text": len(mine),
            "compiled": len(compiled),
            "skipped": len(mine) - len(compiled),
            "pixel_changing": sum(r["pixel_changed"] for r in compiled),
            "false_fails_strict": sum(not r["passes_strict"] for r in compiled),
            "false_fails_original": sum(not r["passes_original"] for r in compiled),
        }
    return totals


def sweep_none_class(rows: list[dict]) -> dict:
    positives = [
        {"label": f"{r['pair']}:{r['variant']}", **r} for r in rows if r["hash_class"] == "none" and r.get("compiled")
    ]
    negatives = load_negatives(ROOT / "results" / "pass_rule_validation.json")
    report = {"strict": summarize(positives, negatives, STRICT), "original": summarize(positives, negatives, ORIGINAL)}
    if not report["strict"]["false_fails"]:
        report["freeze_stands"] = True
        return report
    report["freeze_stands"] = False
    widening = smallest_widening(positives)
    if widening is None:
        report["widening"] = {"found": False}
        return report
    thresholds = tuple(widening["thresholds"].values())
    report["widening"] = {"found": True, **widening, "negatives": summarize(positives, negatives, thresholds)}
    return report


def main(out_path: Path, work_dir: Path, prefixes: list[str]) -> int:
    rows, pairs = [], {}
    with ReferenceRenderer() as ref_r, GodotRenderer(ROOT / "godot", work_dir) as godot:
        uv = uv_check(ref_r, godot)
        print(json.dumps({"uv_check": uv}))
        names = tuple(n for n in ROUNDING_NAMES if n != "uv" or uv["passes_strict"])
        variants = {**{n: (n,) for n in ROUNDING_NAMES}, "all": names}
        ports = [p for p in iter_hand_ports() if not prefixes or p.slug[:2] in prefixes]
        for pair, glsl, port, spec in ports:
            hash_class, snippet = classify_hash(glsl)
            pairs[pair] = {"hash_class": hash_class, "snippet": snippet}
            ref = ref_r.render(glsl, spec)
            base = godot.render(port, spec)
            if ref.frames is None or base.frames is None:
                pairs[pair]["unrendered"] = True
                continue
            for variant, rewrites in variants.items():
                source, changed = apply_rewrites(port, rewrites)
                row = {
                    "pair": pair,
                    "hash_class": hash_class,
                    "variant": variant,
                    "rewrites": changed,
                    "text_changed": source != port,
                }
                rows.append(
                    render_variant(godot, source, spec, ref.frames, base.frames, row) if row["text_changed"] else row
                )
            print(json.dumps([r for r in rows if r["pair"] == pair and r["text_changed"]], default=str))
    report = {
        "strict": dict(zip(KNOBS, STRICT, strict=False)),
        "original": dict(zip(KNOBS, ORIGINAL, strict=False)),
        "uv_check": uv,
        "pairs": pairs,
        "totals": class_totals(rows),
        "sweep_none_class": sweep_none_class(rows),
        "rows": rows,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("uv_check", "totals", "sweep_none_class")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]))
