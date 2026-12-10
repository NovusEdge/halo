"""Renders each hand port's equivalent rewrites against the reference: a correct port must pass the rule whatever its arithmetic."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

from postluminal.controls import REWRITE_NAMES, apply_rewrites
from postluminal.godot_renderer import GodotRenderer
from postluminal.handports import iter_hand_ports
from postluminal.reference import ReferenceRenderer
from postluminal.score import ORIGINAL, STRICT, passes_thresholds, port_verdict, worst_stats
from postluminal.sweep import KNOBS

ROOT = Path(__file__).parents[1]
VARIANTS = {"all": REWRITE_NAMES, "literal": ("literal",)}


def main(out_path: Path, work_dir: Path) -> int:
    rows = []
    with ReferenceRenderer() as ref_r, GodotRenderer(ROOT / "godot", work_dir) as godot:
        for pair, glsl, port, spec in iter_hand_ports():
            ref = ref_r.render(glsl, spec)
            for variant, names in VARIANTS.items():
                source, changed = apply_rewrites(port, names)
                row = {"pair": pair, "variant": variant, "rewrites": changed, "text_changed": source != port}
                result = godot.render(source, spec) if ref.frames is not None else None
                if result is None or result.frames is None:
                    rows.append(
                        {
                            **row,
                            "compiled": False,
                            "timed_out": bool(result and result.timed_out),
                            "compile_errors": [asdict(e) for e in result.compile_errors]
                            if result
                            else ["reference failed"],
                        }
                    )
                    continue
                stats = worst_stats(port_verdict(ref.frames, result.frames, True).diffs)
                rows.append(
                    {
                        **row,
                        "compiled": True,
                        **stats,
                        "passes_strict": passes_thresholds(stats, *STRICT),
                        "passes_original": passes_thresholds(stats, *ORIGINAL),
                    }
                )
    compiled = [r for r in rows if r["compiled"]]
    report = {
        "strict": dict(zip(KNOBS, STRICT, strict=False)),
        "original": dict(zip(KNOBS, ORIGINAL, strict=False)),
        "totals": {
            variant: {
                "pairs": sum(r["variant"] == variant for r in rows),
                "changed_text": sum(r["variant"] == variant and r["text_changed"] for r in rows),
                "compiled": sum(r["variant"] == variant for r in compiled),
                "skipped": sum(r["variant"] == variant and not r["compiled"] for r in rows),
                "false_fails_strict": sum(r["variant"] == variant and not r["passes_strict"] for r in compiled),
                "false_fails_original": sum(r["variant"] == variant and not r["passes_original"] for r in compiled),
            }
            for variant in VARIANTS
        },
        "changed_per_rewrite": {
            n: sum(n in r["rewrites"] for r in rows if r["variant"] == "all") for n in REWRITE_NAMES
        },
        "rows": rows,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("totals", "changed_per_rewrite")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
