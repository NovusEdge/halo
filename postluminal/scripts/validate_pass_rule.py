"""Runs every hand port and its negative controls through the pass rule; exits non-zero if the rule misjudges any."""

import json
import sys
from pathlib import Path

import numpy as np

from postluminal.controls import CONTROL_NAMES, gamma_shift, perturb_constant, scale_spec, shift_spec, static_spec
from postluminal.godot_renderer import GodotRenderer
from postluminal.handports import iter_hand_ports
from postluminal.reference import ReferenceRenderer
from postluminal.score import MAX_MEAN_ABS, MIN_SHARE_WITHIN, PIXEL_TOLERANCE, port_verdict, worst_stats

ROOT = Path(__file__).parents[1]
# A control whose frames stay this close to the port's own frames did not change the image, so no threshold can reject it.
VOID_MAX_ABS = 1


def _control_frames(name, port, spec, godot, own_frames):
    """(frames, reason): frames is None when the control could not produce any; reason says why ("no candidate", "timeout", "compile")."""
    if name == "y_flip":
        return [f[::-1] for f in own_frames], None
    if name == "gamma":
        return [gamma_shift(f) for f in own_frames], None
    if name == "constant":
        port = perturb_constant(port)
        if port is None:
            return None, "no candidate"
    if name == "time_shift":
        spec = shift_spec(spec, 1 / 30)
    if name == "time_scale":
        spec = scale_spec(spec, 0.9)
    if name == "static":
        spec = static_spec(spec)
    result = godot.render(port, spec)
    if result.frames is None:
        return None, "timeout" if result.timed_out else "compile"
    return result.frames, None


def _is_void(own_frames, frames) -> bool:
    return all(
        np.abs(a.astype(np.int16) - b.astype(np.int16)).max() <= VOID_MAX_ABS
        for a, b in zip(own_frames, frames, strict=True)
    )


def main(out_path: Path, work_dir: Path) -> int:
    rows, void_controls, render_failures = [], [], []
    with ReferenceRenderer() as ref_r, GodotRenderer(ROOT / "godot", work_dir) as godot:
        for pair, glsl, port, spec in iter_hand_ports():
            ref = ref_r.render(glsl, spec)
            own = godot.render(port, spec)
            if ref.frames is None or own.frames is None:
                render_failures.append(
                    [
                        pair,
                        "port" if ref.frames is not None else "reference",
                        "timeout" if own.timed_out else "compile",
                    ]
                )
                rows.append({"pair": pair, "port_passes": False, **dict.fromkeys(CONTROL_NAMES)})
                continue
            own_verdict = port_verdict(ref.frames, own.frames, True)
            row = {"pair": pair, "port_passes": own_verdict.passed, "port_worst": worst_stats(own_verdict.diffs)}
            for name in CONTROL_NAMES:
                frames, reason = _control_frames(name, port, spec, godot, own.frames)
                if frames is None:
                    if reason == "no candidate":
                        void_controls.append([pair, name, "no float literal other than 0.0 and 1.0"])
                        row[name] = None
                    else:
                        render_failures.append([pair, name, reason])
                        row[name] = False
                else:
                    verdict = port_verdict(ref.frames, frames, True)
                    is_void = _is_void(own.frames, frames)
                    if is_void:
                        void_controls.append([pair, name, f"frames within {VOID_MAX_ABS} level of the port's own"])
                    row[name] = None if is_void else verdict.passed
                    row[f"{name}_worst"] = {**worst_stats(verdict.diffs), "void": is_void}
            rows.append(row)
    false_fails = [r["pair"] for r in rows if not r["port_passes"]]
    false_passes = [[r["pair"], n] for r in rows for n in CONTROL_NAMES if r[n]]
    controls_counted = sum(r[n] is not None for r in rows for n in CONTROL_NAMES)
    report = {
        "thresholds": {
            "pixel_tolerance": PIXEL_TOLERANCE,
            "min_share_within": MIN_SHARE_WITHIN,
            "max_mean_abs": MAX_MEAN_ABS,
        },
        "pairs": len(rows),
        "controls_counted": controls_counted,
        "false_fail_rate": len(false_fails) / len(rows),
        "false_pass_rate": len(false_passes) / controls_counted,
        "false_fails": false_fails,
        "false_passes": false_passes,
        "void_controls": void_controls,
        "render_failures": render_failures,
        "rows": rows,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    summary_keys = (
        "pairs",
        "controls_counted",
        "false_fail_rate",
        "false_pass_rate",
        "false_fails",
        "false_passes",
        "void_controls",
        "render_failures",
    )
    print(json.dumps({k: report[k] for k in summary_keys}, indent=2))
    return 0 if not false_fails and not false_passes else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
