"""The demo Space's gallery: which items it shows, chosen from two eval-command runs over the same sets, and the
clips it renders with the harness's own renderers, the original beside the base model's and Postluminal's first
attempts. Module CLI: `python -m postluminal.gallery {select,render}`; render runs in the Halo image with ffmpeg.
"""

import argparse
import json
import random
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from postluminal.batch import open_pair
from postluminal.constructs import REPORTED_CONSTRUCTS
from postluminal.evalcmd import conditions_mismatch, set_dirs
from postluminal.facts import COMPILED_WITHIN_LIMIT, PASSED_WITHIN_LIMIT, headline_cells, load_sets, pair_counts
from postluminal.fixer import attempt_path
from postluminal.gguf import NOT_THE_MODEL
from postluminal.godot_renderer import GodotResult
from postluminal.loop import ATTEMPTS, COMPILE_ATTEMPTS
from postluminal.prompts import extract_port
from postluminal.records import read_jsonl
from postluminal.refcache import DEFAULT_CACHE, RefCache
from postluminal.reference import ReferenceRenderer, ReferenceResult
from postluminal.render_spec import RenderSpec
from postluminal.score import PIXEL_TOLERANCE

REAL_SET = "set3"
FRESH_SET = "fresh-s1"
FRESH_SHOWN = 12
SAMPLE_SEED = 0
SIDES = ("base", "tuned")
# 960x540 shows near 1:1 in the Space's ~900 px panels; the not-compiled text and the gap scale with it.
PANEL = (960, 540)
GAP = 12
PANEL_TEXT_SIZE = 30
FPS = 30
CLIP_FRAMES = 90
CLIP_START_S = 1.0
# The page's dark background, and a lighter grey for a side that has no reply, so an empty panel reads as missing
# rather than as a black render.
BACKGROUND = (17, 19, 24)
EMPTY_PANEL = (48, 52, 60)
NOT_COMPILED_PANEL = (70, 24, 28)
ERROR_LINE_CHARS = 80
# Why a side with a reply has no scored render, by its first verdict's failure; page.js keeps the same wording.
NOT_SCORED_LABELS = {"compile": "does not compile", "timeout": "timed out"}
NOT_SCORED_DEFAULT = "not scored: harness fault"
# The eval's 20 s per 6 frames scaled to the clip's 90 frames; Godot measures about 0.02 s a frame, so this is
# headroom against a slow host, not the expected time.
RENDER_TIMEOUT_S = 300.0
# Caps a clip's bitrate; only grain-like frames reach it (three came out at 30-50 MB, about 133 Mbit/s). libvpx
# refuses -maxrate beside -b:v 0, so VP9 runs constrained quality, where -b:v is the ceiling; libvpx overshoots it
# about 3x on pure noise, while x264's VBV holds it.
RATE_CEILING = "6M"
X264_VBV = ("-maxrate", RATE_CEILING, "-bufsize", "12M")
BYTE_KEYS = ("bytes", "tile_bytes", "diff_bytes", "final_bytes", "final_diff_bytes")
MEDIA = {"webm": "video/webm", "mp4": "video/mp4", "webp": "image/webp"}
# A pixel this far off in its worst channel, or more, is drawn at the ramp's top; HEAT_RAMP holds (error, colour)
# stops from the first error above PIXEL_TOLERANCE, brightening in every channel from dark red to near-white.
HEAT_SATURATED_AT = 64
HEAT_RAMP = (
    (PIXEL_TOLERANCE + 1, (64, 0, 0)),
    (24, (230, 80, 0)),
    (HEAT_SATURATED_AT, (255, 245, 230)),
)
TILE_SCALE = 2
HEADLINE_METRICS = (
    (", first attempt", ("model", "pass_at_1")),
    (", within 3 attempts", ("model", "pass_within", "3")),
    (f", within {COMPILE_ATTEMPTS} attempts", PASSED_WITHIN_LIMIT),
    (f", compiles within {COMPILE_ATTEMPTS} attempts", COMPILED_WITHIN_LIMIT),
)
# A fresh candidate whose reference frame correlates with an earlier pick's above this is a look-alike. The frame is
# the clip's first, a 32x18 grey thumbnail averaged down from the panel (BOX) and normalised to zero mean, unit variance.
LOOKALIKE_CORRELATION = 0.8
SIGNATURE_SIZE = (32, 18)
LOOKALIKE_FRAME_TIME_S = CLIP_START_S
FrameOf = Callable[[dict], np.ndarray]
HEADLINE_FRESH_LABEL = "Generated shaders"
HEADLINE_CONVERTER_LABEL = "Converter failures"
HEADLINE_CONVERTER_SUFFIX = ", first attempt"
CONVERTER_FAILURES = "pass_at_1_on_converter_failures"


def _fixes(set_dir: Path) -> dict[str, dict]:
    """The compile fixer's record of each item it was asked about, with the reply of the attempt that compiled."""
    runs_path = set_dir / "fixer" / "runs.jsonl"
    if not runs_path.exists():
        return {}
    fixes = {}
    for fix in read_jsonl(runs_path):
        reply = None
        if fix["fixed_at"]:
            replies = read_jsonl(attempt_path(set_dir, fix["fixed_at"], "jsonl"))
            reply = next(row.get("raw") for row in replies if row["id"] == fix["item_id"])
        fixes[fix["item_id"]] = fix | {"reply": reply}
    return fixes


def load_runs(out: Path, label: str) -> dict[str, dict]:
    """One set's item runs by id, each carrying its first attempt's reply, `replies`, every attempt's reply by
    attempt number, and `fixer` when the compile fixer was asked about it."""
    model_dir = out / label / "model"
    by_attempt = {
        int(path.stem.removeprefix("attempt")): {row["id"]: row.get("raw") for row in read_jsonl(path)}
        for path in model_dir.glob("attempt*.jsonl")
    }
    fixes = _fixes(out / label)
    return {
        run["item_id"]: run
        | {
            "first_reply": by_attempt.get(1, {}).get(run["item_id"]),
            "replies": {k: replies.get(run["item_id"]) for k, replies in by_attempt.items()},
        }
        | ({"fixer": fixes[run["item_id"]]} if run["item_id"] in fixes else {})
        for run in read_jsonl(model_dir / "runs.jsonl")
    }


def signature(frame: np.ndarray) -> np.ndarray:
    """The frame as a SIGNATURE_SIZE grey thumbnail with zero mean and unit variance (all zeros for a flat frame)."""
    grey = Image.fromarray(frame[..., :3]).convert("L").resize(SIGNATURE_SIZE, Image.Resampling.BOX)
    centred = np.asarray(grey, np.float64) - np.mean(grey)
    spread = centred.std()
    return centred / spread if spread else centred


def correlation(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.mean(first * second))


class PickedFrames:
    """The signatures of the items picked so far, to find a candidate that looks like one of them."""

    def __init__(self, frame_of: FrameOf):
        self._frame_of = frame_of
        self._signatures: dict[str, np.ndarray] = {}

    def matches(self, item: dict) -> list[tuple[str, float]]:
        """The picked ids whose frame correlates with the item's above LOOKALIKE_CORRELATION, with the correlation."""
        candidate = signature(self._frame_of(item))
        scored = [(picked, correlation(candidate, other)) for picked, other in self._signatures.items()]
        return [(picked, score) for picked, score in scored if score > LOOKALIKE_CORRELATION]

    def add(self, item: dict) -> None:
        self._signatures[item["id"]] = signature(self._frame_of(item))


def _first(run: dict) -> dict:
    return (run.get("verdicts") or [{}])[0]


def _compile_error_line(verdict: dict) -> str | None:
    """The first non-empty compile message, else the first line of the feedback, cut to ERROR_LINE_CHARS."""
    messages = verdict.get("compile_messages") or [verdict.get("feedback") or ""]
    messages = [messages] if isinstance(messages, str) else messages
    lines = [line.strip() for message in messages for line in str(message).splitlines() if line.strip()]
    return lines[0][:ERROR_LINE_CHARS] if lines else None


def _attempt_error_line(verdict: dict, passed: bool) -> str | None:
    """Why an attempt failed in one line: the first compile message, or for a mismatch the share of pixels in tolerance."""
    if passed:
        return None
    if verdict.get("failure") == "mismatch" and verdict.get("worst_share_within") is not None:
        return f"renders differently: {verdict['worst_share_within']:.1%} of pixels within tolerance"[
            :ERROR_LINE_CHARS
        ]
    return _compile_error_line(verdict)


def model_side(run: dict) -> dict:
    first = _first(run)
    reply = run["first_reply"]
    verdicts = run.get("verdicts") or []
    final = run["passed_at"] or len(verdicts)
    final_verdict = verdicts[final - 1] if final else {}
    final_reply = run.get("replies", {}).get(final) if final > 1 else reply
    side = {
        "port": extract_port(reply) if reply is not None else None,
        "pass_at_1": run["passed_at"] == 1,
        "passed_at": run["passed_at"],
        "compiled": first.get("compiled"),
        "compile_error": None if first.get("compiled") else _compile_error_line(first),
        "failure": first.get("failure"),
        "message": first.get("feedback") or first.get("error"),
        "attempts": [
            {
                "attempt": k,
                "passed": run["passed_at"] == k,
                "failure": verdict.get("failure"),
                "error_line": _attempt_error_line(verdict, run["passed_at"] == k),
            }
            for k, verdict in enumerate(verdicts, 1)
        ],
        "final_attempt": final,
        "final_port": extract_port(final_reply) if final_reply is not None else None,
        "final_compiled": final_verdict.get("compiled"),
    }
    if first.get("failure") == "mismatch":
        side["share_within"] = first["worst_share_within"]
    fix = run.get("fixer")
    if fix:
        # `fixed_by` is present, None or the fixer's model, exactly when the fixer was asked about this side.
        side["fixed_by"] = fix["fixed_by"]
        if fix["fixed_by"]:
            side |= {"final_port": extract_port(fix["reply"]), "final_compiled": True, "fixed_after": len(verdicts)}
    return side


def outcome_counts(base: dict[str, dict], tuned: dict[str, dict]) -> dict[str, int]:
    """First-attempt outcomes over every item both runs scored."""
    shared = sorted(set(base) & set(tuned))
    counts = {"n": len(shared), "both": 0, "tuned_only": 0, "base_only": 0, "neither": 0}
    outcomes = {
        (True, True): "both",
        (False, True): "tuned_only",
        (True, False): "base_only",
        (False, False): "neither",
    }
    for item_id in shared:
        counts[outcomes[base[item_id]["passed_at"] == 1, tuned[item_id]["passed_at"] == 1]] += 1
    return counts


def exemplars(
    tuned: dict[str, dict], items: dict[str, dict], shown: set[str], picked: PickedFrames | None = None
) -> dict[str, str]:
    """Per reported construct, the first item by id whose tuned first attempt failed, to compile or to match,
    skipping items already shown, items already chosen for another construct and, given `picked`, look-alikes of
    its items (each exemplar is added to it)."""
    chosen: dict[str, str] = {}
    for item_id in sorted(tuned):
        first = _first(tuned[item_id])
        if item_id in shown:
            continue
        if tuned[item_id]["passed_at"] == 1 or first.get("failure") in NOT_THE_MODEL:
            continue
        for construct in items[item_id]["constructs"]:
            if construct in REPORTED_CONSTRUCTS and construct not in chosen:
                if picked is not None:
                    if picked.matches(items[item_id]):
                        break
                    picked.add(items[item_id])
                chosen[construct] = item_id
                break
    return chosen


def _entry(item: dict, label: str, kind: str, base: dict, tuned: dict) -> dict:
    entry = {
        "id": item["id"],
        "set": label,
        "kind": kind,
        "constructs": item["constructs"],
        "uses_mouse": item["uses_mouse"],
        "source": item["source"],
        "base": model_side(base),
        "tuned": model_side(tuned),
    }
    if kind == "real":
        entry["credit"] = {key: item[key] for key in ("author", "license", "source_url", "adaptation")}
    return entry


def headline_rows(base_outs: list[Path], tuned_outs: list[Path], compare: dict | None) -> list[dict]:
    """The headline numbers as pass counts, the same cells the writeup's headline table holds (facts.headline_cells)
    for each system, plus the converter-failures row from the compare report where it has one."""
    base_sets, tuned_sets = load_sets(base_outs), load_sets(tuned_outs)
    per_metric = [
        (
            suffix,
            zip(
                headline_cells(base_sets, path, tuned_sets),
                headline_cells(tuned_sets, path, base_sets),
                strict=True,
            ),
        )
        for suffix, path in HEADLINE_METRICS
    ]
    rows = []
    for cells in zip(*(pairs for _, pairs in per_metric), strict=True):
        for (suffix, _), (base, tuned) in zip(per_metric, cells, strict=True):
            if not (base.n and tuned.n):
                continue
            label = HEADLINE_FRESH_LABEL if base.label == "fresh" else base.title
            rows.append(
                {"label": label + suffix}
                | {"base_pass": base.passes, "base_n": base.n, "tuned_pass": tuned.passes, "tuned_n": tuned.n}
            )
    result = ((compare or {}).get("fresh") or {}).get(CONVERTER_FAILURES)
    if result:
        base_pass, tuned_pass = pair_counts(result)
        row = {
            "label": HEADLINE_CONVERTER_LABEL + HEADLINE_CONVERTER_SUFFIX,
            "base_pass": base_pass,
            "base_n": result["n"],
        }
        after_fresh = sum(r["label"].startswith(HEADLINE_FRESH_LABEL) for r in rows)
        rows.insert(after_fresh, row | {"tuned_pass": tuned_pass, "tuned_n": result["n"]})
    return rows


def _compile_attempts(out: Path) -> int:
    return json.loads((out / "summary.json").read_text()).get("compile_attempts", ATTEMPTS)


def require_same_conditions(
    base_outs: list[Path], tuned_outs: list[Path], base_dirs: dict[str, Path], tuned_dirs: dict[str, Path]
) -> None:
    """Raises ValueError when base and tuned ran a set to different numbers of attempts, or when the directories
    differ in a compared setting (the extension settings only among the extended directories)."""
    for label in sorted(base_dirs.keys() & tuned_dirs.keys()):
        base_attempts, tuned_attempts = _compile_attempts(base_dirs[label]), _compile_attempts(tuned_dirs[label])
        if base_attempts != tuned_attempts:
            raise ValueError(
                f"set {label}: base ran to {base_attempts} attempts and tuned to {tuned_attempts}; "
                "extend both runs of a set or neither"
            )
    mismatch = conditions_mismatch([*base_outs, *tuned_outs], mixed_extensions=True)
    if mismatch:
        raise ValueError(f"the runs were not made under the same conditions: {mismatch}")


def _still_fails(entry: dict, side: str) -> dict:
    attempts = entry[side]["attempts"]
    return {
        "id": entry["id"],
        "set": entry["set"],
        "side": side,
        "attempts": len(attempts),
        "error_line": attempts[-1]["error_line"],
    }


def select(
    base_outs: list[Path],
    tuned_outs: list[Path],
    labels: dict[str, str],
    compare: dict | None = None,
    *,
    frame_of: FrameOf,
) -> dict:
    """The gallery's entries: all of set 3, and fresh items drawn in seeded order that skip any whose reference frame
    (`frame_of(item)`) looks like an earlier pick's, then per construct an exemplar failure the same way. An entry
    with a side the compile fixer was asked about and could not compile moves to `still_fails`, one record per side.
    Raises ValueError for runs that disagree on a set's attempts or on any other compared setting, and for too few
    distinct fresh items."""
    base_dirs, tuned_dirs = set_dirs(base_outs), set_dirs(tuned_outs)
    require_same_conditions(base_outs, tuned_outs, base_dirs, tuned_dirs)
    picked = PickedFrames(frame_of)
    entries, counts, set3_lookalike_pairs = [], {}, []
    for label in (REAL_SET, FRESH_SET):
        if label not in base_dirs or label not in tuned_dirs:
            raise ValueError(f"both runs must score {label}; the gallery compares the same items")
        items = {item["id"]: item for item in read_jsonl(tuned_dirs[label] / label / "items.jsonl")}
        base, tuned = load_runs(base_dirs[label], label), load_runs(tuned_dirs[label], label)
        counts[label] = outcome_counts(base, tuned)
        shared = sorted(set(base) & set(tuned))
        if label == REAL_SET:
            for item_id in shared:
                set3_lookalike_pairs += [
                    {"a": earlier, "b": item_id, "correlation": round(score, 4)}
                    for earlier, score in picked.matches(items[item_id])
                ]
                picked.add(items[item_id])
                entries.append(_entry(items[item_id], label, "real", base[item_id], tuned[item_id]))
            continue
        sample = []
        for item_id in random.Random(SAMPLE_SEED).sample(shared, len(shared)):
            if len(sample) == FRESH_SHOWN:
                break
            if not picked.matches(items[item_id]):
                picked.add(items[item_id])
                sample.append(item_id)
        if len(sample) < FRESH_SHOWN:
            raise ValueError(f"only {len(sample)} of {len(shared)} fresh items are unlike the earlier picks")
        entries += [_entry(items[i], label, "fresh", base[i], tuned[i]) for i in sorted(sample)]
        for construct, item_id in sorted(exemplars({i: tuned[i] for i in shared}, items, set(sample), picked).items()):
            entries.append(
                _entry(items[item_id], label, "exemplar", base[item_id], tuned[item_id]) | {"construct": construct}
            )
    still_fails = [
        _still_fails(e, side)
        for e in entries
        for side in SIDES
        if "fixed_by" in e[side] and not e[side]["final_compiled"]
    ]
    failed_ids = {failure["id"] for failure in still_fails}
    return {
        "labels": labels,
        "runs": {"base": [str(p) for p in base_outs], "tuned": [str(p) for p in tuned_outs]},
        "selection_note": f"fresh items drawn with seed {SAMPLE_SEED}, skipping look-alikes of earlier picks",
        "set3_lookalike_pairs": set3_lookalike_pairs,
        "counts": counts,
        "entries": [e for e in entries if e["id"] not in failed_ids],
        "still_fails": still_fails,
        "still_fails_count": len(still_fails),
        "headline": headline_rows(base_outs, tuned_outs, compare),
    }


def changed_entries(old: dict, new: dict) -> list[str]:
    """The ids of `new`'s entries that are not in `old` or whose base or tuned side differs: the entries to render
    again after a run was extended."""
    old_by_id = {entry["id"]: entry for entry in old["entries"]}
    return [
        entry["id"]
        for entry in new["entries"]
        if entry["id"] not in old_by_id or any(old_by_id[entry["id"]][side] != entry[side] for side in SIDES)
    ]


def clip_spec(uses_mouse: bool) -> RenderSpec:
    """One size, CLIP_FRAMES times from CLIP_START_S at FPS, and the mouse held at the centre for a mouse item."""
    times = tuple(round(CLIP_START_S + frame / FPS, 4) for frame in range(CLIP_FRAMES))
    return RenderSpec((PANEL,), times, ((0.5, 0.5),) if uses_mouse else ())


def _not_compiled_panel(label: str, error_line: str) -> np.ndarray:
    height = PANEL[1]
    image = Image.new("RGB", PANEL, NOT_COMPILED_PANEL)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(PANEL_TEXT_SIZE)
    draw.text((24, height // 2 - 42), label, fill=(255, 255, 255), font=font)
    draw.text((24, height // 2 + 6), error_line, fill=(255, 255, 255), font=font)
    return np.asarray(image)


def compose(panels: list[list[np.ndarray] | tuple[str, str] | None]) -> np.ndarray:
    """The clip's frames, shape (frames, height, width, 3): the panels left to right, GAP pixels apart. A panel is
    its frames, None for a side with no reply (EMPTY_PANEL), or the (label, error line) of a port that was not scored."""
    width, height = PANEL
    clip = np.empty((CLIP_FRAMES, height, len(panels) * width + (len(panels) - 1) * GAP, 3), np.uint8)
    clip[...] = BACKGROUND
    for index, panel in enumerate(panels):
        left = index * (width + GAP)
        if isinstance(panel, tuple):
            clip[:, :, left : left + width] = _not_compiled_panel(*panel)
        else:
            clip[:, :, left : left + width] = np.stack([f[..., :3] for f in panel]) if panel else EMPTY_PANEL
    return clip


def heat_map(error: np.ndarray) -> np.ndarray:
    """RGB for a per-pixel error (max over channels of |port - original|): black up to PIXEL_TOLERANCE, then the
    HEAT_RAMP, which stays at its last colour from HEAT_SATURATED_AT."""
    levels = [level for level, _ in HEAT_RAMP]
    colours = np.array([colour for _, colour in HEAT_RAMP], np.float64)
    channels = [np.interp(error, levels, colours[:, c]) for c in range(3)]
    return np.where((error > PIXEL_TOLERANCE)[..., None], np.stack(channels, axis=-1).round(), 0).astype(np.uint8)


def diff_frame(original: np.ndarray, port: np.ndarray) -> np.ndarray:
    error = np.abs(original[..., :3].astype(np.int16) - port[..., :3].astype(np.int16)).max(axis=-1)
    return heat_map(error)


def halve(clip: np.ndarray) -> np.ndarray:
    """The clip downscaled TILE_SCALE times by averaging each block of pixels."""
    frames, height, width, channels = clip.shape
    blocks = clip.reshape(frames, height // TILE_SCALE, TILE_SCALE, width // TILE_SCALE, TILE_SCALE, channels)
    return blocks.mean(axis=(2, 4)).round().astype(np.uint8)


def encode(clip: np.ndarray, stem: Path, poster: bool = True) -> dict[str, int]:
    """VP9 WebM, H.264 MP4 (even sizes, yuv420p, so every browser plays one) and, with poster, a WebP of the middle frame."""
    frames, height, width, _ = clip.shape
    raw = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}"]
    raw += ["-r", str(FPS), "-i", "-"]
    outputs = {
        "webm": [
            "-c:v",
            "libvpx-vp9",
            "-crf",
            "30",
            "-b:v",
            RATE_CEILING,
            "-row-mt",
            "1",
            "-pix_fmt",
            "yuv420p",
        ],
        "mp4": [
            "-c:v",
            "libx264",
            "-crf",
            "22",
            *X264_VBV,
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ],
    }
    # Appended, not with_suffix: a named clip's stem (<id>.diff) already has a dot, and with_suffix would replace it
    # and overwrite the entry's main clip.
    paths = {suffix: stem.parent / f"{stem.name}.{suffix}" for suffix in (*outputs, *(["webp"] if poster else []))}
    for suffix, options in outputs.items():
        subprocess.run([*raw, *options, str(paths[suffix])], input=clip.tobytes(), check=True)
    if poster:
        subprocess.run(
            [*raw, "-frames:v", "1", "-c:v", "libwebp", "-quality", "85", str(paths["webp"])],
            input=clip[frames // 2].tobytes(),
            check=True,
        )
    return {suffix: path.stat().st_size for suffix, path in paths.items()}


def _require_frames(result: GodotResult | ReferenceResult, entry: dict, side: str) -> list[np.ndarray]:
    """The render's frames; a side the eval scored as compiled, or the reference, must have them here too, since a
    grey panel under a caption would misreport. Raises RuntimeError with the renderer's own error otherwise."""
    if result.frames is not None:
        return result.frames
    if result.timed_out:
        cause = f"timed out after {RENDER_TIMEOUT_S:.0f} s"
    else:
        errors = getattr(result, "error", None) or "; ".join(e.message for e in getattr(result, "compile_errors", ()))
        cause = f"returned no frames: {errors}" if errors else "returned no frames"
    raise RuntimeError(f"{entry['id']}: the {side} render {cause}; rerun this item by hand")


def _side_panel(pair, spec: RenderSpec, entry: dict, side: str, port, compiled, failure, error_line):
    """A side's panel for a port: None without one, its frames if it compiled, else the (label, error line) pair."""
    if not port:
        return None
    if compiled:
        return _require_frames(pair.godot.render(port, spec), entry, side)
    return (NOT_SCORED_LABELS.get(failure, NOT_SCORED_DEFAULT), error_line or "")


def _diff_panels(original: list[np.ndarray], panels: list) -> list:
    """The side panels (after the original) as difference frames, on the raw frames: an encoded clip's compression
    noise alone exceeds the tolerance. A not-compiled or empty panel stays as it is."""
    return [
        [diff_frame(o, p) for o, p in zip(original, panel, strict=True)] if isinstance(panel, list) else panel
        for panel in panels[1:]
    ]


def _final_failure(side: dict) -> tuple[str | None, str | None]:
    """The failure and compile-error line of a side's final attempt."""
    last = side["attempts"][side["final_attempt"] - 1]
    return last["failure"], last["error_line"]


def render(selection: dict, out: Path, only: set[str] | None = None, records: Path | None = None) -> dict:
    """Renders every entry of the selection into `out` and writes gallery.json. With `only`, renders just those ids
    and takes every other entry's record from the existing gallery.json, `records` or else `out`'s, leaving its clips
    where they are; an entry the selection no longer holds (moved to `still_fails`) leaves the gallery. Raises
    ValueError, before rendering, for an id the selection lacks or an entry with no existing record."""
    entries = selection["entries"]
    if only is not None:
        unknown = sorted(only - {e["id"] for e in entries})
        if unknown:
            raise ValueError(f"not in the selection: {', '.join(unknown)}")
        existing = {e["id"]: e for e in json.loads((records or out / "gallery.json").read_text())["entries"]}
        unrecorded = [e["id"] for e in entries if e["id"] not in only and e["id"] not in existing]
        if unrecorded:
            raise ValueError(f"no record in the existing gallery.json: {', '.join(unrecorded)}; name them in --only")
        entries = [e for e in entries if e["id"] in only]
    media = out / "media"
    media.mkdir(parents=True, exist_ok=True)

    def _add_clip(entry: dict, name: str, clip: np.ndarray) -> None:
        entry[f"{name}_bytes"] = encode(clip, media / f"{entry['id']}.{name}", poster=False)
        entry["media"][name] = {suffix: f"media/{entry['id']}.{name}.{suffix}" for suffix in entry[f"{name}_bytes"]}

    pair = open_pair(0, out / "renderers", RENDER_TIMEOUT_S)
    try:
        for position, entry in enumerate(entries, 1):
            started = time.monotonic()
            spec = clip_spec(entry["uses_mouse"])
            original = _require_frames(pair.reference.render(entry["source"], spec), entry, "reference")

            panels = [original] + [
                _side_panel(pair, spec, entry, side, e["port"], e["compiled"], e["failure"], e["compile_error"])
                for side in SIDES
                for e in [entry[side]]
            ]
            entry["bytes"] = encode(compose(panels), media / entry["id"])
            entry["media"] = {suffix: f"media/{entry['id']}.{suffix}" for suffix in MEDIA}
            _add_clip(entry, "diff", compose(_diff_panels(original, panels)))
            if entry["tuned"]["pass_at_1"]:
                _add_clip(entry, "tile", halve(compose([panels[2]])))
            if any(entry[side]["final_attempt"] != 1 for side in SIDES):
                finals = [original] + [
                    _side_panel(pair, spec, entry, side, e["final_port"], e["final_compiled"], *_final_failure(e))
                    for side in SIDES
                    for e in [entry[side]]
                ]
                _add_clip(entry, "final", compose(finals))
                _add_clip(entry, "final_diff", compose(_diff_panels(original, finals)))
            # A box stage that times out returns nothing, so its log is the only record of how far it got.
            print(
                f"gallery {position}/{len(entries)} {entry['id']} done in {time.monotonic() - started:.1f} s",
                file=sys.stderr,
                flush=True,
            )
    finally:
        pair.close()
    if only is not None:
        selection["entries"] = [e if e["id"] in only else existing[e["id"]] for e in selection["entries"]]
    selection["panel"] = {"width": PANEL[0], "height": PANEL[1], "gap": GAP, "diff_order": list(SIDES)}
    (out / "gallery.json").write_text(json.dumps(selection, indent=1) + "\n")
    totals = {key: sum(sum(e[key].values()) for e in selection["entries"] if key in e) for key in BYTE_KEYS}
    return {"entries": len(selection["entries"]), **totals}


def _select(args: argparse.Namespace) -> int:
    compare = json.loads(args.compare.read_text()) if args.compare else None
    cache, renderer = RefCache(args.cache), ReferenceRenderer(RENDER_TIMEOUT_S)

    def reference_frame(item: dict) -> np.ndarray:
        spec = replace(clip_spec(item["uses_mouse"]), times=(LOOKALIKE_FRAME_TIME_S,))
        return cache.frames(renderer, item["source"], spec)[0]

    try:
        selection = select(
            args.base,
            args.tuned,
            {"base": args.base_label, "tuned": args.tuned_label},
            compare,
            frame_of=reference_frame,
        )
    finally:
        renderer.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(selection, indent=1) + "\n")
    kinds = {kind: sum(e["kind"] == kind for e in selection["entries"]) for kind in ("real", "fresh", "exemplar")}
    summary = {"out": str(args.out), "entries": kinds, "counts": selection["counts"]}
    print(json.dumps(summary | {"still_fails": selection["still_fails_count"]}))
    return 0


def _render(args: argparse.Namespace) -> int:
    out, only = args.into or args.out, set(args.only) if args.only else None
    print(json.dumps(render(json.loads(args.selection.read_text()), out, only, args.records)))
    return 0


def _changed(args: argparse.Namespace) -> int:
    old, new = (json.loads(path.read_text()) for path in (args.old, args.new))
    print(" ".join(changed_entries(old, new)))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.gallery")
    sub = parser.add_subparsers(dest="command", required=True)
    pick = sub.add_parser("select", help="choose the gallery's items from two eval-command runs")
    pick.add_argument("--base", type=Path, nargs="+", required=True, help="the base model's eval output directories")
    pick.add_argument("--tuned", type=Path, nargs="+", required=True, help="the tuned model's eval output directories")
    pick.add_argument("--base-label", required=True)
    pick.add_argument("--tuned-label", required=True)
    pick.add_argument("--compare", type=Path, help="the compare report of the same two systems, base first")
    pick.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="the reference frame cache")
    pick.add_argument("--out", type=Path, required=True)
    pick.set_defaults(handler=_select)
    clips = sub.add_parser("render", help="render and encode every selected item's clip (Halo image, ffmpeg)")
    clips.add_argument("--selection", type=Path, required=True)
    target = clips.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path, help="a new gallery directory; renders every entry")
    target.add_argument(
        "--into", type=Path, help="an existing gallery directory to merge into; needs --only (list them: `changed`)"
    )
    clips.add_argument("--only", nargs="+", metavar="ID", help="render just these entries; others keep their clips")
    clips.add_argument(
        "--records",
        type=Path,
        help="with --only, the gallery.json the other entries' records come from (default: --into's)",
    )
    clips.set_defaults(handler=_render)
    changed = sub.add_parser("changed", help="the entries of a new selection whose sides differ from a gallery.json")
    changed.add_argument("--old", type=Path, required=True, help="the rendered gallery's gallery.json")
    changed.add_argument("--new", type=Path, required=True, help="the new selection")
    changed.set_defaults(handler=_changed)
    args = parser.parse_args(argv)
    if args.command == "render" and bool(args.into) != bool(args.only):
        parser.error("--only and --into go together")
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
