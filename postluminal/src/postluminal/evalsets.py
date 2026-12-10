"""Builds and freezes the eval sets: set 1 (generator), the quick eval, set 2 (teacher-written) and set 3 (real shaders)."""

import argparse
import hashlib
import json
import random
import re
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from postluminal import HARNESS_VERSION, PROJECT_DIR
from postluminal.constructs import CONSTRUCTS, detect_constructs
from postluminal.gen import parts
from postluminal.gen.filter import keep_shaders
from postluminal.llm import Request, SpendGuard, endpoint, run_requests
from postluminal.prompts import extract_port
from postluminal.records import read_jsonl, write_jsonl
from postluminal.refcache import DEFAULT_CACHE, RefCache
from postluminal.reference import ReferenceRenderer
from postluminal.render_spec import render_spec_for

EVALSETS_DIR = PROJECT_DIR / "evalsets"
MANIFEST = "MANIFEST.json"
FROZEN_FILES = (
    "set1.jsonl",
    "quick.jsonl",
    "probe.jsonl",
    "set2.jsonl",
    "set3.jsonl",
    "set4.jsonl",
    "set2_themes.json",
    "set4_themes.json",
    "real/sources.json",
    "create_fs.jsonl",
    "create_mat.jsonl",
    "create_critique.json",
    "create_edit.jsonl",
)
REQUIRED_BEFORE_TRAINING = ("set1.jsonl", "quick.jsonl", "set2.jsonl", "set3.jsonl")
MAX_FILE_BYTES = 10_000_000
SET2_SEED_BASE = 200_000
SET3_SEED_BASE = 300_000
SET4_SEED_BASE = 400_000
# Per teacher-written set: request id prefix and candidate seed base.
TEACHER_SETS = {"2": ("t", SET2_SEED_BASE), "4": ("s4", SET4_SEED_BASE)}
LICENSES = ("MIT", "Apache-2.0", "CC0-1.0")
MOUSE_SHARE = 0.25
HINT_SHARE = 0.5
TEACHER_SYSTEM = "You write original Shadertoy fragment shaders."
TEACHER_REFERENCES_SENTENCE = "For style only, two shaders by other authors follow. Do not copy them."
TEACHER_REFERENCES = (
    f"{TEACHER_REFERENCES_SENTENCE}\n\n```glsl\n{{reference_a}}\n```\n\n```glsl\n{{reference_b}}\n```\n\n"
)
TEACHER_TEMPLATE = (
    "Write one original Shadertoy shader on this theme: {theme}.\n"
    "\n"
    "Requirements:\n"
    "- Single pass in Shadertoy form: define `void mainImage(out vec4 fragColor, in vec2 fragCoord)` and use the "
    "uniforms iTime and iResolution{mouse_clause}. Do not declare them, and do not write #version, precision "
    "statements or main().\n"
    "- No textures, no iChannel inputs, no buffers, no iFrame.\n"
    "- Valid GLSL ES 3.00 as WebGL 2 compiles it: float literals with a decimal point, explicit int and float conversions.\n"
    "- It must animate with iTime, fill the frame with visible detail, and write alpha 1.0.\n"
    "- At most 120 lines, and at most 100 loop iterations per pixel in total.\n"
    "{hint_line}"
    "\n"
    f"{TEACHER_REFERENCES}"
    "Reply with the shader in one ```glsl code block."
)
MOUSE_CLAUSE = (
    ", and iMouse with Shadertoy's meaning (xy is the pixel position, origin bottom-left); the shader must react to it"
)
CONSTRUCT_HINTS = {
    "int_float": "Use integer arithmetic somewhere: int or ivec2 values, integer division and explicit conversions.",
    "mod": "Use mod() on values that can be negative.",
    "atan2": "Use atan(y, x) for an angle.",
    "const_array": "Use a constant array.",
    "mutable_global": "Use a global variable that helper functions update.",
    "struct": "Use a struct.",
    "define_object": "Use #define constants.",
    "define_function": "Use a #define macro with parameters.",
    "imouse": "React to iMouse.",
    "loop_nonconst": "Use a loop whose bound is computed at run time.",
    "resolution_in_helper": "Use iResolution inside a helper function.",
    "mat_scalars": "Build a rotation matrix from four scalars, as in mat2(c, -s, s, c).",
}
LABEL_HEIGHT = 48
_REDUNDANT_LINE = re.compile(
    r"^[ \t]*(?:#[ \t]*version\b.*|precision\s+\w+\s+\w+\s*;|uniform\s+\w+\s+(?:iTime|iResolution|iMouse)\s*;)[ \t]*$",
    re.M,
)


def quick_subset(items: list[dict], n: int, seed: int) -> list[dict]:
    """n items stratified by construct: at least 3 per construct (rarest first), then each construct toward its share."""
    rng = random.Random(seed)
    order = sorted(items, key=lambda item: item["id"])
    rng.shuffle(order)
    counts = Counter(c for item in items for c in item["constructs"])
    rarest_first = sorted(counts, key=lambda c: (counts[c], c))
    chosen: dict[str, dict] = {}

    def fill(construct: str, target: int) -> None:
        have = sum(construct in item["constructs"] for item in chosen.values())
        for item in order:
            if have >= target or len(chosen) == n:
                return
            if construct in item["constructs"] and item["id"] not in chosen:
                chosen[item["id"]] = item
                have += 1

    for construct in rarest_first:
        fill(construct, min(3, counts[construct]))
    for construct in rarest_first:
        fill(construct, round(n * counts[construct] / len(items)))
    for item in order:
        if len(chosen) == n:
            break
        chosen.setdefault(item["id"], item)
    return sorted(chosen.values(), key=lambda item: item["id"])


def clean_source(text: str) -> str:
    """Teacher output with the lines Shadertoy supplies itself removed: #version, precision, uniform redeclarations."""
    return _REDUNDANT_LINE.sub("", text).strip() + "\n"


def teacher_requests(
    themes: list[str], references: list[dict], start: int, n: int, model: str, set_name: str = "2"
) -> list[Request]:
    """Teacher requests for one set; an empty `references` leaves the style examples out of the prompt."""
    id_prefix, _ = TEACHER_SETS[set_name]
    template = TEACHER_TEMPLATE if references else TEACHER_TEMPLATE.replace(TEACHER_REFERENCES, "")
    requests = []
    for index in range(start, start + n):
        rng = random.Random(f"set{set_name}:{index}")
        hint = rng.choice(CONSTRUCTS) if rng.random() < HINT_SHARE else None
        mouse = hint == "imouse" or rng.random() < MOUSE_SHARE
        ref_a, ref_b = rng.sample(references, 2) if references else ({}, {})
        theme = themes[index % len(themes)]
        prompt = (
            template.replace("{theme}", theme)
            .replace("{mouse_clause}", MOUSE_CLAUSE if mouse else "")
            .replace("{hint_line}", f"- {CONSTRUCT_HINTS[hint]}\n" if hint else "")
            .replace("{reference_a}", ref_a.get("source", "").strip())
            .replace("{reference_b}", ref_b.get("source", "").strip())
        )
        messages = [{"role": "system", "content": TEACHER_SYSTEM}, {"role": "user", "content": prompt}]
        meta = {
            "index": index,
            "theme": theme,
            "hint": hint,
            "mouse": mouse,
            "reference_ids": [ref_a["id"], ref_b["id"]] if references else [],
            "teacher_model": model,
        }
        requests.append(Request(f"{id_prefix}-{index:04d}", messages, seed=index, meta=meta))
    return requests


def candidate_item(item_id: str, set_name: str, seed: int, source: str, **fields) -> dict:
    """A candidate item: the source with its detected constructs and whether it reads the mouse, then `fields`."""
    constructs = detect_constructs(source)
    return {
        "id": item_id,
        "set": set_name,
        "seed": seed,
        "source": source,
        "uses_mouse": "imouse" in constructs,
        "constructs": constructs,
        "parts": [],
        **fields,
    }


def teacher_candidates(rows: list[dict], set_name: str = "2") -> list[dict]:
    """Candidate items of a teacher-written set from teacher replies, by request index; failed requests are dropped."""
    id_prefix, seed_base = TEACHER_SETS[set_name]
    if foreign := [row["id"] for row in rows if not row["id"].startswith(f"{id_prefix}-")]:
        raise ValueError(f"set {set_name} ids start with {id_prefix}-; got {foreign[0]} (is --set-name missing?)")
    latest = {row["id"]: row for row in rows if row["raw"]}
    candidates = []
    for row_id in sorted(latest):
        row = latest[row_id]
        candidates.append(
            candidate_item(
                row_id,
                set_name,
                seed_base + row["index"],
                clean_source(extract_port(row["raw"])),
                theme=row["theme"],
                hint=row["hint"],
                teacher_model=row["teacher_model"],
                reference_ids=row["reference_ids"],
            )
        )
    return candidates


def real_candidates(real_dir: Path) -> list[dict]:
    """Candidate set-3 items from the adapted files listed in real/sources.json."""
    candidates = []
    for i, entry in enumerate(json.loads((real_dir / "sources.json").read_text())):
        if entry["license"] not in LICENSES:
            raise ValueError(f"{entry['slug']} has licence {entry['license']!r}; set 3 takes only {LICENSES}")
        candidates.append(
            candidate_item(
                f"r-{entry['slug']}",
                "3",
                SET3_SEED_BASE + i,
                (real_dir / f"{entry['slug']}.glsl").read_text(),
                license=entry["license"],
                source_url=entry["url"],
                author=entry["author"],
                adaptation=entry["adaptation"],
            )
        )
    return candidates


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(directory: Path, provenance: dict[str, str]) -> dict:
    """Records sha256, size and item count of every frozen file present, keeping earlier provenance notes.

    Raises ValueError when a file the manifest already lists has changed: unfreezing a set means deleting its entry
    by hand, with a docket decision.
    """
    path = directory / MANIFEST
    old = json.loads(path.read_text()) if path.exists() else {}
    if old and (changed := manifest_mismatches(directory)):
        raise ValueError(f"changed since frozen: {', '.join(changed)}")
    files = {}
    for name in FROZEN_FILES:
        file = directory / name
        if file.exists():
            lines = len(file.read_text().splitlines()) if name.endswith(".jsonl") else None
            files[name] = {"sha256": _sha256(file), "bytes": file.stat().st_size, "items": lines}
    manifest = {
        "harness_version": HARNESS_VERSION,
        "hash_variant": parts.HASH_VARIANT,
        "files": files,
        "provenance": {**old.get("provenance", {}), **provenance},
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def manifest_mismatches(directory: Path) -> list[str]:
    manifest = json.loads((directory / MANIFEST).read_text())
    return [
        name
        for name, entry in manifest["files"].items()
        if not (directory / name).exists() or _sha256(directory / name) != entry["sha256"]
    ]


def training_blocker(directory: Path) -> str | None:
    """Why training items may not be generated yet, or None once every eval set is frozen and unchanged."""
    path = directory / MANIFEST
    if not path.exists():
        return f"the eval sets are not frozen: {MANIFEST} is missing"
    missing = [name for name in REQUIRED_BEFORE_TRAINING if name not in json.loads(path.read_text())["files"]]
    if missing:
        return f"the eval sets are not all frozen: {MANIFEST} lacks {', '.join(missing)}"
    changed = manifest_mismatches(directory)
    if changed:
        return f"frozen eval files changed since the manifest was written: {', '.join(changed)}"
    return None


def _labelled_tile(frame: np.ndarray, item: dict) -> Image.Image:
    tile = Image.new("RGB", (frame.shape[1], frame.shape[0] + LABEL_HEIGHT))
    tile.paste(Image.fromarray(frame), (0, 0))
    parts = ", ".join(part.split(":", 1)[1] for part in item["parts"])
    label = f"{item['id']}  {parts}\nconstructs: {', '.join(item['constructs']) or '-'}"
    lines = [wrapped for line in label.splitlines() for wrapped in textwrap.wrap(line, 52)][:4]
    ImageDraw.Draw(tile).text((4, frame.shape[0] + 2), "\n".join(lines), fill=(230, 230, 230))
    return tile


def contact_sheet(items: list[dict], out_path: Path, cache: RefCache, columns: int = 6) -> None:
    """The second frame of each item's reference render, tiled and labelled with id, parts and constructs."""
    with ReferenceRenderer() as renderer:
        tiles = [
            _labelled_tile(
                cache.frames(renderer, item["source"], render_spec_for(item["seed"], item["uses_mouse"]))[1], item
            )
            for item in items
        ]
    width, height = tiles[0].size
    sheet = Image.new("RGB", (columns * width, -(-len(tiles) // columns) * height), (40, 40, 40))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % columns) * width, (i // columns) * height))
    sheet.save(out_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.evalsets")
    sub = parser.add_subparsers(dest="command", required=True)
    quick = sub.add_parser("quick")
    quick.add_argument("--set1", type=Path, required=True)
    quick.add_argument("--out", type=Path, required=True)
    quick.add_argument("--n", type=int, default=50)
    teacher = sub.add_parser("teacher")
    teacher.add_argument("--provider", default="nebius")
    teacher.add_argument("--model", required=True)
    teacher.add_argument("--themes", type=Path, required=True)
    teacher.add_argument("--references", type=Path)
    teacher.add_argument("--no-references", action="store_true", help="leave the style examples out of the prompt")
    teacher.add_argument("--set-name", choices=TEACHER_SETS, default="2")
    teacher.add_argument("--start", type=int, default=0)
    teacher.add_argument("--n", type=int, required=True)
    teacher.add_argument("--out", type=Path, required=True)
    teacher.add_argument("--max-usd", type=float, required=True)
    teacher.add_argument("--usd-per-mtok-in", type=float, required=True)
    teacher.add_argument("--usd-per-mtok-out", type=float, required=True)
    teacher.add_argument("--concurrency", type=int, default=8)
    teacher.add_argument("--max-tokens", type=int, default=4096)
    teacher.add_argument("--extra-body", default="{}", help="JSON merged into each request, such as a thinking switch")
    candidates = sub.add_parser("candidates")
    candidates.add_argument("--teacher-raw", type=Path)
    candidates.add_argument("--real-dir", type=Path)
    candidates.add_argument("--set-name", choices=TEACHER_SETS, default="2")
    candidates.add_argument("--out", type=Path, required=True)
    keep = sub.add_parser("filter")
    keep.add_argument("--candidates", type=Path, required=True)
    keep.add_argument("--against", type=Path, nargs="*", default=[])
    keep.add_argument("--count", type=int)
    keep.add_argument("--out", type=Path, required=True)
    keep.add_argument("--workers", type=int, default=4)
    keep.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    manifest = sub.add_parser("manifest")
    manifest.add_argument("--dir", type=Path, default=EVALSETS_DIR)
    manifest.add_argument(
        "--provenance", nargs="*", default=[], help="KEY=VALUE notes, such as the command that built a set"
    )
    sheet = sub.add_parser("sheet")
    sheet.add_argument("--items", type=Path, required=True)
    sheet.add_argument("--n", type=int, default=24)
    sheet.add_argument("--out", type=Path, required=True)
    sheet.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args(argv)

    if args.command == "quick":
        write_jsonl(args.out, quick_subset(read_jsonl(args.set1), args.n, seed=0))
    elif args.command == "teacher":
        if args.no_references == bool(args.references):
            parser.error("teacher takes --references or --no-references, not both and not neither")
        references = [] if args.no_references else read_jsonl(args.references)
        requests = teacher_requests(
            json.loads(args.themes.read_text()), references, args.start, args.n, args.model, args.set_name
        )
        guard = SpendGuard(args.max_usd, args.usd_per_mtok_in, args.usd_per_mtok_out)
        counts = run_requests(
            requests,
            endpoint(args.provider, args.model, extra_body=json.loads(args.extra_body)),
            args.out,
            temperature=0.8,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            guard=guard,
        )
        print(json.dumps(counts))
    elif args.command == "candidates":
        rows = (
            teacher_candidates(read_jsonl(args.teacher_raw), args.set_name)
            if args.teacher_raw
            else real_candidates(args.real_dir)
        )
        write_jsonl(args.out, rows)
        print(json.dumps({"candidates": len(rows)}))
    elif args.command == "filter":
        prior = [item["source"] for path in args.against for item in read_jsonl(path)]
        kept, reasons, fragile_by_construct = keep_shaders(
            read_jsonl(args.candidates),
            count=args.count,
            workers=args.workers,
            cache=RefCache(args.cache),
            prior_sources=prior,
            reject_timeouts=True,
        )
        write_jsonl(args.out, kept)
        print(
            json.dumps(
                {"kept": len(kept), "rejected": dict(reasons), "fragile_by_construct": dict(fragile_by_construct)}
            )
        )
        return 0 if args.count is None or len(kept) == args.count else 1
    elif args.command == "manifest":
        notes = dict(note.split("=", 1) for note in args.provenance)
        print(json.dumps(write_manifest(args.dir, notes)["files"], indent=2))
    elif args.command == "sheet":
        items = read_jsonl(args.items)
        picked = random.Random(0).sample(items, min(args.n, len(items)))
        contact_sheet(picked, args.out, RefCache(args.cache))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
