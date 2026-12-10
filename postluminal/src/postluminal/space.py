"""Builds the demo Space as a static site: the page shell, the owner's writeup, figures, the gallery with its clips,
the third-party notices and the README front matter; it checks the writeup's required lines first.
Module CLI: `python -m postluminal.space build`.
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

from postluminal import PROJECT_DIR

SHELL = PROJECT_DIR / "space"
NOTICES = PROJECT_DIR / "THIRD_PARTY_NOTICES.txt"
COMPONENTS = PROJECT_DIR / "space-app" / "THIRD_PARTY_COMPONENTS.txt"
TEAM_LEAD_LINE = "Team lead: @NovusEdge"
# AGENTS.md asks only for the `Team lead: @handle` line; fifteen non-empty lines (the title, a short intro and the
# line) is this project's own window for it.
TEAM_LEAD_WITHIN = 15
FINAL_HEADINGS = ("Platforms used", "Third-party")
UNFINISHED = re.compile(r"\b(TODO|TBD|FIXME|XXX)\b|\{\{|\}\}")
README = """---
title: Postluminal
colorFrom: gray
colorTo: blue
sdk: static
app_file: index.html
license: apache-2.0
short_description: Shadertoy GLSL to Godot 4 shaders, checked by pixels
tags:
  - godot
  - glsl
  - shaders
  - halo-competition
models:
  - NovusEdge/postluminal-ministral-3-8b
pinned: false
---

Postluminal's demo and writeup for the White Circle Halo Competition. The model shown is SFT-C, published as
`NovusEdge/postluminal-ministral-3-8b`. The page is `index.html`; it renders `writeup.md` and the gallery in
`gallery/`.
"""


def writeup_problems(text: str, final: bool) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    problems = []
    if not any(TEAM_LEAD_LINE in line for line in lines[:TEAM_LEAD_WITHIN]):
        problems.append(f'"{TEAM_LEAD_LINE}" must be within the first {TEAM_LEAD_WITHIN} non-empty lines')
    if not final:
        return problems
    headings = [line.lstrip("#").strip() for line in lines if line.startswith("#")]
    for heading in FINAL_HEADINGS:
        if not any(h.startswith(heading) for h in headings):
            problems.append(f'the final writeup needs a "{heading}" section')
    for number, line in enumerate(text.splitlines(), 1):
        if UNFINISHED.search(line):
            problems.append(f"line {number} looks unfinished: {line.strip()[:60]}")
    return problems


def build(writeup: Path, gallery: Path, figures: Path, extra_media: Path | None, out: Path, final: bool) -> dict:
    problems = writeup_problems(writeup.read_text(), final)
    if problems:
        raise SystemExit("the writeup is not ready:\n  " + "\n  ".join(problems))
    unrendered = [e["id"] for e in json.loads((gallery / "gallery.json").read_text())["entries"] if "media" not in e]
    if unrendered:
        raise SystemExit(
            f"{len(unrendered)} gallery entries have no clip ({unrendered[0]} first): run `gallery render` first"
        )
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(SHELL, out)
    shutil.copy(writeup, out / "writeup.md")
    shutil.copytree(gallery, out / "gallery", ignore=shutil.ignore_patterns("renderers", "selection.json"))
    shutil.copytree(figures, out / "figures", ignore=shutil.ignore_patterns("*.md"))
    if extra_media:
        shutil.copytree(extra_media, out / "media")
    if NOTICES.exists():
        shutil.copy(NOTICES, out / NOTICES.name)
    shutil.copy(COMPONENTS, out / COMPONENTS.name)
    (out / "README.md").write_text(README)
    files = [p for p in out.rglob("*") if p.is_file()]
    return {"out": str(out), "files": len(files), "bytes": sum(p.stat().st_size for p in files)}


def _build(args: argparse.Namespace) -> int:
    report = build(args.writeup, args.gallery, args.figures, args.extra_media, args.out, args.final)
    print(json.dumps(report))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.space")
    sub = parser.add_subparsers(dest="command", required=True)
    build_cmd = sub.add_parser("build", help="lay out the static Space in --out")
    build_cmd.add_argument("--writeup", type=Path, required=True)
    build_cmd.add_argument("--gallery", type=Path, required=True, help="the directory gallery render wrote")
    build_cmd.add_argument("--figures", type=Path, required=True)
    build_cmd.add_argument("--extra-media", type=Path, help="the showcase clips")
    build_cmd.add_argument("--final", action="store_true", help="also require the final sections and no open markers")
    # The package's common argparse ending; a helper for it would only forward.
    # jscpd:ignore-start  # noqa: ERA001
    build_cmd.add_argument("--out", type=Path, required=True)
    build_cmd.set_defaults(handler=_build)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
# jscpd:ignore-end  # noqa: ERA001
