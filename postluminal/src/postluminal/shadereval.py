"""Rows R: real Shadertoy programs as eval-loop items, and the rows their harness-passing ports make for SFT-D.
Module CLI: `python -m postluminal.shadereval {items,rows}`; `items` renders, so it runs on the box.
"""

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from postluminal import PROJECT_DIR, godot_facts
from postluminal.cli import convert_rows
from postluminal.create_data import record_block
from postluminal.evalcmd import load_model_runs
from postluminal.evalsets import candidate_item
from postluminal.fixer import FIXER_ATTEMPTS, attempt_path, fixer_runs
from postluminal.gen.filter import keep_shaders
from postluminal.llm import read_rows
from postluminal.loop import ItemRun
from postluminal.records import read_jsonl, write_jsonl
from postluminal.refcache import DEFAULT_CACHE, RefCache
from postluminal.sft_data import MIRROR_DEFAULT, keep_for_sft, port_row, teacher_pairs

SHADEREVAL_DIR = PROJECT_DIR / "work" / "external" / "shadereval"
NEARDUP_REPORT = PROJECT_DIR / "runs" / "r_neardup.json"
ITEM_SET = "r"
# Clear of every other set's block: 200k to 400k are the transfer sets, 500k to 540k the Create sets.
SEED_BASE = 600_000
DATASET_SOURCE = "shadereval"
# No tokenizer on the laptop; a row's size is counted in characters, at about three to a token.
CHARS_PER_TOKEN = 3
TOKEN_LIMITS = (8192, 16384)
ATTRIBUTION_KEYS = ("author", "source_url", "license", "license_header")
# The prompt's original header and the published attribution sidecar meet these licences' notice terms beside the
# dataset's Apache-2.0; CC-BY programs are left out rather than make the card mixed-licence.
ROW_LICENCES = frozenset({"mit", "cc0-1.0", "isc", "libpng"})


def program_candidates(programs: list[dict]) -> list[dict]:
    return [
        candidate_item(
            f"sr-{program['id']}",
            ITEM_SET,
            SEED_BASE + index,
            program["image_code"],
            author=program["author"],
            source_url=program["url"],
            license=program["license"],
            license_header=program["header_comment"],
        )
        for index, program in enumerate(programs)
    ]


def _rounds(runs: dict[str, ItemRun]) -> list[tuple[list[dict], list[dict]]]:
    """(reply rows, verdicts) per attempt, in the shape `teacher_pairs` reads."""
    longest = max((len(run.verdicts) for run in runs.values()), default=0)
    return [
        (
            [run.rows[k] for run in runs.values() if len(run.verdicts) > k],
            [run.verdicts[k] for run in runs.values() if len(run.verdicts) > k],
        )
        for k in range(longest)
    ]


def first_passes(
    items: list[dict], rounds: list[tuple[list[dict], list[dict]]], *, target_source: str, teacher_model: str | None
) -> dict[str, dict]:
    """Each item's earliest passing pair, by item id."""
    pairs, _ = teacher_pairs(items, rounds, teacher_model, target_source=target_source)
    first: dict[str, dict] = {}
    for pair in pairs:
        first.setdefault(pair["item"]["id"], pair)
    return first


def fixer_rounds(set_dir: Path, fixer_model: str) -> list[tuple[list[dict], list[dict]]]:
    """The fixer's (replies, verdicts) per attempt, or none when it was not run; `fixer_runs` refuses files that are
    not `fixer_model`'s answers."""
    if not attempt_path(set_dir, 1, "requests.jsonl").exists():
        return []
    fixer_runs(set_dir, fixer_model)
    rounds = []
    for attempt in range(1, FIXER_ATTEMPTS + 1):
        verdicts_path = attempt_path(set_dir, attempt, "verdicts.jsonl")
        if not verdicts_path.exists():
            break
        rounds.append((read_rows(attempt_path(set_dir, attempt, "jsonl")), read_jsonl(verdicts_path)))
    return rounds


def chosen_ports(set_dir: Path, items: list[dict], *, model: str, fixer_model: str, origin: str) -> dict[str, dict]:
    """Per item the first passing port, from the converter then the model's repairs, else the model alone, else the
    fixer. The converter's attempt 1 is `converter`; the fixer's ports are a teacher's. The run kept no file of the
    converter's ports, so they are made again, as deterministically as the run made them."""
    converted = {row["id"]: row for row in convert_rows(items, origin)}
    pass_through = load_model_runs(set_dir / "converter_then_model", first_rows=converted)
    repaired = first_passes(items, _rounds(pass_through), target_source="model", teacher_model=model)
    converter = {
        item_id: pair | {"target_source": "converter", "teacher_model": None}
        for item_id, pair in repaired.items()
        if pair["attempt"] == 1
    }
    alone = first_passes(
        items, _rounds(load_model_runs(set_dir / "model")), target_source="model", teacher_model=model
    )
    fixed = first_passes(items, fixer_rounds(set_dir, fixer_model), target_source="teacher", teacher_model=fixer_model)
    return {**fixed, **alone, **repaired, **converter}


def licensed_for_rows(pairs: list[dict]) -> tuple[list[dict], Counter]:
    """The pairs whose program carries one of ROW_LICENCES, and the count of the rest by licence."""
    kept = [pair for pair in pairs if pair["item"]["license"] in ROW_LICENCES]
    dropped = Counter(pair["item"]["license"] for pair in pairs if pair["item"]["license"] not in ROW_LICENCES)
    return kept, dropped


def attribution(row: dict, item: dict) -> dict:
    return {"id": row["id"], "item_id": item["id"]} | {key: item[key] for key in ATTRIBUTION_KEYS}


def size_in_chars(rows: list[dict]) -> dict:
    chars = [sum(len(message["content"]) for message in row["prompt"]) for row in rows]
    return {
        "unit": f"characters, not tokens; the limits are the token limits at {CHARS_PER_TOKEN} characters each",
        "median": int(statistics.median(chars)) if chars else 0,
        "max": max(chars, default=0),
        **{f"over_{limit}_tokens": sum(c > limit * CHARS_PER_TOKEN for c in chars) for limit in TOKEN_LIMITS},
    }


def _items(args: argparse.Namespace) -> int:
    kept, reasons, fragile_by_construct = keep_shaders(
        program_candidates(read_jsonl(args.programs)),
        count=None,
        workers=args.workers,
        cache=RefCache(args.cache),
        tag_fragile=True,
        reject_timeouts=True,
    )
    write_jsonl(args.out, kept)
    print(
        json.dumps(
            {
                "kept": len(kept),
                "rounding_fragile": sum(item["rounding_fragile"] for item in kept),
                "rejected": dict(reasons),
                "fragile_by_construct": dict(fragile_by_construct),
            }
        )
    )
    return 0


def _rows(args: argparse.Namespace) -> int:
    set_dir = args.run_dir / args.label
    items = read_jsonl(set_dir / "items.jsonl")
    by_id = {item["id"]: item for item in items}
    threshold = json.loads(args.stats.read_text())["mirror_threshold"] if args.stats else MIRROR_DEFAULT
    origin = godot_facts.FRAGCOORD_Y_BELOW_1_IS
    passed = chosen_ports(set_dir, items, model=args.model_name, fixer_model=args.fixer_model, origin=origin)
    mirrored = [pair for _, pair in sorted(passed.items()) if keep_for_sft(pair, threshold)]
    kept, dropped_by_licence = licensed_for_rows(mirrored)
    rows = [port_row(pair, origin) | {"dataset_source": DATASET_SOURCE} for pair in kept]
    write_jsonl(args.out_dir / "rows.jsonl", rows)
    write_jsonl(args.out_dir / "attribution.jsonl", [attribution(row, by_id[row["item_id"]]) for row in rows])
    near_dup = json.loads(args.neardup_report.read_text())["items"]
    by_source = Counter(
        "fixer" if pair["target_source"] == "teacher" else pair["target_source"] for pair in passed.values()
    )
    counts = {
        "items_built": near_dup["items"],
        "near_dup_dropped": near_dup["dropped"],
        "items_evaluated": len(items),
        "passed_by_source": dict(by_source),
        "dropped_by_mirror_filter": len(passed) - len(mirrored),
        "mirror_threshold": threshold,
        "dropped_by_licence": dict(dropped_by_licence),
        "rows": len(rows),
        "row_size": size_in_chars(rows),
    }
    record_block("rows_r", counts)
    print(json.dumps(counts))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.shadereval")
    sub = parser.add_subparsers(dest="command", required=True)

    items = sub.add_parser("items", help="box: the programs as loop items that render, tagged rounding-fragile")
    items.add_argument("--programs", type=Path, default=SHADEREVAL_DIR / "programs.jsonl")
    items.add_argument("--out", type=Path, required=True)
    items.add_argument("--workers", type=int, default=4)
    items.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    items.set_defaults(handler=_items)

    rows = sub.add_parser(
        "rows", help="SFT-D's R rows from a finished (extended, fixed) eval run, and their attribution"
    )
    rows.add_argument(
        "--run-dir", type=Path, required=True, help="the run's out directory; the `-c10` copy holds attempts 1 to 10"
    )
    rows.add_argument("--label", default=ITEM_SET, help="the set's label in the run")
    rows.add_argument("--model-name", required=True, help="the served model, recorded as each row's teacher_model")
    rows.add_argument("--fixer-model", required=True, help="the fixer model, as `llm run` sent it")
    rows.add_argument(
        "--stats", type=Path, help="the assemble stats.json holding mirror_threshold; default MIRROR_DEFAULT"
    )
    rows.add_argument("--neardup-report", type=Path, default=NEARDUP_REPORT)
    rows.add_argument("--out-dir", type=Path, default=SHADEREVAL_DIR)
    rows.set_defaults(handler=_rows)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
