"""Post-hoc record of a converter-first pipeline: run the rule-based converter, keep what passes, and send the rest to the
model. Computed from committed per-item verdicts after the results were seen, so it is not a pre-registered result.

Inputs: results/eval_sftc.verdicts.jsonl (one row per eval item: converter pass, and the attempt SFT-C passed at, from the
plan-3 eval outputs runs/eval_sftc.json was built from) and runs/frontier.json.
Output: runs/pipeline_posthoc.json.
CLI: `python3 -m postluminal.pipeline_posthoc [--extract WORK_EVAL_DIR_PARENT]`.
"""

import argparse
import json
from pathlib import Path

from postluminal import PROJECT_DIR

VERDICTS = PROJECT_DIR / "results" / "eval_sftc.verdicts.jsonl"
OUTPUT = PROJECT_DIR / "runs" / "pipeline_posthoc.json"
FRONTIER = PROJECT_DIR / "runs" / "frontier.json"
BUDGET = PROJECT_DIR / "evalsets" / "budget.json"
EVAL_DIRS = ["sft-c-s1", "sft-c-s2", "sft-c-s3", "sft-c-sets", "sft-c-set4"]
FRESH = ["fresh-s1", "fresh-s2", "fresh-s3"]
ATTEMPTS = 3
# Sets whose converter verdicts are also committed on their own; extraction and these must agree.
CONVERTER_FILES = {"set2": "converter_set2.verdicts.jsonl", "set3": "converter_set3.verdicts.jsonl"}


def extract(eval_root: Path) -> list[dict]:
    """One compact row per item from the eval's git-ignored out dirs: the converter's attempt-1 verdict (the first row of
    converter_then_model) and the attempt SFT-C's own run passed at (null when it never did)."""
    rows = []
    for name in EVAL_DIRS:
        for out in sorted((eval_root / name / "out").glob("*/")):
            if not (out / "model" / "runs.jsonl").exists():
                continue
            model = {r["item_id"]: r["passed_at"] for r in _jsonl(out / "model" / "runs.jsonl")}
            converter = {r["item_id"]: r["passed_at"] == 1 for r in _jsonl(out / "converter_then_model" / "runs.jsonl")}
            rows += [
                {"set": out.name, "item_id": i, "converter_pass": converter[i], "model_passed_at": model[i]}
                for i in model
            ]
    return rows


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _count(rows: list[dict]) -> dict:
    conv = [r["converter_pass"] for r in rows]
    at = [r["model_passed_at"] for r in rows]
    model1 = [a == 1 for a in at]
    model3 = [a is not None and a <= ATTEMPTS for a in at]
    union1 = [c or m for c, m in zip(conv, model1, strict=True)]
    union3 = [c or m for c, m in zip(conv, model3, strict=True)]
    return {
        "n": len(rows),
        "converter": sum(conv),
        "model_at_1": sum(model1),
        "model_within_3": sum(model3),
        "union_at_1": sum(union1),
        "union_within_3": sum(union3),
        "converter_only_vs_model_at_1": sum(c and not m for c, m in zip(conv, model1, strict=True)),
        "model_at_1_only_vs_converter": sum(m and not c for c, m in zip(conv, model1, strict=True)),
        "converter_only_vs_model_within_3": sum(c and not m for c, m in zip(conv, model3, strict=True)),
        "model_within_3_only_vs_converter": sum(m and not c for c, m in zip(conv, model3, strict=True)),
    }


def summarize(rows: list[dict], over_budget_set3: list[str]) -> dict:
    by_set: dict[str, list[dict]] = {}
    for r in rows:
        by_set.setdefault(r["set"], []).append(r)
    sets = {name: _count(by_set[name]) for name in ["set3", "set2", "set4", *FRESH] if name in by_set}
    fresh = [r for name in FRESH for r in by_set.get(name, [])]
    if fresh:
        sets["fresh_pooled"] = _count(fresh)
    if "set3" in by_set:
        over = set(over_budget_set3)
        sets["set3_within_budget"] = _count([r for r in by_set["set3"] if r["item_id"] not in over])
    return sets


def check_against_committed(rows: list[dict], results_dir: Path) -> None:
    for name, file in CONVERTER_FILES.items():
        path = results_dir / file
        committed = {r["item_id"]: r["passed"] for r in _jsonl(path)}
        mine = {r["item_id"]: r["converter_pass"] for r in rows if r["set"] == name}
        if committed != mine:
            raise ValueError(f"converter verdicts for {name} differ from {path}")


def build(rows: list[dict], frontier: dict, over_budget_set3: list[str]) -> dict:
    return {
        "post_hoc": True,
        "note": (
            "Computed after the results were seen, from per-item verdicts already recorded; the pipeline was not "
            "pre-registered and no run was made for it. Union means converter passes OR the model passes, on the same "
            "item, with the model's attempts as the eval ran them (temperature 0, up to 3). Set 3 has 27 items."
        ),
        "sources": ["results/eval_sftc.verdicts.jsonl", "results/converter_set2.verdicts.jsonl",
                    "results/converter_set3.verdicts.jsonl", "evalsets/budget.json", "runs/frontier.json"],
        "model": "SFT-C (runs/eval_sftc.json)",
        "sets": summarize(rows, over_budget_set3),
        "frontier": {
            "model": frontier["model"],
            "set3": frontier["pass_at_1"]["set3"],
            "fresh-s1 first 200": frontier["pass_at_1"]["fresh-s1 first 200"],
            "attempts": frontier["settings"]["attempts"],
            "spend_usd": frontier["spend_usd_estimate"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", type=Path, help="work/eval/sftc-1: rewrite the committed verdicts from the eval outputs")
    args = parser.parse_args()
    if args.extract:
        rows = extract(args.extract)
        VERDICTS.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    rows = _jsonl(VERDICTS)
    check_against_committed(rows, VERDICTS.parent)
    over = json.loads(BUDGET.read_text())["over_budget"]["set3"]
    result = build(rows, json.loads(FRONTIER.read_text()), over)
    OUTPUT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["sets"], indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
