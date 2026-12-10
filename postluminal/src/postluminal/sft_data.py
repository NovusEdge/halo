"""SFT rows: verified ports (the converter's where it passes, a teacher's where it does not), fix rows from a teacher's
failed attempts, a selection that oversamples converter-failing items, provenance on every row, and the near-duplicate
report against eval items. Module CLI: `python -m postluminal.sft_data {hard-items,assemble,loop-rows,neardup,finalize}`.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from postluminal import HARNESS_VERSION, godot_facts
from postluminal.batch import require_covering_verdicts
from postluminal.constructs import REPORTED_CONSTRUCTS, report_only_tags
from postluminal.glsl_text import tokens
from postluminal.loop import wants_retry
from postluminal.neardup import KEPT_NAMES, NEAR_DUP_JACCARD, SHINGLE, NearDupIndex, canonical_tokens
from postluminal.prompts import extract_port, first_messages, retry_messages
from postluminal.records import read_jsonl, write_jsonl

PROMPT_STYLE = "rulebook"
HARD_SHARE = 0.6
MAX_PAIRS = 5000
MIRROR_PERCENTILE = 5
# The mirror bar when no converter port passed to calibrate it: between the converter's lowest (0.83) and median (0.93)
# score on the 30 hand-port sources.
MIRROR_DEFAULT = 0.85
# Every row carries these keys and no others, so `datasets` types each column once for the whole file.
ROW_KEYS = (
    "id",
    "kind",
    "prompt",
    "tools",
    "item_id",
    "seed",
    "parts",
    "constructs",
    "target_source",
    "teacher_model",
    "base_model",
    "dataset_source",
    "attempt",
    "harness_version",
    "pass_worst_share_within",
    "pass_worst_mean_abs",
    "rounding_fragile",
    "mirror",
    "teacher_addendum",
)


def fenced(port: str) -> str:
    """The reply a row trains: the verified port, as extract_port returned it, in the one block SYSTEM_PROMPT asks for."""
    return f"```glsl\n{port}```"


def is_rounding_fragile(item: dict) -> bool:
    """Plan 2's tag: the source's own frames fail the pass rule against its render with fragCoord moved by 1/8192 px."""
    return bool(item.get("rounding_fragile"))


def _skeleton_shingles(code: str) -> set[tuple[str, ...]]:
    # Names are blanked, not numbered as in the near-duplicate rule: a port's added declarations would shift every
    # number after them.
    skeleton = ["_" if (t[0].isalpha() or t[0] == "_") and t not in KEPT_NAMES else t for t in tokens(code)]
    return {tuple(skeleton[i : i + SHINGLE]) for i in range(len(skeleton) - SHINGLE + 1)}


def mirror_score(source: str, port: str) -> float:
    """The share of the source's token 5-grams, names blanked, that the port keeps: how much of the source's operations
    and their order survives. On the 30 hand-port sources: converter ports 0.83-0.98, hand-written ports 0.58-0.93."""
    source_shingles = _skeleton_shingles(source)
    if not source_shingles:
        return 0.0
    return len(source_shingles & _skeleton_shingles(port)) / len(source_shingles)


def _pair(
    item: dict,
    port: str,
    verdict: dict,
    attempt: int,
    target_source: str,
    teacher_model: str | None,
    teacher_addendum: str | None = None,
) -> dict:
    return {
        "item": item,
        "port": port,
        "verdict": verdict,
        "attempt": attempt,
        "target_source": target_source,
        "teacher_model": teacher_model,
        "teacher_addendum": teacher_addendum,
        "mirror": round(mirror_score(item["source"], port), 4),
    }


def converter_pairs(items: list[dict], rows: list[dict], verdicts: list[dict]) -> list[dict]:
    by_id = {item["id"]: item for item in items}
    replies = {row["id"]: row for row in rows}
    return [
        _pair(by_id[v["item_id"]], extract_port(replies[v["item_id"]]["raw"]), v, 1, "converter", None)
        for v in verdicts
        if v["passed"]
    ]


def hard_items(items: list[dict], converter_verdicts: list[dict]) -> list[dict]:
    """Items the converter's port failed for a reason a better port can fix."""
    failed = {v["item_id"] for v in converter_verdicts if wants_retry(v)}
    return [item for item in items if item["id"] in failed]


def teacher_pairs(
    items: list[dict],
    rounds: list[tuple[list[dict], list[dict]]],
    teacher_model: str | None,
    *,
    target_source: str = "teacher",
    last_failure: dict[str, tuple[dict, dict]] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Pairs for items an attempt passed, and fix pairs for those that passed after a failed attempt.

    `rounds` holds (port rows, verdicts) per attempt. A fix pair shows the attempt just before the pass, which is the
    reply and feedback the passing attempt's prompt showed. `target_source` and `teacher_model` name who wrote the
    ports. `last_failure` maps an item to the (row, verdict) its first round's prompt showed, when another model failed
    it first; it is updated in place, so the caller reads each item's last failure from it afterwards.
    """
    by_id = {item["id"]: item for item in items}
    pairs, fixes = [], []
    last_failure = {} if last_failure is None else last_failure
    for attempt, (rows, verdicts) in enumerate(rounds, start=1):
        replies = {row["id"]: row for row in rows}
        for verdict in verdicts:
            row = replies.get(verdict["item_id"])
            if not row or not row.get("raw"):
                continue
            if verdict["passed"]:
                port = extract_port(row["raw"])
                addendum = row.get("teacher_addendum")
                pair = _pair(by_id[verdict["item_id"]], port, verdict, attempt, target_source, teacher_model, addendum)
                pairs.append(pair)
                if verdict["item_id"] in last_failure:
                    failed_row, failed_verdict = last_failure[verdict["item_id"]]
                    fixes.append(
                        pair
                        | {
                            "failed_reply": fenced(extract_port(failed_row["raw"])),
                            "feedback": failed_verdict["feedback"],
                        }
                    )
            elif wants_retry(verdict):
                last_failure[verdict["item_id"]] = (row, verdict)
    return pairs, fixes


def mirror_threshold(converter_pairs: list[dict]) -> float:
    """The score a port must reach to count as mirroring its source: what 95% of the converter's mechanical ports
    reach on the same pool."""
    scores = sorted(pair["mirror"] for pair in converter_pairs)
    if not scores:
        return MIRROR_DEFAULT
    return scores[len(scores) * MIRROR_PERCENTILE // 100]


def keep_for_sft(pair: dict, threshold: float) -> bool:
    """On a rounding-fragile item a pass says little about a port that computes differently from the source, so a
    model's or teacher's port there trains only when it mirrors the source. Converter ports mirror it by construction."""
    if pair["target_source"] == "converter" or not is_rounding_fragile(pair["item"]):
        return True
    return pair["mirror"] >= threshold


def select_pairs(easy: list[dict], hard: list[dict], *, hard_share: float, max_total: int, seed: int) -> list[dict]:
    """Every hard pair (up to max_total), and easy pairs drawn at random until the hard ones make up hard_share.
    A hard_share of 0 asks for easy pairs only, up to max_total: SFT-0, built before any teacher port exists."""
    hard = sorted(hard, key=lambda pair: pair["item"]["id"])[:max_total] if hard_share > 0 else []
    wanted = round(len(hard) * (1 - hard_share) / hard_share) if hard_share > 0 else max_total
    count = min(len(easy), wanted, max_total - len(hard))
    easy = sorted(easy, key=lambda pair: pair["item"]["id"])
    return hard + random.Random(seed).sample(easy, count)


def build_row(row_id: str, kind: str, prompt: list[dict], **fields) -> dict:
    return (
        dict.fromkeys(ROW_KEYS)
        | {
            "id": row_id,
            "kind": kind,
            "prompt": prompt,
            "parts": [],
            "constructs": [],
            "harness_version": HARNESS_VERSION,
        }
        | fields
    )


def item_constructs(item: dict) -> list[str]:
    """The generator's construct tags plus the ones computed from the source at scoring time, such as `derivative`."""
    return [*item["constructs"], *report_only_tags(item["source"])]


def _item_fields(pair: dict) -> dict:
    item, verdict = pair["item"], pair["verdict"]
    return {
        "item_id": item["id"],
        "seed": item["seed"],
        "parts": list(item.get("parts", [])),
        "constructs": item_constructs(item),
        "target_source": pair["target_source"],
        "teacher_model": pair["teacher_model"],
        "attempt": pair["attempt"],
        "pass_worst_share_within": verdict.get("worst_share_within"),
        "pass_worst_mean_abs": verdict.get("worst_mean_abs"),
        "rounding_fragile": is_rounding_fragile(item),
        "mirror": pair["mirror"],
        "teacher_addendum": pair["teacher_addendum"],
    }


def port_row(pair: dict, origin: str) -> dict:
    messages = first_messages(pair["item"]["source"], PROMPT_STYLE, origin)
    messages.append({"role": "assistant", "content": fenced(pair["port"])})
    return build_row(f"port-{pair['item']['id']}", "port", messages, **_item_fields(pair))


def fix_row(fix: dict, origin: str) -> dict:
    """A multi-turn row: the failed attempt and its feedback are context, and only the passing port trains (Halo's
    train_on_last_assistant_only)."""
    messages = retry_messages(fix["item"]["source"], PROMPT_STYLE, origin, fix["failed_reply"], fix["feedback"])
    messages.append({"role": "assistant", "content": fenced(fix["port"])})
    return build_row(f"fix-{fix['item']['id']}", "fix", messages, **_item_fields(fix))


def general_row(row: dict) -> dict:
    """A row from general.train_rows, with the provenance keys every row carries."""
    extra = set(row) - set(ROW_KEYS)
    if extra:
        raise ValueError(f"general row {row['id']} has keys no other row carries: {sorted(extra)}")
    return build_row(
        row["id"], "general", row["prompt"], **{k: v for k, v in row.items() if k not in ("id", "prompt")}
    )


def order_for_halo(rows: list[dict]) -> list[dict]:
    """Rows holding a tool call first: `datasets` types the message schema from the first 10 MB of a JSON file, and a
    key that first appears later fails the load."""
    return sorted(rows, key=lambda row: not any(m.get("tool_calls") for m in row["prompt"]))


def construct_shares(items: list[dict]) -> dict[str, float]:
    if not items:
        return {}
    tagged = [set(item_constructs(item)) for item in items]
    return {c: round(sum(c in tags for tags in tagged) / len(items), 4) for c in REPORTED_CONSTRUCTS}


def drop_near_duplicates(items: list[dict], eval_sources: list[str]) -> tuple[list[dict], dict]:
    """The items that are neither near-duplicates (spec 6's rule) nor canonical-token copies of an eval shader, and
    the counts. Each match is dropped on its own, however few there are."""
    index = NearDupIndex()
    for source in eval_sources:
        index.add(source)
    eval_canonical = {" ".join(canonical_tokens(source)) for source in eval_sources}
    kept, dropped, near, copies = [], [], 0, 0
    for item in items:
        is_near = index.is_near_dup(item["source"])
        is_copy = " ".join(canonical_tokens(item["source"])) in eval_canonical
        near, copies = near + is_near, copies + is_copy
        (dropped if is_near or is_copy else kept).append(item)
    report = {
        "rule": f"token {SHINGLE}-gram Jaccard >= {NEAR_DUP_JACCARD} after canonical renaming, or a canonical copy",
        "items": len(items),
        "eval_shaders": len(eval_sources),
        "near_duplicates": near,
        "canonical_copies": copies,
        "dropped": len(dropped),
        "kept": len(kept),
        "dropped_ids": [item["id"] for item in dropped],
    }
    return kept, report


def read_rounds(rows_dir: Path, verdict_dir: Path) -> list[tuple[list[dict], list[dict]]]:
    rounds = []
    for attempt in range(1, 4):
        rows_path, verdicts_path = (
            rows_dir / f"attempt{attempt}.jsonl",
            verdict_dir / f"attempt{attempt}.verdicts.jsonl",
        )
        if not verdicts_path.exists():
            break
        rows, verdicts = read_jsonl(rows_path), read_jsonl(verdicts_path)
        require_covering_verdicts(verdicts, [row["id"] for row in rows], verdicts_path, "replies")
        rounds.append((rows, verdicts))
    return rounds


def loop_rows(
    pool: list[dict],
    model_rounds: list[tuple[list[dict], list[dict]]],
    teacher_rounds: list[tuple[list[dict], list[dict]]],
    *,
    model_name: str,
    teacher_model: str | None,
    threshold: float,
    origin: str,
) -> tuple[list[dict], dict]:
    """Rows from a model's own loop on `pool`, and the counts. A repair row shows the failed reply and feedback of the
    attempt before the pass: the model's, or the teacher's, whose first round saw the model's last failure. Where the
    first attempt failed, a plain row pairs the source with the port that finally passed."""
    model_failures: dict[str, tuple[dict, dict]] = {}
    model_pairs, model_fixes = teacher_pairs(
        pool, model_rounds, model_name, target_source="model", last_failure=model_failures
    )
    model_passed = {pair["item"]["id"] for pair in model_pairs}
    asked_twice = sorted({v["item_id"] for _, verdicts in teacher_rounds for v in verdicts} & model_passed)
    if asked_twice:
        raise ValueError(
            f"the teacher has verdicts for {len(asked_twice)} items the model passed, such as {asked_twice[0]}"
        )
    unpassed_failures = {i: failure for i, failure in model_failures.items() if i not in model_passed}
    teacher_passes, teacher_fixes = teacher_pairs(pool, teacher_rounds, teacher_model, last_failure=unpassed_failures)
    plain = [pair for pair in model_pairs if pair["attempt"] > 1] + teacher_passes
    fixes = model_fixes + teacher_fixes
    kept_plain = [pair for pair in plain if keep_for_sft(pair, threshold)]
    kept_fixes = [fix for fix in fixes if keep_for_sft(fix, threshold)]
    rows = [port_row(pair, origin) for pair in kept_plain] + [fix_row(fix, origin) for fix in kept_fixes]
    row_ids = Counter(row["id"] for row in rows)
    repeated = sorted(i for i, n in row_ids.items() if n > 1)
    if repeated:
        raise ValueError(f"{len(repeated)} new rows share an id, such as {repeated[0]}")
    stats = {
        "pool_items": len(pool),
        "first_attempt_passes": sum(pair["attempt"] == 1 for pair in model_pairs),
        "model_repair_rows": sum(fix["target_source"] == "model" for fix in kept_fixes),
        "teacher_repair_rows": sum(fix["target_source"] == "teacher" for fix in kept_fixes),
        "plain_rows_model": sum(pair["target_source"] == "model" for pair in kept_plain),
        "plain_rows_teacher": sum(pair["target_source"] == "teacher" for pair in kept_plain),
        "rows_dropped_by_mirror_filter": len(plain) + len(fixes) - len(rows),
        "items_without_verified_port": len(pool) - len(model_passed) - len(teacher_passes),
        "new_rows": len(rows),
        "mirror_threshold": threshold,
    }
    return rows, stats


def _loop_rows(args: argparse.Namespace) -> int:
    teacher_args = (args.teacher_dir, args.teacher_verdict_dir, args.teacher_model)
    if any(teacher_args) != all(teacher_args):
        raise ValueError("--teacher-dir, --teacher-verdict-dir and --teacher-model go together")
    teacher_rounds = read_rounds(args.teacher_dir, args.teacher_verdict_dir) if args.teacher_dir else []
    rows, stats = loop_rows(
        read_jsonl(args.pool),
        read_rounds(args.model_dir, args.model_verdict_dir),
        teacher_rounds,
        model_name=args.model_name,
        teacher_model=args.teacher_model,
        threshold=json.loads(args.stats.read_text())["mirror_threshold"],
        origin=godot_facts.FRAGCOORD_Y_BELOW_1_IS,
    )
    base = read_jsonl(args.base_rows)
    clashes = {row["id"] for row in base} & {row["id"] for row in rows}
    if clashes:
        raise ValueError(f"{len(clashes)} new rows reuse a base row's id, such as {sorted(clashes)[0]}")
    write_jsonl(args.out_dir / "train.jsonl", order_for_halo(base + rows))
    write_jsonl(args.out_dir / "new_rows.jsonl", rows)
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))
    return 0


def _hard_items(args: argparse.Namespace) -> int:
    pool, verdicts = read_jsonl(args.pool), read_jsonl(args.converter_verdicts)
    require_covering_verdicts(verdicts, [item["id"] for item in pool], args.converter_verdicts, "pool items")
    hard = hard_items(pool, verdicts)
    write_jsonl(args.out, hard)
    harness = sum(v["failure"] in ("harness", "source") for v in verdicts)
    # Teacher ports of these are kept only when they mirror the source (keep_for_sft), so some teacher calls go unused.
    fragile = sum(is_rounding_fragile(item) for item in hard)
    print(
        json.dumps(
            {"pool": len(pool), "hard": len(hard), "hard_rounding_fragile": fragile, "harness_or_source": harness}
        )
    )
    return 1 if harness else 0


def _assemble(args: argparse.Namespace) -> int:
    origin = godot_facts.FRAGCOORD_Y_BELOW_1_IS
    pool = read_jsonl(args.pool)
    converter_verdicts = read_jsonl(args.converter_verdicts)
    require_covering_verdicts(converter_verdicts, [item["id"] for item in pool], args.converter_verdicts, "pool items")
    easy = converter_pairs(pool, read_jsonl(args.converter_rows), converter_verdicts)
    hard_pool = hard_items(pool, converter_verdicts)
    passed, passed_fixes = teacher_pairs(
        hard_pool, read_rounds(args.teacher_dir, args.teacher_verdict_dir), args.teacher_model
    )
    threshold = mirror_threshold(easy)
    hard = [pair for pair in passed if keep_for_sft(pair, threshold)]
    fixes = [fix for fix in passed_fixes if keep_for_sft(fix, threshold)]
    selected = select_pairs(easy, hard, hard_share=args.hard_share, max_total=args.max_total, seed=args.seed)
    general = [general_row(row) for row in read_jsonl(args.general)]
    full = [port_row(pair, origin) for pair in selected] + [fix_row(fix, origin) for fix in fixes] + general
    # The ablation: converter-passing pairs alone, as many as the full set holds, beside the same general rows.
    easy_only = random.Random(args.seed).sample(
        sorted(easy, key=lambda p: p["item"]["id"]), min(len(easy), len(selected))
    )
    ablation = [port_row(pair, origin) for pair in easy_only] + general
    write_jsonl(args.out_dir / "train.jsonl", order_for_halo(full))
    write_jsonl(args.out_dir / "train_easy.jsonl", order_for_halo(ablation))
    stats = {
        "pool": len(pool),
        "converter_passes": len(easy),
        "converter_failures": len(hard_pool),
        "teacher_passes": len(passed),
        "rounding_fragile_pool_items": sum(is_rounding_fragile(item) for item in pool),
        "mirror_threshold": round(threshold, 4),
        "teacher_passes_dropped_as_fragile": len(passed) - len(hard),
        "fix_rows_dropped_as_fragile": len(passed_fixes) - len(fixes),
        "fix_rows": len(fixes),
        "selected_pairs": len(selected),
        "selected_hard": sum(pair["target_source"] == "teacher" for pair in selected),
        "general_rows": len(general),
        "rows": len(full),
        "ablation_rows": len(ablation),
        "construct_share_pool": construct_shares(pool),
        "construct_share_selected": construct_shares([pair["item"] for pair in selected]),
        "teacher_pass_by_attempt": dict(Counter(pair["attempt"] for pair in passed)),
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if not k.startswith("construct_share")}))
    return 0


def _neardup(args: argparse.Namespace) -> int:
    eval_sources = [item["source"] for path in args.eval for item in read_jsonl(path)]
    kept, report = drop_near_duplicates(read_jsonl(args.pool), eval_sources)
    write_jsonl(args.out, kept)
    reports = json.loads(args.report.read_text()) if args.report.exists() else {}
    reports[args.pool.stem] = report | {"eval_files": [str(path) for path in args.eval]}
    args.report.write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "dropped_ids"}))
    return 0


def _finalize(args: argparse.Namespace) -> int:
    check = json.loads(args.check.read_text())
    if check["serve_prefix_mismatches"]:
        ids = check["serve_prefix_mismatches"]
        print(
            f"refusing: {len(ids)} rows render differently when trained than when served, such as {ids[0]}",
            file=sys.stderr,
        )
        return 2
    drop = set(check["over_max_length"]) | set(check["render_errors"]) | set(check["span_mismatches"])
    rows = [row for row in read_jsonl(args.rows) if row["id"] not in drop]
    # Every row trains under an explicit system prompt, so the template never inserts its own default one.
    unsystemed = [row["id"] for row in rows if row["prompt"][0]["role"] != "system"]
    if unsystemed:
        print(
            f"refusing: {len(unsystemed)} rows do not start with a system message, such as {unsystemed[0]}",
            file=sys.stderr,
        )
        return 2
    write_jsonl(args.out, rows)
    print(json.dumps({"kept": len(rows), "dropped": len(drop), "over_max_length": len(check["over_max_length"])}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.sft_data")
    sub = parser.add_subparsers(dest="command", required=True)

    hard = sub.add_parser("hard-items", help="the pool items whose converter port failed")
    hard.add_argument("--pool", type=Path, required=True)
    hard.add_argument("--converter-verdicts", type=Path, required=True)
    hard.add_argument("--out", type=Path, required=True)
    hard.set_defaults(handler=_hard_items)

    assemble = sub.add_parser("assemble", help="build train.jsonl, train_easy.jsonl and stats.json")
    assemble.add_argument("--pool", type=Path, required=True)
    assemble.add_argument("--converter-rows", type=Path, required=True)
    assemble.add_argument("--converter-verdicts", type=Path, required=True)
    assemble.add_argument("--teacher-dir", type=Path, required=True, help="attempt<k>.jsonl teacher replies")
    assemble.add_argument("--teacher-verdict-dir", type=Path, required=True, help="attempt<k>.verdicts.jsonl")
    assemble.add_argument("--teacher-model", required=True)
    assemble.add_argument("--general", type=Path, required=True, help="general.py train rows")
    assemble.add_argument("--out-dir", type=Path, required=True)
    assemble.add_argument("--hard-share", type=float, default=HARD_SHARE)
    assemble.add_argument("--max-total", type=int, default=MAX_PAIRS)
    assemble.add_argument("--seed", type=int, default=0)
    assemble.set_defaults(handler=_assemble)

    loop = sub.add_parser(
        "loop-rows", help="repair and first-attempt rows from a model's own loop and a teacher's fixes"
    )
    loop.add_argument("--pool", type=Path, required=True)
    loop.add_argument("--model-dir", type=Path, required=True, help="attempt<k>.jsonl replies of the model")
    loop.add_argument("--model-verdict-dir", type=Path, required=True, help="attempt<k>.verdicts.jsonl")
    loop.add_argument("--model-name", required=True)
    loop.add_argument(
        "--teacher-dir", type=Path, help="attempt<k>.jsonl replies of a teacher shown the model's last failure"
    )
    loop.add_argument("--teacher-verdict-dir", type=Path)
    loop.add_argument("--teacher-model")
    loop.add_argument("--stats", type=Path, required=True, help="the assemble stats.json holding mirror_threshold")
    loop.add_argument("--base-rows", type=Path, required=True, help="the finalized train rows the new rows join")
    loop.add_argument("--out-dir", type=Path, required=True)
    loop.set_defaults(handler=_loop_rows)

    neardup = sub.add_parser("neardup", help="drop every pool item that is a near-duplicate of an eval shader")
    neardup.add_argument("--pool", type=Path, required=True, help="generator items")
    neardup.add_argument("--eval", type=Path, action="append", required=True, help="eval items; repeat per file")
    neardup.add_argument("--out", type=Path, required=True, help="the pool without them")
    neardup.add_argument("--report", type=Path, required=True, help="JSON of counts per pool, updated in place")
    neardup.set_defaults(handler=_neardup)

    finalize = sub.add_parser("finalize", help="drop the rows the Halo-image rows check refused")
    finalize.add_argument("--rows", type=Path, required=True)
    finalize.add_argument("--check", type=Path, required=True)
    finalize.add_argument("--out", type=Path, required=True)
    finalize.set_defaults(handler=_finalize)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
