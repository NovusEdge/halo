"""Offline GRPO data (spec 7): sample requests for the SFT model, render-scored rewards, groups in Halo's offline row
format with provenance, the gate's statistics and the length caps the config needs.
Module CLI: `python -m postluminal.grpo_data {requests,groups}`.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

from postluminal import HARNESS_VERSION, godot_facts
from postluminal.batch import require_covering_verdicts
from postluminal.llm import Request, write_requests
from postluminal.prompts import first_messages
from postluminal.records import read_jsonl, write_jsonl
from postluminal.sft_data import is_rounding_fragile, item_constructs

PROMPT_STYLE = "rulebook"
SAMPLES = 8
REWARD_PASS = 1.0
REWARD_FAIL = 0.0
# A port that compiles but draws nothing or nothing that moves earns no similarity credit (spec 7, step 4).
REWARD_BLANK_OR_STATIC = 0.05
PARTIAL_CAP = 0.5
GATE_MAX_PASS = 0.85
GATE_MIN_MIXED = 0.30
LENGTH_STEP = 256


def sample_id(item_id: str, sample: int) -> str:
    return f"{item_id}#s{sample}"


def sample_requests(items: list[dict], origin: str, samples: int = SAMPLES) -> list[Request]:
    """`samples` requests per item, each with its own seed, so a sampled group holds distinct ports. Sample them with
    `llm run --temperature`: the reply rows record the temperature sent, and `build_groups` reads it from there."""
    return [
        Request(
            sample_id(item["id"], k),
            first_messages(item["source"], PROMPT_STYLE, origin),
            k,
            {"item_id": item["id"]},
        )
        for item in items
        for k in range(samples)
    ]


def sample_items(items: list[dict], samples: int = SAMPLES) -> list[dict]:
    """One scoring item per sample, so `postluminal score` reads each sample's row by its own id."""
    return [item | {"id": sample_id(item["id"], k), "group": item["id"]} for item in items for k in range(samples)]


def reward(verdict: dict) -> float | None:
    """1 for a pass; similarity credit up to 0.5 for a port that renders, moves and is not blank; 0.05 for a blank or
    static one; 0 for no port, a compile error or a timeout; None when the harness or the source failed."""
    if verdict["failure"] in ("harness", "source"):
        return None
    if verdict["passed"]:
        return REWARD_PASS
    if not verdict["compiled"]:
        return REWARD_FAIL
    if verdict["blank"] or verdict["static"]:
        return REWARD_BLANK_OR_STATIC
    return REWARD_BLANK_OR_STATIC + (PARTIAL_CAP - REWARD_BLANK_OR_STATIC) * (verdict["worst_share_within"] or 0.0)


def build_groups(
    items: list[dict], rows: list[dict], verdicts: list[dict], origin: str, policy_model: str, samples: int = SAMPLES
) -> tuple[list[dict], dict[str, int]]:
    """One offline GRPO row per item: its prompt, the sampled replies as completions and their rewards, plus
    provenance, and the counts of replies left out. A sample with no reply, an empty reply (the Ministral template
    refuses an empty assistant turn), a reply cut at the token limit (Halo would end it with an EOS the policy never
    sampled) or no reward is left out; a group needs two completions."""
    replies = {row["id"]: row for row in rows}
    by_sample = {verdict["item_id"]: verdict for verdict in verdicts}
    groups = []
    skipped = {"empty_replies": 0, "length_truncated_replies": 0}
    for item in items:
        completions, rewards, kept, shares, temperatures = [], [], [], [], set()
        for sample in range(samples):
            key = sample_id(item["id"], sample)
            row, verdict = replies.get(key), by_sample.get(key)
            if not row or row.get("raw") is None or verdict is None:
                continue
            if not row["raw"].strip():
                skipped["empty_replies"] += 1
                continue
            if row.get("finish_reason") == "length":
                skipped["length_truncated_replies"] += 1
                continue
            if (value := reward(verdict)) is None:
                continue
            if "temperature" not in row:
                raise ValueError(f"{key}'s reply row records no temperature; sample it again with `llm run`")
            temperatures.add(row["temperature"])
            completions.append([{"role": "assistant", "content": row["raw"]}])
            rewards.append(round(value, 6))
            kept.append(sample)
            shares.append(verdict.get("worst_share_within"))
        if len(completions) < 2:
            continue
        if len(temperatures) > 1:
            raise ValueError(f"{item['id']}'s samples were drawn at different temperatures: {sorted(temperatures)}")
        groups.append(
            {
                "prompt": first_messages(item["source"], PROMPT_STYLE, origin),
                "completions": completions,
                "rewards": rewards,
                "item_id": item["id"],
                "seed": item["seed"],
                "parts": list(item.get("parts", [])),
                "constructs": item_constructs(item),
                "sample_seeds": kept,
                "worst_share_within": shares,
                "passes": sum(r == REWARD_PASS for r in rewards),
                "policy_model": policy_model,
                "sample_temperature": temperatures.pop(),
                "harness_version": HARNESS_VERSION,
            }
        )
    return groups, skipped


def gate_stats(groups: list[dict]) -> dict:
    """The share of groups holding both a pass and a failure, and the sampled pass rate."""
    n = len(groups)
    samples = sum(len(group["rewards"]) for group in groups)
    mixed = sum(0 < group["passes"] < len(group["rewards"]) for group in groups)
    varied = sum(len(set(group["rewards"])) > 1 for group in groups)
    return {
        "groups": n,
        "samples": samples,
        "sampled_pass_rate": round(sum(group["passes"] for group in groups) / samples, 4) if samples else 0.0,
        "mixed_share": round(mixed / n, 4) if n else 0.0,
        "varied_reward_share": round(varied / n, 4) if n else 0.0,
        "all_pass": sum(group["passes"] == len(group["rewards"]) for group in groups),
        "all_fail": sum(group["passes"] == 0 for group in groups),
    }


def gate_passes(single_attempt_pass: float, mixed_share: float) -> bool:
    return single_attempt_pass < GATE_MAX_PASS and mixed_share >= GATE_MIN_MIXED


def select_groups(groups: list[dict], max_groups: int | None, seed: int = 0) -> list[dict]:
    """The groups worth training on, within the budget: a group whose rewards are all equal has zero advantage and
    teaches nothing, so it is dropped; groups holding a pass and a failure come first, then those with only partial
    credit apart, each class in a seeded random order."""
    mixed = sorted((g for g in groups if 0 < g["passes"] < len(g["rewards"])), key=lambda g: g["item_id"])
    partial = sorted(
        (g for g in groups if len(set(g["rewards"])) > 1 and not 0 < g["passes"] < len(g["rewards"])),
        key=lambda g: g["item_id"],
    )
    rng = random.Random(seed)
    rng.shuffle(mixed)
    rng.shuffle(partial)
    return (mixed + partial)[:max_groups]


def length_caps(rows: list[dict], path: Path | str) -> dict:
    """max_prompt_length above every sampled prompt and max_completion_length above every reply `build_groups` keeps
    (not cut at the token limit, not empty), each rounded up to LENGTH_STEP and then one more step. Halo's trainer
    tokenizes the prompt itself and need not land on vLLM's count, and it cuts a completion over the cap from the end.
    Raises ValueError, naming `path`, when no reply is kept."""

    def cap(tokens: int) -> int:
        return LENGTH_STEP * math.ceil((tokens + 1) / LENGTH_STEP)

    answered = [row for row in rows if row.get("error") is None]
    kept = [row for row in answered if row["raw"].strip() and row.get("finish_reason") != "length"]
    if not kept:
        raise ValueError(
            f"{path} holds no reply to size the completion cap from: {len(rows)} rows, {len(answered)} answered, "
            "each blank or cut at the token limit. Sample again with a larger max_tokens."
        )
    return {
        "max_prompt_length": cap(max(row["prompt_tokens"] for row in answered)) + LENGTH_STEP,
        "max_completion_length": cap(max(row["completion_tokens"] for row in kept)) + LENGTH_STEP,
        "truncated_replies": sum(row.get("finish_reason") == "length" for row in answered),
    }


def _requests(args: argparse.Namespace) -> int:
    pool = read_jsonl(args.items)
    # A rounding-fragile source fails the pass rule against itself at a 1/8192 px offset, so its rewards are noise.
    items = [item for item in pool if not is_rounding_fragile(item)]
    write_requests(args.out, sample_requests(items, godot_facts.FRAGCOORD_Y_BELOW_1_IS, args.samples))
    write_jsonl(args.score_items, sample_items(items, args.samples))
    summary = {"items": len(items), "rounding_fragile_skipped": len(pool) - len(items)}
    print(json.dumps(summary | {"requests": len(items) * args.samples}))
    return 0


def _groups(args: argparse.Namespace) -> int:
    items, rows = read_jsonl(args.items), read_jsonl(args.replies)
    origin = godot_facts.FRAGCOORD_Y_BELOW_1_IS
    verdicts = read_jsonl(args.verdicts)
    scored = [sample_id(item["id"], k) for item in items if not is_rounding_fragile(item) for k in range(args.samples)]
    require_covering_verdicts(verdicts, scored, args.verdicts, "samples")
    groups, skipped = build_groups(items, rows, verdicts, origin, args.policy_model, args.samples)
    trained = select_groups(groups, args.max_groups)
    write_jsonl(args.out, trained)
    stats = (
        gate_stats(groups)
        | length_caps(rows, args.replies)
        | skipped
        | {"trained_groups": len(trained), "max_groups": args.max_groups}
    )
    if args.single_attempt_pass is not None:
        stats["single_attempt_pass"] = args.single_attempt_pass
        stats["gate_passes"] = gate_passes(args.single_attempt_pass, stats["mixed_share"])
    args.stats.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.grpo_data")
    sub = parser.add_subparsers(dest="command", required=True)

    requests = sub.add_parser("requests", help="sample requests and the matching scoring items")
    requests.add_argument("--items", type=Path, required=True)
    requests.add_argument("--samples", type=int, default=SAMPLES)
    requests.add_argument("--out", type=Path, required=True)
    requests.add_argument("--score-items", type=Path, required=True)
    requests.set_defaults(handler=_requests)

    groups = sub.add_parser("groups", help="offline GRPO rows, the gate statistics and the length caps")
    groups.add_argument("--items", type=Path, required=True)
    groups.add_argument("--replies", type=Path, required=True)
    groups.add_argument("--verdicts", type=Path, required=True)
    groups.add_argument("--samples", type=int, default=SAMPLES)
    groups.add_argument("--policy-model", required=True, help="the model that wrote the samples, for provenance")
    groups.add_argument("--max-groups", type=int, help="the most groups training can afford; default all useful ones")
    groups.add_argument("--single-attempt-pass", type=float, help="the SFT model's quick-eval pass at attempt 1")
    groups.add_argument("--out", type=Path, required=True)
    groups.add_argument("--stats", type=Path, required=True)
    groups.set_defaults(handler=_groups)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
