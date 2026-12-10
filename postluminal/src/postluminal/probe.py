"""The model probe: each candidate ports the probe set with the harness loop, run as rounds.

API calls run on the laptop and rendering on the render box, so each attempt is a round: generate on the laptop into
api_out/, then score on the box into results/. A retry shows the model the source, its last reply and the feedback.
"""

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path

from postluminal import HARNESS_VERSION, PROJECT_DIR, godot_facts
from postluminal.batch import ItemVerdict, require_covering_verdicts, summarize
from postluminal.cli import DEFAULT_WORKERS, score_file
from postluminal.llm import PROVIDERS, Request, SpendGuard, endpoint, run_requests
from postluminal.loop import next_requests
from postluminal.records import read_jsonl
from postluminal.refcache import DEFAULT_CACHE

TRACKS = {"ministral-3-8b": "ft-mistral", "qwen3.5-9b": "ft-hf", "gpt-oss-20b": "ft-gpt-oss"}
HEADROOM_BAND = (0.10, 0.70)
TIE_POINTS = 0.05
FALLBACK = "qwen3.5-9b"
PROBE_STYLE = "rulebook"
ATTEMPTS = 3
COMPILE_SHARE_NOTE = 0.5
CONVERTER = "converter"
# Laptop-written replies stay out of results/, which every box call copies back over the laptop's copy.
RAW_DIR = PROJECT_DIR / "api_out" / "probe"
VERDICT_DIR = PROJECT_DIR / "results" / "probe"


def attempt_path(raw_dir: Path, system: str, attempt: int) -> Path:
    return raw_dir / system / f"attempt{attempt}.jsonl"


def verdicts_path(verdict_dir: Path, system: str, attempt: int) -> Path:
    return verdict_dir / system / f"attempt{attempt}.verdicts.jsonl"


def probe_requests(items: list[dict], origin: str, system: str) -> list[Request]:
    return next_requests(items, 1, style=PROBE_STYLE, origin=origin, meta={"system": system})


def retry_requests(
    items: list[dict], origin: str, system: str, last_rows: list[dict], last_verdicts: list[dict]
) -> list[Request]:
    """The next attempt for every item that failed for its port (loop.next_requests); a `harness` or `source` failure
    gets no retry: score that attempt again."""
    return next_requests(
        items,
        2,
        style=PROBE_STYLE,
        origin=origin,
        meta={"system": system},
        last_rows=last_rows,
        last_verdicts=last_verdicts,
    )


def _distance_to_band(rate: float) -> float:
    low, high = HEADROOM_BAND
    return max(low - rate, rate - high, 0.0)


def recommend(pass_rates: dict[str, float]) -> dict:
    """The spec's rule on zero-shot pass rates: most headroom among candidates passing 10-70%; else the passing one
    nearest that band; else the fallback."""
    passing = {name: rate for name, rate in pass_rates.items() if name in TRACKS and rate > 0}
    if not passing:
        return {
            "model": FALLBACK,
            "track": TRACKS[FALLBACK],
            "rule": "no candidate passed a port",
            "tied_with": [],
            "note": "",
        }
    in_band = {name: rate for name, rate in passing.items() if _distance_to_band(rate) == 0}
    if in_band:
        best = min(in_band, key=lambda name: (in_band[name], name))
        tied = [name for name in in_band if name != best and round(in_band[name] - in_band[best], 4) <= TIE_POINTS]
        rule = "most headroom among candidates passing 10-70%"
    else:
        best = min(passing, key=lambda name: (_distance_to_band(passing[name]), name))
        tied = [
            name
            for name in passing
            if name != best
            and round(_distance_to_band(passing[name]) - _distance_to_band(passing[best]), 4) <= TIE_POINTS
        ]
        rule = "no candidate in the 10-70% band; nearest to it"
    note = "a tie goes to the less crowded track, which the orchestrator settles with the owner" if tied else ""
    return {"model": best, "track": TRACKS[best], "rule": rule, "tied_with": sorted(tied), "note": note}


def paired_comparison(a: list[dict], b: list[dict]) -> dict:
    """Exact McNemar test on the items both systems were scored on: items only one of them passes, and the p-value."""
    passed_a = {v["item_id"]: v["passed"] for v in a}
    passed_b = {v["item_id"]: v["passed"] for v in b}
    shared = passed_a.keys() & passed_b.keys()
    only_a = sum(passed_a[i] and not passed_b[i] for i in shared)
    only_b = sum(passed_b[i] and not passed_a[i] for i in shared)
    discordant = only_a + only_b
    tail = sum(math.comb(discordant, k) for k in range(min(only_a, only_b) + 1)) / 2**discordant
    return {
        "shared": len(shared),
        "only_first": only_a,
        "only_second": only_b,
        "p_value": round(min(1.0, 2 * tail), 4),
    }


def _within(attempt_verdicts: list[list[dict]], ids: set[str]) -> list[float]:
    passed: set[str] = set()
    rates = []
    for verdicts in attempt_verdicts:
        passed |= {row["item_id"] for row in verdicts if row["passed"] and row["item_id"] in ids}
        rates.append(round(len(passed) / len(ids), 4) if ids else 0.0)
    return rates


def system_summary(attempt_verdicts: list[list[dict]], first_rows: list[dict], converter_failed: set[str]) -> dict:
    """Attempt 1 summarized as by batch.summarize, pass within each later attempt, the same on the items the
    converter fails, and the kind of first-attempt failures."""
    first = [ItemVerdict(**row) for row in attempt_verdicts[0]]
    first_rows = list({row["id"]: row for row in first_rows}.values())
    ids = {v.item_id for v in first}
    failures = [v for v in first if not v.passed]
    compile_failures = [v for v in failures if v.failure == "compile"]
    answered = [row for row in first_rows if row.get("error") is None]
    hard = ids & converter_failed
    return {
        **summarize(first),
        "rows": len(first_rows),
        "attempts_scored": len(attempt_verdicts),
        "pass_within_attempts": _within(attempt_verdicts, ids),
        "on_converter_failures": {"n": len(hard), "pass_within_attempts": _within(attempt_verdicts, hard)},
        "first_attempt_compile_share": round(len(compile_failures) / len(failures), 4) if failures else 0.0,
        "top_compile_errors": Counter(
            v.compile_messages[0] for v in compile_failures if v.compile_messages
        ).most_common(5),
        "generation_errors": len(first_rows) - len(answered),
        "truncated": sum(row.get("finish_reason") == "length" for row in answered),
        "mean_completion_tokens": round(
            sum(row.get("completion_tokens") or 0 for row in answered) / max(1, len(answered)), 1
        ),
    }


def repair_notes(systems: dict[str, dict]) -> list[str]:
    """Candidates below the band whose first failures are mostly compile errors: a strong SFT target the zero-shot
    rule alone would pass over. The orchestrator weighs these against the rule. Most repairable first: the pass rate
    after the last attempt separates candidates that all start near zero."""
    notes = []
    for name, s in sorted(systems.items(), key=lambda entry: -entry[1]["pass_within_attempts"][-1]):
        low = s["pass_rate"] < HEADROOM_BAND[0]
        if name in TRACKS and low and s["first_attempt_compile_share"] >= COMPILE_SHARE_NOTE:
            notes.append(
                f"{name}: {s['pass_rate']:.0%} zero-shot, {s['pass_within_attempts'][-1]:.0%} within "
                f"{s['attempts_scored']} attempts; {s['first_attempt_compile_share']:.0%} of first-attempt failures "
                "are compile errors, which SFT on passing ports fixes cheaply"
            )
    return notes


def read_attempt1_verdicts(path: Path, item_ids: list[str]) -> list[dict]:
    """An attempt-1 verdict file, refused unless it holds a verdict for every item scored (a run that died, or a file
    copied while its scorer was still writing, leaves fewer)."""
    rows = read_jsonl(path)
    require_covering_verdicts(rows, item_ids, path, "items")
    return rows


def _converter_failed(verdict_dir: Path, expected: list[str] | None = None) -> set[str]:
    path = verdicts_path(verdict_dir, CONVERTER, 1)
    if not path.exists():
        return set()
    rows = read_jsonl(path) if expected is None else read_attempt1_verdicts(path, expected)
    return {row["item_id"] for row in rows if not row["passed"]}


def build_report(items_path: Path, limit: int, raw_dir: Path, verdict_dir: Path) -> dict:
    scored = [item["id"] for item in read_jsonl(items_path)[:limit]]
    converter_failed = _converter_failed(verdict_dir, scored)
    systems, first_verdicts = {}, {}
    for system_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        attempt_verdicts = []
        for attempt in range(1, ATTEMPTS + 1):
            path = verdicts_path(verdict_dir, system_dir.name, attempt)
            if not path.exists():
                break
            attempt_verdicts.append(read_attempt1_verdicts(path, scored) if attempt == 1 else read_jsonl(path))
        if attempt_verdicts:
            first_rows = read_jsonl(attempt_path(raw_dir, system_dir.name, 1))
            systems[system_dir.name] = system_summary(attempt_verdicts, first_rows, converter_failed)
            first_verdicts[system_dir.name] = attempt_verdicts[0]
    candidates = sorted(name for name in first_verdicts if name in TRACKS)
    return {
        "items": str(items_path),
        "items_sha256": hashlib.sha256(items_path.read_bytes()).hexdigest(),
        "limit": limit,
        "prompt": PROBE_STYLE,
        "harness_version": HARNESS_VERSION,
        "systems": systems,
        "missing_candidates": sorted(set(TRACKS) - set(first_verdicts)),
        "paired_zero_shot": {
            f"{a} vs {b}": paired_comparison(first_verdicts[a], first_verdicts[b])
            for a, b in itertools.combinations(candidates, 2)
        },
        "recommendation": recommend({name: s["pass_rate"] for name, s in systems.items()}),
        "repair_notes": repair_notes(systems),
    }


def _requests_for(args: argparse.Namespace, items: list[dict]) -> list[Request]:
    origin = godot_facts.FRAGCOORD_Y_BELOW_1_IS
    if args.attempt == 1:
        return probe_requests(items, origin, args.system)
    last_rows = read_jsonl(attempt_path(args.raw_dir, args.system, args.attempt - 1))
    last_path = verdicts_path(args.verdict_dir, args.system, args.attempt - 1)
    last_verdicts = (
        read_attempt1_verdicts(last_path, [item["id"] for item in items])
        if args.attempt == 2
        else read_jsonl(last_path)
    )
    return retry_requests(items, origin, args.system, last_rows, last_verdicts)


def _add_dirs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="replies, written on the laptop")
    parser.add_argument("--verdict-dir", type=Path, default=VERDICT_DIR, help="verdicts, written on the render box")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.probe")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="laptop: one candidate's replies for one attempt")
    gen.add_argument("--system", choices=tuple(TRACKS), required=True)
    gen.add_argument("--provider", choices=tuple(PROVIDERS), required=True)
    gen.add_argument("--model", required=True)
    gen.add_argument("--extra-body", default="{}")
    gen.add_argument("--items", type=Path, required=True)
    gen.add_argument("--limit", type=int, default=100)
    gen.add_argument("--attempt", type=int, choices=range(1, ATTEMPTS + 1), default=1)
    gen.add_argument("--max-tokens", type=int, default=4096)
    gen.add_argument("--concurrency", type=int, default=4)
    gen.add_argument("--max-usd", type=float, required=True)
    gen.add_argument("--usd-per-mtok-in", type=float, required=True)
    gen.add_argument("--usd-per-mtok-out", type=float, required=True)
    _add_dirs(gen)
    req = sub.add_parser("requests", help="one attempt's requests as JSON, for a candidate served on Modal")
    req.add_argument("--system", choices=tuple(TRACKS), required=True)
    req.add_argument("--items", type=Path, required=True)
    req.add_argument("--limit", type=int, default=100)
    req.add_argument("--attempt", type=int, choices=range(1, ATTEMPTS + 1), default=1)
    req.add_argument("--out", type=Path, required=True)
    _add_dirs(req)
    score = sub.add_parser("score", help="render box: score one attempt of every system")
    score.add_argument("--items", type=Path, required=True)
    score.add_argument("--limit", type=int, default=100)
    score.add_argument("--attempt", type=int, choices=range(1, ATTEMPTS + 1), default=1)
    score.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    score.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    _add_dirs(score)
    report = sub.add_parser("report", help="the probe report from the scored attempts, with the recommendation")
    report.add_argument("--items", type=Path, required=True)
    report.add_argument("--limit", type=int, default=100)
    report.add_argument("--out", type=Path, required=True)
    _add_dirs(report)
    args = parser.parse_args(argv)

    if args.command in ("generate", "requests"):
        requests = _requests_for(args, read_jsonl(args.items)[: args.limit])
    if args.command == "generate":
        ep = endpoint(args.provider, args.model, extra_body=json.loads(args.extra_body))
        guard = SpendGuard(args.max_usd, args.usd_per_mtok_in, args.usd_per_mtok_out)
        counts = run_requests(
            requests,
            ep,
            attempt_path(args.raw_dir, args.system, args.attempt),
            temperature=0.0,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            guard=guard,
        )
        print(json.dumps({"attempt": args.attempt, "requests": len(requests), **counts}))
        return 0 if counts.get("error", 0) == 0 and counts.get("skipped_at_spend_cap", 0) == 0 else 1
    if args.command == "requests":
        rows = [{"id": r.row_id, "messages": r.messages, "system": args.system} for r in requests]
        args.out.write_text(json.dumps(rows))
        print(json.dumps({"attempt": args.attempt, "requests": len(rows)}))
        return 0
    if args.command == "score":
        items = read_jsonl(args.items)[: args.limit]
        summaries = {}
        for ports in sorted(args.raw_dir.glob(f"*/attempt{args.attempt}.jsonl")):
            system = ports.parent.name
            answered = {row["id"] for row in read_jsonl(ports)}
            # Later attempts hold only the items that had not passed; the others are not this attempt's to score.
            subset = items if args.attempt == 1 else [item for item in items if item["id"] in answered]
            out = verdicts_path(args.verdict_dir, system, args.attempt)
            summary = score_file(subset, ports, out, workers=args.workers, cache=args.cache, timeout_s=20.0)
            summaries[system] = {"n": summary["n"], "pass_rate": summary["pass_rate"], "failures": summary["failures"]}
        hard = _converter_failed(args.verdict_dir)
        for system, line in summaries.items():
            verdicts = read_jsonl(verdicts_path(args.verdict_dir, system, args.attempt))
            on_hard = [v for v in verdicts if v["item_id"] in hard]
            line["pass_rate_on_converter_failures"] = (
                round(sum(v["passed"] for v in on_hard) / len(on_hard), 4) if on_hard else None
            )
        print(json.dumps({"attempt": args.attempt, "systems": summaries}))
        return int(any(s["failures"]["harness"] or s["failures"]["source"] for s in summaries.values()))
    result = build_report(args.items, args.limit, args.raw_dir, args.verdict_dir)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"recommendation": result["recommendation"], "repair_notes": result["repair_notes"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
