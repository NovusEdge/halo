"""The compile fixer: mistral-large-2512 repairs the 8B's last port when it still does not compile, in up to three
attempts, each after the compiler's feedback. Its files stay in DIR/fixer/, apart from the 8B's own.
Module CLI: `python -m postluminal.fixer {requests,score,summarize}`; `requests` and `summarize` run on the laptop,
`llm run` between them with the Mistral key, and `score` on the box that renders.
"""

import argparse
import json
import sys
import tempfile
from collections.abc import Collection
from pathlib import Path

from postluminal.batch import require_covering_verdicts
from postluminal.evalcmd import REFUSED, load_model_runs
from postluminal.llm import Request, read_requests, read_rows, write_requests
from postluminal.loop import (
    COMPILE_ATTEMPTS,
    COMPILE_FAILURES,
    Score,
    first_compiled_attempt,
    loop_summary,
    renderer_scorer,
)
from postluminal.prompts import extract_port, fix_compile_messages, fix_compile_retry_messages
from postluminal.records import read_jsonl, write_jsonl
from postluminal.refcache import RefCache

FIXER_ATTEMPTS = 3
# A repair, not a sample; `llm run` sends the temperature, so `summarize` checks the one each row records.
FIXER_TEMPERATURE = 0.0
FIXER_SEED = 0


def attempt_path(set_dir: Path, attempt: int, suffix: str) -> Path:
    """DIR/fixer/attempt<k>.<suffix>: `requests.jsonl`, `items.jsonl`, `jsonl` (the replies) or `verdicts.jsonl`."""
    return set_dir / "fixer" / f"attempt{attempt}.{suffix}"


def _require_only_asked(found: Collection[str], asked: Collection[str], path: Path) -> None:
    stray = sorted(set(found) - set(asked))
    if stray:
        raise ValueError(f"{path} holds entries for {', '.join(stray)}, which this attempt did not ask")


def _first_ask(set_dir: Path, after: int) -> dict[str, list[dict]]:
    """Item id to messages for every item whose last 8B verdict is a compile failure, showing that attempt's port and
    feedback. Raises ValueError for an item that stopped on a compile failure before attempt `after`."""
    runs = load_model_runs(set_dir / "model")
    unfinished = [
        run.item_id
        for run in runs.values()
        if run.verdicts and run.verdicts[-1]["failure"] in COMPILE_FAILURES and len(run.verdicts) < after
    ]
    if unfinished:
        raise ValueError(
            f"{', '.join(unfinished)} ended on a compile failure before attempt {after}; run `evalcmd extend` first"
        )
    pending = {}
    for run in runs.values():
        if not run.verdicts or run.verdicts[-1]["failure"] not in COMPILE_FAILURES:
            continue
        reply = run.rows[-1].get("raw")
        if reply is None:
            raise ValueError(f"{run.item_id}: the 8B's last attempt has no reply to fix")
        pending[run.item_id] = fix_compile_messages(extract_port(reply), run.verdicts[-1]["feedback"])
    return pending


def _retry_ask(set_dir: Path, attempt: int) -> dict[str, list[dict]]:
    """Item id to messages for every item asked at the previous fixer attempt whose fix did not compile, as the
    next turn of that request."""
    before = attempt - 1
    requests_path = attempt_path(set_dir, before, "requests.jsonl")
    verdicts_path = attempt_path(set_dir, before, "verdicts.jsonl")
    asked = read_requests(requests_path)
    verdicts = {verdict["item_id"]: verdict for verdict in read_jsonl(verdicts_path)}
    require_covering_verdicts(
        list(verdicts.values()), [request.row_id for request in asked], verdicts_path, "requests"
    )
    replies = {row["id"]: row.get("raw") for row in read_rows(attempt_path(set_dir, before, "jsonl"))}
    pending = {}
    for request in asked:
        verdict = verdicts[request.row_id]
        if verdict["compiled"]:
            continue
        if verdict["failure"] not in COMPILE_FAILURES:
            raise ValueError(
                f"{request.row_id}: fixer attempt {before} ended on {verdict['failure']!r}, which another attempt "
                "cannot repair; rerun that attempt until its rows and verdicts are the fixer's"
            )
        if replies.get(request.row_id) is None:
            raise ValueError(f"{request.row_id}: fixer attempt {before} has no reply to fix")
        pending[request.row_id] = fix_compile_retry_messages(
            request.messages, replies[request.row_id], verdict["feedback"]
        )
    return pending


def write_fixer_requests(
    set_dir: Path, attempt: int, ids: Collection[str] | None = None, *, after: int = COMPILE_ATTEMPTS
) -> list[Request]:
    """Writes the requests of fixer attempt `attempt` and the items they ask about, and returns the requests. Attempt 1
    asks the items the 8B's last attempt (at least attempt `after`) left uncompiled; a later attempt, those the
    attempt before it left uncompiled. `ids` restricts the ask. Raises ValueError for an attempt past FIXER_ATTEMPTS,
    an id that is not to be asked, or files that do not cover the attempt before."""
    if not 1 <= attempt <= FIXER_ATTEMPTS:
        raise ValueError(f"the fixer makes {FIXER_ATTEMPTS} attempts at most, not attempt {attempt}")
    pending = _first_ask(set_dir, after) if attempt == 1 else _retry_ask(set_dir, attempt)
    unknown = sorted(set(ids or ()) - pending.keys())
    if unknown:
        raise ValueError(
            f"{', '.join(unknown)} is not to be asked at fixer attempt {attempt}; to ask: {sorted(pending)}"
        )
    requests = [
        Request(item_id, messages, FIXER_SEED, {"fixer_attempt": attempt})
        for item_id, messages in pending.items()
        if ids is None or item_id in ids
    ]
    asked = {request.row_id for request in requests}
    write_requests(attempt_path(set_dir, attempt, "requests.jsonl"), requests)
    items = read_jsonl(set_dir / "items.jsonl")
    write_jsonl(attempt_path(set_dir, attempt, "items.jsonl"), [item for item in items if item["id"] in asked])
    return requests


def score_attempt(set_dir: Path, attempt: int, score: Score) -> list[dict]:
    """Verdicts, written to attempt<k>.verdicts.jsonl, of the replies in attempt<k>.jsonl on the items asked, from the
    harness's own `score`. Raises ValueError for a reply to an item not asked and for an asked item with no reply."""
    items = read_jsonl(attempt_path(set_dir, attempt, "items.jsonl"))
    rows_path = attempt_path(set_dir, attempt, "jsonl")
    rows = read_rows(rows_path)
    asked = [item["id"] for item in items]
    answered = {row["id"] for row in rows}
    _require_only_asked(answered, asked, rows_path)
    unanswered = [item_id for item_id in asked if item_id not in answered]
    if unanswered:
        raise ValueError(f"{rows_path} has no row for {', '.join(unanswered)}; run `llm run` on the requests again")
    verdicts = score(items, rows)
    write_jsonl(attempt_path(set_dir, attempt, "verdicts.jsonl"), verdicts)
    return verdicts


def _require_fixer_rows(rows_path: Path, ids: Collection[str], model: str) -> None:
    rows = read_rows(rows_path)
    _require_only_asked({row["id"] for row in rows}, ids, rows_path)
    for row in rows:
        if row["model"] != model:
            raise ValueError(f"{rows_path}: {row['id']} was answered by {row['model']}, not {model}")
        if row["temperature"] != FIXER_TEMPERATURE:
            raise ValueError(
                f"{rows_path}: {row['id']} was asked at temperature {row['temperature']}, not {FIXER_TEMPERATURE}"
            )


def fixer_runs(set_dir: Path, model: str) -> list[dict]:
    """One record per item asked at attempt 1: the fixer verdicts in order and, when an attempt compiled, `fixed_by`
    (`model`) and `fixed_at`. Raises ValueError for rows or verdicts that are not `model`'s answers to the asked
    items, or a request without a verdict."""
    asked = [request.row_id for request in read_requests(attempt_path(set_dir, 1, "requests.jsonl"))]
    verdicts: dict[str, list[dict]] = {item_id: [] for item_id in asked}
    for attempt in range(1, FIXER_ATTEMPTS + 1):
        requests_path = attempt_path(set_dir, attempt, "requests.jsonl")
        if not requests_path.exists():
            break
        ids = [request.row_id for request in read_requests(requests_path)]
        if not ids:
            break
        _require_only_asked(ids, asked, requests_path)
        _require_fixer_rows(attempt_path(set_dir, attempt, "jsonl"), ids, model)
        verdicts_path = attempt_path(set_dir, attempt, "verdicts.jsonl")
        scored = read_jsonl(verdicts_path)
        _require_only_asked({verdict["item_id"] for verdict in scored}, ids, verdicts_path)
        require_covering_verdicts(scored, ids, verdicts_path, "requests")
        for verdict in scored:
            verdicts[verdict["item_id"]].append(verdict)
    runs = []
    for item_id, item_verdicts in verdicts.items():
        fixed_at = first_compiled_attempt(item_verdicts)
        runs.append(
            {
                "item_id": item_id,
                "fixed_by": model if fixed_at else None,
                "fixed_at": fixed_at,
                "compiled": fixed_at is not None,
                "passed": any(verdict["passed"] for verdict in item_verdicts),
                "verdicts": item_verdicts,
            }
        )
    return runs


def summarize(set_dir: Path, model: str, *, after: int = COMPILE_ATTEMPTS) -> dict:
    """Writes fixer/runs.jsonl and the `fixer` block of this set's `model` entry in the run's summary.json, and returns
    the block, which names the 8B attempts the fixer came `after`. `compiled_with_fixer` counts an item once
    whichever side compiled it. Raises ValueError, writing nothing, when the summary's 8B numbers are not those of the
    run's files taken to `after` attempts."""
    summary_path = set_dir.parent / "summary.json"
    summary = json.loads(summary_path.read_text())
    model_block = summary["sets"][set_dir.name]["model"]
    eight_b = load_model_runs(set_dir / "model")
    recomputed = loop_summary(eight_b, after)
    # Runs scored before compiled_within existed hold only pass_within.
    for key in ("pass_within", "compiled_within"):
        if key in model_block and model_block[key] != recomputed[key]:
            raise ValueError(
                f"{summary_path}: {key} of {set_dir.name} is {model_block[key]}, and the run's files give "
                f"{recomputed[key]}; run `evalcmd extend` first"
            )
    runs = fixer_runs(set_dir, model)
    compiled_by_8b = {run.item_id for run in eight_b.values() if run.compiled_at is not None}
    compiled_by_fixer = {run["item_id"] for run in runs if run["compiled"]}
    block = {
        "model": model,
        "after_attempts": after,
        "asked": len(runs),
        "compiled": len(compiled_by_fixer),
        "passed": sum(run["passed"] for run in runs),
        "compiled_with_fixer": round(len(compiled_by_8b | compiled_by_fixer) / recomputed["n"], 4),
    }
    write_jsonl(set_dir / "fixer" / "runs.jsonl", runs)
    model_block["fixer"] = block
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return block


def _requests(args: argparse.Namespace) -> int:
    requests = write_fixer_requests(args.set_dir, args.attempt, args.ids, after=args.after)
    print(json.dumps({"attempt": args.attempt, "requests": len(requests)}))
    return 0


def _score(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory(prefix="postluminal-fixer-") as work:
        score = renderer_scorer(
            workers=args.workers, cache=RefCache(args.cache), work_root=Path(work), timeout_s=args.timeout
        )
        verdicts = score_attempt(args.set_dir, args.attempt, score)
    print(
        json.dumps(
            {"attempt": args.attempt, "scored": len(verdicts), "compiled": sum(v["compiled"] for v in verdicts)}
        )
    )
    return 0


def _summarize(args: argparse.Namespace) -> int:
    print(json.dumps(summarize(args.set_dir, args.model, after=args.after)))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.fixer")
    sub = parser.add_subparsers(dest="command", required=True)

    requests = sub.add_parser("requests", help="one fixer attempt's requests, and the items they ask about")
    requests.add_argument("--set-dir", type=Path, required=True, help="DIR/<label> of an extended eval run")
    requests.add_argument("--attempt", type=int, required=True)
    requests.add_argument("--ids", nargs="+", help="ask only these items; default: every item to ask")
    requests.add_argument("--after", type=int, default=COMPILE_ATTEMPTS, help="the 8B attempts the run was taken to")
    requests.set_defaults(handler=_requests)

    scoring = sub.add_parser("score", help="render one attempt's fixed shaders and write their verdicts (the box)")
    scoring.add_argument("--set-dir", type=Path, required=True)
    scoring.add_argument("--attempt", type=int, required=True)
    scoring.add_argument("--workers", type=int, default=4)
    scoring.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "postluminal-eval-cache")
    scoring.add_argument("--timeout", type=float, default=20.0)
    scoring.set_defaults(handler=_score)

    summarize_parser = sub.add_parser("summarize", help="fixer/runs.jsonl and the fixer block of summary.json")
    summarize_parser.add_argument("--set-dir", type=Path, required=True)
    summarize_parser.add_argument("--model", required=True, help="the fixer model, as `llm run` sent it")
    summarize_parser.add_argument("--after", type=int, default=COMPILE_ATTEMPTS)
    summarize_parser.set_defaults(handler=_summarize)

    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except ValueError as failure:
        print(f"refusing to {args.command}: {failure}", file=sys.stderr)
        return REFUSED


if __name__ == "__main__":
    sys.exit(main())
