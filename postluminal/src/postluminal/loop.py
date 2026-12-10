"""The harness loop: up to three attempts per shader, each after the feedback on the last, stopping at the first pass.

`next_requests` builds one attempt's requests; `run_rounds` drives whole rounds in one process (the `port` and eval
commands). Pipelines that generate on one machine and render on another build each round's requests with
`python -m postluminal.loop requests`.
"""

import argparse
import functools
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from postluminal import godot_facts
from postluminal.batch import jobs_from_rows, open_pair, require_covering_verdicts, score_jobs
from postluminal.constructs import REPORTED_CONSTRUCTS, report_only_tags
from postluminal.llm import Endpoint, Request, SpendGuard, read_rows, run_requests, write_requests
from postluminal.prompts import PROMPT_STYLES, first_messages, retry_messages
from postluminal.records import read_jsonl, write_jsonl
from postluminal.refcache import RefCache

ATTEMPTS = 3
COMPILE_ATTEMPTS = 10
# Attempts after ATTEMPTS sample here, so a shader stuck on one wrong output is not asked the same question again.
EXPLORE_TEMPERATURE = 0.7
# The failures of a port that did not compile; past ATTEMPTS only these get another attempt.
COMPILE_FAILURES = frozenset({"no_port", "compile", "timeout"})
# Failures the model's next attempt can fix. A harness, source or transport failure is not the model's, and an overflow
# repeats on the same prompt, so none of them gets a retry.
PORT_FAILURES = COMPILE_FAILURES | {"mismatch"}

# Hints for the training teacher only, appended to the first user turn of its requests and named in each reply row's
# `teacher_addendum`. They stay out of the frozen rulebook, so the eval prompt and the trained prompt never carry them.
TEACHER_ADDENDA = {
    "derivative-v1": (
        "One more rule for this port. The port flips y, so Godot's dFdy has the opposite sign to the source's: "
        "where the source calls dFdy(x), the port calls -dFdy(x). dFdx and fwidth need no change."
    ),
}

Generate = Callable[[int, list[Request]], list[dict]]
Score = Callable[[list[dict], list[dict]], list[dict]]


def wants_retry(verdict: dict) -> bool:
    return not verdict["passed"] and verdict["failure"] in PORT_FAILURES


def _with_addendum(messages: list[dict], addendum: str | None) -> list[dict]:
    if addendum is None:
        return messages
    first_user = messages[1] | {"content": f"{messages[1]['content']}\n\n{TEACHER_ADDENDA[addendum]}"}
    return [messages[0], first_user, *messages[2:]]


def next_requests(
    items: list[dict],
    attempt: int,
    *,
    style: str,
    origin: str,
    seed: int = 0,
    meta: dict | None = None,
    last_rows: Sequence[dict] = (),
    last_verdicts: Sequence[dict] = (),
    addendum: str | None = None,
    verdicts_path: Path | str = "the last verdicts",
) -> list[Request]:
    """Attempt 1 asks every item. A later attempt asks only items whose last verdict failed for the port, showing the
    last reply and its feedback; past ATTEMPTS only those whose port did not compile, each with the seed `item["seed"]`
    (else `seed`) plus the attempt, and with no token cap when the last reply was cut off at it (`fill_context`). An
    item whose last request has no row starts over, but one whose last request ended
    on a transport error gets no later attempt (rerun `llm run` until no error rows are left before asking again). `addendum` names a
    TEACHER_ADDENDA entry for the teacher's requests. Raises ValueError when a reply has no verdict (a verdict file
    cut short would otherwise end those items' retries silently); `verdicts_path` names the file in the message."""
    meta = (meta or {}) | ({"teacher_addendum": addendum} if addendum else {})
    if attempt == 1:
        return [
            Request(item["id"], _with_addendum(first_messages(item["source"], style, origin), addendum), seed, meta)
            for item in items
        ]
    replies = {row["id"]: row.get("raw") for row in last_rows}
    cut_off = {row["id"] for row in last_rows if row.get("finish_reason") == "length"}
    verdicts = {verdict["item_id"]: verdict for verdict in last_verdicts}
    require_covering_verdicts(
        list(last_verdicts), sorted(replies.keys() & {item["id"] for item in items}), verdicts_path, "replies"
    )
    requests = []
    for item in items:
        verdict = verdicts.get(item["id"])
        if verdict is None or not wants_retry(verdict):
            continue
        if attempt > ATTEMPTS and verdict["failure"] not in COMPILE_FAILURES:
            continue
        reply = replies.get(item["id"])
        if reply:
            messages = retry_messages(item["source"], style, origin, reply, verdict["feedback"])
        else:
            messages = first_messages(item["source"], style, origin)
        exploring = attempt > ATTEMPTS
        request_seed = item.get("seed", seed) + attempt if exploring else seed
        # A reply cut off at the cap fails the same way at the same cap, whatever the sample.
        fill_context = exploring and item["id"] in cut_off
        requests.append(
            Request(item["id"], _with_addendum(messages, addendum), request_seed, meta, None, fill_context)
        )
    return requests


def first_compiled_attempt(verdicts: Sequence[dict]) -> int | None:
    """The 1-based attempt of the first verdict whose port compiled (a pass or a mismatch), or None."""
    return next(
        (
            i + 1
            for i, verdict in enumerate(verdicts)
            if verdict["failure"] not in COMPILE_FAILURES and verdict["compiled"]
        ),
        None,
    )


@dataclass
class ItemRun:
    """One item's attempts: the port row and the verdict of each, in order."""

    item_id: str
    constructs: list[str]
    rows: list[dict] = field(default_factory=list)
    verdicts: list[dict] = field(default_factory=list)

    @property
    def passed_at(self) -> int | None:
        return next((i + 1 for i, verdict in enumerate(self.verdicts) if verdict["passed"]), None)

    @property
    def compiled_at(self) -> int | None:
        return first_compiled_attempt(self.verdicts)

    @property
    def completion_tokens(self) -> int:
        return sum(row.get("completion_tokens") or 0 for row in self.rows)


def run_rounds(
    items: list[dict],
    *,
    generate: Generate,
    score: Score,
    style: str,
    origin: str,
    attempts: int = ATTEMPTS,
    seed: int = 0,
    first_rows: dict[str, dict] | None = None,
    prior: dict[str, ItemRun] | None = None,
) -> dict[str, ItemRun]:
    """Rounds of generate, then score, until every item passed, failed for the harness, or used `attempts`.

    `generate(attempt, requests)` returns port rows; `score(items, rows)` returns verdict dicts in item order.
    `first_rows`, keyed by item id, stand in for attempt 1 (the converter's ports), so the model only repairs them.
    `prior`, keyed by item id, holds the attempts already made (every item that has any made the same number, or
    stopped): they are extended in place and returned, and the rounds start after them.
    """
    by_id = {item["id"]: item for item in items}
    prior = prior or {}
    runs = {
        item["id"]: prior.get(item["id"])
        or ItemRun(item["id"], [*item["constructs"], *report_only_tags(item["source"])])
        for item in items
    }
    started = [run for run in runs.values() if run.verdicts]
    rows = [run.rows[-1] for run in started]
    verdicts = [run.verdicts[-1] for run in started]
    first_attempt = 1 + max((len(run.verdicts) for run in started), default=0)
    for attempt in range(first_attempt, attempts + 1):
        if attempt == 1 and first_rows is not None:
            pending = items
            rows = [first_rows[item["id"]] for item in items]
        else:
            requests = next_requests(
                items, attempt, style=style, origin=origin, seed=seed, last_rows=rows, last_verdicts=verdicts
            )
            if not requests:
                break
            pending = [by_id[request.row_id] for request in requests]
            rows = generate(attempt, requests)
        verdicts = score(pending, rows)
        last_row = {row["id"]: row for row in rows}
        for item, verdict in zip(pending, verdicts, strict=True):
            runs[item["id"]].rows.append(last_row.get(item["id"], {"id": item["id"], "raw": None}))
            runs[item["id"]].verdicts.append(verdict)
    return runs


def endpoint_generator(
    ep: Endpoint,
    out_dir: Path,
    *,
    temperature: float | None,
    max_tokens: int,
    concurrency: int,
    guard: SpendGuard | None = None,
) -> Generate:
    """`generate` for run_rounds: attempt k's rows go to out_dir/attempt<k>.jsonl, so a rerun asks only what is left.
    One `guard` (none: no cap, for a server of your own) spans every attempt. Attempts past ATTEMPTS send
    EXPLORE_TEMPERATURE whatever `temperature` is."""
    guard = guard or SpendGuard(float("inf"), 0.0, 0.0)

    def generate(attempt: int, requests: list[Request]) -> list[dict]:
        path = out_dir / f"attempt{attempt}.jsonl"
        run_requests(
            requests,
            ep,
            path,
            temperature=EXPLORE_TEMPERATURE if attempt > ATTEMPTS else temperature,
            max_tokens=max_tokens,
            concurrency=concurrency,
            guard=guard,
        )
        last = {row["id"]: row for row in read_rows(path)}
        return [last[request.row_id] for request in requests if request.row_id in last]

    return generate


def renderer_scorer(*, workers: int, cache: RefCache, work_root: Path, timeout_s: float = 20.0) -> Score:
    """`score` for run_rounds on this machine's renderers: at most `workers` renderer pairs per round."""
    pair_factory = functools.partial(open_pair, work_root=work_root, timeout_s=timeout_s)

    def score(items: list[dict], rows: list[dict]) -> list[dict]:
        jobs = jobs_from_rows(items, rows)
        if not jobs:
            return []
        verdicts = score_jobs(jobs, workers=min(workers, len(jobs)), cache=cache, open_pair=pair_factory)
        return [asdict(verdict) for verdict in verdicts]

    return score


def first_attempt_image_scores(group: list[ItemRun]) -> dict:
    """Mean worst-frame PSNR and SSIM of the first attempt, over the items whose first port compiled."""
    compiled = [run.verdicts[0] for run in group if run.verdicts and run.verdicts[0].get("worst_psnr") is not None]
    if not compiled:
        return {"compiled": 0, "mean_worst_psnr": None, "mean_worst_ssim": None}
    return {
        "compiled": len(compiled),
        "mean_worst_psnr": round(sum(v["worst_psnr"] for v in compiled) / len(compiled), 3),
        "mean_worst_ssim": round(sum(v["worst_ssim"] for v in compiled) / len(compiled), 4),
    }


def loop_summary(runs: dict[str, ItemRun], attempts: int = ATTEMPTS) -> dict:
    """Pass at the first attempt and within each later one, the same for compiling (`compiled_within`), attempts used, completion tokens per passing port, the
    first attempt's image scores, and the same by construct. An item stopped by a harness or source failure counts as
    not passed. Items whose last request got no usable answer (`request_failures`) are counted apart from the model's
    failures, as are the timeouts of the port renders and the items cut short by the token cap or the context window."""
    values = list(runs.values())
    n = len(values)

    def last_failure(run: ItemRun) -> str | None:
        return run.verdicts[-1]["failure"] if run.verdicts else None

    def rate(group: list[ItemRun], within: int, reached: str = "passed_at") -> float:
        hits = sum(getattr(run, reached) is not None and getattr(run, reached) <= within for run in group)
        return round(hits / len(group), 4) if group else 0.0

    def mean_attempts(group: list[ItemRun]) -> float:
        return round(sum(run.passed_at or len(run.verdicts) for run in group) / len(group), 3) if group else 0.0

    def tokens_per_passing_port(group: list[ItemRun]) -> float | None:
        passing = sum(run.passed_at is not None for run in group)
        return round(sum(run.completion_tokens for run in group) / passing, 1) if passing else None

    def ids_where(match: Callable[[ItemRun], bool]) -> dict:
        ids = [run.item_id for run in values if match(run)]
        return {"n": len(ids), "ids": ids}

    by_construct = {}
    for construct in REPORTED_CONSTRUCTS:
        group = [run for run in values if construct in run.constructs]
        if group:
            by_construct[construct] = {
                "n": len(group),
                "pass_at_1": rate(group, 1),
                "pass_within": rate(group, attempts),
                "mean_attempts": mean_attempts(group),
                "tokens_per_passing_port": tokens_per_passing_port(group),
                **first_attempt_image_scores(group),
            }
    return {
        "n": n,
        "pass_at_1": rate(values, 1),
        "pass_within": {str(k): rate(values, k) for k in range(1, attempts + 1)},
        "compiled_within": {str(k): rate(values, k, "compiled_at") for k in range(1, attempts + 1)},
        "mean_attempts": mean_attempts(values),
        "harness_or_source_failures": sum(last_failure(run) in ("harness", "source") for run in values),
        "request_failures": sum(last_failure(run) == "transport" for run in values),
        "timeouts": sum(verdict["failure"] == "timeout" for run in values for verdict in run.verdicts),
        "cut_off_attempts": sum(row.get("finish_reason") == "length" for run in values for row in run.rows),
        "last_attempt_cut_short": {
            "length": ids_where(lambda run: bool(run.rows) and run.rows[-1].get("finish_reason") == "length"),
            "overflow": ids_where(lambda run: last_failure(run) == "overflow"),
        },
        "completion_tokens": sum(run.completion_tokens for run in values),
        "tokens_per_passing_port": tokens_per_passing_port(values),
        **first_attempt_image_scores(values),
        "by_construct": by_construct,
    }


def _requests(args: argparse.Namespace) -> int:
    items = read_jsonl(args.items)
    requests = next_requests(
        items,
        args.attempt,
        style=args.style,
        origin=godot_facts.FRAGCOORD_Y_BELOW_1_IS,
        seed=args.seed,
        meta=json.loads(args.meta),
        last_rows=read_rows(args.rows) if args.rows else [],
        last_verdicts=read_jsonl(args.verdicts) if args.verdicts else [],
        addendum=args.teacher_addendum,
        verdicts_path=args.verdicts,
    )
    asked = {request.row_id for request in requests}
    write_requests(args.out, requests)
    write_jsonl(args.items_out, [item for item in items if item["id"] in asked])
    print(json.dumps({"attempt": args.attempt, "requests": len(requests)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.loop")
    sub = parser.add_subparsers(dest="command", required=True)
    requests = sub.add_parser("requests", help="one attempt's requests, and the items they ask about for scoring")
    requests.add_argument("--items", type=Path, required=True)
    requests.add_argument("--attempt", type=int, required=True)
    requests.add_argument("--rows", type=Path, help="the last attempt's replies (attempt 2 and later)")
    requests.add_argument("--verdicts", type=Path, help="the last attempt's verdicts (attempt 2 and later)")
    requests.add_argument("--style", choices=PROMPT_STYLES, default="rulebook")
    requests.add_argument("--seed", type=int, default=0)
    requests.add_argument("--meta", default="{}", help="JSON copied into every reply row")
    requests.add_argument("--teacher-addendum", choices=sorted(TEACHER_ADDENDA), help="teacher requests only")
    requests.add_argument("--out", type=Path, required=True)
    requests.add_argument("--items-out", type=Path, required=True)
    requests.set_defaults(handler=_requests)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
