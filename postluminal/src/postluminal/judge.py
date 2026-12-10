"""Judge requests, verdict parsing, the brief control and the standing run (spec 6.3 and 7).

Only `llm run` calls the API, so a first parse failure is retried through `retry.requests.jsonl`: `collect` writes it,
the caller answers it and calls `collect` again with those replies.
"""

import random
from collections import Counter
from pathlib import Path

from postluminal.llm import Request, write_requests
from postluminal.prompts import JUDGE_RETRY_SUFFIX, judge_edit_messages, judge_messages, parse_json_reply

CONTROL_OWN_MIN = 0.9
CONTROL_SHUFFLED_MAX = 0.1
JUDGE_KINDS = ("fullscreen", "material", "edit")
VERDICT_BOOLS = {False: ("subject", "look"), True: ("applied", "kept")}


def judge_request(request_id: str, brief: dict, frame_paths: list[str], times: list[float]) -> Request:
    return Request(request_id, judge_messages(brief, frame_paths, times), 0)


def judge_edit_request(
    request_id: str, change_request: str, before_paths: list[str], after_paths: list[str], times: list[float]
) -> Request:
    return Request(request_id, judge_edit_messages(change_request, before_paths, after_paths, times), 0)


def parse_verdict(reply: str, edit: bool) -> dict:
    """The verdict in `reply`: two bools (`subject`, `look`; for an edit `applied`, `kept`), `score` an int from 1
    to 10 and `reason`. Raises ValueError for anything else."""
    data = parse_json_reply(reply)
    verdict = {}
    for key in VERDICT_BOOLS[edit]:
        if not isinstance(data.get(key), bool):
            raise ValueError(f"verdict field {key!r} is not a bool")
        verdict[key] = data[key]
    score = data.get("score")
    if type(score) is not int or not 1 <= score <= 10:
        raise ValueError(f"verdict score {score!r} is not an integer from 1 to 10")
    if not isinstance(data.get("reason"), str):
        raise ValueError("verdict field 'reason' is not a string")
    return {**verdict, "score": score, "reason": data["reason"]}


def retry_request(request: Request) -> Request:
    *earlier, last = request.messages
    content = last["content"]
    parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
    suffixed = {**last, "content": [*parts, {"type": "text", "text": JUDGE_RETRY_SUFFIX}]}
    return Request(request.row_id, [*earlier, suffixed], request.seed, request.meta)


def _parsed(row: dict | None, edit: bool) -> dict | None:
    if row is None or row["error"] is not None:
        return None
    try:
        return parse_verdict(row["raw"], edit)
    except ValueError:
        return None


def collect(
    requests: list[Request], replies: list[dict], retry_replies: list[dict] | None, edit: bool, retry_path: Path
) -> dict[str, dict | None]:
    """Verdicts by request id. A request whose reply does not parse is retried once: with `retry_replies` None its
    retry request goes to `retry_path` (removed when none is needed) and its id is left out of the result; with the
    retry replies, a second failure gives None, a judge error. Raises KeyError for a request with no reply row and
    for a retried request with no retry row."""
    reply_of = {row["id"]: row for row in replies}
    retry_of = {row["id"]: row for row in retry_replies or []}
    verdicts: dict[str, dict | None] = {}
    unparsed = []
    for request in requests:
        verdict = _parsed(reply_of[request.row_id], edit)
        if verdict is not None:
            verdicts[request.row_id] = verdict
        elif retry_replies is None:
            unparsed.append(request)
        else:
            verdicts[request.row_id] = _parsed(retry_of[request.row_id], edit)
    if unparsed:
        write_requests(retry_path, [retry_request(request) for request in unparsed])
    else:
        retry_path.unlink(missing_ok=True)
    return verdicts


def item_scores(
    item_ids: list[str], valid_ids: set[str], verdicts: dict[str, dict | None], edit: bool
) -> dict[str, tuple[int, int] | None]:
    """Per item `(pass, score)`: (0, 0) without a valid render, which was never sent; None for a judge error."""
    flags = VERDICT_BOOLS[edit]
    scores: dict[str, tuple[int, int] | None] = {}
    for item_id in item_ids:
        if item_id not in valid_ids:
            scores[item_id] = (0, 0)
        elif verdicts[item_id] is None:
            scores[item_id] = None
        else:
            verdict = verdicts[item_id]
            scores[item_id] = (int(all(verdict[flag] for flag in flags)), verdict["score"])
    return scores


def paired(a: dict, b: dict) -> tuple[list[str], list[int], list[int], list[int], list[int]]:
    """Items with no judge error on either side: ids, a passes, b passes, a scores, b scores."""
    ids = [item_id for item_id in a if a[item_id] is not None and b[item_id] is not None]
    return (
        ids,
        [a[i][0] for i in ids],
        [b[i][0] for i in ids],
        [a[i][1] for i in ids],
        [b[i][1] for i in ids],
    )


def derangement(
    items: list[dict], seed: int = 0, within: str | None = "kind", differ: str = "theme"
) -> dict[str, str]:
    """Item id -> the id of another item of the same `within` value whose brief it is judged with: never itself,
    never an item with the same `differ` value. `within` None puts all items in one group. Seeded. Raises
    ValueError when a group has a `differ` value on more than half its items, where no such pairing exists."""
    rng = random.Random(seed)
    groups: dict[object, list[dict]] = {}
    for item in items:
        groups.setdefault(item[within] if within else None, []).append(item)
    mapping = {}
    for key in sorted(groups, key=str):
        group = rng.sample(groups[key], len(groups[key]))
        counts = Counter(item[differ] for item in group)
        if max(counts.values()) > len(group) // 2:
            raise ValueError(f"no derangement in group {key!r}: one {differ} holds more than half of its items")
        rank = {value: i for i, value in enumerate(rng.sample(sorted(counts), len(counts)))}
        # Equal values sit in one block no longer than half the group, so a half-turn leaves every block.
        ordered = sorted(group, key=lambda item: rank[item[differ]])
        shift = len(ordered) // 2
        for i, item in enumerate(ordered):
            mapping[item["id"]] = ordered[(i + shift) % len(ordered)]["id"]
    return mapping


def control_verdict(own: list[bool], shuffled: list[bool]) -> dict:
    if not own or not shuffled:
        raise ValueError("a control needs both own and shuffled results")
    own_passes, shuffled_passes = sum(own), sum(shuffled)
    return {
        "own_pass": own_passes / len(own),
        "shuffled_pass": shuffled_passes / len(shuffled),
        # Integer comparison: 0.9 and 0.1 are not exact in floating point.
        "passed": own_passes * 10 >= len(own) * round(CONTROL_OWN_MIN * 10)
        and shuffled_passes * 10 <= len(shuffled) * round(CONTROL_SHUFFLED_MAX * 10),
    }


def standing_run(off: dict[str, dict], on: dict[str, dict] | None) -> str:
    """The run that stands: 'on' when the thinking-on control ran and its full-screen kind passed, else 'off'."""
    return "on" if on is not None and on["fullscreen"]["passed"] else "off"


def reported_kinds(standing: dict[str, dict]) -> set[str]:
    """The kinds whose control passed in the run that stands: only their judge metrics may be reported."""
    return {kind for kind in JUDGE_KINDS if standing[kind]["passed"]}
