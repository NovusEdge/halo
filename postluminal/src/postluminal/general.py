"""General skills: rows the base model answers, which keep its skills through SFT, and the check that measures them.

Items come from public Hugging Face datasets through the datasets-server rows API, which needs no key and no parquet
reader. Instruction following is scored by lm-eval's IFEval on Modal; knowledge, maths and tool calls are scored here.
Module CLI: `python -m postluminal.general {fetch,train-requests,train-rows,check-requests,score,verdict}`.
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from postluminal.batch import paired_bootstrap
from postluminal.llm import Request, is_transport_error, read_requests, read_rows, write_requests
from postluminal.records import read_jsonl, write_jsonl

ROWS_API = "https://datasets-server.huggingface.co/rows"
PAGE = 100
SOURCES = {
    "chat": ("HuggingFaceH4/ultrachat_200k", "default", "train_sft"),
    "math_train": ("openai/gsm8k", "main", "train"),
    "math_check": ("openai/gsm8k", "main", "test"),
    "knowledge_train": ("cais/mmlu", "all", "auxiliary_train"),
    "knowledge_check": ("TIGER-Lab/MMLU-Pro", "default", "test"),
    "tools": ("NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train"),
}
TRAIN_COUNTS = {"chat": 800, "math": 400, "knowledge": 300, "tools": 400}
CHECK_COUNT = 300
ARMS = ("instruction", "knowledge", "math", "tools")
# Hermes rows whose index is a multiple of this belong to the check and are never trained on.
TOOL_HOLDOUT_EVERY = 6
# An arm fails when the tuned score drops more than MAX_DROP below the base's, or the 95% interval of the change
# reaches below MIN_LOWER_BOUND (spec 8).
MAX_DROP = 0.02
MIN_LOWER_BOUND = -0.05
MATH_INSTRUCTION = "Solve the problem step by step. End with the line 'The answer is N.', where N is the final number."
KNOWLEDGE_INSTRUCTION = (
    "Think step by step, then end with 'The answer is (X).', where X is the letter of the correct option."
)
LETTERS = "ABCDEFGHIJ"
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
# Models often bold the answer ("The answer is **(G)**") or add a colon; a word after "answer is" ("Because") is no
# letter.
_ANSWER_LETTER = re.compile(r"(?i:answer is)[\s:*_]*\(?([A-J])\)?(?![A-Za-z])")
# A reply that opens with a bare letter ("B", "B.", "(B) because"); prose such as "Based on" must not read as B.
_LEADING_LETTER = re.compile(r"\s*\(?([A-J])(?:[).:]|\s*$)")
_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

MAX_WAIT_S = 300


def _get(url: str, retries: int = 8) -> dict:
    """A datasets-server JSON answer. A 429 waits as long as its Retry-After asks, at most MAX_WAIT_S (the rate limit spans
    minutes when spread-out offsets cost one request per row); other failures back off exponentially, at most a minute.
    Each wait prints one stderr line, so a long stall is visible."""
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.loads(response.read())
        except (OSError, ValueError) as failure:
            if attempt == retries:
                raise
            retry_after = failure.headers.get("Retry-After") if isinstance(failure, urllib.error.HTTPError) else None
            wait = (
                min(float(retry_after), MAX_WAIT_S) if retry_after and retry_after.isdigit() else min(2**attempt, 60)
            )
            status = failure.code if isinstance(failure, urllib.error.HTTPError) else type(failure).__name__
            print(f"waiting {wait:g}s after {status}: {url.split('?')[0]}", file=sys.stderr)
            time.sleep(wait)
    raise AssertionError("unreachable")


def _page_url(name: str, offset: int, length: int) -> str:
    dataset, config, split = SOURCES[name]
    query = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    )
    return f"{ROWS_API}?{query}"


def pages(offsets: list[int]) -> list[tuple[int, int]]:
    """(offset, length) requests covering sorted offsets, runs of consecutive ones sharing a page."""
    runs: list[tuple[int, int]] = []
    for offset in sorted(set(offsets)):
        if runs and runs[-1][0] + runs[-1][1] == offset and runs[-1][1] < PAGE:
            runs[-1] = (runs[-1][0], runs[-1][1] + 1)
        else:
            runs.append((offset, 1))
    return runs


def row_count(name: str) -> int:
    return _get(_page_url(name, 0, 1))["num_rows_total"]


def fetch_rows(name: str, offsets: list[int], workers: int = 3) -> list[dict]:
    """The dataset rows at the given offsets, each with its `row_idx`, in offset order."""
    wanted = set(offsets)
    with ThreadPoolExecutor(workers) as pool:
        answers = list(pool.map(lambda page: _get(_page_url(name, *page)), pages(offsets)))
    rows = [{"row_idx": r["row_idx"], **r["row"]} for answer in answers for r in answer["rows"]]
    return sorted((row for row in rows if row["row_idx"] in wanted), key=lambda row: row["row_idx"])


def spread(count: int, total: int) -> list[int]:
    return [i * total // count for i in range(count)]


def source_label(name: str, row_idx: int) -> str:
    dataset, config, split = SOURCES[name]
    return f"{dataset}:{config}:{split}#{row_idx}"


def reference_calls(hermes_row: dict) -> list[dict]:
    """The calls Hermes' answer turn makes, as {"name", "arguments"} mappings."""
    answer = next(turn["value"] for turn in hermes_row["conversations"] if turn["from"] == "gpt")
    return [json.loads(match) for match in _TOOL_CALL.findall(answer)]


def _integral_floats_as_ints(value):
    """1.0 and 1 are the same argument; JSON text tells them apart."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: _integral_floats_as_ints(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_integral_floats_as_ints(item) for item in value]
    return value


def _canonical_calls(calls: list[dict]) -> list[str]:
    return sorted(
        json.dumps({"name": c["name"], "arguments": _integral_floats_as_ints(c["arguments"])}, sort_keys=True)
        for c in calls
    )


def served_calls(tool_calls: list[dict] | None) -> list[dict]:
    """A reply's OpenAI tool calls as {"name", "arguments"} mappings; unparsable arguments become a string."""
    calls = []
    for call in tool_calls or []:
        arguments = call["function"].get("arguments") or "{}"
        try:
            parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
        except ValueError:
            parsed = arguments
        calls.append({"name": call["function"]["name"], "arguments": parsed})
    return calls


def last_number(text: str) -> float | None:
    numbers = _NUMBER.findall(text or "")
    return float(numbers[-1].replace(",", "")) if numbers else None


def gsm8k_gold(answer: str) -> float:
    return float(answer.split("####")[-1].strip().replace(",", ""))


def answer_letter(text: str) -> str | None:
    found = _ANSWER_LETTER.findall(text or "")
    return found[-1] if found else None


def _options(question: str, choices: list[str], instruction: str) -> str:
    lines = [question, ""] + [f"{LETTERS[i]}. {choice}" for i, choice in enumerate(choices)]
    return "\n".join(lines + ["", instruction])


def _messages(system_prompt: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user}]


def _request(arm: str, name: str, row: dict, system_prompt: str, user: str, gold, tools=None) -> Request:
    meta = {"arm": arm, "dataset_source": source_label(name, row["row_idx"]), "gold": gold}
    return Request(f"{arm}-{row['row_idx']}", _messages(system_prompt, user), 0, meta, tools)


def train_requests(data: dict[str, list[dict]], system_prompt: str) -> list[Request]:
    """Prompts for the base model's own answers: UltraChat turns, GSM8K and MMLU training questions, Hermes calls."""
    requests = [_request("chat", "chat", row, system_prompt, row["prompt"], None) for row in data["chat"]]
    requests += [
        _request("math", "math_train", row, system_prompt, row["question"], gsm8k_gold(row["answer"]))
        for row in data["math_train"]
    ]
    requests += [
        _request(
            "knowledge",
            "knowledge_train",
            row,
            system_prompt,
            _options(row["question"], row["choices"], "Answer with the letter of the correct option."),
            LETTERS[int(row["answer"])],
        )
        for row in data["knowledge_train"]
    ]
    # Hermes lists its no-call rows after its call rows, so a prefix would train only calls while the check, which
    # spans the source, holds both; spreading over the source keeps the two mixes alike.
    trainable = [row for row in data["tools"] if row["row_idx"] % TOOL_HOLDOUT_EVERY]
    count = min(TRAIN_COUNTS["tools"], len(trainable))
    requests += [_tool_request(trainable[i], system_prompt) for i in spread(count, len(trainable))]
    return requests


def _tool_request(row: dict, system_prompt: str) -> Request:
    user = next(turn["value"] for turn in row["conversations"] if turn["from"] == "human")
    return _request("tools", "tools", row, system_prompt, user, reference_calls(row), json.loads(row["tools"]))


def check_requests(data: dict[str, list[dict]], system_prompt: str) -> list[Request]:
    requests = [
        _request(
            "math",
            "math_check",
            row,
            system_prompt,
            f"{row['question']}\n\n{MATH_INSTRUCTION}",
            gsm8k_gold(row["answer"]),
        )
        for row in data["math_check"]
    ]
    requests += [
        _request(
            "knowledge",
            "knowledge_check",
            row,
            system_prompt,
            _options(row["question"], row["options"], KNOWLEDGE_INSTRUCTION),
            row["answer"],
        )
        for row in data["knowledge_check"]
    ]
    held_out = [row for row in data["tools"] if row["row_idx"] % TOOL_HOLDOUT_EVERY == 0][:CHECK_COUNT]
    return requests + [_tool_request(row, system_prompt) for row in held_out]


def score_reply(arm: str, gold, reply: dict) -> float:
    if reply.get("error"):
        return 0.0
    if arm == "math":
        value = last_number(reply.get("raw"))
        return float(value is not None and abs(value - gold) < 1e-6)
    if arm == "knowledge":
        return float(answer_letter(reply.get("raw")) == gold)
    if arm == "tools":
        return float(_canonical_calls(served_calls(reply.get("tool_calls"))) == _canonical_calls(gold))
    raise ValueError(f"no scorer for arm {arm!r}")


def _is_correct_training_answer(arm: str, gold, reply: dict) -> bool:
    """A knowledge training prompt asks for the letter alone, so its row keeps only a reply that opens with the right
    one; the check's prompts ask for "The answer is (X)", which `score_reply` reads."""
    if arm == "knowledge":
        leading = _LEADING_LETTER.match(reply.get("raw") or "")
        return leading is not None and leading.group(1) == gold
    return bool(score_reply(arm, gold, reply))


def train_rows(requests: list[Request], replies: list[dict], base_model: str) -> tuple[list[dict], Counter]:
    """SFT rows from the base model's finished, correct answers; the counter says why the others were dropped."""
    last = {row["id"]: row for row in replies}
    rows, dropped = [], Counter()
    for request in requests:
        reply = last.get(request.row_id)
        arm = request.meta["arm"]
        if reply is None or reply.get("error"):
            dropped[f"{arm}:no_reply"] += 1
            continue
        if reply["finish_reason"] not in ("stop", "tool_calls"):
            dropped[f"{arm}:{reply['finish_reason']}"] += 1
            continue
        if arm != "chat" and not _is_correct_training_answer(arm, request.meta["gold"], reply):
            dropped[f"{arm}:wrong"] += 1
            continue
        if arm == "chat" and not (reply.get("raw") or "").strip():
            dropped[f"{arm}:empty"] += 1
            continue
        answer = {"role": "assistant", "content": reply.get("raw") or ""}
        if arm == "tools" and reply.get("tool_calls"):
            answer["tool_calls"] = [
                {"id": call["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for call, c in zip(reply["tool_calls"], served_calls(reply["tool_calls"]), strict=True)
            ]
        rows.append(
            {
                "id": f"general-{request.row_id}",
                "prompt": [*request.messages, answer],
                "tools": request.tools,
                "item_id": request.row_id,
                "target_source": "base",
                "base_model": base_model,
                "dataset_source": request.meta["dataset_source"],
            }
        )
    return _cap_no_call_tool_rows(rows, requests, dropped), dropped


def _cap_no_call_tool_rows(rows: list[dict], requests: list[Request], dropped: Counter) -> list[dict]:
    """The base answers no-call items right more often than call items, so keeping only correct answers would tilt
    the tool rows toward not calling; no-call rows beyond the requests' own share are dropped, latest first."""
    tool_requests = [r for r in requests if r.meta["arm"] == "tools"]
    if not tool_requests:
        return rows
    share = sum(not r.meta["gold"] for r in tool_requests) / len(tool_requests)
    no_call = [row for row in rows if row["item_id"].startswith("tools-") and "tool_calls" not in row["prompt"][-1]]
    calls = sum(row["item_id"].startswith("tools-") for row in rows) - len(no_call)
    allowed = len(no_call) if share >= 1 else min(len(no_call), int(share * calls / (1 - share)))
    excess = {id(row) for row in no_call[allowed:]}
    if excess:
        dropped["tools:no_call_over_share"] += len(excess)
    return [row for row in rows if id(row) not in excess]


def ifeval_scores(samples_path: Path) -> dict[str, float]:
    """Prompt-level strict accuracy per IFEval document from an lm-eval `--log_samples` file."""
    scores = {}
    for sample in read_rows(samples_path):
        if "prompt_level_strict_acc" not in sample:
            raise ValueError(f"{samples_path} has no prompt_level_strict_acc; keys: {sorted(sample)}")
        scores[f"instruction-{sample['doc_id']}"] = float(sample["prompt_level_strict_acc"])
    return scores


def arm_verdict(base: dict[str, float], tuned: dict[str, float]) -> dict:
    """The paired change on one arm. A base mean of 0 means the arm measured nothing (a parser or a server that never
    answered), so it fails with a reason instead of passing on a drop that cannot show."""
    shared = sorted(set(base) & set(tuned))
    result = paired_bootstrap([base[i] for i in shared], [tuned[i] for i in shared])
    if result["first"] == 0:
        return result | {"failed": True, "reason": "the base model scored 0 on this arm, so it measured nothing"}
    return result | {"failed": result["diff"] < -MAX_DROP or result["ci95"][0] < MIN_LOWER_BOUND}


def arm_summary(item_scores: dict[str, float], cut_short: list[str] | None) -> dict:
    """An arm's mean beside how many replies hit the token cap and the mean over the rest: a cut-short reply scores 0,
    so a model that only answers more briefly gains on the mean without knowing more. `cut_short` is None where the
    arm's replies carry no finish reason (IFEval)."""
    summary = {"mean": round(sum(item_scores.values()) / len(item_scores), 4), "n": len(item_scores)}
    if cut_short is None:
        return summary
    finished = [score for item_id, score in item_scores.items() if item_id not in set(cut_short)]
    mean_finished = round(sum(finished) / len(finished), 4) if finished else None
    return summary | {"cut_short": len(cut_short), "mean_finished": mean_finished}


def _load(directory: Path) -> dict[str, list[dict]]:
    return {name: read_jsonl(directory / f"{name}.jsonl") for name in SOURCES}


def system_prompt(variant_dir: Path) -> str:
    """The system prompt every general row and check item carries, the same for the base and the tuned model."""
    return (variant_dir / "general_system.txt").read_text().rstrip("\n")


def _fetch(args: argparse.Namespace) -> int:
    plan = {
        "chat": spread(TRAIN_COUNTS["chat"], row_count("chat")),
        "math_train": list(range(TRAIN_COUNTS["math"])),
        "knowledge_train": spread(TRAIN_COUNTS["knowledge"], row_count("knowledge_train")),
        "math_check": list(range(CHECK_COUNT)),
        "knowledge_check": spread(CHECK_COUNT, row_count("knowledge_check")),
        "tools": list(range(row_count("tools"))),
    }
    counts = {}
    for name, offsets in plan.items():
        rows = fetch_rows(name, offsets)
        write_jsonl(args.out_dir / f"{name}.jsonl", rows)
        counts[name] = len(rows)
    print(json.dumps(counts))
    return 0


def _train_requests(args: argparse.Namespace) -> int:
    requests = train_requests(_load(args.dir), system_prompt(args.variant))
    write_requests(args.out, requests)
    print(json.dumps(Counter(r.meta["arm"] for r in requests)))
    return 0


def _train_rows(args: argparse.Namespace) -> int:
    rows, dropped = train_rows(read_requests(args.requests), read_rows(args.replies), args.base_model)
    write_jsonl(args.out, rows)
    print(json.dumps({"kept": dict(Counter(row["item_id"].split("-")[0] for row in rows)), "dropped": dict(dropped)}))
    return 0


def _check_requests(args: argparse.Namespace) -> int:
    requests = check_requests(_load(args.dir), system_prompt(args.variant))
    write_requests(args.out, requests)
    print(json.dumps(Counter(r.meta["arm"] for r in requests)))
    return 0


def _score(args: argparse.Namespace) -> int:
    last = {row["id"]: row for row in read_rows(args.replies)}
    requests = read_requests(args.requests)
    unanswered = [r.row_id for r in requests if r.row_id not in last or is_transport_error(last[r.row_id])]
    if unanswered:
        print(
            f"refusing to score: {len(unanswered)} of {len(requests)} check requests have no reply or a failed "
            f"request (the first: {unanswered[0]}); rerun `llm run` into the same --out to resume",
            file=sys.stderr,
        )
        return 3
    scores: dict[str, dict] = {}
    cut_short: dict[str, list[str]] = {}
    for request in requests:
        arm, reply = request.meta["arm"], last[request.row_id]
        scores.setdefault(arm, {})[request.row_id] = score_reply(arm, request.meta["gold"], reply)
        cut = cut_short.setdefault(arm, [])
        if reply.get("finish_reason") == "length":
            cut.append(request.row_id)
    if args.ifeval_samples:
        scores["instruction"] = ifeval_scores(args.ifeval_samples)
    summaries = {arm: arm_summary(item_scores, cut_short.get(arm)) for arm, item_scores in scores.items()}
    args.out.write_text(json.dumps(scores | {"cut_short": cut_short}, indent=1) + "\n")
    print(json.dumps(summaries))
    return 0


def _verdict(args: argparse.Namespace) -> int:
    base, tuned = json.loads(args.base.read_text()), json.loads(args.tuned.read_text())
    report = {arm: arm_verdict(base[arm], tuned[arm]) for arm in ARMS if arm in base and arm in tuned}
    for arm in report:
        report[arm]["sides"] = {
            side: arm_summary(scores[arm], scores.get("cut_short", {}).get(arm))
            for side, scores in (("base", base), ("tuned", tuned))
        }
    missing = [arm for arm in ARMS if arm not in report]
    report["missing_arms"] = missing
    report["failed_arms"] = [arm for arm in ARMS if report.get(arm, {}).get("failed")]
    for arm in report["failed_arms"]:
        if "reason" in report[arm]:
            print(f"{arm}: {report[arm]['reason']}", file=sys.stderr)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"failed_arms": report["failed_arms"], "missing_arms": missing}))
    return 1 if report["failed_arms"] or missing else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.general")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download the source rows through the datasets-server API")
    fetch.add_argument("--out-dir", type=Path, required=True)
    fetch.set_defaults(handler=_fetch)

    for name, handler, help_text in (
        ("train-requests", _train_requests, "requests for the base model's general rows"),
        ("check-requests", _check_requests, "requests for the knowledge, maths and tool arms of the check"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--dir", type=Path, required=True, help="the fetch output directory")
        command.add_argument(
            "--variant", type=Path, required=True, help="configs/<variant>, which holds general_system.txt"
        )
        command.add_argument("--out", type=Path, required=True)
        command.set_defaults(handler=handler)

    rows = sub.add_parser("train-rows", help="SFT rows from the base model's correct, finished answers")
    rows.add_argument("--requests", type=Path, required=True)
    rows.add_argument("--replies", type=Path, required=True)
    rows.add_argument("--base-model", required=True)
    rows.add_argument("--out", type=Path, required=True)
    rows.set_defaults(handler=_train_rows)

    score = sub.add_parser("score", help="per-item scores of one model on the check")
    score.add_argument("--requests", type=Path, required=True)
    score.add_argument("--replies", type=Path, required=True)
    score.add_argument("--ifeval-samples", type=Path, help="lm-eval's ifeval samples file for the same model")
    score.add_argument("--out", type=Path, required=True)
    score.set_defaults(handler=_score)

    verdict = sub.add_parser("verdict", help="base against tuned per arm; exit 1 when an arm fails or is missing")
    verdict.add_argument("--base", type=Path, required=True)
    verdict.add_argument("--tuned", type=Path, required=True)
    verdict.add_argument("--out", type=Path, required=True)
    verdict.set_defaults(handler=_verdict)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
