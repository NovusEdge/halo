"""One OpenAI-compatible chat client on urllib for vLLM, Mistral, Nebius Token Factory, OpenRouter and OpenAI, with
resumable batch runs and their command line (`python -m postluminal.llm run`)."""

import argparse
import base64
import http.client
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

from postluminal.records import read_jsonl, write_jsonl

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_RETRY_WAIT_S = 60.0
FILE_URL_PREFIX = "file:"
# base URL, API-key variable, and the name the provider gives the sampling seed.
PROVIDERS = {
    "vllm": ("http://localhost:8000/v1", None, "seed"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY", "random_seed"),
    "nebius": ("https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY", "seed"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "seed"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", "seed"),
}
# OpenAI's current models refuse max_tokens with HTTP 400 and take max_completion_tokens.
TOKEN_LIMIT_PARAMS = {"openai": "max_completion_tokens"}


class LLMError(RuntimeError):
    """An endpoint refused a request, or kept failing after every retry; `status` is the last HTTP status, if any."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    model: str
    api_key_env: str | None = None
    seed_param: str = "seed"
    extra_body: dict = field(default_factory=dict)
    timeout_s: float = 600.0
    max_tokens_param: str = "max_tokens"


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str | None
    tool_calls: list[dict] | None = None
    cost_usd: float | None = None
    provider: str | None = None
    generation_id: str | None = None


@dataclass(frozen=True)
class Request:
    """`fill_context` sends no token cap, so the server answers with all the context window leaves: the retry of a
    reply that was cut off at the cap."""

    row_id: str
    messages: list[dict[str, str]]
    seed: int
    meta: dict = field(default_factory=dict)
    tools: list[dict] | None = None
    fill_context: bool = False


@dataclass
class SpendGuard:
    """Spend as the billed cost where a call reports one (OpenRouter), else estimated from token counts. A call is sent only if what is spent, what calls in flight could still
    spend at their worst, and its own worst case together stay within max_usd, so concurrency cannot pass the cap.
    A call that does not fit beside those in flight waits for them to settle."""

    max_usd: float
    usd_per_mtok_in: float
    usd_per_mtok_out: float
    spent_usd: float = 0.0
    held_usd: float = 0.0
    _in_flight: int = field(default=0, repr=False)
    _lock: threading.Condition = field(default_factory=threading.Condition, repr=False)

    def _usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.usd_per_mtok_in + completion_tokens * self.usd_per_mtok_out) / 1e6

    def add(self, prompt_tokens: int, completion_tokens: int, billed_usd: float | None = None) -> None:
        with self._lock:
            self.spent_usd += self._usd(prompt_tokens, completion_tokens) if billed_usd is None else billed_usd

    def hold(self, messages: list[dict], max_tokens: int) -> float | None:
        """Holds the call's worst case and returns it; waits while calls in flight could still free room for it,
        and returns None once spent plus its worst case passes max_usd."""
        worst = self._usd(worst_prompt_tokens(messages), max_tokens)
        with self._lock:
            while self.spent_usd + self.held_usd + worst > self.max_usd:
                if self.spent_usd + worst > self.max_usd or self._in_flight == 0:
                    return None
                self._lock.wait()
            self.held_usd += worst
            self._in_flight += 1
        return worst

    def settle(
        self, held_usd: float, prompt_tokens: int, completion_tokens: int, billed_usd: float | None = None
    ) -> None:
        """Releases the hold and adds the call's billed cost, or its token estimate when none was billed."""
        with self._lock:
            self._in_flight -= 1
            # Float subtraction leaves a residue; zeroing it keeps an idle guard from refusing a call that fits.
            self.held_usd = self.held_usd - held_usd if self._in_flight else 0.0
            self.spent_usd += self._usd(prompt_tokens, completion_tokens) if billed_usd is None else billed_usd
            self._lock.notify_all()

    @property
    def exhausted(self) -> bool:
        return self.spent_usd >= self.max_usd


def worst_prompt_tokens(messages: list[dict]) -> int:
    """An upper bound on a prompt's tokens: measured prompts ran to 0.46 tokens a text character and 140 to 300 an
    image (Mistral Large, three 960x540 frames)."""
    chars, images = 0, 0
    for message in messages:
        content = message["content"]
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        for part in parts:
            if part.get("type") == "text":
                chars += len(part["text"])
            else:
                images += 1
    return chars // 2 + 1024 * images


def endpoint(provider: str, model: str, base_url: str | None = None, extra_body: dict | None = None) -> Endpoint:
    default_url, key_env, seed_param = PROVIDERS[provider]
    return Endpoint(
        base_url or default_url,
        model,
        key_env,
        seed_param,
        # OpenRouter bills the price of whichever provider serves the model, so ask for the billed cost.
        {"usage": {"include": True}, **(extra_body or {})} if provider == "openrouter" else extra_body or {},
        max_tokens_param=TOKEN_LIMIT_PARAMS.get(provider, "max_tokens"),
    )


def _retry_after(error: urllib.error.HTTPError) -> float | None:
    value = error.headers.get("Retry-After") if error.headers else None
    try:
        return min(float(value), MAX_RETRY_WAIT_S) if value else None
    except ValueError:
        return None


def _inline_image_part(part: dict) -> dict:
    url = part.get("image_url", {}).get("url", "") if part.get("type") == "image_url" else ""
    if not url.startswith(FILE_URL_PREFIX):
        return part
    data = base64.b64encode(Path(url.removeprefix(FILE_URL_PREFIX)).read_bytes()).decode()
    return {**part, "image_url": {**part["image_url"], "url": f"data:image/png;base64,{data}"}}


def inline_images(messages: list[dict]) -> list[dict]:
    """New message dicts with each `file:` image URL replaced by a base64 PNG data URL; str content passes unchanged."""
    return [
        {**message, "content": [_inline_image_part(part) for part in message["content"]]}
        if isinstance(message.get("content"), list)
        else message
        for message in messages
    ]


def chat(
    ep: Endpoint,
    messages: list[dict],
    *,
    temperature: float | None,
    max_tokens: int | None,
    seed: int,
    tools: list[dict] | None = None,
    retries: int = 6,
    backoff_s: float = 2.0,
) -> Completion:
    """One chat completion; 429 and 5xx answers and network errors are retried with exponential backoff.

    A temperature of None sends none, for models that accept only their default; a max_tokens of None sends no cap."""
    headers = {"Content-Type": "application/json"}
    if ep.api_key_env:
        key = os.environ.get(ep.api_key_env)
        if not key:
            raise LLMError(f"{ep.api_key_env} is not set; export it from the repo's .env before calling {ep.base_url}")
        headers["Authorization"] = f"Bearer {key}"
    body = {
        "model": ep.model,
        "messages": inline_images(messages),
        ep.seed_param: seed,
    }
    if max_tokens is not None:
        body[ep.max_tokens_param] = max_tokens
    if temperature is not None:
        body["temperature"] = temperature
    if tools:
        body["tools"] = tools
    request = urllib.request.Request(
        f"{ep.base_url.rstrip('/')}/chat/completions",
        data=json.dumps({**body, **ep.extra_body}).encode(),
        headers=headers,
    )
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=ep.timeout_s) as response:
                reply = json.loads(response.read())
            break
        except urllib.error.HTTPError as error:
            try:
                detail = error.read()[:500].decode(errors="replace")
            except OSError:
                detail = ""
            if error.code not in RETRY_STATUS or attempt == retries:
                raise LLMError(f"{ep.base_url} answered HTTP {error.code}: {detail}", error.code) from error
            wait = _retry_after(error) or backoff_s * 2**attempt
        except (OSError, http.client.HTTPException, ValueError) as error:
            # OSError covers URLError, timeouts, resets and ssl.SSLError raised while reading the body; ValueError a
            # truncated or garbled JSON body (JSONDecodeError). A retry usually cures each.
            if attempt == retries:
                raise LLMError(f"{ep.base_url} unreachable after {retries + 1} attempts: {error}") from error
            wait = backoff_s * 2**attempt
        time.sleep(min(wait, MAX_RETRY_WAIT_S))
    try:
        choice = reply["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as error:
        raise LLMError(f"{ep.base_url} sent a reply without a message: {json.dumps(reply)[:300]}") from error
    usage = reply.get("usage") or {}
    return Completion(
        text=message.get("content") or "",
        prompt_tokens=usage.get("prompt_tokens") or 0,
        completion_tokens=usage.get("completion_tokens") or 0,
        finish_reason=choice.get("finish_reason"),
        tool_calls=message.get("tool_calls") or None,
        cost_usd=usage.get("cost"),
        provider=reply.get("provider"),
        generation_id=reply.get("id"),
    )


def is_overflow(row: dict) -> bool:
    """A request the server refused for exceeding its context window: the item's own outcome, not an outage."""
    return row.get("status") == 400 and "context length" in (row.get("error") or "")


def is_transport_error(row: dict) -> bool:
    """A request that got no answer after its retries, or an answer that is not the model's (anything but overflow)."""
    return bool(row.get("error")) and not is_overflow(row)


def read_rows(out_path: Path) -> list[dict]:
    return read_jsonl(out_path) if out_path.exists() else []


def run_requests(
    requests: list[Request],
    ep: Endpoint,
    out_path: Path,
    *,
    temperature: float | None,
    max_tokens: int,
    concurrency: int,
    guard: SpendGuard,
) -> dict:
    """Answer every request not yet answered in out_path, appending one row each; returns counts by outcome.

    Rows already in out_path count against the guard, so a resumed run cannot spend the cap a second time.
    """
    earlier = read_rows(out_path)
    for row in earlier:
        guard.add(row.get("prompt_tokens") or 0, row.get("completion_tokens") or 0, row.get("cost_usd"))
    done = {row["id"] for row in earlier if row["error"] is None}
    counts: Counter = Counter(already_answered=len(done))
    lock = threading.Lock()

    def answer(request: Request) -> None:
        sent_max_tokens = None if request.fill_context else max_tokens
        held = guard.hold(request.messages, max_tokens)
        if held is None:
            with lock:
                counts["skipped_at_spend_cap"] += 1
            return
        # The temperature, token cap and seed actually sent (null when none), after the meta so a request cannot claim
        # others.
        row = {
            "id": request.row_id,
            **request.meta,
            "model": ep.model,
            "temperature": temperature,
            "max_tokens": sent_max_tokens,
            "seed": request.seed,
        }
        try:
            completion = chat(
                ep,
                request.messages,
                temperature=temperature,
                max_tokens=sent_max_tokens,
                seed=request.seed,
                tools=request.tools,
            )
        except LLMError as error:
            guard.settle(held, 0, 0)
            row |= {
                "raw": None,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "finish_reason": None,
                "tool_calls": None,
                "cost_usd": None,
                "provider": None,
                "generation_id": None,
                "error": str(error),
                "status": error.status,
            }
        else:
            guard.settle(held, completion.prompt_tokens, completion.completion_tokens, completion.cost_usd)
            row |= {
                "cost_usd": completion.cost_usd,
                "provider": completion.provider,
                "generation_id": completion.generation_id,
                "raw": completion.text,
                "prompt_tokens": completion.prompt_tokens,
                "completion_tokens": completion.completion_tokens,
                "finish_reason": completion.finish_reason,
                "tool_calls": completion.tool_calls,
                "error": None,
            }
        with lock:
            with out_path.open("a") as out:
                out.write(json.dumps(row) + "\n")
            counts["error" if row["error"] else "answered"] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(concurrency) as pool:
        list(pool.map(answer, [r for r in requests if r.row_id not in done]))
    return {**counts, "spent_usd_estimate": round(guard.spent_usd, 4)}


def request_row(request: Request) -> dict:
    row = {"id": request.row_id, "messages": request.messages, "seed": request.seed, "meta": request.meta}
    if request.tools:
        row["tools"] = request.tools
    if request.fill_context:
        row["fill_context"] = True
    return row


def write_requests(path: Path, requests: list[Request]) -> None:
    write_jsonl(path, (request_row(request) for request in requests))


def read_requests(path: Path) -> list[Request]:
    return [
        Request(r["id"], r["messages"], r["seed"], r.get("meta", {}), r.get("tools"), r.get("fill_context", False))
        for r in read_rows(path)
    ]


def add_spend_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-usd", type=float, help="spend cap; required for every provider but vllm")
    parser.add_argument("--usd-in", type=float, help="price per million prompt tokens; required beside --max-usd")
    parser.add_argument("--usd-out", type=float, help="price per million completion tokens; required beside --max-usd")


def spend_guard(args: argparse.Namespace) -> SpendGuard | None:
    """The run's guard from `add_spend_arguments`, or None, after saying why, for a paid provider without a priced cap."""
    priced = args.max_usd is not None and (args.usd_in or 0) > 0 and (args.usd_out or 0) > 0
    if args.provider != "vllm" and not priced:
        print(
            f"refusing to call {args.provider} without --max-usd and positive --usd-in and --usd-out", file=sys.stderr
        )
        return None
    return SpendGuard(args.max_usd if priced else float("inf"), args.usd_in or 0.0, args.usd_out or 0.0)


def _run(args: argparse.Namespace) -> int:
    guard = spend_guard(args)
    if guard is None:
        return 2
    ep = endpoint(args.provider, args.model, base_url=args.base_url, extra_body=json.loads(args.extra_body))
    if args.api_key_env:
        ep = replace(ep, api_key_env=args.api_key_env)
    rows_before = len(read_rows(args.out))
    start = time.perf_counter()
    counts = run_requests(
        read_requests(args.requests),
        ep,
        args.out,
        temperature=None if args.no_temperature else args.temperature,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        guard=guard,
    )
    elapsed = time.perf_counter() - start
    new_tokens = sum(row["completion_tokens"] for row in read_rows(args.out)[rows_before:])
    throughput = round(new_tokens / elapsed, 1) if elapsed > 0 else 0.0
    print(
        json.dumps(
            {**counts, "elapsed_s": round(elapsed, 1), "completion_tokens": new_tokens, "tokens_per_s": throughput}
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.llm")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="answer a requests JSONL, appending one row per request; reruns resume")
    run.add_argument("--requests", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--base-url", help="overrides the provider's URL, e.g. a Modal tunnel to vLLM")
    run.add_argument("--api-key-env", help="the variable holding the key, overriding the provider's")
    run.add_argument("--extra-body", default="{}", help="JSON merged into every request body")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--no-temperature", action="store_true", help="send no temperature")
    run.add_argument("--max-tokens", type=int, required=True)
    run.add_argument("--concurrency", type=int, default=16)
    add_spend_arguments(run)
    run.set_defaults(handler=_run)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
