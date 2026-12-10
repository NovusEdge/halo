import base64
import io
import json
import ssl
import threading
import time
import urllib.error

import pytest
from fakes import FakeServer
from fakes import reply as _reply
from PIL import Image

from postluminal import llm
from postluminal.llm import (
    Completion,
    Endpoint,
    LLMError,
    Request,
    SpendGuard,
    chat,
    endpoint,
    inline_images,
    is_overflow,
    is_transport_error,
    main,
    read_requests,
    read_rows,
    run_requests,
    write_requests,
)


@pytest.fixture
def server(request):
    fake = FakeServer(getattr(request, "param", []))
    yield fake
    fake.close()


MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


@pytest.mark.parametrize("server", [[(429, {}), (503, {}), (200, _reply("port"))]], indirect=True)
def test_retries_429_and_5xx_then_returns_the_reply(server):
    completion = chat(Endpoint(server.url, "m"), MESSAGES, temperature=0.0, max_tokens=64, seed=3, backoff_s=0.01)
    assert completion.text == "port" and completion.completion_tokens == 20 and len(server.requests) == 3
    assert server.requests[0]["path"] == "/v1/chat/completions"
    assert server.requests[0]["body"] | {} == {
        "model": "m",
        "messages": MESSAGES,
        "temperature": 0.0,
        "max_tokens": 64,
        "seed": 3,
    }


@pytest.mark.parametrize("server", [[(503, {})] * 3], indirect=True)
def test_retries_run_out_and_raise(server):
    with pytest.raises(LLMError, match="503"):
        chat(Endpoint(server.url, "m"), MESSAGES, temperature=0.0, max_tokens=8, seed=0, retries=2, backoff_s=0.01)
    assert len(server.requests) == 3


@pytest.mark.parametrize("server", [[(422, {"detail": "extra_forbidden"})]], indirect=True)
def test_a_client_error_is_raised_at_once(server):
    with pytest.raises(LLMError, match="422"):
        chat(Endpoint(server.url, "m"), MESSAGES, temperature=0.0, max_tokens=8, seed=0, backoff_s=0.01)
    assert len(server.requests) == 1


def test_mistral_takes_random_seed_and_the_key_from_the_environment(server, monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "k-test")
    ep = endpoint("mistral", "ministral-x", base_url=server.url, extra_body={"safe_prompt": False})
    chat(ep, MESSAGES, temperature=0.0, max_tokens=8, seed=7, backoff_s=0.01)
    body = server.requests[0]["body"]
    assert body["random_seed"] == 7 and "seed" not in body and body["safe_prompt"] is False
    assert server.requests[0]["auth"] == "Bearer k-test"


def test_a_missing_key_is_named(monkeypatch):
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    with pytest.raises(LLMError, match="NEBIUS_API_KEY"):
        chat(endpoint("nebius", "m"), MESSAGES, temperature=0.0, max_tokens=8, seed=0)


@pytest.mark.parametrize("server", [[(200, '{"choices": [{"mess'), (200, _reply("whole"))]], indirect=True)
def test_a_truncated_body_is_retried(server):
    completion = chat(Endpoint(server.url, "m"), MESSAGES, temperature=0.0, max_tokens=8, seed=0, backoff_s=0.01)
    assert completion.text == "whole" and len(server.requests) == 2


@pytest.mark.parametrize("server", [[(400, {"error": "bad"})]], indirect=True)
def test_run_requests_records_errors_and_resumes_only_unanswered_rows(server, tmp_path):
    out = tmp_path / "rows.jsonl"
    requests = [Request(f"r{i}", MESSAGES, seed=i, meta={"system": "x"}) for i in range(3)]
    guard = SpendGuard(max_usd=1.0, usd_per_mtok_in=1.0, usd_per_mtok_out=1.0)
    first = run_requests(
        requests, Endpoint(server.url, "m"), out, temperature=0.0, max_tokens=8, concurrency=1, guard=guard
    )
    assert first["answered"] == 2 and first["error"] == 1
    second = run_requests(
        requests, Endpoint(server.url, "m"), out, temperature=0.0, max_tokens=8, concurrency=2, guard=guard
    )
    assert second["already_answered"] == 2 and second["answered"] == 1
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 4 and all(row["system"] == "x" for row in rows)


def test_eight_calls_in_flight_at_once_cannot_pass_the_spend_cap(monkeypatch, tmp_path):
    def slow_chat(*args, **kwargs):
        time.sleep(0.2)
        return Completion("x", 0, 20, "stop")

    monkeypatch.setattr(llm, "chat", slow_chat)
    guard = SpendGuard(max_usd=0.00005, usd_per_mtok_in=0.0, usd_per_mtok_out=1.0)
    requests = [Request(f"r{i}", MESSAGES, seed=i) for i in range(8)]
    counts = run_requests(
        requests, Endpoint("http://unused", "m"), tmp_path / "o.jsonl", temperature=0.0, max_tokens=20,
        concurrency=8, guard=guard,
    )  # fmt: skip
    assert counts["answered"] == 2 and counts["skipped_at_spend_cap"] == 6
    assert guard.spent_usd <= guard.max_usd


def test_a_guard_with_nothing_in_flight_holds_nothing_even_after_float_rounding():
    guard = SpendGuard(max_usd=10.0, usd_per_mtok_in=0.0, usd_per_mtok_out=1e5)
    first, second = guard.hold([], 1), guard.hold([], 2)  # worst cases 0.1 and 0.2 USD
    assert first is not None and second is not None
    guard.settle(first, 0, 0)
    guard.settle(second, 0, 0)
    guard.max_usd = 0.1
    results = []
    thread = threading.Thread(target=lambda: results.append(guard.hold([], 1)), daemon=True)
    thread.start()
    thread.join(timeout=2)
    assert results == [0.1]


def test_a_call_that_does_not_fit_beside_those_in_flight_waits_for_them_instead_of_being_skipped(
    monkeypatch, tmp_path
):
    def cheap_chat(*args, **kwargs):
        time.sleep(0.1)
        return Completion("x", 0, 5, "stop")

    monkeypatch.setattr(llm, "chat", cheap_chat)
    guard = SpendGuard(max_usd=0.00005, usd_per_mtok_in=0.0, usd_per_mtok_out=1.0)
    requests = [Request(f"r{i}", MESSAGES, seed=i) for i in range(8)]
    counts = run_requests(
        requests, Endpoint("http://unused", "m"), tmp_path / "o.jsonl", temperature=0.0, max_tokens=20,
        concurrency=8, guard=guard,
    )  # fmt: skip
    assert counts["answered"] == 7 and counts["skipped_at_spend_cap"] == 1
    assert guard.spent_usd <= guard.max_usd


def test_run_requests_stops_at_the_spend_cap(server, tmp_path):
    guard = SpendGuard(max_usd=0.00003, usd_per_mtok_in=1.0, usd_per_mtok_out=1.0)
    requests = [Request(f"r{i}", MESSAGES, seed=i) for i in range(5)]
    counts = run_requests(
        requests,
        Endpoint(server.url, "m"),
        tmp_path / "o.jsonl",
        temperature=0.0,
        max_tokens=8,
        concurrency=1,
        guard=guard,
    )
    assert counts["answered"] == 1 and counts["skipped_at_spend_cap"] == 4
    fresh_guard = SpendGuard(max_usd=0.00003, usd_per_mtok_in=1.0, usd_per_mtok_out=1.0)
    again = run_requests(
        requests,
        Endpoint(server.url, "m"),
        tmp_path / "o.jsonl",
        temperature=0.0,
        max_tokens=8,
        concurrency=1,
        guard=fresh_guard,
    )
    assert again.get("answered", 0) == 0 and again["skipped_at_spend_cap"] == 4


@pytest.mark.parametrize("server", [[(200, {"object": "error", "message": "overloaded"})]], indirect=True)
def test_a_reply_without_choices_is_an_llm_error(server):
    with pytest.raises(LLMError, match="without a message"):
        chat(Endpoint(server.url, "m"), MESSAGES, temperature=0.0, max_tokens=8, seed=0, backoff_s=0.01)


TOOLS = [{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}]
CALL = {"id": "call0abcd", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}


def _tool_reply():
    return {
        "choices": [{"message": {"content": None, "tool_calls": [CALL]}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7},
    }


def test_openai_takes_max_completion_tokens_and_may_omit_temperature(server, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k-test")
    chat(endpoint("openai", "gpt-x", base_url=server.url), MESSAGES, temperature=None, max_tokens=99, seed=1)
    body = server.requests[0]["body"]
    assert body["max_completion_tokens"] == 99 and "max_tokens" not in body and "temperature" not in body


@pytest.mark.parametrize("server", [[(200, _tool_reply())]], indirect=True)
def test_tools_go_out_and_tool_calls_come_back_into_the_row(server, tmp_path):
    out = tmp_path / "rows.jsonl"
    guard = SpendGuard(max_usd=1.0, usd_per_mtok_in=0.0, usd_per_mtok_out=0.0)
    request = Request("t0", MESSAGES, seed=0, tools=TOOLS)
    run_requests([request], Endpoint(server.url, "m"), out, temperature=0.0, max_tokens=8, concurrency=1, guard=guard)
    assert server.requests[0]["body"]["tools"] == TOOLS
    row = json.loads(out.read_text())
    assert row["raw"] == "" and row["tool_calls"] == [CALL] and row["finish_reason"] == "tool_calls"


def test_requests_survive_a_round_trip_through_jsonl(tmp_path):
    requests = [Request("a", MESSAGES, seed=3, meta={"k": 1}), Request("b", MESSAGES, seed=4, tools=TOOLS)]
    write_requests(tmp_path / "r.jsonl", requests)
    assert read_requests(tmp_path / "r.jsonl") == requests


def test_the_command_refuses_a_paid_provider_without_a_cap(tmp_path, capsys):
    write_requests(tmp_path / "r.jsonl", [Request("a", MESSAGES, seed=0)])
    argv = ["run", "--requests", str(tmp_path / "r.jsonl"), "--out", str(tmp_path / "o.jsonl")]
    paid = [*argv, "--provider", "nebius", "--model", "m", "--max-tokens", "8"]
    assert main(paid) == 2
    assert main([*paid, "--max-usd", "40"]) == 2
    assert main([*paid, "--max-usd", "40", "--usd-in", "0.5", "--usd-out", "0"]) == 2
    assert "--usd-out" in capsys.readouterr().err and not (tmp_path / "o.jsonl").exists()


def test_the_command_reports_throughput(server, tmp_path, capsys):
    write_requests(tmp_path / "r.jsonl", [Request(f"r{i}", MESSAGES, seed=i) for i in range(3)])
    argv = ["run", "--requests", str(tmp_path / "r.jsonl"), "--out", str(tmp_path / "o.jsonl"), "--provider", "vllm"]
    assert main([*argv, "--base-url", server.url, "--model", "m", "--max-tokens", "8"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["answered"] == 3 and report["completion_tokens"] == 60 and report["tokens_per_s"] > 0


def test_an_ssl_error_while_reading_the_body_is_a_row_error_not_a_crash(monkeypatch, tmp_path):
    def broken(*args, **kwargs):
        raise ssl.SSLError("bad record mac")

    monkeypatch.setattr("postluminal.llm.urllib.request.urlopen", broken)
    monkeypatch.setattr("postluminal.llm.time.sleep", lambda seconds: None)
    counts = run_requests(
        [Request("r1", MESSAGES, 0)],
        Endpoint("http://x/v1", "m"),
        tmp_path / "out.jsonl",
        temperature=0.0,
        max_tokens=8,
        concurrency=1,
        guard=SpendGuard(float("inf"), 0.0, 0.0),
    )
    assert counts["error"] == 1 and "bad record mac" in read_rows(tmp_path / "out.jsonl")[0]["error"]


@pytest.mark.parametrize(
    "server",
    [
        [
            (
                200,
                {
                    "choices": [{"message": {"content": "p"}}],
                    "usage": {"prompt_tokens": None, "completion_tokens": None},
                },
            )
        ]
    ],
    indirect=True,
)
def test_null_token_counts_are_zero(server):
    completion = chat(Endpoint(server.url, "m"), MESSAGES, temperature=0.0, max_tokens=8, seed=0)
    assert (completion.prompt_tokens, completion.completion_tokens) == (0, 0)


def test_error_rows_carry_the_http_status_and_an_overflow_is_told_from_an_outage(monkeypatch, tmp_path):
    window = {"error": {"message": "This model's maximum context length is 16384 tokens. Reduce the prompt."}}
    fake = FakeServer([(400, window), *[(503, {})] * 7])
    monkeypatch.setattr("postluminal.llm.time.sleep", lambda seconds: None)
    try:
        run_requests(
            [Request("long", MESSAGES, 0), Request("down", MESSAGES, 0)],
            Endpoint(fake.url, "m"),
            tmp_path / "out.jsonl",
            temperature=0.0,
            max_tokens=8,
            concurrency=1,
            guard=SpendGuard(float("inf"), 0.0, 0.0),
        )
    finally:
        fake.close()
    long, down = read_rows(tmp_path / "out.jsonl")
    assert (long["status"], down["status"]) == (400, 503)
    assert is_overflow(long) and not is_transport_error(long)
    assert is_transport_error(down) and not is_overflow(down)
    assert not is_transport_error({"error": None}) and not is_overflow({"status": 400, "error": "HTTP 400: bad json"})


def test_an_http_error_whose_body_cannot_be_read_still_raises_llm_error(monkeypatch):
    def refuse(*args, **kwargs):
        error = urllib.error.HTTPError("http://x", 400, "bad", {}, io.BytesIO())
        error.read = lambda *a: (_ for _ in ()).throw(OSError("connection reset"))
        raise error

    monkeypatch.setattr("postluminal.llm.urllib.request.urlopen", refuse)
    with pytest.raises(LLMError, match="HTTP 400") as caught:
        chat(Endpoint("http://x/v1", "m"), MESSAGES, temperature=0.0, max_tokens=8, seed=0, retries=0)
    assert caught.value.status == 400


@pytest.mark.parametrize("sent", [0.7, None])
def test_a_reply_row_records_the_temperature_that_was_sent(server, tmp_path, sent):
    run_requests(
        [Request("r1", MESSAGES, 0, {"temperature": 99})],
        Endpoint(server.url, "m"),
        tmp_path / "out.jsonl",
        temperature=sent,
        max_tokens=8,
        concurrency=1,
        guard=SpendGuard(float("inf"), 0.0, 0.0),
    )
    assert read_rows(tmp_path / "out.jsonl")[0]["temperature"] == sent
    assert ("temperature" in server.requests[0]["body"]) == (sent is not None)


def test_a_reply_row_records_the_seed_that_was_sent(server, tmp_path):
    run_requests(
        [Request("r1", MESSAGES, 14, {"seed": 99})],
        Endpoint(server.url, "m"),
        tmp_path / "out.jsonl",
        temperature=0.0,
        max_tokens=8,
        concurrency=1,
        guard=SpendGuard(float("inf"), 0.0, 0.0),
    )
    assert read_rows(tmp_path / "out.jsonl")[0]["seed"] == server.requests[0]["body"]["seed"] == 14


def test_a_request_that_fills_the_context_sends_no_token_cap_and_its_row_says_so(server, tmp_path):
    run_requests(
        [Request("r1", MESSAGES, 0, {"max_tokens": 99}, fill_context=True), Request("r2", MESSAGES, 0)],
        Endpoint(server.url, "m"),
        tmp_path / "out.jsonl",
        temperature=0.0,
        max_tokens=8,
        concurrency=1,
        guard=SpendGuard(float("inf"), 0.0, 0.0),
    )
    rows = {row["id"]: row for row in read_rows(tmp_path / "out.jsonl")}
    assert rows["r1"]["max_tokens"] is None and rows["r2"]["max_tokens"] == 8
    assert [("max_tokens" in request["body"]) for request in server.requests] == [False, True]


def test_fill_context_survives_a_round_trip_through_jsonl(tmp_path):
    write_requests(tmp_path / "r.jsonl", [Request("a", MESSAGES, 3, fill_context=True), Request("b", MESSAGES, 3)])
    assert [r.fill_context for r in read_requests(tmp_path / "r.jsonl")] == [True, False]


def test_file_images_are_sent_as_data_urls(tmp_path):
    png = tmp_path / "f.png"
    Image.new("RGB", (2, 2)).save(png)
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "x"}, {"type": "image_url", "image_url": {"url": f"file:{png}"}}],
        }
    ]
    server = FakeServer([(200, _reply("ok"))])
    try:
        chat(Endpoint(server.url, "m"), messages, temperature=0.0, max_tokens=8, seed=0)
    finally:
        server.close()
    sent = server.requests[0]["body"]["messages"][0]["content"][1]["image_url"]["url"]
    assert sent == "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode()
    assert messages[0]["content"][1]["image_url"]["url"] == f"file:{png}"


def test_string_content_and_other_parts_are_sent_unchanged():
    web_image = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": [{"type": "text", "text": "x"}, web_image]},
    ]
    assert inline_images(messages) == messages
    server = FakeServer([(200, _reply("ok"))])
    try:
        chat(Endpoint(server.url, "m"), MESSAGES, temperature=0.0, max_tokens=8, seed=0)
    finally:
        server.close()
    assert server.requests[0]["body"]["messages"] == MESSAGES


def _billed_reply(cost):
    return {**_reply("ok", prompt=1000, completion=1000), "id": "gen-1", "provider": "Parasail"} | {
        "usage": {"prompt_tokens": 1000, "completion_tokens": 1000, "cost": cost}
    }


@pytest.mark.parametrize("server", [[(200, _billed_reply(0.05))]], indirect=True)
def test_the_guard_counts_the_billed_cost_not_the_token_estimate(server, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    guard = SpendGuard(max_usd=1.0, usd_per_mtok_in=1.0, usd_per_mtok_out=1.0)
    ep = endpoint("openrouter", "m", base_url=server.url)
    out = tmp_path / "o.jsonl"
    run_requests([Request("r", MESSAGES, seed=1)], ep, out, temperature=0.0, max_tokens=8, concurrency=1, guard=guard)
    assert guard.spent_usd == pytest.approx(0.05)
    row = read_rows(out)[0]
    assert (row["cost_usd"], row["provider"], row["generation_id"]) == (0.05, "Parasail", "gen-1")


def test_the_guard_estimates_when_the_reply_carries_no_cost(server, tmp_path):
    guard = SpendGuard(max_usd=1.0, usd_per_mtok_in=1.0, usd_per_mtok_out=1.0)
    out = tmp_path / "o.jsonl"
    run_requests(
        [Request("r", MESSAGES, seed=1)], Endpoint(server.url, "m"), out, temperature=0.0, max_tokens=8,
        concurrency=1, guard=guard,
    )  # fmt: skip
    assert guard.spent_usd == pytest.approx(30e-6)
    row = read_rows(out)[0]
    assert (row["cost_usd"], row["provider"], row["generation_id"]) == (None, None, None)


def test_only_openrouter_asks_for_usage_accounting(server):
    for provider, expected in (("openrouter", {"include": True}), ("mistral", None)):
        server.requests.clear()
        ep = endpoint(provider, "m", base_url=server.url)
        key = llm.PROVIDERS[provider][1]
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv(key, "k")
            chat(ep, MESSAGES, temperature=0.0, max_tokens=8, seed=1)
        assert server.requests[0]["body"].get("usage") == expected
    custom = endpoint("openrouter", "m", base_url=server.url, extra_body={"usage": {"include": False}})
    assert custom.extra_body["usage"] == {"include": False}


def test_a_resumed_run_counts_an_earlier_rows_billed_cost(server, tmp_path):
    out = tmp_path / "o.jsonl"
    rows = [
        {"id": "a", "error": None, "prompt_tokens": 10, "completion_tokens": 10, "cost_usd": 0.5},
        {"id": "b", "error": None, "prompt_tokens": 10, "completion_tokens": 10},
    ]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    guard = SpendGuard(max_usd=1.0, usd_per_mtok_in=1.0, usd_per_mtok_out=1.0)
    run_requests([], Endpoint(server.url, "m"), out, temperature=0.0, max_tokens=8, concurrency=1, guard=guard)
    assert guard.spent_usd == pytest.approx(0.5 + 20e-6)
