import io
import json
import urllib.error

import pytest

from postluminal import general
from postluminal.general import (
    SOURCES,
    TOOL_HOLDOUT_EVERY,
    answer_letter,
    arm_summary,
    arm_verdict,
    check_requests,
    ifeval_scores,
    last_number,
    main,
    pages,
    reference_calls,
    score_reply,
    train_requests,
    train_rows,
)
from postluminal.llm import Request, write_requests
from postluminal.records import write_jsonl

TOOLS = [{"type": "function", "function": {"name": "get_feed", "parameters": {"type": "object", "properties": {}}}}]
GPT_TURN = '<tool_call>\n{"name": "get_feed", "arguments": {"camera_id": "front", "quality": "1080p"}}\n</tool_call>'


def _hermes(row_idx):
    return {
        "row_idx": row_idx,
        "tools": json.dumps(TOOLS),
        "conversations": [
            {"from": "system", "value": "Hermes system"},
            {"from": "human", "value": "show the front camera"},
            {"from": "gpt", "value": GPT_TURN},
        ],
    }


def _served(arguments):
    return [{"id": "abcdefghi", "type": "function", "function": {"name": "get_feed", "arguments": arguments}}]


DATA = {
    "chat": [{"row_idx": 5, "prompt": "Write a haiku."}],
    "math_train": [{"row_idx": 0, "question": "1+1?", "answer": "so\n#### 2"}],
    "math_check": [{"row_idx": 0, "question": "2+3?", "answer": "#### 5"}],
    "knowledge_train": [{"row_idx": 3, "question": "Q?", "choices": ["a", "b", "c", "d"], "answer": 2}],
    "knowledge_check": [{"row_idx": 40, "question": "Q?", "options": list("abcdefghij"), "answer": "J"}],
    "tools": [_hermes(i) for i in range(13)],
}


def test_consecutive_offsets_share_pages_of_at_most_one_hundred():
    assert pages([5, 0, 1, 2, 7]) == [(0, 3), (5, 1), (7, 1)]
    assert pages(list(range(250))) == [(0, 100), (100, 100), (200, 50)]


def test_scorers_read_the_last_number_the_answer_letter_and_the_calls():
    assert last_number("so 3 apples, then 1,250 in total.") == 1250.0 and last_number("none") is None
    assert answer_letter("first (A)... The answer is (C).") == "C" and answer_letter("Answer is d") is None
    gold = reference_calls(_hermes(0))
    assert gold == [{"name": "get_feed", "arguments": {"camera_id": "front", "quality": "1080p"}}]
    assert score_reply("tools", gold, {"tool_calls": _served('{"quality": "1080p", "camera_id": "front"}')}) == 1.0
    assert score_reply("tools", gold, {"tool_calls": _served('{"camera_id": "back"}')}) == 0.0
    assert score_reply("math", 5.0, {"raw": "The answer is 5."}) == 1.0
    assert score_reply("knowledge", "J", {"raw": "The answer is (J)."}) == 1.0


@pytest.mark.parametrize(
    ("raw", "letter"),
    [
        ("so 62 men.\n\n### The answer is **(G)**.", "G"),
        ("The answer is **(E).**", "E"),
        ("Final Answer:\nThe answer is: (C)", "C"),
        ("The answer is __D__", "D"),
        ("The answer is (J).", "J"),
        ("The answer is Because of the tax", None),
    ],
)
def test_the_answer_letter_is_read_through_markdown_emphasis_and_a_colon(raw, letter):
    assert answer_letter(raw) == letter


def test_a_tool_argument_counts_one_and_one_point_zero_as_the_same_number():
    gold = [{"name": "evolve", "arguments": {"time": 1.0, "terms": [{"coeff": 2}], "rate": 0.5}}]
    same = '{"time": 1, "terms": [{"coeff": 2.0}], "rate": 0.5}'
    assert score_reply("tools", gold, {"tool_calls": [{"function": {"name": "evolve", "arguments": same}}]}) == 1.0
    other = '{"time": 1, "terms": [{"coeff": 2}], "rate": 0.25}'
    assert score_reply("tools", gold, {"tool_calls": [{"function": {"name": "evolve", "arguments": other}}]}) == 0.0


@pytest.mark.parametrize(
    ("raw", "gold", "kept"),
    [
        ("B", "B", True),
        ("B.", "B", True),
        ("(C) because", "C", True),
        ("Based on the text, D.", "B", False),
        ("A good question.", "A", False),
        ("Reasoning first.\n\nThe answer is **(C)**.", "C", False),
        ("the correct answer is:\n\n**C. Yes, if a reasonable person**", "C", False),
    ],
)
def test_a_knowledge_training_row_keeps_only_a_reply_that_opens_with_the_right_bare_letter(raw, gold, kept):
    request = Request("knowledge-9", [{"role": "user", "content": "q"}], 0, {"arm": "knowledge", "gold": gold})
    request.meta["dataset_source"] = "cais/mmlu:all:auxiliary_train#9"
    rows, dropped = train_rows([request], [{"id": "knowledge-9", "raw": raw, "finish_reason": "stop"}], "base-m")
    assert (len(rows), dict(dropped)) == ((1, {}) if kept else (0, {"knowledge:wrong": 1}))


def test_a_knowledge_check_reply_counts_only_its_stated_answer():
    assert score_reply("knowledge", "B", {"raw": "Reasoning.\n\nThe answer is **(B)**."}) == 1.0
    assert score_reply("knowledge", "B", {"raw": "B"}) == 0.0


def test_training_and_check_draw_disjoint_tool_rows_and_share_the_system_prompt():
    train = train_requests(DATA, "SYS")
    check = check_requests(DATA, "SYS")
    train_tools = {r.row_id for r in train if r.meta["arm"] == "tools"}
    check_tools = {r.row_id for r in check if r.meta["arm"] == "tools"}
    assert check_tools == {f"tools-{i}" for i in range(0, 13, TOOL_HOLDOUT_EVERY)} and not train_tools & check_tools
    assert all(r.messages[0] == {"role": "system", "content": "SYS"} for r in train + check)
    assert "The answer is N." in next(r for r in check if r.meta["arm"] == "math").messages[1]["content"]
    assert next(r for r in train if r.meta["arm"] == "knowledge").meta["gold"] == "C"
    assert SOURCES["knowledge_check"][0] == "TIGER-Lab/MMLU-Pro"


def test_training_tool_rows_hold_the_check_s_share_of_no_call_rows(monkeypatch):
    def no_call(row_idx):
        row = _hermes(row_idx)
        row["conversations"][2] = {"from": "gpt", "value": "No tool fits; here is the answer."}
        return row

    # The source's order: call rows first, no-call rows after, as in Hermes func_calling_singleturn.
    data = DATA | {"tools": [_hermes(i) for i in range(1200)] + [no_call(i) for i in range(1200, 1900)]}
    monkeypatch.setitem(general.TRAIN_COUNTS, "tools", 400)

    def no_call_share(requests):
        tools = [r for r in requests if r.meta["arm"] == "tools"]
        return sum(not r.meta["gold"] for r in tools) / len(tools)

    train, check = train_requests(data, "SYS"), check_requests(data, "SYS")
    assert len([r for r in train if r.meta["arm"] == "tools"]) == 400
    assert abs(no_call_share(train) - no_call_share(check)) <= 0.10


def test_a_correct_no_call_tool_reply_trains_as_plain_text():
    request = Request("tools-7", [{"role": "user", "content": "hi"}], 0, {"arm": "tools", "gold": []}, TOOLS)
    request.meta["dataset_source"] = "NousResearch/hermes-function-calling-v1:func_calling_singleturn:train#7"
    reply = {"id": "tools-7", "raw": "No tool fits.", "finish_reason": "stop", "tool_calls": None}
    rows, dropped = train_rows([request], [reply], "base-m")
    assert not dropped and rows[0]["prompt"][-1] == {"role": "assistant", "content": "No tool fits."}


def test_kept_tool_rows_keep_the_requests_share_of_no_call_rows():
    requests, replies = [], []
    for i in range(20):
        gold = [] if i % 2 else reference_calls(_hermes(i))
        request = Request(f"tools-{i}", [{"role": "user", "content": "q"}], 0, {"arm": "tools", "gold": gold}, TOOLS)
        request.meta["dataset_source"] = f"hermes#{i}"
        requests.append(request)
        right = '{"camera_id": "front", "quality": "1080p"}' if i < 8 else '{"camera_id": "back"}'
        calls = None if gold == [] else _served(right)
        replies.append({"id": f"tools-{i}", "raw": "", "finish_reason": "stop", "tool_calls": calls})
    rows, dropped = train_rows(requests, replies, "base-m")
    kept_no_call = sum("tool_calls" not in row["prompt"][-1] for row in rows)
    assert (len(rows), kept_no_call) == (8, 4) and dropped["tools:no_call_over_share"] == 6
    assert abs(kept_no_call / len(rows) - 0.5) <= 0.10


def test_train_rows_keep_finished_correct_answers_and_tool_calls_as_mappings():
    requests = [r for r in train_requests(DATA, "SYS") if r.row_id in ("math-0", "chat-5", "tools-1", "knowledge-3")]
    replies = [
        {"id": "math-0", "raw": "The answer is 3.", "finish_reason": "stop", "error": None},
        {"id": "chat-5", "raw": "Leaves fall", "finish_reason": "length", "error": None},
        {
            "id": "tools-1",
            "raw": "",
            "finish_reason": "tool_calls",
            "error": None,
            "tool_calls": _served('{"camera_id": "front", "quality": "1080p"}'),
        },
        {"id": "knowledge-3", "raw": "C", "finish_reason": "stop", "error": None},
    ]
    rows, dropped = train_rows(requests, replies, "base-m")
    assert [row["id"] for row in rows] == ["general-knowledge-3", "general-tools-1"]
    assert dropped == {"math:wrong": 1, "chat:length": 1}
    call = rows[1]["prompt"][-1]["tool_calls"][0]
    assert call["function"]["arguments"] == {"camera_id": "front", "quality": "1080p"} and rows[1]["tools"] == TOOLS


def test_ifeval_samples_give_one_score_per_document(tmp_path):
    write_jsonl(
        tmp_path / "s.jsonl",
        [{"doc_id": 0, "prompt_level_strict_acc": True}, {"doc_id": 1, "prompt_level_strict_acc": False}],
    )
    assert ifeval_scores(tmp_path / "s.jsonl") == {"instruction-0": 1.0, "instruction-1": 0.0}
    write_jsonl(tmp_path / "bad.jsonl", [{"doc_id": 0, "acc": 1}])
    with pytest.raises(ValueError, match="prompt_level_strict_acc"):
        ifeval_scores(tmp_path / "bad.jsonl")


def test_an_arm_fails_on_a_drop_over_two_points_or_a_low_interval():
    base = {f"i{k}": float(k % 2) for k in range(300)}
    same = arm_verdict(base, dict(base))
    assert same["diff"] == 0.0 and not same["failed"]
    worse = {k: (0.0 if int(k[1:]) < 30 else v) for k, v in base.items()}
    assert arm_verdict(base, worse)["failed"]


def _check_files(tmp_path, replies):
    requests = [
        Request("math-1", [{"role": "user", "content": "q"}], 0, {"arm": "math", "gold": 4.0}),
        Request("math-2", [{"role": "user", "content": "q"}], 0, {"arm": "math", "gold": 5.0}),
    ]
    write_requests(tmp_path / "q.jsonl", requests)
    write_jsonl(tmp_path / "r.jsonl", replies)
    return ["score", "--requests", str(tmp_path / "q.jsonl"), "--replies", str(tmp_path / "r.jsonl")]


def test_scoring_refuses_a_check_with_a_request_that_got_no_reply_or_failed(tmp_path, capsys):
    out = ["--out", str(tmp_path / "s.json")]
    answered = {"id": "math-1", "raw": "The answer is 4.", "error": None}
    assert main([*_check_files(tmp_path, [answered]), *out]) == 3
    assert "1 of 2 check requests have no reply or a failed request (the first: math-2)" in capsys.readouterr().err
    outage = {"id": "math-2", "raw": None, "error": "http://x unreachable", "status": None}
    assert main([*_check_files(tmp_path, [answered, outage]), *out]) == 3 and not (tmp_path / "s.json").exists()
    window = {"id": "math-2", "raw": None, "error": "HTTP 400: context length", "status": 400}
    assert main([*_check_files(tmp_path, [answered, window]), *out]) == 0
    assert json.loads((tmp_path / "s.json").read_text())["math"] == {"math-1": 1.0, "math-2": 0.0}


def test_an_arm_the_base_model_scored_zero_on_fails_with_the_reason(tmp_path, capsys):
    scores = {"tools": {f"t{i}": 0.0 for i in range(20)}}
    verdict = arm_verdict(scores["tools"], scores["tools"])
    assert verdict["failed"] and "base model scored 0" in verdict["reason"]
    (tmp_path / "scores.json").write_text(json.dumps(scores))
    scored = str(tmp_path / "scores.json")
    assert main(["verdict", "--base", scored, "--tuned", scored, "--out", str(tmp_path / "v.json")]) == 1
    assert "tools: the base model scored 0" in capsys.readouterr().err


def test_a_rate_limited_page_waits_as_long_as_retry_after_asks(monkeypatch):
    answers = iter(
        [
            urllib.error.HTTPError("u", 429, "Too Many Requests", {"Retry-After": "37"}, None),
            urllib.error.URLError("reset"),
            io.BytesIO(b'{"rows": []}'),
        ]
    )

    def urlopen(url, timeout):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    slept = []
    monkeypatch.setattr(general.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(general.time, "sleep", slept.append)
    assert general._get("u") == {"rows": []}
    assert slept == [37.0, 2]


def test_a_long_retry_after_is_capped_and_every_wait_is_printed_without_the_query(monkeypatch, capsys):
    answers = iter(
        [
            urllib.error.HTTPError("u", 429, "Too Many Requests", {"Retry-After": "5000"}, None),
            io.BytesIO(b"{}"),
        ]
    )

    def urlopen(url, timeout):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    slept = []
    monkeypatch.setattr(general.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(general.time, "sleep", slept.append)
    assert general._get("https://h/rows?offset=3&token=x") == {}
    assert slept == [300]
    assert capsys.readouterr().err == "waiting 300s after 429: https://h/rows\n"


def test_each_arm_reports_its_cap_hits_and_the_mean_over_finished_replies(tmp_path):
    requests = [
        Request(f"knowledge-{i}", [{"role": "user", "content": "q"}], 0, {"arm": "knowledge", "gold": "B"})
        for i in range(4)
    ]
    replies = [
        {"id": "knowledge-0", "raw": "The answer is (B).", "finish_reason": "stop"},
        {"id": "knowledge-1", "raw": "The answer is (C).", "finish_reason": "stop"},
        {"id": "knowledge-2", "raw": "Let me think at length", "finish_reason": "length"},
        {"id": "knowledge-3", "raw": "Still thinking", "finish_reason": "length"},
    ]
    write_requests(tmp_path / "requests.jsonl", requests)
    write_jsonl(tmp_path / "replies.jsonl", replies)
    out = tmp_path / "scores.json"
    args = ["score", "--requests", str(tmp_path / "requests.jsonl"), "--replies", str(tmp_path / "replies.jsonl")]
    assert main([*args, "--out", str(out)]) == 0
    scored = json.loads(out.read_text())
    assert scored["cut_short"] == {"knowledge": ["knowledge-2", "knowledge-3"]}
    assert arm_summary(scored["knowledge"], scored["cut_short"]["knowledge"]) == {
        "mean": 0.25,
        "n": 4,
        "cut_short": 2,
        "mean_finished": 0.5,
    }
    assert main(["verdict", "--base", str(out), "--tuned", str(out), "--out", str(tmp_path / "v.json")]) == 1
    sides = json.loads((tmp_path / "v.json").read_text())["knowledge"]["sides"]
    assert sides["base"]["cut_short"] == sides["tuned"]["cut_short"] == 2
