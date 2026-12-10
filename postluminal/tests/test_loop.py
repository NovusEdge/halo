from dataclasses import asdict

import pytest

from postluminal import loop
from postluminal.batch import jobs_from_rows, score_job
from postluminal.llm import Endpoint, read_requests
from postluminal.loop import (
    COMPILE_ATTEMPTS,
    EXPLORE_TEMPERATURE,
    TEACHER_ADDENDA,
    ItemRun,
    endpoint_generator,
    loop_summary,
    main,
    next_requests,
    run_rounds,
)
from postluminal.prompts import first_messages
from postluminal.records import read_jsonl, write_jsonl

ITEMS = [
    {
        "id": "a",
        "source": "void mainImage(out vec4 c, in vec2 p) { c = vec4(1.0); }",
        "seed": 1,
        "uses_mouse": False,
        "constructs": ["mod"],
    },
    {
        "id": "b",
        "source": "void mainImage(out vec4 c, in vec2 p) { c = vec4(0.5); }",
        "seed": 2,
        "uses_mouse": False,
        "constructs": [],
    },
]


def _verdict(item_id, passed, failure=None):
    return {
        "item_id": item_id,
        "passed": passed,
        "compiled": passed or failure == "mismatch",
        "failure": None if passed else failure,
        "feedback": f"fb-{item_id}",
    }


def test_attempt_one_asks_every_item_with_the_system_prompt():
    requests = next_requests(ITEMS, 1, style="rulebook", origin="top", seed=4, meta={"system": "s"})
    assert [r.row_id for r in requests] == ["a", "b"]
    assert (
        requests[0].messages[0]["role"] == "system" and requests[0].seed == 4 and requests[0].meta == {"system": "s"}
    )


def test_a_retry_shows_the_last_reply_and_skips_passes_and_harness_faults():
    rows = [{"id": "a", "raw": "```glsl\nbad\n```"}, {"id": "b", "raw": "x"}]
    verdicts = [_verdict("a", False, "compile"), _verdict("b", False, "harness")]
    requests = next_requests(ITEMS, 2, style="rulebook", origin="top", last_rows=rows, last_verdicts=verdicts)
    assert [r.row_id for r in requests] == ["a"]
    assert [m["role"] for m in requests[0].messages] == ["system", "user", "assistant", "user"]
    assert "fb-a" in requests[0].messages[3]["content"]


def test_an_item_whose_reply_was_lost_starts_over():
    requests = next_requests(
        ITEMS[:1],
        2,
        style="rulebook",
        origin="top",
        last_rows=[{"id": "a", "raw": None}],
        last_verdicts=[_verdict("a", False, "no_port")],
    )
    assert [m["role"] for m in requests[0].messages] == ["system", "user"]


class Script:
    """Replies 'bad' until an item's pass attempt, then 'good'; the scorer passes 'good' only."""

    def __init__(self, pass_at):
        self.pass_at, self.asked = pass_at, []

    def generate(self, attempt, requests):
        self.asked.append((attempt, [r.row_id for r in requests]))
        return [
            {"id": r.row_id, "raw": "good" if self.pass_at[r.row_id] == attempt else "bad", "completion_tokens": 10}
            for r in requests
        ]

    @staticmethod
    def score(items, rows):
        raw = {row["id"]: row["raw"] for row in rows}
        return [_verdict(item["id"], raw[item["id"]] == "good", "mismatch") for item in items]


def test_rounds_stop_at_the_first_pass_and_after_three_attempts():
    script = Script({"a": 2, "b": 9})
    runs = run_rounds(ITEMS, generate=script.generate, score=script.score, style="rulebook", origin="top")
    assert script.asked == [(1, ["a", "b"]), (2, ["a", "b"]), (3, ["b"])]
    assert runs["a"].passed_at == 2 and runs["b"].passed_at is None and len(runs["b"].verdicts) == 3


def test_converter_ports_stand_in_for_attempt_one():
    script = Script({"a": 2, "b": 3})
    first = {"a": {"id": "a", "raw": "bad"}, "b": {"id": "b", "raw": "good"}}
    runs = run_rounds(
        ITEMS, generate=script.generate, score=script.score, style="rulebook", origin="top", first_rows=first
    )
    assert script.asked == [(2, ["a"])] and runs["b"].passed_at == 1 and runs["a"].passed_at == 2


def test_summary_counts_passes_attempts_tokens_and_constructs():
    runs = {
        "a": ItemRun(
            "a",
            ["mod"],
            [{"completion_tokens": 10}, {"completion_tokens": 30}],
            [_verdict("a", False, "compile"), _verdict("a", True)],
        ),
        "b": ItemRun("b", [], [{"completion_tokens": 20}] * 3, [_verdict("b", False, "mismatch")] * 3),
    }
    summary = loop_summary(runs)
    assert summary["pass_at_1"] == 0.0 and summary["pass_within"] == {"1": 0.0, "2": 0.5, "3": 0.5}
    assert summary["mean_attempts"] == 2.5 and summary["tokens_per_passing_port"] == 100.0
    construct = summary["by_construct"]["mod"]
    assert (construct["n"], construct["pass_at_1"], construct["pass_within"]) == (1, 0.0, 1.0)


def test_the_requests_command_writes_a_round_and_the_items_it_asks_about(tmp_path):
    write_jsonl(tmp_path / "items.jsonl", ITEMS)
    write_jsonl(tmp_path / "rows.jsonl", [{"id": "a", "raw": "x"}, {"id": "b", "raw": "y"}])
    write_jsonl(tmp_path / "v.jsonl", [_verdict("a", True), _verdict("b", False, "timeout")])
    args = [
        "requests",
        "--items",
        str(tmp_path / "items.jsonl"),
        "--attempt",
        "2",
        "--rows",
        str(tmp_path / "rows.jsonl"),
        "--verdicts",
        str(tmp_path / "v.jsonl"),
        "--out",
        str(tmp_path / "q.jsonl"),
        "--items-out",
        str(tmp_path / "asked.jsonl"),
        "--meta",
        '{"system": "teacher"}',
    ]
    assert main(args) == 0
    [request] = read_requests(tmp_path / "q.jsonl")
    assert request.row_id == "b" and request.meta == {"system": "teacher"}
    assert [item["id"] for item in read_jsonl(tmp_path / "asked.jsonl")] == ["b"]


def test_image_scores_average_the_first_compiled_attempt():
    compiled = {
        "passed": False,
        "compiled": True,
        "failure": "mismatch",
        "worst_psnr": 30.0,
        "worst_ssim": 0.8,
        "feedback": "f",
    }
    broken = {
        "passed": False,
        "compiled": False,
        "failure": "compile",
        "worst_psnr": None,
        "worst_ssim": None,
        "feedback": "f",
    }
    runs = {
        "a": ItemRun("a", ["mod"], verdicts=[compiled, compiled | {"worst_psnr": 100.0}]),
        "b": ItemRun("b", ["mod"], verdicts=[compiled | {"worst_psnr": 20.0, "worst_ssim": 0.6}]),
        "c": ItemRun("c", [], verdicts=[broken]),
    }
    summary = loop_summary(runs)
    assert (summary["compiled"], summary["mean_worst_psnr"], summary["mean_worst_ssim"]) == (2, 25.0, 0.7)
    assert summary["by_construct"]["mod"]["mean_worst_psnr"] == 25.0


def test_the_teacher_addendum_follows_the_frozen_prompt_and_is_named_in_the_meta():
    item = {"id": "a", "source": "void mainImage(out vec4 c, in vec2 p) { c = vec4(dFdy(p.y)); }", "constructs": []}
    plain = next_requests([item], 1, style="rulebook", origin="top", meta={"system": "teacher"})[0]
    hinted = next_requests(
        [item], 1, style="rulebook", origin="top", meta={"system": "teacher"}, addendum="derivative-v1"
    )[0]
    frozen = first_messages(item["source"], "rulebook", "top")
    assert plain.messages == frozen and plain.meta == {"system": "teacher"}
    assert hinted.messages[1]["content"] == frozen[1]["content"] + "\n\n" + TEACHER_ADDENDA["derivative-v1"]
    assert hinted.meta == {"system": "teacher", "teacher_addendum": "derivative-v1"}
    failed = {"item_id": "a", "passed": False, "failure": "mismatch", "feedback": "frame 0 differs"}
    retry = next_requests(
        [item],
        2,
        style="rulebook",
        origin="top",
        last_rows=[{"id": "a", "raw": "r"}],
        last_verdicts=[failed],
        addendum="derivative-v1",
    )[0]
    assert retry.messages[1] == hinted.messages[1] and retry.messages[-1]["role"] == "user"


def test_a_source_calling_a_derivative_is_reported_under_its_own_tag():
    item = {
        "id": "a",
        "source": "void mainImage(out vec4 c, in vec2 p) { c = vec4(fwidth(p.x)); }",
        "constructs": ["mod"],
    }
    runs = run_rounds(
        [item],
        generate=lambda attempt, requests: [{"id": r.row_id, "raw": "x", "completion_tokens": 1} for r in requests],
        score=lambda items, rows: [
            {"item_id": i["id"], "passed": True, "compiled": True, "failure": None, "feedback": ""} for i in items
        ],
        style="rulebook",
        origin="top",
    )
    assert runs["a"].constructs == ["mod", "derivative"]
    assert loop_summary(runs)["by_construct"]["derivative"]["pass_at_1"] == 1.0


OUTAGE = {"id": "a", "raw": None, "error": "http://x unreachable after 7 attempts", "status": None}
TOO_LONG = {
    "id": "a",
    "raw": None,
    "error": "http://x answered HTTP 400: This model's maximum context length is 16384 tokens",
    "status": 400,
}


def _verdicts_of(row, item=ITEMS[0]):
    return [score_job(None, None, job) for job in jobs_from_rows([item], [row])]


def test_a_request_with_no_usable_answer_is_a_transport_failure_and_a_context_overflow_the_items_own():
    [outage] = _verdicts_of(OUTAGE)
    [too_long] = _verdicts_of(TOO_LONG)
    [lost] = _verdicts_of({"id": "a", "raw": None, "error": None})
    assert (outage.failure, too_long.failure, lost.failure) == ("transport", "overflow", "no_port")
    assert "unreachable" in outage.error and "context length" in too_long.error


def test_a_request_that_got_no_usable_answer_is_not_asked_again_as_the_models_failure():
    asked = []

    def generate(attempt, requests):
        asked.append((attempt, [r.row_id for r in requests]))
        return [OUTAGE | {"id": r.row_id} for r in requests]

    def score(items, rows):
        return [asdict(score_job(None, None, job)) for job in jobs_from_rows(items, rows)]

    runs = run_rounds(ITEMS, generate=generate, score=score, style="rulebook", origin="top")
    assert asked == [(1, ["a", "b"])]
    assert [v["failure"] for run in runs.values() for v in run.verdicts] == ["transport", "transport"]
    summary = loop_summary(runs)
    assert summary["request_failures"] == 2 and summary["harness_or_source_failures"] == 0


def test_the_summary_lists_the_items_cut_short_by_the_token_cap_or_the_window_and_counts_timeouts():
    cut = {"completion_tokens": 4096, "finish_reason": "length"}
    runs = {
        "a": ItemRun("a", [], [cut], [_verdict("a", False, "compile")]),
        "b": ItemRun("b", [], [{"error": "x"}], [_verdict("b", False, "overflow")]),
        "c": ItemRun("c", [], [cut, {"finish_reason": "stop"}], [_verdict("c", False, "timeout")] * 2),
    }
    summary = loop_summary(runs)
    assert summary["last_attempt_cut_short"] == {
        "length": {"n": 1, "ids": ["a"]},
        "overflow": {"n": 1, "ids": ["b"]},
    }
    assert summary["timeouts"] == 2


def test_by_construct_reports_attempts_and_tokens_per_passing_port():
    runs = {
        "a": ItemRun(
            "a",
            ["mod"],
            [{"completion_tokens": 10}, {"completion_tokens": 30}],
            [_verdict("a", False, "compile"), _verdict("a", True)],
        ),
        "b": ItemRun("b", ["mod"], [{"completion_tokens": 20}], [_verdict("b", True)]),
        "c": ItemRun("c", ["mod"], [{"completion_tokens": 99}] * 3, [_verdict("c", False, "mismatch")] * 3),
    }
    construct = loop_summary(runs)["by_construct"]["mod"]
    assert construct["mean_attempts"] == round((2 + 1 + 3) / 3, 3)
    assert construct["tokens_per_passing_port"] == round((40 + 20 + 297) / 2, 1)


def test_a_verdict_file_that_misses_a_reply_is_refused_with_both_counts():
    rows = [{"id": "a", "raw": "x"}, {"id": "b", "raw": "y"}]
    with pytest.raises(ValueError, match=r"v.jsonl holds 1 verdicts for 2 replies; 1 have none, such as b"):
        next_requests(
            ITEMS,
            2,
            style="rulebook",
            origin="top",
            last_rows=rows,
            last_verdicts=[_verdict("a", False, "compile")],
            verdicts_path="v.jsonl",
        )


THREE_ITEMS = [*ITEMS, {"id": "c", "source": ITEMS[0]["source"], "seed": 3, "uses_mouse": False, "constructs": []}]


class Outcomes:
    """Replies each item's outcome for the attempt ('pass', 'mismatch' or 'compile'); past the end of an item's list
    the last outcome repeats."""

    def __init__(self, by_item):
        self.by_item, self.asked, self.seeds = by_item, [], {}

    def generate(self, attempt, requests):
        self.asked.append((attempt, [r.row_id for r in requests]))
        self.seeds[attempt] = {r.row_id: r.seed for r in requests}
        return [
            {"id": r.row_id, "raw": self.by_item[r.row_id][min(attempt, len(self.by_item[r.row_id])) - 1]}
            for r in requests
        ]

    @staticmethod
    def score(items, rows):
        raw = {row["id"]: row["raw"] for row in rows}
        return [_verdict(i["id"], raw[i["id"]] == "pass", raw[i["id"]]) for i in items]


def test_a_shader_that_has_not_compiled_after_three_attempts_goes_on_until_its_first_compile():
    outcomes = Outcomes({"a": ["compile"] * 4 + ["mismatch"], "b": ["compile"] * 3 + ["pass"], "c": ["compile"]})
    runs = run_rounds(
        THREE_ITEMS,
        generate=outcomes.generate,
        score=outcomes.score,
        style="rulebook",
        origin="top",
        attempts=COMPILE_ATTEMPTS,
    )
    assert outcomes.asked == [
        (1, ["a", "b", "c"]),
        (2, ["a", "b", "c"]),
        (3, ["a", "b", "c"]),
        (4, ["a", "b", "c"]),
        (5, ["a", "c"]),
        *[(attempt, ["c"]) for attempt in range(6, 11)],
    ]
    assert [len(runs[item_id].verdicts) for item_id in "abc"] == [5, 4, 10]
    assert runs["b"].passed_at == 4 and runs["a"].passed_at is None


def test_an_item_whose_third_attempt_compiled_gets_no_fourth():
    outcomes = Outcomes({"a": ["compile", "compile", "mismatch", "compile"]})
    runs = run_rounds(
        ITEMS[:1],
        generate=outcomes.generate,
        score=outcomes.score,
        style="rulebook",
        origin="top",
        attempts=COMPILE_ATTEMPTS,
    )
    assert [attempt for attempt, _ in outcomes.asked] == [1, 2, 3] and len(runs["a"].verdicts) == 3


@pytest.mark.parametrize(
    ("failure", "asked"),
    [
        ("compile", True),
        ("no_port", True),
        ("timeout", True),
        ("mismatch", False),
        ("harness", False),
        ("source", False),
        ("overflow", False),
        ("transport", False),
    ],
)
def test_after_attempt_three_only_a_compile_failure_is_asked_again(failure, asked):
    requests = next_requests(
        ITEMS[:1],
        4,
        style="rulebook",
        origin="top",
        last_rows=[{"id": "a", "raw": "x"}],
        last_verdicts=[_verdict("a", False, failure)],
    )
    assert bool(requests) is asked


def test_attempts_after_the_third_use_the_items_seed_plus_the_attempt_and_earlier_ones_the_runs_seed():
    rows = [{"id": "a", "raw": "x"}, {"id": "b", "raw": "y"}]
    verdicts = [_verdict("a", False, "compile"), _verdict("b", False, "compile")]
    items = [ITEMS[0], {k: v for k, v in ITEMS[1].items() if k != "seed"}]

    def seeds(attempt):
        requests = next_requests(
            items, attempt, style="rulebook", origin="top", seed=9, last_rows=rows, last_verdicts=verdicts
        )
        return [r.seed for r in requests]

    assert seeds(2) == seeds(3) == [9, 9]
    assert seeds(4) == [1 + 4, 9 + 4] and seeds(10) == [1 + 10, 9 + 10]


def test_after_attempt_three_a_reply_cut_off_at_the_cap_is_asked_again_with_the_whole_context():
    rows = [{"id": "a", "raw": "x", "finish_reason": "length"}, {"id": "b", "raw": "y", "finish_reason": "stop"}]
    verdicts = [_verdict("a", False, "compile"), _verdict("b", False, "compile")]

    def fills(attempt):
        requests = next_requests(
            ITEMS, attempt, style="rulebook", origin="top", last_rows=rows, last_verdicts=verdicts
        )
        return {r.row_id: r.fill_context for r in requests}

    assert fills(2) == fills(3) == {"a": False, "b": False}
    assert fills(4) == fills(10) == {"a": True, "b": False}


def test_the_summary_counts_attempts_cut_off_at_the_cap():
    run = ItemRun("a", [], rows=[{"finish_reason": "length"}, {"finish_reason": "stop"}, {"finish_reason": "length"}])
    run.verdicts = [_verdict("a", False, "compile")] * 3
    assert loop_summary({"a": run})["cut_off_attempts"] == 2


@pytest.mark.parametrize("temperature", [0.0, None])
def test_attempts_after_the_third_sample_at_the_exploring_temperature(monkeypatch, tmp_path, temperature):
    sent = {}

    def run_requests(requests, ep, path, *, temperature, **kwargs):
        sent[path.name] = temperature

    monkeypatch.setattr(loop, "run_requests", run_requests)
    generate = endpoint_generator(
        Endpoint("http://x/v1", "m"), tmp_path, temperature=temperature, max_tokens=8, concurrency=1
    )
    for attempt in range(1, COMPILE_ATTEMPTS + 1):
        generate(attempt, [])
    assert [sent[f"attempt{attempt}.jsonl"] for attempt in (1, 2, 3)] == [temperature] * 3
    assert EXPLORE_TEMPERATURE == 0.7
    assert {sent[f"attempt{attempt}.jsonl"] for attempt in range(4, 11)} == {0.7}


def _compile_verdict(item_id, passed, failure=None, psnr=None):
    return _verdict(item_id, passed, failure) | {"worst_psnr": psnr, "worst_ssim": 0.5 if psnr else None}


def test_the_three_attempt_summary_keeps_every_number_and_adds_the_compiled_rates():
    cut = {"completion_tokens": 7, "finish_reason": "length"}
    runs = {
        "a": ItemRun(
            "a",
            ["mod"],
            [{"completion_tokens": 10}] * 2,
            [_compile_verdict("a", False, "compile"), _compile_verdict("a", True, psnr=40.0)],
        ),
        "b": ItemRun(
            "b", ["mod"], [{"completion_tokens": 10}] * 3, [_compile_verdict("b", False, "mismatch", 20.0)] * 3
        ),
        "c": ItemRun("c", [], [{"completion_tokens": 10}] * 3, [_compile_verdict("c", False, "timeout")] * 3),
        "d": ItemRun("d", ["derivative"], [{"completion_tokens": 10}], [_compile_verdict("d", True, psnr=30.0)]),
        "e": ItemRun("e", [], [cut] * 3, [_compile_verdict("e", False, "no_port")] * 3),
    }
    published = {
        "by_construct": {
            "derivative": {
                "compiled": 1,
                "mean_attempts": 1.0,
                "mean_worst_psnr": 30.0,
                "mean_worst_ssim": 0.5,
                "n": 1,
                "pass_at_1": 1.0,
                "pass_within": 1.0,
                "tokens_per_passing_port": 10.0,
            },
            "mod": {
                "compiled": 1,
                "mean_attempts": 2.5,
                "mean_worst_psnr": 20.0,
                "mean_worst_ssim": 0.5,
                "n": 2,
                "pass_at_1": 0.0,
                "pass_within": 0.5,
                "tokens_per_passing_port": 50.0,
            },
        },
        "compiled": 2,
        "completion_tokens": 111,
        "harness_or_source_failures": 0,
        "last_attempt_cut_short": {"length": {"ids": ["e"], "n": 1}, "overflow": {"ids": [], "n": 0}},
        "mean_attempts": 2.4,
        "mean_worst_psnr": 25.0,
        "mean_worst_ssim": 0.5,
        "n": 5,
        "pass_at_1": 0.2,
        "pass_within": {"1": 0.2, "2": 0.4, "3": 0.4},
        "request_failures": 0,
        "timeouts": 3,
        "tokens_per_passing_port": 55.5,
    }
    added = {"compiled_within": {"1": 0.4, "2": 0.6, "3": 0.6}, "cut_off_attempts": 3}
    assert loop_summary(runs) == published | added


def test_the_ten_attempt_summary_counts_an_item_compiled_at_its_first_pass_or_mismatch():
    runs = {
        "x": ItemRun("x", [], verdicts=[_verdict("x", False, "compile")] * 4 + [_verdict("x", False, "mismatch")]),
        "y": ItemRun("y", [], verdicts=[_verdict("y", False, "timeout")] * 10),
        "z": ItemRun("z", [], verdicts=[_verdict("z", False, "no_port")] * 3 + [_verdict("z", True)]),
    }
    summary = loop_summary(runs, COMPILE_ATTEMPTS)
    assert list(summary["compiled_within"]) == [str(k) for k in range(1, 11)]
    third, fourth, fifth, last = (summary["compiled_within"][k] for k in ("3", "4", "5", "10"))
    assert (third, fourth, fifth, last) == (0.0, round(1 / 3, 4), round(2 / 3, 4), round(2 / 3, 4))
    assert (summary["pass_within"]["4"], summary["pass_within"]["10"]) == (round(1 / 3, 4), round(1 / 3, 4))


def test_a_run_resumes_from_prior_attempts_without_asking_them_again():
    first = Outcomes({"a": ["compile"], "b": ["mismatch"], "c": ["pass"]})
    prior = run_rounds(THREE_ITEMS, generate=first.generate, score=first.score, style="rulebook", origin="top")
    before = {item_id: list(run.verdicts) for item_id, run in prior.items()}
    later = Outcomes({"a": ["compile", "compile", "compile", "compile", "pass"], "b": ["mismatch"], "c": ["pass"]})
    runs = run_rounds(
        THREE_ITEMS,
        generate=later.generate,
        score=later.score,
        style="rulebook",
        origin="top",
        attempts=COMPILE_ATTEMPTS,
        prior=prior,
    )
    assert later.asked == [(4, ["a"]), (5, ["a"])]
    assert [len(runs[item_id].verdicts) for item_id in "abc"] == [5, 3, 1] and runs["a"].passed_at == 5
    assert all(runs[item_id].verdicts[: len(old)] == old for item_id, old in before.items())
