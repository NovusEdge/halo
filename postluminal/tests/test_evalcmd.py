import hashlib
import json
import os
from dataclasses import asdict

import pytest
from fakes import FakeServer, reply

from postluminal import evalcmd
from postluminal.batch import jobs_from_rows, score_job
from postluminal.evalcmd import (
    RequestsFailed,
    ServerMismatch,
    compare_runs,
    environment,
    evaluate_set,
    fresh_pooled,
    prompt_mismatches,
    verify_server,
)
from postluminal.llm import endpoint, read_rows
from postluminal.records import read_jsonl, write_jsonl
from postluminal.reference import verify_host

SOURCE = "void mainImage(out vec4 fragColor, in vec2 fragCoord) {\n    fragColor = vec4(0.25, 0.5, 0.75, 1.0);\n}\n"
ITEMS = [
    {"id": f"eval-{i}", "source": SOURCE, "seed": i, "uses_mouse": False, "constructs": ["mod"] if i else []}
    for i in range(3)
]


def _generator_for(pass_at):
    def generator_for(directory):
        def generate(attempt, requests):
            return [
                {"id": r.row_id, "raw": "PASS" if pass_at.get(r.row_id) == attempt else "fail", "completion_tokens": 5}
                for r in requests
            ]

        return generate

    return generator_for


def _score(items, rows):
    raw = {row["id"]: row["raw"] for row in rows}
    return [
        {
            "item_id": i["id"],
            "passed": raw[i["id"]] == "PASS",
            "compiled": True,
            "failure": None if raw[i["id"]] == "PASS" else "mismatch",
            "feedback": "frame 0: off",
        }
        for i in items
    ]


def test_a_set_reports_the_model_alone_the_converter_and_its_repairs(tmp_path):
    summary = evaluate_set(
        ITEMS,
        tmp_path,
        generator_for=_generator_for({"eval-0": 1, "eval-1": 3}),
        score=_score,
        origin="top",
        style="rulebook",
        attempts=3,
        seed=1,
    )
    assert summary["n"] == 3 and summary["converter"]["pass_at_1"] == 0.0
    assert summary["model"]["pass_at_1"] == round(1 / 3, 4) and summary["model"]["pass_within"]["3"] == round(2 / 3, 4)
    assert summary["model_on_converter_failures"]["n"] == 3
    assert summary["converter_then_model"]["pass_within"]["3"] == round(1 / 3, 4)
    runs = read_jsonl(tmp_path / "model" / "runs.jsonl")
    assert [r["passed_at"] for r in runs] == [1, 3, None] and (tmp_path / "items.jsonl").exists()


def _write_run(out, label, passed_at, converter_passed_at):
    (out / label / "model").mkdir(parents=True, exist_ok=True)
    (out / label / "converter_then_model").mkdir(parents=True, exist_ok=True)
    write_jsonl(
        out / label / "model" / "runs.jsonl",
        [{"item_id": f"{label}-{i}", "passed_at": p} for i, p in enumerate(passed_at)],
    )
    write_jsonl(
        out / label / "converter_then_model" / "runs.jsonl",
        [{"item_id": f"{label}-{i}", "passed_at": p} for i, p in enumerate(converter_passed_at)],
    )


def test_compare_pairs_items_by_id_and_pools_the_fresh_sets(tmp_path):
    base, tuned = tmp_path / "base", tmp_path / "tuned"
    for out, results in ((base, [None, None, 2, 1]), (tuned, [1, 1, 1, 1])):
        for label in ("fresh-s1", "fresh-s2", "set3"):
            _write_run(out, label, results, [1, None, None, 1])
        (out / "summary.json").write_text(json.dumps({"sets": {"fresh-s1": {}, "fresh-s2": {}, "set3": {}}}))
    report = compare_runs([base], [tuned])
    assert set(report) == {"fresh-s1", "fresh-s2", "set3", "fresh"}
    assert report["fresh"]["pass_at_1"]["n"] == 8 and report["fresh"]["pass_at_1"]["diff"] == 0.75
    assert report["set3"]["pass_at_1_on_converter_failures"]["n"] == 2
    assert report["set3"]["pass_within_3"]["diff"] == 0.5


def test_an_item_that_ended_on_a_harness_fault_in_either_run_is_left_out(tmp_path):
    base, tuned = tmp_path / "base", tmp_path / "tuned"
    _write_run(base, "set3", [None, 1], [None, None])
    _write_run(tuned, "set3", [1, 1], [None, None])
    faulted = {"item_id": "set3-0", "passed_at": None, "verdicts": [{"failure": "harness"}]}
    write_jsonl(base / "set3" / "model" / "runs.jsonl", [faulted, {"item_id": "set3-1", "passed_at": 1}])
    for out in (base, tuned):
        (out / "summary.json").write_text(json.dumps({"sets": {"set3": {}}}))
    report = compare_runs([base], [tuned])
    assert report["set3"]["pass_at_1"]["n"] == 1 and report["set3"]["pass_at_1"]["diff"] == 0.0


def test_compare_refuses_runs_whose_servers_tokenized_the_same_prompts_differently(tmp_path):
    base, tuned = tmp_path / "base", tmp_path / "tuned"
    for out, tokens in ((base, 812), (tuned, 790)):
        _write_run(out, "set3", [1, None], [None, None])
        write_jsonl(
            out / "set3" / "model" / "runs.jsonl",
            [{"item_id": f"set3-{i}", "passed_at": 1, "first_prompt_tokens": tokens} for i in range(2)],
        )
        (out / "summary.json").write_text(json.dumps({"sets": {"set3": {}}}))
    with pytest.raises(ServerMismatch, match="2 first prompts"):
        compare_runs([base], [tuned])


def test_fresh_sets_pool_by_size_and_frozen_sets_stay_out():
    sets = {
        "fresh-s1": {"model": {"n": 100, "pass_at_1": 0.5, "pass_within": {"3": 0.6}}},
        "fresh-s2": {"model": {"n": 300, "pass_at_1": 0.1, "pass_within": {"3": 0.2}}},
        "set3": {"model": {"n": 20, "pass_at_1": 1.0, "pass_within": {"3": 1.0}}},
    }
    assert fresh_pooled(sets, 3) == {"n": 400, "pass_at_1": 0.2, "pass_within_3": 0.3}
    assert fresh_pooled({"set3": sets["set3"]}, 3) is None


@pytest.fixture
def variant_dir(tmp_path, monkeypatch):
    (tmp_path / "chosen.txt").write_text("v\n")
    (tmp_path / "v").mkdir()
    (tmp_path / "v" / "vllm.args").write_text("--max-model-len 16384\n--tokenizer-mode hf\n")
    monkeypatch.setattr(evalcmd, "CONFIGS_DIR", tmp_path)


def _models(model_id, window):
    return {
        "/v1/models": (200, {"data": [{"id": model_id, "max_model_len": window}]}),
        "/version": (200, {"version": "0.32.0"}),
    }


@pytest.mark.parametrize(
    ("served", "window", "prompt_tokens", "refusal"),
    [
        ("org/m", 16384, 57, None),
        ("other", 16384, 57, "does not serve org/m"),
        ("org/m", 8192, 57, "max_model_len is 8192"),
        ("org/m", 16384, 61, "canary prompt is 61 tokens"),
    ],
)
def test_the_server_check_refuses_a_server_set_up_differently(variant_dir, served, window, prompt_tokens, refusal):
    server = FakeServer([(200, reply("x", prompt=prompt_tokens))], get=_models(served, window))
    try:
        ep = endpoint("vllm", "org/m", base_url=server.url)
        if refusal is None:
            assert verify_server(ep, "top", 57) == {
                "vllm_version": "0.32.0",
                "max_model_len": 16384,
                "canary_prompt_tokens": 57,
            }
        else:
            with pytest.raises(ServerMismatch, match=refusal) as caught:
                verify_server(ep, "top", 57)
            fix = "--entrypoint vllm public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 serve org/m --max-model-len"
            assert fix in str(caught.value) and str(caught.value).endswith("--tokenizer-mode hf")
    finally:
        server.close()


def test_one_side_may_be_split_over_run_directories_but_a_set_appears_once(tmp_path):
    base, tuned = tmp_path / "base", tmp_path / "tuned"
    for seed in (1, 2):
        out = base / f"s{seed}"
        _write_run(out, f"fresh-s{seed}", [None, 1], [None, None])
        (out / "summary.json").write_text(json.dumps({"sets": {f"fresh-s{seed}": {}}}))
    for label in ("fresh-s1", "fresh-s2"):
        _write_run(tuned, label, [1, 1], [None, None])
    (tuned / "summary.json").write_text(json.dumps({"sets": {"fresh-s1": {}, "fresh-s2": {}}}))
    report = compare_runs([base / "s1", base / "s2"], [tuned])
    assert report["fresh"]["pass_at_1"]["n"] == 4 and report["fresh"]["pass_at_1"]["diff"] == 0.5
    with pytest.raises(ValueError, match="fresh-s1 is in both"):
        compare_runs([base / "s1", base / "s1"], [tuned])


def _scored_like_the_harness(items, rows):
    """The renderer scorer without renderers: a port that reads PASS passes, and a request without a port is judged as
    batch.score_job judges it."""
    verdicts = []
    for job in jobs_from_rows(items, rows):
        if job.port is None:
            verdicts.append(asdict(score_job(None, None, job)))
        else:
            passed = job.port.strip() == "PASS"
            verdicts.append(
                {
                    "item_id": job.item_id,
                    "passed": passed,
                    "compiled": True,
                    "failure": None if passed else "mismatch",
                    "feedback": "off",
                }
            )
    return verdicts


def _rows_of(*answers):
    """A generator that answers each request with the next of `answers`: a row, or a callable of the request."""

    def generator_for(directory):
        def generate(attempt, requests):
            return [{"id": r.row_id} | (a(r) if callable(a) else a) for r, a in zip(requests, answers, strict=True)]

        return generate

    return generator_for


OUTAGE = {"raw": None, "error": "http://x unreachable after 7 attempts: timed out", "status": None, "prompt_tokens": 0}
OVERFLOW = {
    "raw": None,
    "error": "http://x answered HTTP 400: This model's maximum context length is 16384 tokens",
    "status": 400,
    "prompt_tokens": 0,
}
PASSED = {"raw": "PASS", "error": None, "prompt_tokens": 40, "completion_tokens": 5, "finish_reason": "stop"}


def _evaluate(tmp_path, generator_for):
    return evaluate_set(
        ITEMS,
        tmp_path,
        generator_for=generator_for,
        score=_scored_like_the_harness,
        origin="top",
        style="rulebook",
        attempts=3,
        seed=1,
    )


def test_a_set_whose_requests_went_unanswered_is_refused_not_scored_as_the_models_failure(tmp_path):
    with pytest.raises(RequestsFailed, match=r"6 item runs .*first: eval-0: .*unreachable.*rerun into the same --out"):
        _evaluate(tmp_path, _rows_of(OUTAGE, OUTAGE, OUTAGE))
    assert not (tmp_path / "model" / "runs.jsonl").exists()


def test_a_request_over_the_context_window_is_that_attempts_failure_with_no_prompt_count_to_compare(tmp_path):
    summary = _evaluate(tmp_path, _rows_of(OVERFLOW, PASSED, PASSED))
    assert summary["model"]["last_attempt_cut_short"]["overflow"] == {"n": 1, "ids": ["eval-0"]}
    base = {row["item_id"]: row for row in read_jsonl(tmp_path / "model" / "runs.jsonl")}
    assert base["eval-0"]["verdicts"][-1]["failure"] == "overflow" and base["eval-0"]["first_prompt_tokens"] is None
    _evaluate(tmp_path / "tuned", _rows_of(PASSED, PASSED | {"prompt_tokens": 41}, PASSED))
    tuned = {row["item_id"]: row for row in read_jsonl(tmp_path / "tuned" / "model" / "runs.jsonl")}
    assert prompt_mismatches(base, tuned) == ["eval-1: 40 vs 41"]


@pytest.fixture
def eval_run(tmp_path, monkeypatch):
    """`evalcmd.main(["run", ...])` against a fake server, with the renderers replaced by `_scored_like_the_harness`."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "chosen.txt").write_text("v\n")
    (tmp_path / "configs" / "v").mkdir()
    (tmp_path / "configs" / "v" / "vllm.args").write_text("--max-model-len 16384\n")
    (tmp_path / "configs" / "v" / "variant.json").write_text(json.dumps({"canary_prompt_tokens": 57}))
    monkeypatch.setattr(evalcmd, "CONFIGS_DIR", tmp_path / "configs")
    monkeypatch.setattr(evalcmd, "frozen_items", lambda name: ITEMS)
    monkeypatch.setattr(evalcmd, "renderer_names", lambda *a: {"reference": "llvmpipe", "godot": "llvmpipe"})
    monkeypatch.setattr(evalcmd, "renderer_scorer", lambda **k: _scored_like_the_harness)
    monkeypatch.setattr("postluminal.llm.time.sleep", lambda seconds: None)
    monkeypatch.setenv("POSTLUMINAL_SETUP_RECORD", str(tmp_path / "no-such-record.json"))
    servers = []

    def run(script, *extra):
        server = FakeServer(script, get=_models("org/m", 16384))
        servers.append(server)
        out = tmp_path / "out"
        argv = ["run", "--base-url", server.url, "--model", "org/m", "--fresh", "0", "--sets", "set3"]
        code = evalcmd.main([*argv, "--concurrency", "1", "--out", str(out), "--cache", str(tmp_path / "c"), *extra])
        return code, out

    yield run
    for server in servers:
        server.close()


CANARY = (200, reply("x", prompt=57))
ANSWER = (200, reply("PASS", prompt=57))
WINDOW = (400, {"error": {"message": "This model's maximum context length is 16384 tokens."}})


def test_a_server_that_stops_after_the_canary_ends_the_run_with_exit_3_and_no_summary(eval_run, capsys):
    code, out = eval_run([CANARY, *[(503, {})] * 300])
    assert code == 3 and not (out / "summary.json").exists()
    error = capsys.readouterr().err
    assert "no usable answer" in error and "HTTP 503" in error and "rerun into the same --out to resume" in error


def test_a_rerun_into_the_same_out_asks_only_what_is_left(eval_run, capsys):
    assert eval_run([CANARY, ANSWER, *[(503, {})] * 300])[0] == 3
    code, out = eval_run([CANARY, *[ANSWER] * 60])
    assert code == 0 and (out / "summary.json").exists()


def test_the_summary_records_what_a_comparison_must_hold_equal_and_the_items_cut_short(eval_run):
    code, out = eval_run([CANARY, WINDOW, *[ANSWER] * 60], "--max-tokens", "512", "--timeout", "7")
    summary = json.loads((out / "summary.json").read_text())
    assert code == 0 and (summary["max_tokens"], summary["timeout"], summary["extra_body"]) == (512, 7.0, {})
    assert summary["sets"]["set3"]["model"]["last_attempt_cut_short"]["overflow"] == {"n": 1, "ids": ["eval-0"]}


def test_a_renderer_the_run_may_not_use_ends_it_with_exit_3_and_the_fix(eval_run, monkeypatch, capsys):
    def refuse(*args):
        raise RuntimeError("reference GL renderer is 'NVIDIA', not Mesa llvmpipe")

    monkeypatch.setattr(evalcmd, "renderer_names", refuse)
    code, _ = eval_run([CANARY])
    error = capsys.readouterr().err
    assert code == 3 and "not Mesa llvmpipe" in error and "LIBGL_ALWAYS_SOFTWARE=1" in error


def test_a_host_other_than_x86_64_ends_the_run_with_exit_3_and_its_own_remedy(eval_run, monkeypatch, capsys):
    monkeypatch.setattr("postluminal.reference.platform.machine", lambda: "aarch64")
    monkeypatch.setattr(evalcmd, "renderer_names", lambda *args: verify_host())
    code, _ = eval_run([CANARY])
    error = capsys.readouterr().err
    assert code == 3 and "postluminal renders on x86_64 only; run the eval command on an x86_64 host" in error
    assert "LIBGL_ALWAYS_SOFTWARE" not in error


def test_fresh_items_are_made_under_the_run_timeout(eval_run, monkeypatch):
    seen = {}

    def generate_items(split, seed, count, **kwargs):
        seen.update(kwargs)
        return ITEMS, None, None

    monkeypatch.setattr(evalcmd, "generate_items", generate_items)
    eval_run([CANARY, *[ANSWER] * 60], "--fresh", "3", "--timeout", "7")
    assert seen["timeout_s"] == 7.0


def test_the_worker_default_follows_the_cpus_the_process_may_use(monkeypatch):
    seen = {}
    monkeypatch.setattr(evalcmd, "_run", lambda args: seen.update(workers=args.workers) or 0)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)))
    assert evalcmd.main(["run", "--model", "m", "--out", "o"]) == 0
    assert seen["workers"] == 4


def test_the_setup_record_is_read_from_where_setup_sh_wrote_it(tmp_path, monkeypatch):
    record = tmp_path / "record.json"
    record.write_text(json.dumps({"mesa": evalcmd.MEASURED_MESA}))
    monkeypatch.setenv("POSTLUMINAL_SETUP_RECORD", str(record))
    assert environment({}, {})["mesa_matches_measured"] is True


def _two_runs(tmp_path, **changed):
    for side in ("base", "tuned"):
        out = tmp_path / side
        _write_run(out, "set3", [1, None], [None, None])
        summary = {
            "prompt": "rulebook",
            "temperature": 0.0,
            "attempts": 3,
            "harness_version": "h1",
            "max_tokens": 4096,
            "extra_body": {},
            "environment": {"mesa": "25.2.8", "renderers": {"reference": "llvmpipe", "godot": "llvmpipe"}},
            "sets": {"set3": {}},
        }
        (out / "summary.json").write_text(json.dumps(summary | (changed if side == "tuned" else {})))
    return [tmp_path / "base"], [tmp_path / "tuned"]


def test_runs_whose_renderers_differ_only_in_the_vector_width_are_refused(tmp_path):
    base, tuned = _two_runs(tmp_path)
    for out, bits in ((base[0], 128), (tuned[0], 256)):
        summary = json.loads((out / "summary.json").read_text())
        names = {"reference": f"llvmpipe (LLVM 19.1.1, {bits} bits)", "godot": f"llvmpipe (LLVM 19.1.1, {bits} bits)"}
        (out / "summary.json").write_text(
            json.dumps(summary | {"environment": {"mesa": "25.2.8", "renderers": names}})
        )
    with pytest.raises(ServerMismatch, match="renderers differs"):
        compare_runs(base, tuned)


def test_compare_pairs_runs_made_under_the_same_conditions_and_names_the_labels_it_pooled(tmp_path):
    report = compare_runs(*_two_runs(tmp_path))
    assert report["set3"]["labels"] == ["set3"]


@pytest.mark.parametrize(
    ("changed", "named"),
    [
        ({"attempts": 1}, "attempts differs"),
        ({"compile_attempts": 10}, "compile_attempts differs"),
        ({"max_tokens": 2048}, "max_tokens differs"),
        ({"temperature": 0.7}, "temperature differs"),
        ({"prompt": "bare"}, "prompt differs"),
        ({"harness_version": "h2"}, "harness_version differs"),
        ({"extra_body": {"x": 1}}, "extra_body differs"),
        (
            {"environment": {"mesa": "26.0.1", "renderers": {"reference": "llvmpipe", "godot": "llvmpipe"}}},
            "mesa differs",
        ),
        (
            {"environment": {"mesa": "25.2.8", "renderers": {"reference": "NVIDIA", "godot": "llvmpipe"}}},
            "renderers differs",
        ),
    ],
)
def test_compare_refuses_runs_made_under_different_conditions(tmp_path, changed, named):
    with pytest.raises(ServerMismatch, match=named):
        compare_runs(*_two_runs(tmp_path, **changed))


def test_a_set_with_an_over_budget_item_reports_the_comparison_on_the_items_that_fit_and_on_the_whole_set(tmp_path):
    summary = evaluate_set(
        ITEMS,
        tmp_path,
        generator_for=_generator_for({"eval-0": 1, "eval-1": 1, "eval-2": 1}),
        score=_score,
        origin="top",
        style="rulebook",
        attempts=3,
        seed=1,
        over_budget=["eval-2"],
    )
    split = summary["budget_split"]
    assert split["over_budget_ids"] == ["eval-2"]
    assert (split["fits_the_budget"]["n"], split["full_set"]["n"]) == (2, 3)
    for part in ("fits_the_budget", "full_set"):
        assert set(split[part]) == {"n", "model", "converter_then_model"}
    assert split["fits_the_budget"]["model"]["n"] == 2 and split["full_set"]["model"]["n"] == 3
    assert "budget_split" not in evaluate_set(
        ITEMS,
        tmp_path / "plain",
        generator_for=_generator_for({}),
        score=_score,
        origin="top",
        style="rulebook",
        attempts=3,
        seed=1,
    )


def test_the_run_summary_names_the_budget_tokenizer_and_splits_only_at_the_budgets_max_tokens(eval_run):
    budget = json.loads((evalcmd.EVALSETS_DIR / "budget.json").read_text())
    code, out = eval_run([CANARY, *[ANSWER] * 60], "--max-tokens", str(budget["completion_budget"]))
    summary = json.loads((out / "summary.json").read_text())
    assert code == 0 and summary["budget"]["split_applied"] is True
    assert summary["budget"]["tokenizer_revision"] == budget["tokenizer_revision"]
    assert "budget_split" not in summary["sets"]["set3"]  # the fake set's ids are not in the list
    code, out = eval_run([CANARY, *[ANSWER] * 60], "--max-tokens", "512")
    note = json.loads((out / "summary.json").read_text())["budget"]
    assert note["split_applied"] is False and "512" in note["reason"]


@pytest.mark.parametrize("damage", ["missing", "unreadable", "frozen"])
def test_a_budget_or_frozen_file_refusal_exits_3_with_its_reason(eval_run, monkeypatch, tmp_path, capsys, damage):
    if damage == "frozen":

        def changed(name):
            raise ValueError("frozen eval files changed since the manifest was written: set3.jsonl")

        monkeypatch.setattr(evalcmd, "frozen_items", changed)
    else:
        (tmp_path / "evalsets").mkdir()
        if damage == "unreadable":
            (tmp_path / "evalsets" / evalcmd.BUDGET_FILE).write_text("{")
        monkeypatch.setattr(evalcmd, "EVALSETS_DIR", tmp_path / "evalsets")
    code, out = eval_run([CANARY, *[ANSWER] * 60])
    assert code == 3 and not (out / "summary.json").exists()
    error = capsys.readouterr().err
    assert (
        "refusing to score" in error
        and {"missing": "is missing", "unreadable": "unreadable", "frozen": "changed"}[damage] in error
    )


def test_an_unknown_set_name_is_refused_with_the_valid_names(tmp_path, monkeypatch):
    sets = tmp_path / "evalsets"
    sets.mkdir()
    (sets / "set1.jsonl").write_text("")
    digest = hashlib.sha256(b"").hexdigest()
    (sets / evalcmd.MANIFEST).write_text(json.dumps({"files": {"set1.jsonl": {"sha256": digest}}}))
    monkeypatch.setattr(evalcmd, "EVALSETS_DIR", sets)
    with pytest.raises(ValueError, match=r"no frozen set named 'set4'; the sets are set1"):
        evalcmd.frozen_items("set4")


def test_an_item_file_is_evaluated_as_its_own_set_once_and_with_no_budget_split(eval_run, tmp_path):
    path = tmp_path / "r.jsonl"
    write_jsonl(path, ITEMS[:2])
    code, out = eval_run([CANARY, *[ANSWER] * 60], "--sets", "", "--items", f"r={path}", "--seeds", "4", "5")
    summary = json.loads((out / "summary.json").read_text())
    assert code == 0 and list(summary["sets"]) == ["r"]
    assert summary["sets"]["r"]["n"] == 2 and "budget_split" not in summary["sets"]["r"]
    assert read_jsonl(out / "r" / "items.jsonl") == ITEMS[:2]


@pytest.mark.parametrize("label", ["set3", "fresh-s1"])
def test_an_item_file_may_not_take_a_frozen_or_fresh_sets_label(eval_run, tmp_path, capsys, label):
    path = tmp_path / "r.jsonl"
    write_jsonl(path, ITEMS[:1])
    code, out = eval_run([CANARY], "--items", f"{label}={path}")
    assert code == 3 and not (out / "summary.json").exists()
    assert f"{label} is taken" in capsys.readouterr().err


def test_the_environment_records_the_cpu_vendor_model_and_flags(tmp_path, monkeypatch):
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("vendor_id\t: AuthenticAMD\nmodel name\t: AMD EPYC 7763\nflags\t\t: fpu avx2 sse4_2\n")
    monkeypatch.setattr(evalcmd.reference, "CPUINFO", cpuinfo)
    assert environment({}, {})["cpu"] == {
        "vendor_id": "AuthenticAMD",
        "model_name": "AMD EPYC 7763",
        "avx2": True,
        "fma": False,
    }


def test_a_three_attempt_run_still_writes_its_published_rows_and_numbers(tmp_path):
    summary = evaluate_set(
        ITEMS,
        tmp_path,
        generator_for=_generator_for({"eval-0": 1, "eval-1": 3}),
        score=_score,
        origin="top",
        style="rulebook",
        attempts=3,
        seed=1,
    )
    [first, *_] = read_jsonl(tmp_path / "model" / "runs.jsonl")
    assert set(first) == {"item_id", "constructs", "passed_at", "completion_tokens", "first_prompt_tokens", "verdicts"}
    model = summary["model"]
    assert (model["pass_at_1"], model["pass_within"], model["mean_attempts"]) == (
        round(1 / 3, 4),
        {"1": round(1 / 3, 4), "2": round(1 / 3, 4), "3": round(2 / 3, 4)},
        round((1 + 3 + 3) / 3, 3),
    )
    assert model["compiled_within"] == {"1": 1.0, "2": 1.0, "3": 1.0}
    assert "compile_attempts" not in summary


EXTEND_OUTCOMES = {"eval-0": ["PASS"], "eval-1": ["COMPILE"] * 4 + ["MISMATCH"], "eval-2": ["COMPILE"]}


class FilingGenerator:
    """`generator_for` that answers each attempt from EXTEND_OUTCOMES (the last outcome repeats) and files it as
    out_dir/attempt<k>.jsonl, as endpoint_generator does; `asked` lists the requests not already in the file."""

    def __init__(self):
        self.asked = []

    def for_dir(self, directory):
        def generate(attempt, requests):
            path = directory / f"attempt{attempt}.jsonl"
            filed = {row["id"]: row for row in read_rows(path)}
            new = [r for r in requests if r.row_id not in filed]
            outcomes = EXTEND_OUTCOMES
            rows = [
                {
                    "id": r.row_id,
                    "raw": outcomes[r.row_id][min(attempt, len(outcomes[r.row_id])) - 1],
                    "completion_tokens": 5,
                    "error": None,
                }
                for r in new
            ]
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as out:
                out.writelines(json.dumps(row) + "\n" for row in rows)
            if new:
                self.asked.append((directory.name, attempt, [r.row_id for r in new]))
            filed |= {row["id"]: row for row in rows}
            return [filed[r.row_id] for r in requests]

        return generate

    def asked_of_model(self):
        return [(attempt, ids) for system, attempt, ids in self.asked if system == "model"]


def _score_outcomes(items, rows):
    raw = {row["id"]: row["raw"] for row in rows}
    verdicts = []
    for item in items:
        outcome = raw[item["id"]]
        failure = {"PASS": None, "MISMATCH": "mismatch"}.get(outcome, "compile")
        verdicts.append(
            {
                "item_id": item["id"],
                "passed": outcome == "PASS",
                "compiled": failure in (None, "mismatch"),
                "failure": failure,
                "feedback": "off",
            }
        )
    return verdicts


def _three_attempt_run(tmp_path, over_budget=()):
    out = tmp_path / "out"
    set_summary = evaluate_set(
        ITEMS,
        out / "set3",
        generator_for=FilingGenerator().for_dir,
        score=_score_outcomes,
        origin="top",
        style="rulebook",
        attempts=3,
        seed=1,
        over_budget=list(over_budget),
    )
    summary = {
        "seeds": [1],
        "prompt": "rulebook",
        "temperature": 0.0,
        "attempts": 3,
        "max_tokens": 4096,
        "extra_body": {},
        "sets": {"set3": set_summary},
    }
    (out / "summary.json").write_text(json.dumps(summary))
    return out, summary


@pytest.fixture
def three_attempt_run(tmp_path):
    return _three_attempt_run(tmp_path)


def _extend(out, generator, compile_attempts=10):
    evalcmd.extend_runs(
        out,
        ["set3"],
        generator_for=generator.for_dir,
        score=_score_outcomes,
        origin="top",
        compile_attempts=compile_attempts,
        max_model_len=32768,
    )


def _summary_of(out):
    return json.loads((out / "summary.json").read_text())


def test_extend_continues_only_the_items_that_did_not_compile_and_leaves_attempts_one_to_three_alone(
    three_attempt_run,
):
    out, before = three_attempt_run
    model_dir = out / "set3" / "model"
    old_files = {path.name: path.read_bytes() for path in model_dir.glob("attempt*.jsonl")}
    converter_before = {path: path.read_bytes() for path in (out / "set3" / "converter_then_model").iterdir()}
    generator = FilingGenerator()
    _extend(out, generator)
    assert generator.asked_of_model() == [
        (4, ["eval-1", "eval-2"]),
        (5, ["eval-1", "eval-2"]),
        *[(attempt, ["eval-2"]) for attempt in range(6, 11)],
    ]
    assert {name: (model_dir / name).read_bytes() for name in old_files} == old_files
    assert [read_rows(model_dir / f"attempt{k}.jsonl") != [] for k in (4, 10)] == [True, True]
    assert {path: path.read_bytes() for path in (out / "set3" / "converter_then_model").iterdir()} == converter_before
    runs = {row["item_id"]: row for row in read_jsonl(model_dir / "runs.jsonl")}
    assert [len(runs[f"eval-{i}"]["verdicts"]) for i in range(3)] == [1, 5, 10]
    assert [runs[f"eval-{i}"]["passed_at"] for i in range(3)] == [1, None, None]
    after = _summary_of(out)
    model = after["sets"]["set3"]["model"]
    assert after["compile_attempts"] == 10 and after["attempts"] == 3
    assert list(model["pass_within"]) == list(model["compiled_within"]) == [str(k) for k in range(1, 11)]
    assert model["pass_within"]["10"] == round(1 / 3, 4) and model["compiled_within"]["10"] == round(2 / 3, 4)
    old_model = before["sets"]["set3"]["model"]
    for within in ("pass_within", "compiled_within"):
        assert {k: model[within][k] for k in "123"} == old_model[within]
    moved = {"pass_within", "compiled_within", "cut_off_attempts"}
    assert {k: v for k, v in model.items() if k not in moved} == {k: v for k, v in old_model.items() if k not in moved}
    assert after["extension_max_model_len"] == 32768
    assert after["sets"]["set3"]["converter_then_model"] == before["sets"]["set3"]["converter_then_model"]


def test_extend_carries_the_budget_split_to_the_extended_attempts(tmp_path):
    out, before = _three_attempt_run(tmp_path, over_budget=["eval-2"])
    _extend(out, FilingGenerator())
    split = _summary_of(out)["sets"]["set3"]["budget_split"]
    fits, full = split["fits_the_budget"]["model"], split["full_set"]["model"]
    assert fits["compiled_within"]["10"] == 1.0 and fits["pass_within"]["10"] == 0.5
    assert full["compiled_within"]["10"] == round(2 / 3, 4)
    old_fits = before["sets"]["set3"]["budget_split"]["fits_the_budget"]["model"]
    assert {k: fits["compiled_within"][k] for k in "123"} == old_fits["compiled_within"]


def test_a_second_extension_asks_nothing_and_one_cut_short_asks_only_what_is_left(three_attempt_run):
    out, _ = three_attempt_run

    class Outage(FilingGenerator):
        def for_dir(self, directory):
            generate = super().for_dir(directory)

            def failing(attempt, requests):
                if attempt == 6:
                    raise ConnectionError("tunnel dropped")
                return generate(attempt, requests)

            return failing

    runs_before = (out / "set3" / "model" / "runs.jsonl").read_bytes()
    with pytest.raises(ConnectionError):
        _extend(out, Outage())
    assert (out / "set3" / "model" / "runs.jsonl").read_bytes() == runs_before
    assert "compile_attempts" not in _summary_of(out)
    resumed = FilingGenerator()
    _extend(out, resumed)
    assert resumed.asked_of_model() == [(6, ["eval-2"])] + [(k, ["eval-2"]) for k in range(7, 11)]
    done = _summary_of(out)
    again = FilingGenerator()
    _extend(out, again)
    assert again.asked == [] and _summary_of(out) == done


def test_extend_refuses_what_it_cannot_continue_and_says_the_remedy(three_attempt_run):
    out, summary = three_attempt_run
    model_dir = out / "set3" / "model"
    assert evalcmd.require_extendable(summary, None, 10) == ["set3"]
    with pytest.raises(ValueError, match="above the 3 attempts"):
        evalcmd.require_extendable(summary, None, 3)
    with pytest.raises(ValueError, match="no set named set9"):
        evalcmd.require_extendable(summary, ["set9"], 10)
    with pytest.raises(ServerMismatch, match=r"attempts is 1.*`evalcmd run --attempts 3`"):
        evalcmd.require_extendable(summary | {"attempts": 1}, None, 10)
    runs = read_jsonl(model_dir / "runs.jsonl")
    runs[2]["verdicts"][-1] = runs[2]["verdicts"][-1] | {"failure": "transport"}
    write_jsonl(model_dir / "runs.jsonl", runs)
    generator = FilingGenerator()
    with pytest.raises(RequestsFailed, match="rerun into the same --out"):
        _extend(out, generator)
    assert generator.asked == [] and "compile_attempts" not in _summary_of(out)


def test_extend_refuses_to_write_numbers_that_move_the_published_within_three(three_attempt_run):
    out, summary = three_attempt_run
    _extend(out, FilingGenerator())
    extended = _summary_of(out)
    extended["sets"]["set3"]["model"]["pass_within"]["2"] = 0.9
    (out / "summary.json").write_text(json.dumps(extended))
    with pytest.raises(ServerMismatch, match=r"set3.*pass_within.*\"2\""):
        _extend(out, FilingGenerator())
    assert _summary_of(out) == extended


@pytest.fixture
def extend_command(three_attempt_run, monkeypatch):
    """`evalcmd.main(["extend", ...])` with the server check, the renderers and the endpoint replaced by fakes."""
    out, _ = three_attempt_run
    generator, sent = FilingGenerator(), {}

    def endpoint_generator(ep, directory, **kwargs):
        sent.update(kwargs, model=ep.model)
        return generator.for_dir(directory)

    def refuse_server(*args):
        raise AssertionError("a refusal comes before the server is asked")

    monkeypatch.setattr(evalcmd, "endpoint_generator", endpoint_generator)
    monkeypatch.setattr(evalcmd, "verify_server", lambda *args: {"vllm_version": "0.32.0", "max_model_len": 32768})
    monkeypatch.setattr(evalcmd, "chosen_variant", lambda: {})
    monkeypatch.setattr(evalcmd, "renderer_names", lambda *args: {"reference": "llvmpipe", "godot": "llvmpipe"})
    monkeypatch.setattr(evalcmd, "renderer_scorer", lambda **kwargs: _score_outcomes)

    def command(*extra):
        argv = ["extend", "--out", str(out), "--model", "org/m", "--compile-attempts", "10", *extra]
        return evalcmd.main(argv)

    command.out, command.sent, command.generator, command.refuse_server = out, sent, generator, refuse_server
    return command


def test_the_extend_command_runs_the_runs_own_decoding_settings_and_records_compile_attempts(extend_command):
    assert extend_command() == 0
    assert extend_command.sent["temperature"] == 0.0 and extend_command.sent["max_tokens"] == 4096
    assert extend_command.sent["model"] == "org/m"
    assert _summary_of(extend_command.out)["compile_attempts"] == 10
    assert _summary_of(extend_command.out)["extension_max_model_len"] == 32768
    assert extend_command.generator.asked_of_model()[0] == (4, ["eval-1", "eval-2"])


def _summaries(tmp_path, **settings_by_name):
    outs = []
    for name, settings in settings_by_name.items():
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "summary.json").write_text(json.dumps({"attempts": 3, "temperature": 0.0, **settings}))
        outs.append(tmp_path / name)
    return outs


def test_mixed_extensions_compare_the_extension_settings_only_among_extended_runs(tmp_path):
    extended = {"compile_attempts": 10, "extension_max_model_len": 32768}
    outs = _summaries(tmp_path, ext=extended, plain={}, ext2=extended)
    assert "compile_attempts" in evalcmd.conditions_mismatch(outs)
    assert evalcmd.conditions_mismatch(outs, mixed_extensions=True) is None
    wider = _summaries(tmp_path / "w", ext=extended, plain={}, other=extended | {"extension_max_model_len": 16384})
    assert "extension_max_model_len" in evalcmd.conditions_mismatch(wider, mixed_extensions=True)
    warmer = _summaries(tmp_path / "t", ext=extended | {"temperature": 0.7}, plain={})
    assert "temperature" in evalcmd.conditions_mismatch(warmer, mixed_extensions=True)


def test_runs_extended_on_servers_with_different_context_windows_are_not_compared(tmp_path):
    for side, window in (("a", 32768), ("b", 16384)):
        (tmp_path / side).mkdir()
        summary = {"attempts": 3, "compile_attempts": 10, "extension_max_model_len": window, "sets": {}}
        (tmp_path / side / "summary.json").write_text(json.dumps(summary))
    assert "extension_max_model_len" in evalcmd.conditions_mismatch([tmp_path / "a", tmp_path / "b"])


@pytest.mark.parametrize(
    ("extra", "named"),
    [(["--max-tokens", "512"], "differs from the run's 4096"), (["--sets", "set9"], "no set named set9")],
)
def test_the_extend_command_refuses_with_exit_3_before_it_asks_the_server(
    extend_command, monkeypatch, capsys, extra, named
):
    monkeypatch.setattr(evalcmd, "verify_server", extend_command.refuse_server)
    assert extend_command(*extra) == 3
    error = capsys.readouterr().err
    assert "refusing to extend" in error and named in error and extend_command.generator.asked == []


def _extended_runs(tmp_path, side, by_item):
    out = tmp_path / side
    for system in ("model", "converter_then_model"):
        (out / "set3" / system).mkdir(parents=True)
    rows = [
        {"item_id": f"set3-{i}", "passed_at": passed_at, "verdicts": verdicts}
        for i, (passed_at, verdicts) in enumerate(by_item)
    ]
    write_jsonl(out / "set3" / "model" / "runs.jsonl", rows)
    write_jsonl(out / "set3" / "converter_then_model" / "runs.jsonl", [r | {"passed_at": None} for r in rows])
    summary = {
        "prompt": "rulebook",
        "temperature": 0.0,
        "attempts": 3,
        "compile_attempts": 10,
        "harness_version": "h1",
        "max_tokens": 4096,
        "extra_body": {},
        "environment": {"mesa": "25.2.8", "renderers": {"reference": "llvmpipe", "godot": "llvmpipe"}},
        "sets": {"set3": {}},
    }
    (out / "summary.json").write_text(json.dumps(summary))
    return [out]


def _verdicts(*outcomes):
    return [
        {
            "passed": o == "pass",
            "compiled": o in ("pass", "mismatch"),
            "failure": {"pass": None, "mismatch": "mismatch"}.get(o, "compile"),
        }
        for o in outcomes
    ]


def test_compare_pairs_the_compiled_and_passed_within_the_extended_attempts_when_both_runs_are_extended(tmp_path):
    base = _extended_runs(
        tmp_path, "base", [(6, _verdicts(*["compile"] * 5, "pass")), (None, _verdicts(*["compile"] * 10))]
    )
    tuned = _extended_runs(
        tmp_path, "tuned", [(6, _verdicts(*["compile"] * 5, "pass")), (None, _verdicts("mismatch"))]
    )
    report = compare_runs(base, tuned)["set3"]
    assert report["compiled_within_10"]["diff"] == 0.5 and report["compiled_within_10"]["n"] == 2
    assert report["pass_within_10"]["diff"] == 0.0 and report["pass_within_3"]["diff"] == 0.0
    plain = compare_runs(*_two_runs(tmp_path / "plain"))["set3"]
    assert "compiled_within_10" not in plain and "pass_within_10" not in plain
