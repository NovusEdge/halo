import json
import re

import pytest

from postluminal.prompts import extract_port
from postluminal.records import read_jsonl, write_jsonl
from postluminal.sft_data import (
    ROW_KEYS,
    construct_shares,
    converter_pairs,
    drop_near_duplicates,
    fenced,
    fix_row,
    general_row,
    hard_items,
    keep_for_sft,
    loop_rows,
    main,
    mirror_score,
    mirror_threshold,
    order_for_halo,
    port_row,
    select_pairs,
    teacher_pairs,
)

SOURCE = "void mainImage(out vec4 c, in vec2 p) {\n    c = vec4(p.x * 0.01, 0.2, 0.3, 1.0);\n}\n"
PORT = "shader_type canvas_item;\nvoid fragment() {\n    COLOR = vec4(0.1, 0.2, 0.3, 1.0);\n}\n"


def _item(i, constructs=()):
    return {
        "id": f"train-{i}",
        "source": SOURCE.replace("0.2", f"0.{i}"),
        "seed": i,
        "uses_mouse": False,
        "constructs": list(constructs),
        "parts": ["shape:circle"],
    }


def _verdict(item_id, passed, failure="mismatch"):
    return {
        "item_id": item_id,
        "passed": passed,
        "failure": None if passed else failure,
        "feedback": f"fb {item_id}",
        "worst_share_within": 1.0 if passed else 0.3,
        "worst_mean_abs": 0.2,
    }


def test_the_trained_reply_extracts_back_to_the_verified_port():
    assert extract_port(fenced(PORT)) == PORT and fenced(PORT).startswith("```glsl\n")


def test_hard_items_are_port_failures_not_harness_faults():
    items = [_item(1), _item(2), _item(3)]
    verdicts = [
        _verdict("train-1", True),
        _verdict("train-2", False, "compile"),
        _verdict("train-3", False, "harness"),
    ]
    assert [item["id"] for item in hard_items(items, verdicts)] == ["train-2"]
    rows = [{"id": "train-1", "raw": PORT}]
    assert [pair["item"]["id"] for pair in converter_pairs(items, rows, verdicts)] == ["train-1"]


def test_a_pass_after_a_failure_gives_a_pair_and_a_fix_from_the_attempt_before():
    items = [_item(1), _item(2)]
    rounds = [
        (
            [{"id": "train-1", "raw": "```glsl\nbad1\n```"}, {"id": "train-2", "raw": f"```glsl\n{PORT}```"}],
            [_verdict("train-1", False, "compile"), _verdict("train-2", True)],
        ),
        ([{"id": "train-1", "raw": "Here:\n```glsl\n" + PORT + "```"}], [_verdict("train-1", True)]),
    ]
    pairs, fixes = teacher_pairs(items, rounds, "teacher-x")
    assert sorted((p["item"]["id"], p["attempt"]) for p in pairs) == [("train-1", 2), ("train-2", 1)]
    assert (
        len(fixes) == 1 and fixes[0]["failed_reply"] == "```glsl\nbad1\n```" and fixes[0]["feedback"] == "fb train-1"
    )
    assert fixes[0]["port"] == PORT and fixes[0]["teacher_model"] == "teacher-x"
    assert {p["target_source"] for p in pairs} == {f["target_source"] for f in fixes} == {"teacher"}


def test_selection_keeps_every_hard_pair_and_tops_up_with_easy_ones():
    easy = [{"item": _item(i)} for i in range(100)]
    hard = [{"item": _item(1000 + i)} for i in range(30)]
    picked = select_pairs(easy, hard, hard_share=0.6, max_total=5000, seed=0)
    assert len(picked) == 50 and sum(p["item"]["id"].startswith("train-10") for p in picked) == 30
    assert picked == select_pairs(easy, hard, hard_share=0.6, max_total=5000, seed=0)
    assert len(select_pairs(easy, hard, hard_share=0.6, max_total=40, seed=0)) == 40


def test_every_row_carries_the_same_keys_and_a_fix_row_trains_only_its_last_turn():
    pair = {
        "item": _item(1, ["mod"]),
        "port": PORT,
        "verdict": _verdict("train-1", True),
        "attempt": 2,
        "target_source": "teacher",
        "teacher_model": "t",
        "teacher_addendum": "derivative-v1",
        "mirror": 0.9,
    }
    port = port_row(pair, "top")
    fix = fix_row(pair | {"failed_reply": "```glsl\nbad\n```", "feedback": "compile: error at line 1"}, "top")
    for row in (port, fix):
        assert tuple(row) == ROW_KEYS and row["prompt"][-1] == {"role": "assistant", "content": fenced(PORT)}
        assert row["prompt"][0]["role"] == "system" and row["constructs"] == ["mod"] and row["harness_version"]
    assert [m["role"] for m in fix["prompt"]] == ["system", "user", "assistant", "user", "assistant"]


def test_a_general_row_with_an_unknown_key_is_refused():
    with pytest.raises(ValueError, match="score"):
        general_row({"id": "g1", "prompt": [], "score": 1})


def test_tool_call_rows_come_first():
    plain = {"prompt": [{"role": "user", "content": "x"}]}
    tool = {"prompt": [{"role": "assistant", "content": "", "tool_calls": [{"id": "a"}]}]}
    assert order_for_halo([plain, tool, plain]) == [tool, plain, plain]


def test_every_near_duplicate_of_an_eval_shader_is_dropped_on_its_own(tmp_path):
    renamed = re.sub(r"\bp\b", "pos", re.sub(r"\bc\b", "colour", SOURCE))
    other = "void mainImage(out vec4 o, in vec2 q) {\n    float d = length(q - 3.0);\n    o = vec4(sin(d * 9.0));\n}\n"
    items = [{"id": "copy", "source": renamed}, {"id": "other", "source": other}]
    kept, report = drop_near_duplicates(items, [SOURCE])
    assert [item["id"] for item in kept] == ["other"]
    assert (report["near_duplicates"], report["canonical_copies"], report["dropped_ids"]) == (1, 1, ["copy"])
    write_jsonl(tmp_path / "grpo-s200.jsonl", items)
    write_jsonl(tmp_path / "set1.jsonl", [{"id": "e", "source": SOURCE}])
    argv = ["neardup", "--pool", str(tmp_path / "grpo-s200.jsonl"), "--eval", str(tmp_path / "set1.jsonl")]
    assert main([*argv, "--out", str(tmp_path / "clean.jsonl"), "--report", str(tmp_path / "neardup.json")]) == 0
    assert [item["id"] for item in read_jsonl(tmp_path / "clean.jsonl")] == ["other"]
    assert json.loads((tmp_path / "neardup.json").read_text())["grpo-s200"]["dropped"] == 1


def test_assemble_writes_the_full_set_the_size_matched_ablation_and_stats(tmp_path):
    pool = [_item(i) for i in range(10)]
    conv_verdicts = [_verdict(f"train-{i}", i < 6, "compile") for i in range(10)]
    write_jsonl(tmp_path / "pool.jsonl", pool)
    write_jsonl(tmp_path / "conv.jsonl", [{"id": f"train-{i}", "raw": PORT} for i in range(10)])
    write_jsonl(tmp_path / "conv.verdicts.jsonl", conv_verdicts)
    (tmp_path / "t").mkdir()
    write_jsonl(
        tmp_path / "t/attempt1.jsonl", [{"id": f"train-{i}", "raw": f"```glsl\n{PORT}```"} for i in range(6, 10)]
    )
    write_jsonl(tmp_path / "t/attempt1.verdicts.jsonl", [_verdict(f"train-{i}", i < 9) for i in range(6, 10)])
    general = {
        "id": "general-chat-0",
        "prompt": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
        ],
        "target_source": "base",
        "base_model": "b",
    }
    write_jsonl(tmp_path / "general.jsonl", [general])
    args = [
        "assemble",
        "--pool",
        str(tmp_path / "pool.jsonl"),
        "--converter-rows",
        str(tmp_path / "conv.jsonl"),
        "--converter-verdicts",
        str(tmp_path / "conv.verdicts.jsonl"),
        "--teacher-dir",
        str(tmp_path / "t"),
        "--teacher-verdict-dir",
        str(tmp_path / "t"),
        "--teacher-model",
        "tm",
        "--general",
        str(tmp_path / "general.jsonl"),
        "--out-dir",
        str(tmp_path / "out"),
    ]
    assert main(args) == 0
    stats = json.loads((tmp_path / "out/stats.json").read_text())
    assert stats["teacher_passes"] == 3 and stats["selected_pairs"] == 5 and stats["rows"] == 6
    rows = read_jsonl(tmp_path / "out/train.jsonl")
    assert {tuple(row) for row in rows} == {ROW_KEYS} and len(read_jsonl(tmp_path / "out/train_easy.jsonl")) == 6


def test_a_teacher_port_on_a_rounding_fragile_item_trains_only_when_it_mirrors_the_source():
    fragile = _item(5) | {"rounding_fragile": True}
    mirror = {"item": fragile, "port": "x", "target_source": "teacher", "mirror": 0.9}
    rewrite = mirror | {"mirror": 0.3}
    assert keep_for_sft(mirror, 0.8) and not keep_for_sft(rewrite, 0.8)
    assert keep_for_sft(rewrite | {"target_source": "converter"}, 0.8)
    assert keep_for_sft(rewrite | {"item": _item(5)}, 0.8)


def test_the_mirror_bar_is_what_the_converter_reaches_on_the_same_pool():
    scores = [0.6, 0.7] + [0.95] * 18
    assert mirror_threshold([{"mirror": s} for s in scores]) == 0.7
    assert mirror_threshold([]) == 0.85


def test_a_port_that_keeps_the_source_code_mirrors_it_and_a_rewrite_does_not():
    source = (
        "float h(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }\n"
        "void mainImage(out vec4 c, in vec2 q) { vec2 uv = q / iResolution.xy; c = vec4(h(floor(uv * 8.0))); }\n"
    )
    kept = source.replace("void mainImage(out vec4 c, in vec2 q)", "void fragment()").replace("q /", "FRAGCOORD.xy /")
    rewrite = "float k(vec2 a) { a = a * 8.0; return fract(43758.5453 * sin(78.233 * a.y + 12.9898 * a.x)); }\n"
    assert mirror_score(source, kept) > 0.6 > mirror_score(source, rewrite)


def test_a_hard_share_of_zero_takes_easy_pairs_only_up_to_the_cap():
    easy = [{"item": {"id": f"e{i}"}} for i in range(5)]
    hard = [{"item": {"id": "h"}}]
    assert len(select_pairs(easy, hard, hard_share=0.0, max_total=3, seed=0)) == 3
    assert all(p["item"]["id"].startswith("e") for p in select_pairs(easy, hard, hard_share=0.0, max_total=9, seed=0))


def test_finalize_refuses_a_row_without_a_leading_system_message(tmp_path, capsys):
    rows = [
        {"id": "a", "prompt": [{"role": "system", "content": "s"}]},
        {"id": "b", "prompt": [{"role": "user", "content": "u"}]},
    ]
    write_jsonl(tmp_path / "rows.jsonl", rows)
    (tmp_path / "check.json").write_text(
        json.dumps({"over_max_length": [], "render_errors": [], "span_mismatches": [], "serve_prefix_mismatches": []})
    )
    argv = ["finalize", "--rows", str(tmp_path / "rows.jsonl"), "--check", str(tmp_path / "check.json")]
    assert main([*argv, "--out", str(tmp_path / "out.jsonl")]) == 2
    assert "such as b" in capsys.readouterr().err and not (tmp_path / "out.jsonl").exists()


def test_a_teacher_pair_records_its_addendum_and_rows_carry_the_derivative_tag():
    item = _item(1) | {"source": "void mainImage(out vec4 c, in vec2 p) {\n    c = vec4(dFdy(p.y));\n}\n"}
    row = {"id": "train-1", "raw": f"```glsl\n{PORT}```", "teacher_addendum": "derivative-v1"}
    [pair], _ = teacher_pairs([item], [([row], [_verdict("train-1", True)])], "teacher-x")
    built = port_row(pair, "top")
    assert built["teacher_addendum"] == "derivative-v1" and "derivative" in built["constructs"]
    assert "dFdy has the opposite sign" not in built["prompt"][1]["content"]
    assert construct_shares([item, _item(2)])["derivative"] == 0.5


def _check(tmp_path, **fields):
    check = {"over_max_length": [], "render_errors": [], "span_mismatches": [], "serve_prefix_mismatches": []}
    (tmp_path / "check.json").write_text(json.dumps(check | fields))
    return ["finalize", "--rows", str(tmp_path / "rows.jsonl"), "--check", str(tmp_path / "check.json")]


def test_finalize_drops_rows_whose_trained_span_is_not_the_last_reply(tmp_path):
    system = {"role": "system", "content": "s"}
    write_jsonl(tmp_path / "rows.jsonl", [{"id": "a", "prompt": [system]}, {"id": "b", "prompt": [system]}])
    argv = _check(tmp_path, span_mismatches=["b"])
    assert main([*argv, "--out", str(tmp_path / "out.jsonl")]) == 0
    assert [row["id"] for row in read_jsonl(tmp_path / "out.jsonl")] == ["a"]


def test_finalize_refuses_rows_that_render_differently_trained_and_served(tmp_path, capsys):
    write_jsonl(tmp_path / "rows.jsonl", [{"id": "a", "prompt": [{"role": "system", "content": "s"}]}])
    argv = _check(tmp_path, serve_prefix_mismatches=["a"])
    assert main([*argv, "--out", str(tmp_path / "out.jsonl")]) == 2
    assert "such as a" in capsys.readouterr().err and not (tmp_path / "out.jsonl").exists()


def test_a_fix_row_shows_the_attempt_just_before_the_pass_not_the_first_failure():
    items = [_item(1)]
    rounds = [
        ([{"id": "train-1", "raw": "```glsl\nfirst\n```"}], [_verdict("train-1", False, "compile")]),
        (
            [{"id": "train-1", "raw": "```glsl\nsecond\n```"}],
            [_verdict("train-1", False, "compile") | {"feedback": "fb2"}],
        ),
        ([{"id": "train-1", "raw": f"```glsl\n{PORT}```"}], [_verdict("train-1", True)]),
    ]
    _, [fix] = teacher_pairs(items, rounds, "t")
    assert fix["failed_reply"] == "```glsl\nsecond\n```" and fix["feedback"] == "fb2" and fix["attempt"] == 3


def _converter_files(tmp_path, verdict_ids):
    write_jsonl(tmp_path / "pool.jsonl", [_item(i) for i in range(3)])
    write_jsonl(tmp_path / "conv.verdicts.jsonl", [_verdict(f"train-{i}", True) for i in verdict_ids])


def test_hard_items_refuses_a_verdict_file_that_misses_pool_items(tmp_path):
    _converter_files(tmp_path, [0, 1])
    argv = ["hard-items", "--pool", str(tmp_path / "pool.jsonl"), "--out", str(tmp_path / "hard.jsonl")]
    argv += ["--converter-verdicts", str(tmp_path / "conv.verdicts.jsonl")]
    with pytest.raises(ValueError, match=r"conv.verdicts.jsonl holds 2 verdicts for 3 pool items; 1 have none"):
        main(argv)
    assert not (tmp_path / "hard.jsonl").exists()


def test_assemble_refuses_teacher_verdicts_that_miss_replies(tmp_path):
    _converter_files(tmp_path, [0, 1, 2])
    write_jsonl(tmp_path / "conv.jsonl", [{"id": f"train-{i}", "raw": PORT} for i in range(3)])
    (tmp_path / "t").mkdir()
    write_jsonl(tmp_path / "t/attempt1.jsonl", [{"id": "train-0", "raw": PORT}, {"id": "train-1", "raw": PORT}])
    write_jsonl(tmp_path / "t/attempt1.verdicts.jsonl", [_verdict("train-0", True)])
    write_jsonl(tmp_path / "general.jsonl", [])
    argv = ["assemble", "--pool", str(tmp_path / "pool.jsonl"), "--converter-rows", str(tmp_path / "conv.jsonl")]
    argv += ["--converter-verdicts", str(tmp_path / "conv.verdicts.jsonl"), "--teacher-model", "t"]
    argv += ["--teacher-dir", str(tmp_path / "t"), "--teacher-verdict-dir", str(tmp_path / "t")]
    argv += ["--general", str(tmp_path / "general.jsonl"), "--out-dir", str(tmp_path / "out")]
    with pytest.raises(ValueError, match=r"attempt1.verdicts.jsonl holds 1 verdicts for 2 replies"):
        main(argv)


def _loop_dirs(tmp_path):
    def bad(tag):
        return f"```glsl\nbad {tag}\n```"

    good = f"```glsl\n{PORT}```"
    pool = [_item(i) for i in range(1, 6)]
    pool[3] |= {"rounding_fragile": True}
    write_jsonl(tmp_path / "pool.jsonl", pool)
    # (item number, raw reply, passed) per attempt; SFT-B2 retries only the items that failed the one before.
    model = [
        [
            (1, good, True),
            (2, bad("m2a1"), False),
            (3, bad("m3a1"), False),
            (4, bad("m4a1"), False),
            (5, bad("m5a1"), False),
        ],
        [(2, good, True), (3, bad("m3a2"), False), (4, good, True), (5, bad("m5a2"), False)],
        [(3, bad("m3a3"), False), (5, bad("m5a3"), False)],
    ]
    kimi = [[(3, good, True), (5, bad("k5"), False)]]
    for name, rounds in (("m", model), ("k", kimi)):
        (tmp_path / name).mkdir()
        for k, attempt in enumerate(rounds, start=1):
            write_jsonl(
                tmp_path / name / f"attempt{k}.jsonl", [{"id": f"train-{i}", "raw": raw} for i, raw, _ in attempt]
            )
            write_jsonl(
                tmp_path / name / f"attempt{k}.verdicts.jsonl",
                [_verdict(f"train-{i}", ok, "compile") for i, _, ok in attempt],
            )
    (tmp_path / "stats.json").write_text(json.dumps({"mirror_threshold": 0.99}))
    write_jsonl(tmp_path / "base.jsonl", [{"id": "base-0", "prompt": []}, {"id": "base-1", "prompt": []}])
    argv = ["loop-rows", "--pool", str(tmp_path / "pool.jsonl"), "--stats", str(tmp_path / "stats.json")]
    argv += ["--model-dir", str(tmp_path / "m"), "--model-verdict-dir", str(tmp_path / "m"), "--model-name", "sftb2"]
    argv += [
        "--teacher-dir",
        str(tmp_path / "k"),
        "--teacher-verdict-dir",
        str(tmp_path / "k"),
        "--teacher-model",
        "kimi",
    ]
    return argv + ["--base-rows", str(tmp_path / "base.jsonl"), "--out-dir", str(tmp_path / "out")]


def test_loop_rows_repairs_and_plain_rows_come_from_the_loop_and_a_teacher_round(tmp_path):
    assert main(_loop_dirs(tmp_path)) == 0
    new = {row["id"]: row for row in read_jsonl(tmp_path / "out/new_rows.jsonl")}
    assert sorted(new) == ["fix-train-2", "fix-train-3", "port-train-2", "port-train-3"]
    model_fix, teacher_fix = new["fix-train-2"], new["fix-train-3"]
    assert (
        model_fix["prompt"][2]["content"] == "```glsl\nbad m2a1\n```"
        and "fb train-2" in model_fix["prompt"][3]["content"]
    )
    assert (
        teacher_fix["prompt"][2]["content"] == "```glsl\nbad m3a3\n```"
        and "fb train-3" in teacher_fix["prompt"][3]["content"]
    )
    assert (model_fix["target_source"], model_fix["teacher_model"], model_fix["attempt"]) == ("model", "sftb2", 2)
    assert (new["port-train-3"]["target_source"], new["port-train-3"]["teacher_model"]) == ("teacher", "kimi")
    assert new["port-train-2"]["attempt"] == 2 and new["port-train-2"]["prompt"][-1]["content"] == fenced(PORT)
    assert len(new["port-train-2"]["prompt"]) == 3 and len(model_fix["prompt"]) == 5


def test_loop_rows_keeps_the_base_rows_and_counts_what_it_dropped_and_what_has_no_port(tmp_path, capsys):
    assert main(_loop_dirs(tmp_path)) == 0
    train = read_jsonl(tmp_path / "out/train.jsonl")
    assert [row["id"] for row in train[:2]] == ["base-0", "base-1"] and len(train) == 6
    stats = json.loads((tmp_path / "out/stats.json").read_text())
    assert stats == {
        "pool_items": 5,
        "first_attempt_passes": 1,
        "model_repair_rows": 1,
        "teacher_repair_rows": 1,
        "plain_rows_model": 1,
        "plain_rows_teacher": 1,
        "rows_dropped_by_mirror_filter": 2,
        "items_without_verified_port": 1,
        "new_rows": 4,
        "mirror_threshold": 0.99,
    }
    assert json.loads(capsys.readouterr().out) == stats


def test_loop_rows_refuses_teacher_verdicts_for_an_item_the_model_passed(tmp_path):
    argv = _loop_dirs(tmp_path)
    for name in ("attempt1.jsonl", "attempt1.verdicts.jsonl"):
        extra = read_jsonl(tmp_path / "k" / name)
        row = (
            {"id": "train-2", "raw": f"```glsl\n{PORT}```"} if name == "attempt1.jsonl" else _verdict("train-2", True)
        )
        write_jsonl(tmp_path / "k" / name, [*extra, row])
    with pytest.raises(ValueError, match="1 items the model passed, such as train-2"):
        main(argv)
    assert not (tmp_path / "out/train.jsonl").exists()


def test_loop_rows_refuses_new_rows_that_share_an_id():
    item = _item(1)
    good = f"```glsl\n{PORT}```"
    twice = [([{"id": "train-1", "raw": good}], [_verdict("train-1", True)])]
    with pytest.raises(ValueError, match="share an id, such as port-train-1"):
        loop_rows([item], [], twice + twice, model_name="m", teacher_model="t", threshold=0.0, origin="top")
