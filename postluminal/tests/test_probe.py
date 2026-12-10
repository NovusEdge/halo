import json
import re
from dataclasses import asdict
from pathlib import Path

import pytest

from postluminal.batch import ItemVerdict
from postluminal.probe import (
    FALLBACK,
    TRACKS,
    main,
    paired_comparison,
    probe_requests,
    recommend,
    repair_notes,
    retry_requests,
    system_summary,
)
from postluminal.records import write_jsonl

SOURCE = "void mainImage(out vec4 fragColor, in vec2 fragCoord) {}"
README = Path(__file__).parents[2] / "README.md"


def _verdict(item_id, passed, failure=None, feedback=None, compile_messages=()):
    """A verdict row; feedback is opaque text here, since plan 1 owns its wording."""
    return asdict(
        ItemVerdict(
            item_id,
            passed,
            failure != "compile",
            failure,
            feedback,
            feedback or "",
            ["mod"],
            compile_messages=list(compile_messages),
        )
    )


def test_every_track_id_is_one_the_halo_readme_lists():
    listed = set(re.findall(r"`(ft-[a-z0-9-]+)`", README.read_text()))
    assert set(TRACKS.values()) <= listed


def test_most_headroom_inside_the_band_wins():
    choice = recommend({"ministral-3-8b": 0.45, "qwen3.5-9b": 0.22, "gpt-oss-20b": 0.8, "converter": 0.05})
    assert choice["model"] == "qwen3.5-9b" and choice["track"] == "ft-hf" and choice["tied_with"] == []


def test_close_rates_are_reported_as_a_tie():
    choice = recommend({"ministral-3-8b": 0.24, "qwen3.5-9b": 0.21, "gpt-oss-20b": 0.6})
    assert (
        choice["model"] == "qwen3.5-9b"
        and choice["tied_with"] == ["ministral-3-8b"]
        and "less crowded" in choice["note"]
    )


def test_outside_the_band_the_nearest_wins():
    assert recommend({"ministral-3-8b": 0.03, "qwen3.5-9b": 0.05, "gpt-oss-20b": 0.0})["model"] == "qwen3.5-9b"
    assert recommend({"ministral-3-8b": 0.95, "qwen3.5-9b": 0.85, "gpt-oss-20b": 0.9})["model"] == "qwen3.5-9b"


def test_no_pass_anywhere_falls_back():
    choice = recommend({"ministral-3-8b": 0.0, "qwen3.5-9b": 0.0, "gpt-oss-20b": 0.0, "converter": 0.3})
    assert choice["model"] == FALLBACK and choice["rule"] == "no candidate passed a port"


def test_probe_requests_use_the_rulebook_and_seed_zero():
    requests = probe_requests(
        [{"id": "eval-1", "source": "void mainImage(out vec4 fragColor, in vec2 fragCoord) {}"}], "top", "gpt-oss-20b"
    )
    assert requests[0].row_id == "eval-1" and requests[0].seed == 0 and requests[0].meta == {"system": "gpt-oss-20b"}
    assert "Port contract" in requests[0].messages[1]["content"]


def test_retries_go_only_to_failed_items_and_carry_the_feedback():
    items = [{"id": i, "source": SOURCE} for i in ("a", "b", "c")]
    rows = [{"id": "a", "raw": "```glsl\nA\n```"}, {"id": "b", "raw": "B"}, {"id": "c", "raw": None}]
    verdicts = [
        _verdict("a", False, "compile", "FEEDBACK FOR A"),
        _verdict("b", True),
        _verdict("c", False, "no_port", "FEEDBACK FOR C"),
        _verdict("d", False, "harness", "FEEDBACK FOR D"),
    ]
    items.append({"id": "d", "source": SOURCE})
    rows.append({"id": "d", "raw": "```glsl\nD\n```"})
    requests = retry_requests(items, "top", "qwen3.5-9b", rows, verdicts)
    assert [r.row_id for r in requests] == ["a", "c"] and all(r.seed == 0 for r in requests)
    assert requests[0].messages[2] == {"role": "assistant", "content": "```glsl\nA\n```"}
    assert "FEEDBACK FOR A" in requests[0].messages[3]["content"]
    assert len(requests[1].messages) == 2


def test_summary_counts_passes_within_attempts_and_first_compile_failures():
    first = [
        _verdict("a", True),
        _verdict("b", False, "compile", "FEEDBACK B", ["Redefinition of 'TIME'."]),
        _verdict("c", False, "compile", "FEEDBACK C", ["Redefinition of 'TIME'.", "Unknown identifier."]),
        _verdict("d", False, "mismatch", "FEEDBACK D"),
    ]
    second = [_verdict("b", True), _verdict("c", False, "compile", "x"), _verdict("d", False, "mismatch", "y")]
    rows = [{"id": i, "raw": "r", "error": None, "finish_reason": "stop", "completion_tokens": 10} for i in "abcd"]
    summary = system_summary([first, second], rows, converter_failed={"b", "d"})
    assert summary["pass_rate"] == 0.25 and summary["pass_within_attempts"] == [0.25, 0.5]
    assert summary["on_converter_failures"] == {"n": 2, "pass_within_attempts": [0.0, 0.5]}
    assert summary["first_attempt_compile_share"] == round(2 / 3, 4)
    assert summary["top_compile_errors"] == [("Redefinition of 'TIME'.", 2)]


def test_repair_note_names_a_low_candidate_whose_failures_are_mostly_compile_errors():
    base = {"attempts_scored": 3, "pass_within_attempts": [0.0, 0.2, 0.3]}
    notes = repair_notes(
        {
            "ministral-3-8b": {**base, "pass_rate": 0.0, "first_attempt_compile_share": 0.83},
            "qwen3.5-9b": {**base, "pass_rate": 0.3, "first_attempt_compile_share": 0.9},
            "gpt-oss-20b": {**base, "pass_rate": 0.05, "first_attempt_compile_share": 0.2},
        }
    )
    assert len(notes) == 1 and notes[0].startswith("ministral-3-8b: 0% zero-shot, 30% within 3 attempts")
    ranked = repair_notes(
        {
            "ministral-3-8b": {**base, "pass_rate": 0.0, "first_attempt_compile_share": 0.83},
            "gpt-oss-20b": {
                **base,
                "pass_rate": 0.02,
                "pass_within_attempts": [0.02, 0.3, 0.5],
                "first_attempt_compile_share": 0.7,
            },
        }
    )
    assert [note.split(":")[0] for note in ranked] == ["gpt-oss-20b", "ministral-3-8b"]


def test_paired_comparison_counts_discordant_items_and_an_exact_p_value():
    a = [_verdict(f"i{k}", k < 8) for k in range(10)]
    b = [_verdict(f"i{k}", k < 1) for k in range(10)]
    result = paired_comparison(a, b)
    assert (result["shared"], result["only_first"], result["only_second"]) == (10, 7, 0)
    assert result["p_value"] == round(2 / 2**7, 4)
    assert paired_comparison(a, a)["p_value"] == 1.0


def test_second_round_requests_and_the_report_read_the_round_files(tmp_path):
    items = tmp_path / "probe.jsonl"
    write_jsonl(items, [{"id": i, "source": SOURCE, "constructs": ["mod"]} for i in ("a", "b")])
    raw, verdicts = tmp_path / "api_out", tmp_path / "results"
    dirs = ["--raw-dir", str(raw), "--verdict-dir", str(verdicts)]
    rows = [{"id": i, "raw": "R", "error": None, "finish_reason": "stop", "completion_tokens": 5} for i in ("a", "b")]
    write_jsonl(raw / "qwen3.5-9b" / "attempt1.jsonl", rows)
    write_jsonl(
        verdicts / "qwen3.5-9b" / "attempt1.verdicts.jsonl",
        [_verdict("a", True), _verdict("b", False, "compile", "FEEDBACK B", ["Unknown identifier."])],
    )
    write_jsonl(raw / "converter" / "attempt1.jsonl", rows)
    write_jsonl(
        verdicts / "converter" / "attempt1.verdicts.jsonl", [_verdict("a", True), _verdict("b", False, "compile", "x")]
    )
    out = tmp_path / "requests.json"
    args = ["requests", "--system", "qwen3.5-9b", "--items", str(items), "--attempt", "2", "--out", str(out)]
    assert main([*args, *dirs]) == 0
    assert [r["id"] for r in json.loads(out.read_text())] == ["b"]
    write_jsonl(raw / "qwen3.5-9b" / "attempt2.jsonl", rows[1:])
    write_jsonl(verdicts / "qwen3.5-9b" / "attempt2.verdicts.jsonl", [_verdict("b", True)])
    report = tmp_path / "probe.json"
    assert main(["report", "--items", str(items), "--out", str(report), *dirs]) == 0
    result = json.loads(report.read_text())
    system = result["systems"]["qwen3.5-9b"]
    assert system["pass_rate"] == 0.5 and system["pass_within_attempts"] == [0.5, 1.0] and system["rows"] == 2
    assert system["on_converter_failures"] == {"n": 1, "pass_within_attempts": [0.0, 1.0]}
    assert result["systems"]["converter"]["attempts_scored"] == 1 and result["paired_zero_shot"] == {}
    assert result["missing_candidates"] == ["gpt-oss-20b", "ministral-3-8b"]


def test_an_exact_five_point_gap_is_a_tie_on_both_sides_of_the_band():
    inside = recommend({"ministral-3-8b": 0.21, "qwen3.5-9b": 0.26, "gpt-oss-20b": 0.9})
    assert inside["model"] == "ministral-3-8b" and inside["tied_with"] == ["qwen3.5-9b"]
    outside = recommend({"ministral-3-8b": 0.85, "qwen3.5-9b": 0.9, "gpt-oss-20b": 0.95})
    assert outside["model"] == "ministral-3-8b" and outside["tied_with"] == ["qwen3.5-9b"]


def test_the_fallback_recommendation_has_a_note():
    assert recommend({"ministral-3-8b": 0.0})["note"] == ""


def test_a_resumed_generate_counts_the_last_row_per_id():
    rows = [
        {"id": "a", "raw": None, "error": "HTTP 500"},
        {"id": "a", "raw": "R", "error": None, "finish_reason": "stop", "completion_tokens": 5},
    ]
    summary = system_summary([[_verdict("a", True)]], rows, converter_failed=set())
    assert summary["rows"] == 1 and summary["generation_errors"] == 0


def _round_files(tmp_path, verdict_rows):
    items = tmp_path / "probe.jsonl"
    write_jsonl(items, [{"id": i, "source": SOURCE, "constructs": ["mod"]} for i in ("a", "b")])
    raw, verdicts = tmp_path / "api_out", tmp_path / "results"
    rows = [{"id": i, "raw": "R", "error": None, "finish_reason": "stop", "completion_tokens": 5} for i in ("a", "b")]
    write_jsonl(raw / "qwen3.5-9b" / "attempt1.jsonl", rows)
    write_jsonl(verdicts / "qwen3.5-9b" / "attempt1.verdicts.jsonl", verdict_rows)
    return items, ["--raw-dir", str(raw), "--verdict-dir", str(verdicts)]


def test_a_short_attempt_1_verdict_file_is_refused_by_the_report_and_the_retry_requests(tmp_path):
    items, dirs = _round_files(tmp_path, [_verdict("a", False, "compile", "F")])
    with pytest.raises(ValueError, match=r"attempt1.verdicts.jsonl holds 1 verdicts for 2 items"):
        main(["report", "--items", str(items), "--out", str(tmp_path / "r.json"), *dirs])
    with pytest.raises(ValueError, match="holds 1 verdicts for 2 items"):
        main(
            [
                "requests",
                "--system",
                "qwen3.5-9b",
                "--items",
                str(items),
                "--attempt",
                "2",
                "--out",
                str(tmp_path / "q.json"),
                *dirs,
            ]
        )


def test_score_exits_1_on_a_harness_or_source_failure_and_names_the_failures(tmp_path, monkeypatch, capsys):
    items, dirs = _round_files(tmp_path, [])
    summary = {"n": 2, "pass_rate": 0.0, "failures": {"harness": 1, "source": 0}}
    monkeypatch.setattr("postluminal.probe.score_file", lambda *a, **k: summary)
    assert main(["score", "--items", str(items), *dirs]) == 1
    assert '"failures": {"harness": 1' in capsys.readouterr().out
    summary["failures"]["harness"] = 0
    assert main(["score", "--items", str(items), *dirs]) == 0


def test_a_short_converter_verdict_file_is_refused_by_the_report(tmp_path):
    items, dirs = _round_files(tmp_path, [_verdict("a", True), _verdict("b", True)])
    write_jsonl(tmp_path / "results" / "converter" / "attempt1.verdicts.jsonl", [_verdict("a", True)])
    with pytest.raises(ValueError, match=r"converter/attempt1.verdicts.jsonl holds 1 verdicts for 2 items"):
        main(["report", "--items", str(items), "--out", str(tmp_path / "r.json"), *dirs])
