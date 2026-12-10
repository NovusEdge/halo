import json

import pytest

from postluminal import gguf
from postluminal.evalcmd import MIN_MODEL_LEN
from postluminal.prompts import SYSTEM_PROMPT


def test_the_modelfile_has_no_default_system_prompt_and_pins_decoding():
    text = gguf.modelfile("model-Q4_K_M.gguf")
    assert text.startswith("FROM ./model-Q4_K_M.gguf\n")
    assert f'SYSTEM """{SYSTEM_PROMPT}"""' in text
    assert "PARAMETER temperature 0\n" in text
    assert f"PARAMETER num_ctx {MIN_MODEL_LEN}\n" in text
    assert "Le Chat" not in text and "currentDate" not in text
    assert "[SYSTEM_PROMPT]{{ .Content }}[/SYSTEM_PROMPT]" in text
    assert "[INST]{{ .Content }}[/INST]" in text


def test_the_canary_request_is_the_eval_commands_canary():
    request = gguf.canary_request()
    assert request.row_id == gguf.CANARY_ID
    assert request.messages[0]["content"] == SYSTEM_PROMPT
    assert "mainImage" in request.messages[1]["content"]


def test_mcnemar_exact():
    assert gguf.mcnemar_exact(0, 0) == 1.0
    assert gguf.mcnemar_exact(5, 0) == 0.0625
    assert gguf.mcnemar_exact(3, 3) == 1.0


def _run(passed_at, failure=None):
    return {"passed_at": passed_at, "verdicts": [{"failure": failure}]}


def _verdict(passed, failure=None):
    return {"passed": passed, "failure": failure}


def test_compare_leaves_out_harness_faults_and_counts_discordant_items():
    merged = {
        "a": _run(1),
        "b": _run(1),
        "c": _run(None, "mismatch"),
        "d": _run(None, "harness"),
        "e": _run(2, "compile"),
    }
    quant = {
        "a": _verdict(True),
        "b": _verdict(False, "compile"),
        "c": _verdict(True),
        "d": _verdict(True),
        "e": _verdict(False, "transport"),
    }
    report = gguf.compare(merged, quant, ["a", "b", "c", "d", "e"])
    assert report["n"] == 3 and report["left_out"] == 2
    assert (report["merged_pass"], report["gguf_pass"], report["merged_only"], report["gguf_only"]) == (2, 2, 1, 1)
    assert report["within_tolerance"] is True


def _gguf_losing(lost: int) -> dict:
    ids = [f"i{k}" for k in range(10)]
    merged = {i: _run(1) for i in ids}
    quant = {i: _verdict(k < 10 - lost, None if k < 10 - lost else "mismatch") for k, i in enumerate(ids)}
    return gguf.compare(merged, quant, ids)


def test_compare_flags_a_quantization_that_loses_more_than_the_tolerance():
    assert _gguf_losing(gguf.MAX_ITEMS_LOST + 1)["within_tolerance"] is False


def test_compare_accepts_a_quantization_that_loses_exactly_the_tolerance():
    assert _gguf_losing(gguf.MAX_ITEMS_LOST)["within_tolerance"] is True


def test_compare_cli_refuses_items_without_a_verdict(tmp_path):
    (tmp_path / "items.jsonl").write_text(json.dumps({"id": "a"}) + "\n" + json.dumps({"id": "b"}) + "\n")
    (tmp_path / "runs.jsonl").write_text("\n".join(json.dumps({"item_id": i} | _run(1)) for i in "ab") + "\n")
    (tmp_path / "verdicts.jsonl").write_text(json.dumps({"item_id": "a"} | _verdict(True)) + "\n")
    args = ["compare", "--items", str(tmp_path / "items.jsonl"), "--merged-runs", str(tmp_path / "runs.jsonl")]
    args += ["--gguf-verdicts", str(tmp_path / "verdicts.jsonl"), "--label", "Q4_K_M", "--gguf-file", "m.gguf"]
    with pytest.raises(ValueError):
        gguf.main([*args, "--out", str(tmp_path / "out.json")])
    assert not (tmp_path / "out.json").exists()


def test_compare_cli_refuses_items_without_a_merged_run(tmp_path):
    (tmp_path / "items.jsonl").write_text(json.dumps({"id": "a"}) + "\n" + json.dumps({"id": "b"}) + "\n")
    (tmp_path / "runs.jsonl").write_text(json.dumps({"item_id": "a"} | _run(1)) + "\n")
    (tmp_path / "verdicts.jsonl").write_text(
        "\n".join(json.dumps({"item_id": i} | _verdict(True)) for i in "ab") + "\n"
    )
    args = ["compare", "--items", str(tmp_path / "items.jsonl"), "--merged-runs", str(tmp_path / "runs.jsonl")]
    args += ["--gguf-verdicts", str(tmp_path / "verdicts.jsonl"), "--label", "Q4_K_M", "--gguf-file", "m.gguf"]
    with pytest.raises(ValueError, match="no merged-model run"):
        gguf.main([*args, "--out", str(tmp_path / "out.json")])
    assert not (tmp_path / "out.json").exists()


def test_compare_cli_merges_labels_into_one_file(tmp_path):
    (tmp_path / "items.jsonl").write_text(json.dumps({"id": "a"}) + "\n")
    (tmp_path / "runs.jsonl").write_text(json.dumps({"item_id": "a"} | _run(1)) + "\n")
    (tmp_path / "verdicts.jsonl").write_text(json.dumps({"item_id": "a"} | _verdict(True)) + "\n")
    base = ["compare", "--items", str(tmp_path / "items.jsonl"), "--merged-runs", str(tmp_path / "runs.jsonl")]
    base += [
        "--gguf-verdicts",
        str(tmp_path / "verdicts.jsonl"),
        "--gguf-file",
        "m.gguf",
        "--out",
        str(tmp_path / "o.json"),
    ]
    assert gguf.main([*base, "--label", "Q4_K_M"]) == 0
    assert gguf.main([*base, "--label", "Q8_0"]) == 0
    assert set(json.loads((tmp_path / "o.json").read_text())) == {"Q4_K_M", "Q8_0"}
