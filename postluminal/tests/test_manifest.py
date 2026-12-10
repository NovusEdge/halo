import copy
import json

import yaml

from postluminal import manifest

TEMPLATE = {
    "schema": 1, "track": "", "partner_tracks": [], "title": "", "description": "", "base_commit": "",
    "run": {"command": "", "config": "", "gpus": 1, "hardware": "", "minutes": None},
    "result": {"metric": "", "unit": "", "baseline": None, "value": None, "repeats": None, "seed": None, "conditions": "", "points": []},
    "optimization": {"category": "", "dataset": "", "subset": "", "dataset_reason": "", "post": ""},
    "finetune": dict.fromkeys(("checkpoint", "recipe", "command", "dataset", "dataset_code", "eval_command", "eval_data", "post"), "") | {"generated_with": []},
    "partner": {"used": "", "url": "", "video": ""},
    "final_review": False, "trajectories": [], "builds_on": [], "writeup": "", "artifacts": [], "agents": [],
    "notes": "", "limitations": "", "extra": {},
}  # fmt: skip


def _complete():
    m = copy.deepcopy(TEMPLATE)
    m.update(track="ft-mistral", partner_tracks=["modal"], title="T", description="Pass rate 0.2728 to 0.61.",
             base_commit="a" * 40, final_review=True, writeup="https://huggingface.co/spaces/NovusEdge/postluminal",
             trajectories=["https://huggingface.co/datasets/NovusEdge/postluminal-trajectories"],
             agents=[{"name": "Claude Code", "model": "claude-x"}], limitations="L", extra={"model": "m/base"})  # fmt: skip
    m["run"].update(command="bash run.sh", gpus=1, hardware="H100", minutes=95)
    m["result"].update(metric="pass", unit="fraction", baseline=0.2728, value=0.61, repeats=3, seed=0, conditions="c",
                       points=[{"label": "fresh s1", "baseline": 0.28, "value": 0.6}])  # fmt: skip
    m["finetune"].update(checkpoint="https://huggingface.co/NovusEdge/x", recipe="r.yaml", command="bash retrain.sh",
                         dataset="https://huggingface.co/datasets/NovusEdge/y", dataset_code="c.py",
                         generated_with=["Nebius Token Factory: k"], eval_command="bash run.sh",
                         eval_data="https://huggingface.co/datasets/NovusEdge/z", post="https://x.com/NovusEdge/status/123")  # fmt: skip
    m["partner"].update(used="Modal for training", url="https://huggingface.co/spaces/NovusEdge/postluminal")
    return m


def test_the_complete_fixture_passes():
    assert manifest.shape_problems(TEMPLATE, _complete()) == []
    assert manifest.complete_problems(_complete(), "m/base") == []


def test_a_key_the_template_lacks_is_refused():
    m = _complete()
    m["run"]["seconds"] = 3
    assert any("run.seconds" in p for p in manifest.shape_problems(TEMPLATE, m))


def test_a_quoted_number_is_refused():
    m = _complete()
    m["result"]["baseline"] = "0.2728"
    assert any("result.baseline" in p for p in manifest.shape_problems(TEMPLATE, m))
    m = _complete()
    m["result"]["points"][0]["value"] = "0.6"
    assert any("points" in p for p in manifest.shape_problems(TEMPLATE, m))


def test_extra_values_must_be_strings():
    m = _complete()
    m["extra"]["gguf_quants"] = 2
    assert any("extra.gguf_quants" in p for p in manifest.shape_problems(TEMPLATE, m))


def test_complete_wants_every_judged_field():
    m = _complete()
    m["finetune"]["post"] = ""
    m["result"]["repeats"] = 2
    m["run"]["hardware"] = "A100"
    m["extra"]["model"] = "other/model"
    problems = manifest.complete_problems(m, "m/base")
    for field in ("finetune.post", "result.repeats", "run.hardware", "extra.model"):
        assert any(field in p for p in problems), field


def test_description_numbers_must_be_in_the_manifest():
    m = _complete()
    assert manifest.number_problems("Base 27.3%, ours 61.0%, Godot 4.7.2, llama.cpp v1.1.1, 0.2728.", m) == []
    assert manifest.number_problems("Ours 63.5%.", m) == ["63.5%"]


def test_final_check_reads_the_base_model_from_hub_names_not_the_template(tmp_path, capsys):
    hub_names = tmp_path / "hub_names.json"
    hub_names.write_text(json.dumps({"base_model": "m/base"}))
    template, submission = tmp_path / "t.yaml", tmp_path / "S.md"
    template.write_text(yaml.safe_dump(TEMPLATE))
    submission.write_text("Pass rate 0.61.")
    good, bad = tmp_path / "good.yaml", tmp_path / "bad.yaml"
    good.write_text(yaml.safe_dump(_complete()))
    wrong = _complete()
    wrong["extra"]["model"] = "other/model"
    bad.write_text(yaml.safe_dump(wrong))
    argv = [
        "check",
        "--template",
        str(template),
        "--submission",
        str(submission),
        "--hub-names",
        str(hub_names),
        "--final",
        "--manifest",
    ]
    assert manifest.main([*argv, str(good)]) == 0
    assert manifest.main([*argv, str(bad)]) == 1
    assert "extra.model must be m/base" in capsys.readouterr().out
