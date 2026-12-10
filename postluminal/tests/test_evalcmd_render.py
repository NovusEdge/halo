"""The eval command end to end on the real renderers and generator, against a scripted server."""

import json

import pytest
from fakes import FakeServer, reply

from postluminal import evalcmd
from postluminal.evalcmd import main

pytestmark = pytest.mark.render


def test_the_eval_command_scores_fresh_items_and_writes_its_summary(tmp_path, monkeypatch):
    configs = tmp_path / "configs"
    (configs / "v").mkdir(parents=True)
    (configs / "chosen.txt").write_text("v\n")
    (configs / "v" / "variant.json").write_text(json.dumps({"request_extra_body": {}, "canary_prompt_tokens": 10}))
    (configs / "v" / "vllm.args").write_text("--max-model-len\n16384\n")
    monkeypatch.setattr(evalcmd, "CONFIGS_DIR", configs)
    broken = "```glsl\nshader_type canvas_item;\nvoid fragment() {\n    COLOR = vec4(1.0)\n}\n```"
    models = {"/v1/models": (200, {"data": [{"id": "m", "max_model_len": 16384}]})}
    server = FakeServer([(200, reply(broken))] * 40, get=models)
    try:
        code = main(
            [
                "run",
                "--base-url",
                server.url,
                "--model",
                "m",
                "--fresh",
                "2",
                "--sets",
                "",
                "--workers",
                "2",
                "--extra-body",
                "{}",
                "--cache",
                str(tmp_path / "cache"),
                "--out",
                str(tmp_path / "out"),
            ]
        )
    finally:
        server.close()
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    fresh = summary["sets"]["fresh-s1"]
    assert code == 0 and fresh["n"] == 2 and fresh["model"]["pass_at_1"] == 0.0
    assert fresh["model"]["mean_attempts"] == 3.0 and fresh["converter"]["pass_at_1"] >= 0.0
    environment = summary["environment"]
    assert environment["mesa_measured_cross_host"] == "25.2.8-0ubuntu0.24.04.5"
    assert all("llvmpipe" in name for name in environment["renderers"].values())
    assert environment["server"] == {"vllm_version": None, "max_model_len": 16384, "canary_prompt_tokens": 10}
    assert summary["fresh_pooled"]["n"] == 2
