import json
from pathlib import Path

import pytest
from fakes import FakeServer, reply

from postluminal import cli

HANDPORTS = Path(__file__).parents[1] / "handports"
GOOD = (HANDPORTS / "01_gradient_time.gdshader").read_text()
BROKEN = "shader_type canvas_item;\nvoid fragment() {\n    COLOR = vec4(1.0)\n}\n"


@pytest.fixture
def shader(tmp_path):
    path = tmp_path / "gradient.glsl"
    path.write_text((HANDPORTS / "01_gradient_time.glsl").read_text())
    return path


def _fake_scorer(**_):
    def score(items, rows):
        return [
            {
                "item_id": item["id"],
                "passed": row["raw"] == GOOD,
                "failure": None if row["raw"] == GOOD else "compile",
                "feedback": "compile: error at line 3: Expected ';'",
            }
            for item, row in zip(items, rows, strict=True)
        ]

    return score


def _port(monkeypatch, shader, script):
    monkeypatch.setattr(cli, "renderer_scorer", _fake_scorer)
    server = FakeServer(script)
    try:
        code = cli.main(["port", str(shader), "--model", "m", "--base-url", server.url])
    finally:
        server.close()
    return code, server.requests


def test_a_repaired_port_is_written_after_the_feedback(monkeypatch, shader, capsys):
    code, requests = _port(monkeypatch, shader, [(200, reply(BROKEN)), (200, reply(GOOD))])
    report = json.loads(capsys.readouterr().out)
    assert code == 0 and report == {"passed": True, "attempts": 2, "out": str(shader.with_suffix(".gdshader"))}
    assert shader.with_suffix(".gdshader").read_text() == GOOD
    assert "Expected ';'" in requests[1]["body"]["messages"][-1]["content"]


def test_a_port_that_never_compiles_is_asked_ten_times_the_last_seven_exploring_and_exits_one(
    monkeypatch, shader, capsys
):
    code, requests = _port(monkeypatch, shader, [(200, reply(BROKEN))] * 10)
    report = json.loads(capsys.readouterr().out)
    assert code == 1 and len(requests) == 10 and report["attempts"] == 10
    assert [r["body"]["temperature"] for r in requests] == [0.0] * 3 + [0.7] * 7
    assert [r["body"]["seed"] for r in requests] == [0, 0, 0, *range(4, 11)]
    assert not shader.with_suffix(".gdshader").exists()
    assert Path(report["out"]).read_text() == BROKEN and report["feedback"].startswith("compile:")


def test_the_attempts_option_still_caps_the_loop(monkeypatch, shader, capsys):
    monkeypatch.setattr(cli, "renderer_scorer", _fake_scorer)
    server = FakeServer([(200, reply(BROKEN))] * 3)
    try:
        code = cli.main(["port", str(shader), "--model", "m", "--base-url", server.url, "--attempts", "3"])
    finally:
        server.close()
    assert code == 1 and len(server.requests) == 3 and json.loads(capsys.readouterr().out)["attempts"] == 3


def test_a_paid_provider_is_refused_without_a_priced_cap(monkeypatch, shader, capsys):
    monkeypatch.setattr(cli, "renderer_scorer", _fake_scorer)
    assert cli.main(["port", str(shader), "--model", "m", "--provider", "openai"]) == 2
    assert "refusing to call openai without --max-usd" in capsys.readouterr().err
