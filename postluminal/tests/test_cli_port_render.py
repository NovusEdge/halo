"""The port command end to end on the real renderers, against a scripted model."""

from pathlib import Path

import pytest
from fakes import FakeServer, reply

from postluminal import cli

pytestmark = pytest.mark.render
HANDPORTS = Path(__file__).parents[1] / "handports"
GOOD = (HANDPORTS / "01_gradient_time.gdshader").read_text()
BROKEN = "shader_type canvas_item;\nvoid fragment() {\n    COLOR = vec4(1.0)\n}\n"


def test_the_port_command_repairs_a_compile_error_and_ships_the_model_text(tmp_path):
    shader = tmp_path / "gradient.glsl"
    shader.write_text((HANDPORTS / "01_gradient_time.glsl").read_text())
    server = FakeServer([(200, reply(f"```glsl\n{BROKEN}```")), (200, reply(f"Fixed:\n```glsl\n{GOOD}```"))])
    try:
        code = cli.main(
            ["port", str(shader), "--model", "m", "--base-url", server.url, "--cache", str(tmp_path / "c")]
        )
    finally:
        server.close()
    assert code == 0 and shader.with_suffix(".gdshader").read_text() == GOOD
    retry = server.requests[1]["body"]["messages"][-1]["content"]
    assert retry.startswith("Your port did not pass.") and "compile: error at line" in retry
