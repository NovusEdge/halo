"""The Godot editor addon: its prompt file against the frozen prompts, its port loop and dock against a scripted
Ollama, its reply parsing and compiled text against the harness's, its plugin in a headless editor, and (render) its
verdicts and feedback against the harness's own renderer. Tests that run Godot skip where no `godot` is on PATH."""

import json
import os
import re
import shutil
import socket
import subprocess
from pathlib import Path

import pytest
from fakes import FakeServer

from postluminal import PROJECT_DIR, editor_addon, godot_facts
from postluminal.batch import GODOT_PROJECT
from postluminal.contract import ContractError, MalformedShaderType, rewrite_time
from postluminal.feedback import CompileError, format_feedback
from postluminal.godot_renderer import XVFB_SCREEN, GodotRenderer
from postluminal.prompts import extract_port, first_messages, retry_messages
from postluminal.reference import PINNED_RENDER_ENV
from postluminal.render_spec import render_spec_for

ADDON_PROJECT = PROJECT_DIR / "godot_addon"
ADDON_DIR = editor_addon.ADDON_DIR
REPO_ROOT = PROJECT_DIR.parent
ORIGIN = godot_facts.FRAGCOORD_Y_BELOW_1_IS
GODOT_SECONDS = 120
SOURCE = (
    "\n\nvoid mainImage(out vec4 fragColor, in vec2 fragCoord) {\n"
    "    fragColor = vec4(fragCoord / iResolution.xy, 0.5 + 0.5 * sin(iTime), 1.0);\n}\n\n"
)
GOOD = (
    "shader_type canvas_item;\nvoid fragment() {\n    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;\n"
    "    COLOR = vec4(FRAGCOORD.xy / res, 0.5 + 0.5 * sin(TIME), 1.0);\n}\n"
)
TYPE_ERROR = "shader_type canvas_item;\nvoid fragment() {\n    float x = 2;\n    COLOR = vec4(x);\n}\n"
NO_SHADER_TYPE = "void fragment() {\n    COLOR = vec4(1.0);\n}\n"
# Replies that take each branch of prompts.extract_port.
REPLIES = [
    f"```glsl\n{GOOD}```",
    f"Here is the port.\n```glsl\n{GOOD}```\nIt keeps the maths.",
    f"<think>draft:\n```glsl\nnot this\n```\n</think>\n```glsl\n{GOOD}```",
    f"  <think>a</think>\n```glsl\n{GOOD}```",
    "<think>a reply cut off while thinking",
    f"```glsl\n{GOOD}",
    f"   ```glsl\n{GOOD}```",
    f"    ```glsl\n{GOOD}```",
    f"Use a ``` fence.\n```\n{GOOD}```",
    GOOD,
    "",
]
# Ports that take each branch of contract.rewrite_time.
PORTS = [
    GOOD,
    TYPE_ERROR,
    NO_SHADER_TYPE,
    "shader_type spatial;\nvoid fragment() {}\n",
    "shader_type canvas_item\nvoid fragment() {\n    COLOR = vec4(1.0);\n}\n",
    "shader_type canvas_item;\nuniform float postluminal_time;\nvoid fragment() {}\n",
    "// shader_type spatial; TIME\n/* TIME */ shader_type canvas_item;\n"
    "void fragment() {\n    float TIMEX = TIME + 1e5;\n    COLOR = vec4(TIMEX);\n}\n",
]
# One port per kind of compile failure the models make (set 2's failure breakdown), then the contract's refusals.
BROKEN = [
    TYPE_ERROR,
    "shader_type canvas_item;\nvoid fragment() {\n    COLOR = vec4(SCREEN_SIZE, 0.0, 1.0);\n}\n",
    "shader_type canvas_item;\nvec2 res() { return 1.0 / SCREEN_PIXEL_SIZE; }\n"
    "void fragment() { COLOR = vec4(res(), 0.0, 1.0); }\n",
    "shader_type canvas_item;\nuniform float TIME;\nvoid fragment() { COLOR = vec4(TIME); }\n",
    "shader_type canvas_item;\nvoid fragment() {\n    TIME = 1.0;\n    COLOR = vec4(1.0);\n}\n",
    "shader_type canvas_item;\nconst float PI = 3.14159;\nvoid fragment() { COLOR = vec4(PI); }\n",
    "shader_type canvas_item;\nvoid fragment() {\n    float f(float x) { return x; }\n    COLOR = vec4(1.0);\n}\n",
    "shader_type canvas_item;\nvoid fragment() {\n    COLOR = vec4(1.0)\n}\n",
    *PORTS[2:6],
]
HANDPORTS = sorted((PROJECT_DIR / "handports").glob("*.gdshader"))
NETWORK = re.compile(
    r"\b(HTTPRequest|HTTPClient|StreamPeerTCP|StreamPeerTLS|PacketPeerUDP|TCPServer|UDPServer|WebSocketPeer"
    r"|WebRTCPeerConnection|ENetConnection|JavaScriptBridge)\b|OS\.(execute|create_process|shell_open)"
)


def ollama(text: str, prompt_tokens: int = 700, done_reason: str = "stop") -> tuple[int, dict]:
    """A non-streamed /api/chat answer."""
    message = {"role": "assistant", "content": text}
    body = {"model": "postluminal", "message": message, "done": True, "done_reason": done_reason}
    return 200, body | {"prompt_eval_count": prompt_tokens, "eval_count": 50}


def fenced(port: str) -> str:
    return f"```glsl\n{port}```"


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _harness_code(port: str) -> dict:
    """contract.rewrite_time's outcome in the shape port_loop.gd's harness_code returns."""
    try:
        return {"code": rewrite_time(port)}
    except MalformedShaderType:
        return {"code": port}
    except ContractError as error:
        return {"line": error.line, "message": str(error)}


@pytest.fixture
def godot() -> str:
    path = shutil.which("godot")
    if path is None:
        pytest.skip("no godot on PATH")
    return path


def _godot_env(tmp_path: Path) -> dict[str, str]:
    """Godot writes editor settings, logs and caches under the XDG directories; tests keep them under tmp_path."""
    homes = {f"XDG_{kind.upper()}_HOME": str(tmp_path / "xdg" / kind) for kind in ("config", "data", "cache")}
    return os.environ | homes


def _project(tmp_path: Path) -> Path:
    """A copy of the addon project: Godot writes its .godot cache and .uid files into the project it opens."""
    copy = tmp_path / "addon_project"
    shutil.copytree(ADDON_PROJECT, copy, ignore=shutil.ignore_patterns(".godot"), dirs_exist_ok=True)
    return copy


def _drive(tmp_path: Path, launch: list[str], *args: str, env: dict[str, str] | None = None) -> dict:
    """Runs tests/port_driver.gd in a copy of the project and returns the JSON object it wrote."""
    out = tmp_path / "driver_out.json"
    driver = ["--path", str(_project(tmp_path)), "-s", "res://tests/port_driver.gd", "--", *args, "--out", str(out)]
    done = subprocess.run(
        [*launch, *driver], env=env or _godot_env(tmp_path), capture_output=True, text=True, timeout=GODOT_SECONDS
    )
    assert done.returncode == 0 and out.exists(), (done.stdout + done.stderr)[-4000:]
    return json.loads(out.read_text())


def _port(godot: str, tmp_path: Path, script: list) -> tuple[dict, list[dict]]:
    """Ports SOURCE against a scripted Ollama; returns the loop's result and the request bodies Ollama received."""
    source = tmp_path / "source.glsl"
    source.write_text(SOURCE)
    server = FakeServer(script)
    try:
        base_url = server.url.removesuffix("/v1")
        args = ["port", "--base-url", base_url, "--model", "postluminal", "--source", str(source)]
        result = _drive(tmp_path, [godot, "--headless"], *args)
    finally:
        server.close()
    assert {request["path"] for request in server.requests} <= {"/api/chat"}
    return result, [request["body"] for request in server.requests]


def _dock(godot: str, tmp_path: Path, script: list, save_as: Path) -> dict:
    source = tmp_path / "source.glsl"
    source.write_text(SOURCE)
    server = FakeServer(script)
    try:
        base_url = server.url.removesuffix("/v1")
        args = ["dock", "--base-url", base_url, "--source", str(source), "--save", str(save_as)]
        return _drive(tmp_path, [godot, "--headless"], *args)
    finally:
        server.close()


def test_the_prompt_file_is_generated_from_the_frozen_prompts():
    assert editor_addon.PROMPT_FILE.read_text() == editor_addon.prompt_file(), (
        "prompt_text.gd is stale: run `uv run python -m postluminal.editor_addon`"
    )


def test_the_prompt_file_holds_the_harness_turns_with_one_slot_each():
    constants = editor_addon.constants()
    asked = constants["FIRST_USER_TEMPLATE"].replace(constants["SOURCE_SLOT"], SOURCE.strip())
    assert [constants["SYSTEM_PROMPT"], asked] == [m["content"] for m in first_messages(SOURCE, "rulebook", ORIGIN)]
    assert constants["FIRST_USER_TEMPLATE"].count(constants["SOURCE_SLOT"]) == 1
    assert constants["RETRY_USER_TEMPLATE"].count(constants["FEEDBACK_SLOT"]) == 1


@pytest.mark.skipif(not (REPO_ROOT / "LICENSE").exists(), reason="only the postluminal/ tree was copied here")
def test_the_addon_folder_carries_the_repositorys_licence():
    assert (ADDON_DIR / "LICENSE.txt").read_bytes() == (REPO_ROOT / "LICENSE").read_bytes()
    assert (ADDON_DIR / "APACHE-2.0.txt").read_bytes() == (REPO_ROOT / "APACHE-2.0.txt").read_bytes()


def test_the_addon_talks_only_to_ollamas_chat_endpoint():
    sources = {path.name: path.read_text() for path in ADDON_DIR.glob("*.gd")}
    assert {name for name, text in sources.items() if NETWORK.search(text)} == {"port_loop.gd"}
    assert sources["port_loop.gd"].count(".request(") == 1 and '+ "/api/chat"' in sources["port_loop.gd"]
    addresses = set(re.findall(r"\b[a-z]+://[^\s\"')]*", "\n".join(sources.values())))
    assert {address for address in addresses if not address.startswith("res://")} == {"http://127.0.0.1:11434"}


def test_the_default_model_is_the_one_the_gguf_card_creates():
    created = re.search(r"ollama create (\S+) -f", (PROJECT_DIR / "src" / "postluminal" / "cards.py").read_text())
    assert f'const DEFAULT_MODEL := "{created.group(1)}"' in (ADDON_DIR / "port_loop.gd").read_text()


def test_reply_parsing_and_the_compiled_text_match_the_harness(godot, tmp_path):
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps({"extract_port": REPLIES, "harness_code": PORTS}))
    result = _drive(tmp_path, [godot, "--headless"], "functions", "--cases", str(cases))
    assert result["extract_port"] == [extract_port(reply) for reply in REPLIES]
    assert result["harness_code"] == [_harness_code(port) for port in PORTS]


def test_the_first_request_is_the_eval_commands_question_and_decoding(godot, tmp_path):
    reply = REPLIES[1]
    result, bodies = _port(godot, tmp_path, [ollama(reply)])
    constants = editor_addon.constants()
    [body] = bodies
    assert body["messages"] == first_messages(SOURCE, "rulebook", ORIGIN)
    assert (body["model"], body["stream"]) == ("postluminal", False)
    decoding = {"temperature": 0, "num_predict": constants["MAX_TOKENS"], "num_ctx": constants["CONTEXT_TOKENS"]}
    assert body["options"] == decoding
    assert result["compiled"] is True and result["port"] == extract_port(reply)
    assert [(attempt["attempt"], attempt["prompt_tokens"]) for attempt in result["attempts"]] == [(1, 700)]


def test_a_contract_refusal_goes_back_in_the_harness_words(godot, tmp_path):
    first = fenced(NO_SHADER_TYPE)
    result, bodies = _port(godot, tmp_path, [ollama(first), ollama(fenced(GOOD))])
    refusal = _harness_code(NO_SHADER_TYPE)
    errors = [CompileError(refusal["line"], refusal["message"], None)]
    feedback = format_feedback(NO_SHADER_TYPE, errors, None, [], [], None)
    assert bodies[1]["messages"] == retry_messages(SOURCE, "rulebook", ORIGIN, first, feedback)
    assert [attempt["compiled"] for attempt in result["attempts"]] == [False, True] and result["compiled"] is True


def test_a_godot_compile_error_goes_back_with_its_line_and_the_models_text(godot, tmp_path):
    first = fenced(TYPE_ERROR)
    result, bodies = _port(godot, tmp_path, [ollama(first), ollama(fenced(GOOD))])
    feedback = result["attempts"][0]["feedback"]
    assert re.fullmatch(r"compile: error at line 3: \S.*\n  > float x = 2;", feedback), feedback
    assert bodies[1]["messages"] == retry_messages(SOURCE, "rulebook", ORIGIN, first, feedback)


def _broken_replies(count: int) -> list[str]:
    return [fenced(TYPE_ERROR.replace("= 2;", f"= {n};")) for n in range(2, 2 + count)]


def test_the_loop_limits_come_from_the_harness_loop():
    constants = editor_addon.constants()
    assert (constants["ATTEMPTS"], constants["COMPILE_ATTEMPTS"], constants["EXPLORE_TEMPERATURE"]) == (3, 10, 0.7)


def test_the_last_port_is_kept_and_not_called_compiled_when_ten_attempts_did_not_compile(godot, tmp_path):
    replies = _broken_replies(11)
    result, bodies = _port(godot, tmp_path, [ollama(reply) for reply in [*replies, fenced(GOOD)]])
    assert len(bodies) == len(result["attempts"]) == editor_addon.constants()["COMPILE_ATTEMPTS"]
    assert result["compiled"] is False and "error" not in result and result["port"] == extract_port(replies[9])


def test_attempts_after_the_third_sample_at_the_exploring_temperature_with_the_attempt_as_seed(godot, tmp_path):
    result, bodies = _port(godot, tmp_path, [ollama(reply) for reply in _broken_replies(10)])
    assert [body["options"]["temperature"] for body in bodies] == [0] * 3 + [0.7] * 7
    assert ["seed" in body["options"] for body in bodies[:3]] == [False] * 3
    assert [body["options"]["seed"] for body in bodies[3:]] == list(range(4, 11))
    assert [body["options"]["num_predict"] for body in bodies] == [editor_addon.constants()["MAX_TOKENS"]] * 10


def test_a_port_that_has_not_compiled_after_three_attempts_goes_on_and_stops_at_the_first_compile(godot, tmp_path):
    script = [ollama(reply) for reply in [*_broken_replies(4), fenced(GOOD), fenced(GOOD)]]
    result, bodies = _port(godot, tmp_path, script)
    assert len(bodies) == len(result["attempts"]) == 5
    assert [attempt["compiled"] for attempt in result["attempts"]] == [False] * 4 + [True]
    assert result["compiled"] is True and result["port"] == extract_port(fenced(GOOD))
    assert bodies[4]["options"]["temperature"] == 0.7 and bodies[4]["options"]["seed"] == 5


def test_a_port_that_compiles_by_the_third_attempt_stops_there(godot, tmp_path):
    script = [ollama(reply) for reply in [*_broken_replies(2), fenced(GOOD), fenced(GOOD)]]
    result, bodies = _port(godot, tmp_path, script)
    assert len(bodies) == 3 and result["compiled"] is True
    assert {body["options"]["temperature"] for body in bodies} == {0}


def test_an_empty_reply_asks_the_first_question_again(godot, tmp_path):
    result, bodies = _port(godot, tmp_path, [ollama(""), ollama(fenced(GOOD))])
    assert bodies[1]["messages"] == first_messages(SOURCE, "rulebook", ORIGIN)
    assert result["compiled"] is True


def test_an_ollama_error_ends_the_loop_without_a_retry(godot, tmp_path):
    result, bodies = _port(godot, tmp_path, [(404, {"error": "model 'postluminal' not found"})])
    assert len(bodies) == 1 and result["attempts"] == [] and result["compiled"] is False
    assert "HTTP 404" in result["error"] and "not found" in result["error"]


def test_no_server_is_an_error_and_not_a_hang(godot, tmp_path):
    source = tmp_path / "source.glsl"
    source.write_text(SOURCE)
    base_url = f"http://127.0.0.1:{_closed_port()}"
    result = _drive(tmp_path, [godot, "--headless"], "port", "--base-url", base_url, "--source", str(source))
    assert "no answer" in result["error"] and result["attempts"] == []


def test_the_dock_ports_saves_and_offers_apply(godot, tmp_path):
    reply = fenced(GOOD)
    result = _dock(godot, tmp_path, [ollama(reply)], tmp_path / "shaders" / "wave.gdshader")
    assert (tmp_path / "shaders" / "wave.gdshader").read_text() == extract_port(reply)
    assert result["apply_enabled"] is True and "Godot compiles this port" in result["log"]


def test_the_dock_keeps_a_port_that_never_compiled_apart(godot, tmp_path):
    result = _dock(godot, tmp_path, [ollama(fenced(TYPE_ERROR))] * 3, tmp_path / "wave.gdshader")
    assert (tmp_path / "wave.failed.gdshader").read_text() == TYPE_ERROR
    assert not (tmp_path / "wave.gdshader").exists() and result["apply_enabled"] is False


def test_the_plugin_adds_its_dock_in_the_editor(godot, tmp_path):
    project = _project(tmp_path)
    command = [godot, "--headless", "--editor", "--quit-after", "200", "--path", str(project)]
    done = subprocess.run(command, env=_godot_env(tmp_path), capture_output=True, text=True, timeout=GODOT_SECONDS)
    log = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in log and "addons/postluminal" not in log, log[-4000:]
    # The editor saves its dock layout on exit, naming each dock it holds.
    assert "Postluminal" in (project / ".godot" / "editor" / "editor_layout.cfg").read_text()


@pytest.fixture(scope="module")
def harness_godot(tmp_path_factory):
    with GodotRenderer(GODOT_PROJECT, tmp_path_factory.mktemp("harness"), timeout_s=10.0) as renderer:
        yield renderer


def _harness_check(renderer: GodotRenderer, port: str) -> dict:
    """batch.score_job's compile verdict and feedback for one port."""
    result = renderer.render(port, render_spec_for(1, False))
    if result.frames is not None:
        return {"compiled": True, "feedback": ""}
    return {"compiled": False, "feedback": format_feedback(port, result.compile_errors, None, [], [], None)}


@pytest.mark.render
def test_the_addon_judges_and_words_every_port_as_the_harness_does(godot, harness_godot, tmp_path):
    ports = [path.read_text() for path in HANDPORTS] + BROKEN
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps({"check_port": ports}))
    display = ["xvfb-run", "-a", "-s", f"-screen 0 {XVFB_SCREEN}", godot]
    renderer = ["--rendering-method", "gl_compatibility", "--rendering-driver", "opengl3", "--audio-driver", "Dummy"]
    env = _godot_env(tmp_path) | PINNED_RENDER_ENV
    result = _drive(tmp_path, [*display, *renderer], "functions", "--cases", str(cases), env=env)
    assert result["renderer"]["driver"] == "opengl3" and "llvmpipe" in result["renderer"]["adapter"]
    assert result["check_port"] == [_harness_check(harness_godot, port) for port in ports]
    assert [check["compiled"] for check in result["check_port"]] == [True] * len(HANDPORTS) + [False] * len(BROKEN)
