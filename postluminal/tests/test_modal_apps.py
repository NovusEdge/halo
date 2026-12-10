"""The Modal apps run inside containers that lack `modal` on the laptop's venv and `postluminal` in the container, so
these tests load the app files against a stand-in `modal` whose decorators return the function unchanged."""

import contextlib
import importlib.util
import io
import json
import re
import sys
import tarfile
import types
from pathlib import Path

import pytest

from postluminal.evalcmd import MIN_MODEL_LEN

PKG = Path(__file__).parents[1]


class _Chain:
    """Any attribute is a call that returns the chain: `Image.from_registry(...).run_commands(...).env(...)`."""

    def __getattr__(self, name):
        return lambda *args, **kwargs: self


class _App:
    def __init__(self, *args, **kwargs):
        pass

    def function(self, **kwargs):
        return lambda fn: fn

    def local_entrypoint(self):
        return lambda fn: fn


@pytest.fixture
def fake_modal(monkeypatch):
    modal = types.ModuleType("modal")
    modal.__version__ = "0"
    modal.is_local = lambda: True
    modal.App = _App
    modal.Image = _Chain()
    modal.Volume = types.SimpleNamespace(from_name=lambda *args, **kwargs: _Chain())
    modal.Dict = types.SimpleNamespace(from_name=lambda *args, **kwargs: {})
    modal.Secret = types.SimpleNamespace(from_name=lambda *args, **kwargs: object())
    monkeypatch.setitem(sys.modules, "modal", modal)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def serve_app(fake_modal):
    return _load("pl_serve_app", PKG / "modal" / "serve.py")


@pytest.fixture
def train_app(fake_modal):
    return _load("pl_train_app", PKG / "modal" / "train.py")


def test_both_apps_load_and_keep_the_spend_import_to_the_laptop(serve_app, train_app, monkeypatch):
    assert serve_app.spend.reserve_stage and train_app.spend.reserve_stage
    monkeypatch.setattr(sys.modules["modal"], "is_local", lambda: False)
    container_side = _load("pl_serve_container", PKG / "modal" / "serve.py")
    assert not hasattr(container_side, "spend")


@pytest.fixture
def ship_app(fake_modal):
    return _load("pl_ship_app", PKG / "modal" / "ship.py")


def test_ship_loads_and_keeps_the_spend_import_to_the_laptop(ship_app, monkeypatch):
    assert ship_app.spend.reserve_stage
    monkeypatch.setattr(sys.modules["modal"], "is_local", lambda: False)
    container_side = _load("pl_ship_container", PKG / "modal" / "ship.py")
    assert not hasattr(container_side, "spend")


def test_only_the_upload_app_names_a_secret(fake_modal, monkeypatch):
    named = []
    monkeypatch.setattr(sys.modules["modal"].Secret, "from_name", lambda name, **kwargs: named.append(name))
    _load("pl_ship_secrets", PKG / "modal" / "ship.py")
    assert named == [], "a ship.py stage would fail to start until the upload secret exists"
    _load("pl_upload_secrets", PKG / "modal" / "upload.py")
    assert named == ["postluminal-hf-upload"]


def test_upload_refuses_a_public_repo_before_any_upload(fake_modal, monkeypatch):
    upload_app = _load("pl_upload_app", PKG / "modal" / "upload.py")
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        stdout = json.dumps({"private": False}) if command[1:3] == ["models", "info"] else ""
        return types.SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr(upload_app.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="exists and is public"):
        upload_app.upload_model("org/model", "/mnt/pl/merged/m", b"card", [])
    assert commands[0][:3] == ["hf", "repos", "create"] and "--private" in commands[0]
    assert not any(command[1] == "upload" for command in commands)


def test_the_ollama_check_refuses_a_modelfile_for_another_quant(ship_app, monkeypatch):
    started = []
    monkeypatch.setattr(ship_app.subprocess, "Popen", lambda *args, **kwargs: started.append(args))
    with pytest.raises(ValueError, match="m-Q8_0.gguf"):
        ship_app.ollama_answer("m", "Q8_0", "FROM ./m-Q4_K_M.gguf\n", b"", b"")
    assert not started


def test_the_addon_smoke_refuses_a_missing_modelfile_before_starting_ollama(ship_app, monkeypatch):
    started = []
    monkeypatch.setattr(ship_app.subprocess, "Popen", lambda *args, **kwargs: started.append(args))
    with pytest.raises(FileNotFoundError, match="Modelfile.Q4_K_M"):
        ship_app.addon_answer("no-such-model", "Q4_K_M", {"canary": "void mainImage() {}"})
    assert not started


def test_the_addon_smoke_installs_the_godot_the_eval_command_installs(ship_app):
    setup = dict(re.findall(r"^(GODOT_\w+)=(\S+)$", (PKG / "eval" / "setup.sh").read_text(), re.MULTILINE))
    assert setup["GODOT_URL"].replace("$GODOT_ZIP", setup["GODOT_ZIP"]) == ship_app.GODOT_URL
    assert setup["GODOT_SHA512"] == ship_app.GODOT_SHA512


def test_the_image_tags_agree_across_the_apps_the_eval_command_and_the_organisers_script():
    texts = {
        name: (PKG / path).read_text()
        for name, path in {
            "serve": "modal/serve.py",
            "train": "modal/train.py",
            "ship": "modal/ship.py",
            "evalcmd": "src/postluminal/evalcmd.py",
            "run.sh": "eval/run.sh",
        }.items()
    }
    vllm_tags = {name: set(re.findall(r"halo:(vllm-[\w.]+-[\d.]+)", text)) for name, text in texts.items()}
    halo_versions = {name: set(re.findall(r"halo:(?:hopper|\$ARCH)-([\d.]+)", text)) for name, text in texts.items()}
    assert vllm_tags["serve"] == vllm_tags["evalcmd"] == vllm_tags["run.sh"] and len(vllm_tags["serve"]) == 1
    assert halo_versions["serve"] == halo_versions["train"] == halo_versions["ship"] == halo_versions["run.sh"]
    assert len(halo_versions["serve"]) == 1
    assert next(iter(vllm_tags["serve"])).endswith("-" + next(iter(halo_versions["serve"])))


class _Server:
    def __init__(self):
        self.terminated = False
        self.returncode = None

    def poll(self):
        return None

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0


def _hang_in_loading(serve_app, monkeypatch, on_sleep=None):
    """vLLM that never answers /health, on a clock that only the sleeps advance."""
    server, clock, sleeps = _Server(), [0.0], []

    def sleep(seconds):
        sleeps.append(seconds)
        assert len(sleeps) < 1000, "the health loop never ended"
        clock[0] += seconds
        if on_sleep:
            on_sleep(len(sleeps))

    def refuse(*args, **kwargs):
        raise OSError("not yet")

    monkeypatch.setattr(serve_app.subprocess, "Popen", lambda *args, **kwargs: server)
    monkeypatch.setattr(serve_app.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(serve_app, "time", types.SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(serve_app, "servers", {})
    return server


def test_the_stop_flag_ends_a_server_that_never_became_healthy(serve_app, monkeypatch):
    server = _hang_in_loading(
        serve_app, monkeypatch, on_sleep=lambda n: n == 3 and serve_app.servers.update({"r1/stop": True})
    )
    result = serve_app.serve("r1", "m", "m", [], "key", 2)
    assert server.terminated and "stopped before vLLM was healthy" in result["error"]
    assert serve_app.servers["r1"] == result


def test_max_hours_ends_a_server_that_never_became_healthy(serve_app, monkeypatch):
    server = _hang_in_loading(serve_app, monkeypatch)
    result = serve_app.serve("r1", "m", "m", [], "key", 0.01)
    assert server.terminated and "error" in result


def test_start_sets_the_stop_flag_before_it_gives_up_on_a_server(serve_app, monkeypatch):
    ticks = iter(range(0, 10_000, 600))
    monkeypatch.setattr(serve_app, "time", types.SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda s: None))
    monkeypatch.setattr(serve_app, "servers", {})
    monkeypatch.setattr(serve_app, "serve", types.SimpleNamespace(spawn=lambda *args: None))
    monkeypatch.setattr(serve_app, "spend", types.SimpleNamespace(reserve_stage=lambda *a, **k: "stage-1"))
    with pytest.raises(SystemExit, match="no server for r1"):
        serve_app.start("r1", "some/model")
    assert serve_app.servers["r1/stop"] is True


def test_stop_ends_the_servers_stage(serve_app, monkeypatch, tmp_path):
    ended = []
    monkeypatch.setattr(serve_app, "servers", {})
    monkeypatch.setattr(serve_app, "SERVERS_DIR", tmp_path)
    monkeypatch.setattr(serve_app, "spend", types.SimpleNamespace(end_stage=ended.append))
    (tmp_path / "r1.json").write_text(json.dumps({"url": "u", "key": "k", "stage": "stage-1"}))
    serve_app.stop("r1")
    assert serve_app.servers["r1/stop"] is True and ended == ["stage-1"]


def _record_train_calls(train_app, monkeypatch, train_result):
    events = []

    def reserve_stage(name, hours, **resources):
        events.append(("reserve", name, hours, resources))
        return name

    def remote(label, result):
        def call(*args):
            events.append(("run", label))
            return dict(result)

        return types.SimpleNamespace(remote=call)

    monkeypatch.setattr(
        train_app,
        "spend",
        types.SimpleNamespace(reserve_stage=reserve_stage, end_stage=lambda stage: events.append(("end", stage))),
    )
    monkeypatch.setattr(train_app, "train_run", remote("train", train_result))
    monkeypatch.setattr(train_app, "merge_adapter", remote("merge", {"merge_returncode": 0, "merged": "/m"}))
    return events


def test_the_merge_is_its_own_cpu_call_with_its_own_reservation_after_training_returns(train_app, monkeypatch):
    events = _record_train_calls(train_app, monkeypatch, {"returncode": 0, "log_tail": ""})
    train_app.train("sft", "sft.yaml", "sft-b")
    kinds = [event[:2] for event in events]
    assert kinds == [
        ("reserve", "sft sft-b"),
        ("run", "train"),
        ("end", "sft sft-b"),
        ("reserve", "merge sft-b"),
        ("run", "merge"),
        ("end", "merge sft-b"),
    ]
    merge_reservation = events[3]
    assert merge_reservation[2] == train_app.MERGE_HOURS and "h100s" not in merge_reservation[3]
    assert train_app.TRAIN_HOURS == 4


@pytest.mark.parametrize(("smoke", "returncode"), [(True, 0), (False, 1)])
def test_no_merge_follows_a_smoke_run_or_a_failed_training(train_app, monkeypatch, smoke, returncode):
    events = _record_train_calls(train_app, monkeypatch, {"returncode": returncode, "log_tail": ""})
    with contextlib.suppress(SystemExit):
        train_app.train("sft", "sft.yaml", "sft-b", smoke=smoke)
    assert ("run", "merge") not in events and [e for e in events if e[0] == "reserve"] == events[:1]


def test_a_failed_remote_call_still_ends_its_stage(train_app, monkeypatch):
    events = _record_train_calls(train_app, monkeypatch, {"returncode": 0, "log_tail": ""})

    def boom(*args):
        raise RuntimeError("container lost")

    monkeypatch.setattr(train_app, "train_run", types.SimpleNamespace(remote=boom))
    with pytest.raises(RuntimeError):
        train_app.train("sft", "sft.yaml", "sft-b")
    assert events[-1] == ("end", "sft sft-b")


def _stub(monkeypatch, name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


class _Tokenizer:
    eos_token_id = 7
    chat_template = None
    eos_token = "</s>"
    pad_token = None

    @classmethod
    def from_pretrained(cls, model):
        cls.loaded = model
        cls.instance = cls()
        return cls.instance

    def decode(self, ids):
        return "reply"

    def apply_chat_template(self, messages, **kwargs):
        return "prompt" + ("" if kwargs.get("add_generation_prompt") else "+reply")


def test_the_rows_check_takes_its_settings_from_the_sft_yaml_and_tolerates_a_missing_generation_config(
    monkeypatch, tmp_path, capsys
):
    seen = {}
    rows = [{"id": "short", "prompt": [{"role": "assistant", "content": "reply"}], "tools": None}] * 1
    rows += [{"id": "long", "prompt": [{"role": "assistant", "content": "reply"}], "tools": None}]
    lengths = {"short": 3, "long": 9}

    def tokenize_training_row(row, tokenizer, eos, conversation_field, tools_field):
        seen["fields"] = (conversation_field, tools_field)
        return {"input_ids": list(range(lengths[row["id"]]))}

    def resolve_eos(tokenizer, model_config, generation_config):
        seen["synced"] = recorded
        seen["generation_config"] = generation_config
        seen["eos_token"] = tokenizer.eos_token
        return frozenset({2})

    def resolve_span_bounds(tokenizer, marker, eos):
        seen["marker"] = marker

    recorded = []

    def record_special_token_id(config, field, token_id):
        recorded.append((config, field, token_id))

    _stub(monkeypatch, "yaml", safe_load=json.load)
    _stub(monkeypatch, "datasets", load_dataset=lambda *args, **kwargs: rows)
    _stub(
        monkeypatch,
        "transformers",
        AutoTokenizer=_Tokenizer,
        AutoConfig=types.SimpleNamespace(from_pretrained=lambda model: model),
    )
    for package in ("halo", "halo.data", "halo.data.pipeline", "halo.model_loading"):
        _stub(monkeypatch, package)
    _stub(
        monkeypatch,
        "halo.data.completion_spans",
        PADDED_SPAN_POLICY={},
        resolve_completion_spans=lambda *args, **kwargs: ([0], [2]),
        resolve_span_bounds=resolve_span_bounds,
    )
    _stub(monkeypatch, "halo.data.conversation", resolve_json_value=lambda value: value)
    _stub(monkeypatch, "halo.data.pipeline.text_rows", tokenize_training_row=tokenize_training_row)
    _stub(
        monkeypatch,
        "halo.data.turn_markers",
        resolve_eos_token_ids=resolve_eos,
        tokenize_response_template=lambda marker, tokenizer: [1],
    )
    _stub(monkeypatch, "halo.model_loading.model_preparation", find_generation_config=lambda model: None)
    _stub(
        monkeypatch,
        "halo.model_loading.tokenizer_setup",
        load_chat_template=lambda template: template,
        record_special_token_id=record_special_token_id,
    )
    config = {
        "model_name_or_path": "org/base",
        "assistant_message_template": "<|im_start|>assistant\n",
        "max_length": 5,
        "conversation_field": "prompt",
        "tools_field": "tools",
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "chat_template": "{{ messages }}",
        "force_chat_template": True,
    }
    (tmp_path / "sft.yaml").write_text(json.dumps(config))
    (tmp_path / "rows.jsonl").write_text("")
    rows_check = _load("pl_rows_check", PKG / "modal" / "inside" / "rows_check.py")
    monkeypatch.setattr(sys, "argv", ["rows_check", "--config", str(tmp_path / "sft.yaml"), "--rows", "rows.jsonl"])
    rows_check.main()
    report = json.loads(capsys.readouterr().out)
    tokenizer = _Tokenizer.instance
    assert _Tokenizer.loaded == "org/base" and report["over_max_length"] == ["long"]
    assert seen["marker"] == "<|im_start|>assistant\n" and seen["generation_config"] is None
    assert (tokenizer.eos_token, tokenizer.pad_token, tokenizer.chat_template) == (
        "<|im_end|>",
        "<|endoftext|>",
        "{{ messages }}",
    )
    assert seen["eos_token"] == "<|im_end|>"
    assert seen["synced"] == [("org/base", "eos_token_id", _Tokenizer.eos_token_id)]


def test_the_sft_configs_name_what_the_rows_check_reads():
    for variant in ("ministral3-8b", "qwen3.5-9b"):
        config = (PKG / "configs" / variant / "sft.yaml").read_text()
        for key in (
            "model_name_or_path",
            "assistant_message_template",
            "max_length",
            "conversation_field",
            "tools_field",
        ):
            assert re.search(rf"^{key}:", config, re.MULTILINE), (variant, key)
        assert "sft_max_length" not in (PKG / "configs" / variant / "variant.json").read_text()


def test_the_merge_entrypoint_reserves_its_stage_before_the_call_and_ends_it_after(train_app, monkeypatch):
    events = _record_train_calls(train_app, monkeypatch, {"returncode": 0, "log_tail": ""})
    train_app.merge("sft-b")
    assert [event[:2] for event in events] == [("reserve", "merge sft-b"), ("run", "merge"), ("end", "merge sft-b")]
    assert events[0][2] == train_app.MERGE_HOURS and events[0][3] == train_app.MERGE_STAGE


def test_a_failed_merge_call_still_ends_its_stage(train_app, monkeypatch):
    events = _record_train_calls(train_app, monkeypatch, {"returncode": 0, "log_tail": ""})
    monkeypatch.setattr(
        train_app, "merge_adapter", types.SimpleNamespace(remote=lambda *a: (_ for _ in ()).throw(RuntimeError("x")))
    )
    with pytest.raises(RuntimeError):
        train_app.merge("sft-b")
    assert events[-1] == ("end", "merge sft-b")


def _tar_gz(root: Path) -> bytes:
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        tar.add(root, arcname="out")
    return archive.getvalue()


def test_extend_ships_the_saved_run_and_lands_the_extension_beside_it(serve_app, monkeypatch, tmp_path):
    run_dir = tmp_path / "eval" / "base-1" / "base-sets" / "out"
    (run_dir / "set3" / "model").mkdir(parents=True)
    (run_dir / "summary.json").write_text('{"attempts": 3}')
    extended = tmp_path / "extended"
    (extended / "set3" / "model").mkdir(parents=True)
    (extended / "summary.json").write_text('{"attempts": 3, "compile_attempts": 10}')
    calls, events = [], []

    def remote(module_args, api_key, inputs):
        with tarfile.open(fileobj=io.BytesIO(inputs), mode="r:gz") as tar:
            calls.append((module_args, api_key, sorted(tar.getnames())))
        return {"returncode": 0, "archive": _tar_gz(extended)}

    monkeypatch.setattr(serve_app, "_server", lambda run_id: {"url": "U", "served_name": "M", "key": "K"})
    monkeypatch.setattr(serve_app, "halo_cpu", types.SimpleNamespace(remote=remote))
    monkeypatch.setattr(serve_app.spend, "reserve_stage", lambda name, *a, **k: events.append(name) or "s1")
    monkeypatch.setattr(serve_app.spend, "end_stage", lambda stage: events.append(("end", stage)))
    serve_app.extend("base-1", str(run_dir), sets="set2 set3")
    ((module_args, api_key, shipped),) = calls
    assert module_args[:4] == ["postluminal.evalcmd", "extend", "--out", "/tmp/out"]
    assert module_args[module_args.index("--sets") + 1 : module_args.index("--sets") + 3] == ["set2", "set3"]
    assert module_args[module_args.index("--compile-attempts") + 1] == "10"
    assert module_args[module_args.index("--model") + 1] == "M" and api_key == "K"
    assert "out/summary.json" in shipped and "out/set3/model" in shipped
    landed = run_dir.parent.with_name("base-sets-c10") / "out" / "summary.json"
    assert json.loads(landed.read_text())["compile_attempts"] == 10
    assert json.loads((run_dir / "summary.json").read_text()) == {"attempts": 3}
    assert events == ["extend base-1 base-sets", ("end", "s1")]


def test_evaluate_ships_each_item_file_and_names_it_to_the_remote_command(serve_app, monkeypatch, tmp_path):
    items = tmp_path / "kept.jsonl"
    items.write_text('{"id": "sr-1"}\n')
    calls = []

    def remote(module_args, api_key, inputs=b""):
        names = {}
        if inputs:
            with tarfile.open(fileobj=io.BytesIO(inputs), mode="r:gz") as tar:
                names = {member.name: tar.extractfile(member).read() for member in tar if member.isfile()}
        calls.append((module_args, names))
        return {"returncode": 0, "archive": _tar_gz(tmp_path)}

    monkeypatch.setattr(serve_app, "_server", lambda run_id: {"url": "U", "served_name": "M", "key": "K"})
    monkeypatch.setattr(serve_app, "halo_cpu", types.SimpleNamespace(remote=remote))
    monkeypatch.setattr(serve_app.spend, "reserve_stage", lambda *a, **k: "s1")
    monkeypatch.setattr(serve_app.spend, "end_stage", lambda stage: None)
    monkeypatch.setattr(serve_app, "PKG", tmp_path / "pkg")
    serve_app.evaluate("r1", "lbl", "--fresh 0", f"r={items}")
    ((module_args, shipped),) = calls
    assert module_args[module_args.index("--items") + 1] == "r=/tmp/items/r.jsonl"
    assert shipped == {"items/r.jsonl": b'{"id": "sr-1"}\n'}


def test_ship_snapshot_excludes_both_globs_through_the_python_api(ship_app, monkeypatch):
    commands = []
    monkeypatch.setattr(ship_app, "_logged", lambda command, log: commands.append(command) or "x\n/cache/snap\n")
    assert ship_app._snapshot("org/model", []) == Path("/cache/snap")
    assert commands[0][:2] == [sys.executable, "-c"] and commands[0][3] == "org/model"
    assert (
        "ignore_patterns" in commands[0][2] and "consolidated*" in commands[0][2] and "params.json" in commands[0][2]
    )


def test_ship_package_mount_skips_files_agents_rewrite_during_runs(ship_app):
    assert "runs/plan3_spend.json" in ship_app.IGNORED and "runs/*.lock" in ship_app.IGNORED


def test_the_served_ollama_window_is_the_eval_commands_minimum(ship_app):
    assert ship_app.MODEL_WINDOW == MIN_MODEL_LEN
