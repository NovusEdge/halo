"""Shipping stages on Modal: GGUF conversion with llama.cpp, the Ollama check of a GGUF, postluminal modules in the
public Halo image on input files (scoring; gallery renders with ffmpeg), and the Godot editor addon's port loop beside
Ollama. Entrypoints: gguf, ollama, halo, addon. Model uploads are modal/upload.py's, whose secret would otherwise have
to exist for every stage here.
"""

# Modal loads each app file alone in its containers, so the blocks this file shares with serve.py stay copies;
# tests/test_modal_apps.py keeps their image tags equal.
# jscpd:ignore-start  # noqa: ERA001
import io
import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import modal

PKG = Path(__file__).parents[1]
# Modal imports this file in containers that carry no postluminal; only the laptop's entrypoints use spend.
if modal.is_local():
    sys.path.insert(0, str(PKG / "src"))
    from postluminal import spend
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# jscpd:ignore-end  # noqa: ERA001
LLAMA_CPP_TAG = "v1.1.1"
OLLAMA_IMAGE = "ollama/ollama:0.40.21"
# eval/setup.sh's snapshot, so ffmpeg's libraries come from the day of the Mesa build the renders were measured on.
APT_SNAPSHOT = "20261206T000000Z"
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "postluminal"
# eval/setup.sh's Godot; tests/test_modal_apps.py keeps the two equal.
GODOT_URL = "https://github.com/godotengine/godot/releases/download/4.7.2-stable/Godot_v4.7.2-stable_linux.x86_64.zip"
GODOT_SHA512 = "9aa00f7a605200940bce3027a567b782f49bd8e940dd06ae9e987bd65aee1b1467edd56ed84fcdcbdd44354bf613bdbb4e5d2913e925850368e150c59ed54c65"
# Each stage's timeout; the Modal cap reserves the stage at this length before it starts.
STAGE_HOURS = 1
# The addon smoke ports five shaders; half an hour is its timeout, so its reservation is half a stage's.
ADDON_SMOKE_HOURS = 0.5
# The final gallery encodes up to five clips per entry; its first hour-long stage timed out with 39 entries.
GALLERY_HOURS = 2.5
GGUF_STAGE = {"cores": 16, "memory_gib": 64}
OLLAMA_STAGE = {"h100s": 1, "cores": 8, "memory_gib": 32}
HALO_STAGE = {"cores": 32, "memory_gib": 64}
# serve.py's list: the image gets code, configs and the frozen eval sets, as a clean checkout would. The ffmpeg image
# and the input files are why these stages do not reuse serve.halo_cpu, whose image must stay the organisers' own.
IGNORED = [
    ".venv",
    "cache",
    "work",
    "api_out",
    "results",
    "evalsets/work",
    "**/__pycache__",
    ".pytest_cache",
    "godot/.godot",
    "runs/plan3_spend.json",
    "runs/*.lock",
]

llama_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential", "cmake", "libcurl4-openssl-dev")
    .run_commands(
        f"git clone --depth 1 --branch {LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp /llama.cpp",
        "python -m pip install --no-cache-dir -r /llama.cpp/requirements/requirements-convert_hf_to_gguf.txt",
        "cmake -S /llama.cpp -B /llama.cpp/build -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=OFF",
        "cmake --build /llama.cpp/build --target llama-quantize -j 16",
    )
    .env({"HF_HOME": "/cache/hf"})
)
ollama_image = (
    modal.Image.from_registry(OLLAMA_IMAGE, add_python="3.12")
    .entrypoint([])
    .env({"OLLAMA_NUM_PARALLEL": "8", "OLLAMA_KEEP_ALIVE": "-1", "PYTHONPATH": "/pkg/src"})
    .add_local_dir(PKG / "src", "/pkg/src", ignore=["**/__pycache__"])
)
# Ollama's image with Godot 4.7.2 and the addon project, so the addon's port loop runs headless beside the server it
# asks. The server keeps ollama_image's settings, so its greedy replies can match the Ollama check's.
addon_image = (
    modal.Image.from_registry(OLLAMA_IMAGE, add_python="3.12")
    .entrypoint([])
    .apt_install("curl", "unzip", "ca-certificates", "libfontconfig1")
    .run_commands(
        f"curl -fsSL -o /tmp/godot.zip {GODOT_URL} && echo '{GODOT_SHA512}  /tmp/godot.zip' | sha512sum -c - "
        "&& unzip -q /tmp/godot.zip -d /opt && install -m 755 /opt/Godot_v4.7.2-stable_linux.x86_64 /usr/local/bin/godot"
    )
    .env({"OLLAMA_NUM_PARALLEL": "8", "OLLAMA_KEEP_ALIVE": "-1"})
    .add_local_dir(PKG / "godot_addon", "/addon", ignore=[".godot"])
)


def _halo_image(*commands: str) -> modal.Image:
    image = modal.Image.from_registry(HALO_IMAGE).entrypoint([])
    if commands:
        image = image.run_commands(*commands)
    return (
        image.run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
        .add_local_dir(PKG, "/src/postluminal", ignore=IGNORED)
        .add_local_file(PKG / "results" / "godot_origin.json", "/src/postluminal/results/godot_origin.json")
    )


halo_image = _halo_image()
media_image = _halo_image(
    f"apt-get update --snapshot {APT_SNAPSHOT} && DEBIAN_FRONTEND=noninteractive apt-get install -y "
    f"--no-install-recommends --snapshot {APT_SNAPSHOT} ffmpeg"
)
hf_cache = modal.Volume.from_name("postluminal-hf-cache", create_if_missing=True, version=2)
runs = modal.Volume.from_name("postluminal-runs", create_if_missing=True, version=2)
VOLUMES = {"/cache": hf_cache, "/mnt/pl": runs}
servers = modal.Dict.from_name("postluminal-servers", create_if_missing=True)
app = modal.App("postluminal-ship")
KEY_ENV = "POSTLUMINAL_VLLM_KEY"
# Wall-clock bound of one served Ollama session; the stage's own cost cap is this long at full price.
SERVE_HOURS = 0.4
# evalcmd.MIN_MODEL_LEN, which the Ollama image cannot import (its /pkg has no results/godot_origin.json); a test keeps them equal.
MODEL_WINDOW = 16384


def _logged(command: list[str], log: list[str]) -> str:
    # llama-quantize prints raw vocabulary bytes, which are not always UTF-8.
    done = subprocess.run(command, capture_output=True, text=True, errors="replace")
    log.append(f"$ {shlex.join(command)}\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    if done.returncode:
        raise RuntimeError("\n".join(log)[-6000:])
    return done.stdout


def _wait_for(url: str, process: subprocess.Popen, seconds: float = 300) -> None:
    deadline = time.monotonic() + seconds
    while True:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except OSError:
            if process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"{url} did not answer") from None
            time.sleep(2)


def _snapshot(repo: str, log: list[str]) -> Path:
    """The repo's Hugging Face files in the shared cache, without the Mistral-format copy of the weights."""
    # The Python API takes a list on every huggingface_hub version; the CLI's --exclude syntax changed between 0.x and 1.x.
    code = (
        "import sys; from huggingface_hub import snapshot_download; "
        "print(snapshot_download(sys.argv[1], ignore_patterns=['consolidated*', 'params.json']))"
    )
    return Path(_logged([sys.executable, "-c", code, repo], log).strip().splitlines()[-1])


def _loadable(model_dir: Path, workdir: Path) -> Path:
    """`model_dir` as llama.cpp's converter can load it. transformers 5, which Halo trains with, saves the tokenizer
    config with `TokenizersBackend`, no `add_bos_token` and its special tokens under `extra_special_tokens` as a list;
    the converter's transformers 4 reads none of that, so the copy uses the class, flag and key the BF16 release's own
    config has. The weights are linked, not copied."""
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    for path in model_dir.iterdir():
        (workdir / path.name).symlink_to(path)
    config_path = workdir / "tokenizer_config.json"
    config = json.loads(config_path.read_text())
    config_path.unlink()
    if config.get("tokenizer_class") == "TokenizersBackend":
        config["tokenizer_class"] = "LlamaTokenizerFast"
    config.setdefault("add_bos_token", True)
    if isinstance(config.get("extra_special_tokens"), list):
        config["additional_special_tokens"] = config.pop("extra_special_tokens")
    config_path.write_text(json.dumps(config))
    return workdir


@app.function(image=llama_image, cpu=16, memory=65536, timeout=STAGE_HOURS * 3600, volumes=VOLUMES)
def convert(source: str, name: str, quants: list[str]) -> dict:
    """A BF16 GGUF of the text model at `source` (a Volume path or a Hub repo), quantized to each of `quants`, in
    /mnt/pl/gguf/<name>/; the BF16 file is deleted once quantized, since nothing ships it."""
    runs.reload()
    log: list[str] = []
    model_dir = _loadable(Path(source) if source.startswith("/") else _snapshot(source, log), Path("/tmp/model"))
    out = Path("/mnt/pl/gguf") / name
    out.mkdir(parents=True, exist_ok=True)
    bf16 = out / f"{name}-BF16.gguf"
    convert_script = "/llama.cpp/convert_hf_to_gguf.py"
    _logged([sys.executable, convert_script, str(model_dir), "--outfile", str(bf16), "--outtype", "bf16"], log)
    for quant in quants:
        _logged(["/llama.cpp/build/bin/llama-quantize", str(bf16), str(out / f"{name}-{quant}.gguf"), quant], log)
    bf16.unlink()
    runs.commit()
    files = {path.name: path.stat().st_size for path in sorted(out.glob("*.gguf"))}
    return {"files": files, "log_tail": "\n".join(log)[-4000:]}


@app.function(image=ollama_image, gpu="H100", cpu=8, memory=32768, timeout=STAGE_HOURS * 3600, volumes=VOLUMES)
def ollama_answer(name: str, quant: str, modelfile: str, canary: bytes, requests: bytes) -> dict:
    """Imports /mnt/pl/gguf/<name>/<name>-<quant>.gguf into Ollama with `modelfile`, written beside it as shipped, and
    answers the canary, then the port requests, through Ollama's OpenAI-compatible API. The canary goes first on a
    fresh server because Ollama's prompt count leaves out tokens it reused from its prompt cache."""
    if f"FROM ./{name}-{quant}.gguf\n" not in modelfile:
        raise ValueError(f"the Modelfile's FROM line does not name {name}-{quant}.gguf")
    runs.reload()
    path = Path("/mnt/pl/gguf") / name / f"Modelfile.{quant}"
    path.write_text(modelfile)
    runs.commit()
    log: list[str] = []
    work = Path("/tmp/ollama")
    work.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen(["ollama", "serve"])
    try:
        _wait_for(f"{OLLAMA_URL}/api/version", server)
        _logged(["ollama", "create", OLLAMA_MODEL, "-f", str(path)], log)
        for label, payload in (("canary", canary), ("ports", requests)):
            if not payload:
                continue
            (work / f"{label}.requests.jsonl").write_bytes(payload)
            command = [
                sys.executable,
                "-m",
                "postluminal.llm",
                "run",
                "--requests",
                str(work / f"{label}.requests.jsonl"),
            ]
            command += ["--out", str(work / f"{label}.replies.jsonl"), "--provider", "vllm"]
            command += ["--base-url", f"{OLLAMA_URL}/v1", "--model", OLLAMA_MODEL, "--temperature", "0"]
            _logged([*command, "--max-tokens", "4096", "--concurrency", "8"], log)
    finally:
        server.terminate()
        server.wait(60)
    replies = {label: work / f"{label}.replies.jsonl" for label in ("canary", "ports")}
    return {label: path.read_bytes() if path.exists() else b"" for label, path in replies.items()} | {
        "log_tail": "\n".join(log)[-4000:]
    }


@app.function(
    image=addon_image, gpu="H100", cpu=8, memory=32768, timeout=int(ADDON_SMOKE_HOURS * 3600), volumes=VOLUMES
)
def addon_answer(name: str, quant: str, sources: dict[str, str]) -> dict:
    """Creates the Ollama model from /mnt/pl/gguf/<name>/Modelfile.<quant>, which the Ollama check wrote as shipped,
    then ports each source with the Godot editor addon's loop, headless, in the order given. The first source runs
    first on a fresh server, so its first prompt count is the whole prompt's."""
    modelfile = Path("/mnt/pl/gguf") / name / f"Modelfile.{quant}"
    runs.reload()
    if not modelfile.exists():
        raise FileNotFoundError(f"{modelfile} is missing: modal/ship.py::ollama writes it for each checked GGUF")
    project = Path("/tmp/addon")
    shutil.copytree("/addon", project, dirs_exist_ok=True)
    log: list[str] = []
    results: dict[str, dict] = {}
    server = subprocess.Popen(["ollama", "serve"])
    try:
        _wait_for(f"{OLLAMA_URL}/api/version", server)
        _logged(["ollama", "create", OLLAMA_MODEL, "-f", str(modelfile)], log)
        for item_id, source in sources.items():
            source_path, out = project / f"{item_id}.glsl", project / f"{item_id}.json"
            source_path.write_text(source)
            driver = ["godot", "--headless", "--path", str(project), "-s", "res://tests/port_driver.gd", "--", "port"]
            options = ["--base-url", OLLAMA_URL, "--model", OLLAMA_MODEL, "--source", str(source_path)]
            _logged([*driver, *options, "--out", str(out)], log)
            results[item_id] = json.loads(out.read_text())
    finally:
        server.terminate()
        server.wait(60)
    return {"results": results, "log_tail": "\n".join(log)[-4000:]}


def _inside(module_args: list[str], inputs: dict[str, bytes]) -> dict:
    """A postluminal module after the eval command's setup, as serve.halo_cpu runs one, with `inputs` written to
    /tmp/in first; /tmp/out comes back as a tarball with the exit code."""
    inbox = Path("/tmp/in")
    inbox.mkdir(parents=True, exist_ok=True)
    for name, data in inputs.items():
        (inbox / name).write_bytes(data)
    done = subprocess.run(["sh", "postluminal/eval/inside.sh", *module_args], cwd="/src")
    # jscpd:ignore-start  # noqa: ERA001
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        if Path("/tmp/out").exists():
            tar.add("/tmp/out", arcname="out")
        if Path("/tmp/postluminal-setup.json").exists():
            tar.add("/tmp/postluminal-setup.json", arcname="out/setup.json")
    return {"returncode": done.returncode, "archive": archive.getvalue()}


# A Modal function has one image: scoring runs in the organisers' image unchanged, gallery renders add ffmpeg.
@app.function(image=halo_image, cpu=32, memory=65536, timeout=STAGE_HOURS * 3600)
def halo_plain(module_args: list[str], inputs: dict[str, bytes]) -> dict:
    return _inside(module_args, inputs)


@app.function(image=media_image, cpu=32, memory=65536, timeout=int(GALLERY_HOURS * 3600))
def halo_media(module_args: list[str], inputs: dict[str, bytes]) -> dict:
    return _inside(module_args, inputs)


def _guard_proxy(api_key: str, window: int) -> ThreadingHTTPServer:
    """Port 8000: Ollama's OpenAI route behind the bearer key, with `max_model_len` added to /v1/models, which the
    eval command's server check reads and Ollama does not report."""

    class Handler(BaseHTTPRequestHandler):
        def _relay(self) -> None:
            if self.headers.get("Authorization") != f"Bearer {api_key}":
                self.send_error(401)
                return
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0)) or None
            request = urllib.request.Request(
                OLLAMA_URL + self.path, data=body, method=self.command, headers={"Content-Type": "application/json"}
            )
            try:
                with urllib.request.urlopen(request, timeout=600) as upstream:
                    code, payload = upstream.status, upstream.read()
            except urllib.error.HTTPError as failure:
                code, payload = failure.code, failure.read()
            if self.path == "/v1/models" and code == 200:
                listing = json.loads(payload)
                for entry in listing["data"]:
                    entry["max_model_len"] = window
                    # Ollama lists `name:latest`; the eval command looks for the name it asked with.
                    entry["id"] = entry["id"].removesuffix(":latest")
                payload = json.dumps(listing).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_POST = _relay  # noqa: N815

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("0.0.0.0", 8000), Handler)  # noqa: S104
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@app.function(
    image=ollama_image, gpu="H100", cpu=8, memory=32768, timeout=int(SERVE_HOURS * 3600) + 600, volumes=VOLUMES
)
def ollama_serve(run_id: str, name: str, modelfiles: dict[str, str], api_key: str, max_hours: float) -> dict:
    """Imports each quant's GGUF into one Ollama server as `{OLLAMA_MODEL}-{quant}` and serves it behind a Modal tunnel
    until the stop flag is set or `max_hours` pass; the URL goes into the servers Dict, as serve.py's vLLM servers do."""
    runs.reload()
    log: list[str] = []
    for quant, modelfile in modelfiles.items():
        if f"FROM ./{name}-{quant}.gguf\n" not in modelfile:
            raise ValueError(f"the Modelfile's FROM line does not name {name}-{quant}.gguf")
        path = Path("/mnt/pl/gguf") / name / f"Modelfile.{quant}"
        path.write_text(modelfile)
    runs.commit()
    started = time.monotonic()
    ollama = subprocess.Popen(["ollama", "serve"])
    try:
        _wait_for(f"{OLLAMA_URL}/api/version", ollama)
        for quant in modelfiles:
            path = Path("/mnt/pl/gguf") / name / f"Modelfile.{quant}"
            _logged(["ollama", "create", f"{OLLAMA_MODEL}-{quant}", "-f", str(path)], log)
        proxy = _guard_proxy(api_key, MODEL_WINDOW)
        load_s = round(time.monotonic() - started, 1)
        with modal.forward(8000) as tunnel:
            servers[run_id] = {"url": f"{tunnel.url}/v1", "load_s": load_s, "log_tail": "\n".join(log)[-1500:]}
            while servers.get(f"{run_id}/stop") is None and ollama.poll() is None:
                if time.monotonic() - started > max_hours * 3600:
                    break
                time.sleep(5)
        proxy.shutdown()
    finally:
        ollama.terminate()
        ollama.wait(60)
    return {"load_s": load_s, "served_s": round(time.monotonic() - started, 1)}


@app.function(image=halo_image, cpu=32, memory=65536, timeout=int(SERVE_HOURS * 3600) + 600)
def eval_against(module_args: list[str], api_key: str) -> dict:
    """`halo_plain` for a module that asks a keyed server: the key reaches it as KEY_ENV."""
    os.environ[KEY_ENV] = api_key
    return _inside(module_args, {})


# jscpd:ignore-end  # noqa: ERA001


def _out_dir(*parts: str) -> Path:
    path = PKG.joinpath("work", "ship", *parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


@app.local_entrypoint()
def gguf(source: str, name: str, quants: str = "Q4_K_M") -> None:
    stage = spend.reserve_stage(f"gguf {name}", STAGE_HOURS, **GGUF_STAGE)
    try:
        result = convert.remote(source, name, quants.split(","))
    finally:
        spend.end_stage(stage)
    print(result.pop("log_tail"))
    (_out_dir("gguf", name) / "files.json").write_text(json.dumps(result["files"], indent=1) + "\n")
    print(json.dumps(result))


@app.local_entrypoint()
def ollama(name: str, quant: str, modelfile: str, canary: str, requests: str = "") -> None:
    payload = Path(requests).read_bytes() if requests else b""
    stage = spend.reserve_stage(f"ollama {name} {quant}", STAGE_HOURS, **OLLAMA_STAGE)
    try:
        result = ollama_answer.remote(name, quant, Path(modelfile).read_text(), Path(canary).read_bytes(), payload)
    finally:
        spend.end_stage(stage)
    out = _out_dir("ollama", f"{name}-{quant}")
    for label in ("canary", "ports"):
        (out / f"{label}.replies.jsonl").write_bytes(result[label])
    print(result["log_tail"][-1500:])
    print(json.dumps({"out": str(out)}))


@app.local_entrypoint()
def collect_halo(name: str, call_id: str) -> None:
    """Unpack the result of a spawned `halo` call whose entrypoint died with the laptop's connection."""
    _unpack_halo(name, modal.FunctionCall.from_id(call_id).get())


@app.local_entrypoint()
def halo(name: str, module_args: str, inputs: str = "", media: bool = False) -> None:
    """A postluminal module in the Halo image on 32 CPUs, with local files as /tmp/in/<file name>; `--media` adds
    ffmpeg. Results land in work/ship/halo/<name>/out."""
    paths = [Path(p) for p in inputs.split(",") if p]
    if len({p.name for p in paths}) != len(paths):
        raise SystemExit("two inputs share a file name; /tmp/in holds one file per name")
    files = {p.name: p.read_bytes() for p in paths}
    stage = spend.reserve_stage(f"halo {name}", GALLERY_HOURS if media else STAGE_HOURS, **HALO_STAGE)
    try:
        call = (halo_media if media else halo_plain).spawn(shlex.split(module_args), files)
        # With `modal run --detach` the app outlives a dropped laptop connection but this entrypoint does not; the
        # call's result stays fetchable by id (collect_halo) for days.
        print(f"function call id: {call.object_id}", flush=True)
        result = call.get()
    finally:
        spend.end_stage(stage)
    _unpack_halo(name, result)


def _unpack_halo(name: str, result: dict) -> None:
    destination = _out_dir("halo", name)
    # jscpd:ignore-start  # noqa: ERA001
    with tarfile.open(fileobj=io.BytesIO(result["archive"]), mode="r:gz") as tar:
        tar.extractall(destination, filter="data")
    print(json.dumps({"out": str(destination / "out"), "returncode": result["returncode"]}))
    if result["returncode"]:
        raise SystemExit(result["returncode"])
    # jscpd:ignore-end  # noqa: ERA001


@app.local_entrypoint()
def collect_ollama_eval(name: str, call_id: str) -> None:
    """Unpack the result of a spawned `ollama_eval` call whose entrypoint died with the laptop's connection."""
    _unpack_halo(name, modal.FunctionCall.from_id(call_id).get())


@app.local_entrypoint()
def ollama_eval(run_id: str, name: str, quants: str, modelfiles: str, eval_args: str) -> None:
    """The eval command (`evalcmd run`, with `eval_args`) against each GGUF quant in one Ollama server on one H100,
    each quant's eval in its own CPU call at once. `modelfiles` is comma-separated local paths, one per quant, in order.
    Results land in work/ship/halo/<run_id>-<quant>/out. Run with `modal run --detach`."""
    quant_list = quants.split(",")
    texts = {q: Path(p).read_text() for q, p in zip(quant_list, modelfiles.split(","), strict=True)}
    api_key = secrets.token_urlsafe(24)
    stages = [
        spend.reserve_stage(f"ollama eval {run_id}", SERVE_HOURS, **OLLAMA_STAGE),
        spend.reserve_stage(f"ollama eval cpu {run_id}", SERVE_HOURS, **HALO_STAGE),
    ]
    calls = {}
    serve_call = ollama_serve.spawn(run_id, name, texts, api_key, SERVE_HOURS)
    print(f"serve call id: {serve_call.object_id}", flush=True)
    try:
        deadline = time.monotonic() + 1500
        while (state := servers.get(run_id)) is None:
            if time.monotonic() > deadline:
                raise SystemExit("no Ollama server after 25 minutes")
            time.sleep(5)
        print(json.dumps({"server_ready_s": state["load_s"]}), flush=True)
        for quant in quant_list:
            args = ["postluminal.evalcmd", "run", "--base-url", state["url"], "--api-key-env", KEY_ENV]
            args += ["--model", f"{OLLAMA_MODEL}-{quant}", "--label", f"{name}-{quant}", "--out", "/tmp/out"]
            calls[quant] = eval_against.spawn([*args, *shlex.split(eval_args)], api_key)
            print(f"eval call id {quant}: {calls[quant].object_id}", flush=True)
        for quant, call in calls.items():
            _unpack_halo(f"{run_id}-{quant}", call.get())
    finally:
        servers[f"{run_id}/stop"] = True
        for stage in stages:
            spend.end_stage(stage)


@app.local_entrypoint()
def addon(name: str, quant: str, sources: str) -> None:
    """The Godot editor addon against a checked GGUF: `sources` is a JSON object of id to Shadertoy source, ported in
    its order. Results land in work/ship/addon/<name>-<quant>/results.json."""
    payload = json.loads(Path(sources).read_text())
    stage = spend.reserve_stage(f"addon {name} {quant}", ADDON_SMOKE_HOURS, **OLLAMA_STAGE)
    try:
        result = addon_answer.remote(name, quant, payload)
    finally:
        spend.end_stage(stage)
    out = _out_dir("addon", f"{name}-{quant}")
    (out / "results.json").write_text(json.dumps(result["results"], indent=1) + "\n")
    print(result["log_tail"][-1500:])
    print(json.dumps({"out": str(out)}))
