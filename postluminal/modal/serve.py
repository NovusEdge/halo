"""Serve a model from Halo's public vLLM image behind a Modal tunnel, and run the clients that need such a server.
Entrypoints: start (prints the tunnel URL), evaluate (the eval command in the Halo image), cpu (any module there),
ifeval, stop.
The laptop reaches the server with the key in ~/.cache/postluminal/servers/<run id>.json, never on a sandbox.
"""

import hashlib
import io
import json
import os
import secrets
import shlex
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import modal

PKG = Path(__file__).parents[1]
# Modal imports this file in containers that carry no postluminal; only the laptop's entrypoints use spend.
if modal.is_local():
    sys.path.insert(0, str(PKG / "src"))
    from postluminal import spend
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# `api` brings the HTTP client lm-eval's local-chat-completions model needs (tenacity, aiohttp).
LM_EVAL = "lm-eval[api,ifeval]==0.4.13"
SERVERS_DIR = Path.home() / ".cache" / "postluminal" / "servers"
KEY_ENV = "POSTLUMINAL_VLLM_KEY"
# Each stage's timeout; plan 3's Modal cap reserves the stage at this length before it starts.
SERVE_HOURS = 2
CPU_HOURS = 1
# The full default eval command (three seeds of 600 fresh items, sets 2 and 3) on one model, up to three attempts.
CLEAN_HOURS = 3
CPU_STAGE = {"cores": 32, "memory_gib": 64}
# Laptop data and caches stay behind: the image gets code, configs and the frozen eval sets only, as a clean checkout.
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
]

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands(
        # The vLLM image has python3 only, and Modal finds the image's Python by running `python`.
        'command -v python || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/cache/hf"})
)
halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .add_local_dir(PKG, "/src/postluminal", ignore=IGNORED)
    .add_local_file(PKG / "results" / "godot_origin.json", "/src/postluminal/results/godot_origin.json")
)
lm_eval_image = modal.Image.debian_slim(python_version="3.12").pip_install(LM_EVAL)
hf_cache = modal.Volume.from_name("postluminal-hf-cache", create_if_missing=True, version=2)
runs = modal.Volume.from_name("postluminal-runs", create_if_missing=True, version=2)
servers = modal.Dict.from_name("postluminal-servers", create_if_missing=True)
app = modal.App("postluminal-serve")


@app.function(
    image=vllm_image,
    gpu="H100",
    cpu=8,
    memory=32768,
    timeout=SERVE_HOURS * 3600,
    volumes={"/cache": hf_cache, "/mnt/pl": runs},
)
def serve(run_id: str, model: str, served_name: str, vllm_args: list[str], api_key: str, max_hours: float) -> dict:
    """Run vLLM until the stop flag is set, the server dies, or max_hours pass; the URL goes into the servers Dict."""
    command = ["vllm", "serve", model, "--served-model-name", served_name, "--api-key", api_key, "--port", "8000"]
    server = subprocess.Popen([*command, *vllm_args])
    start = time.monotonic()
    while True:
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=2)
            break
        except OSError:
            if server.poll() is not None:
                servers[run_id] = {"error": f"vLLM exited with {server.returncode} before it was healthy"}
                return servers[run_id]
            if servers.get(f"{run_id}/stop") is not None or time.monotonic() - start > max_hours * 3600:
                server.terminate()
                server.wait(120)
                servers[run_id] = {"error": "stopped before vLLM was healthy"}
                return servers[run_id]
            time.sleep(5)
    load_s = round(time.monotonic() - start, 1)
    with modal.forward(8000) as tunnel:
        servers[run_id] = {"url": f"{tunnel.url}/v1", "load_s": load_s, "model": model, "served_name": served_name}
        while servers.get(f"{run_id}/stop") is None and server.poll() is None:
            if time.monotonic() - start > max_hours * 3600:
                break
            time.sleep(10)
    server.terminate()
    server.wait(120)
    return {"load_s": load_s, "served_s": round(time.monotonic() - start, 1), "returncode": server.returncode}


def _extract(archive: bytes, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        tar.extractall(destination, filter="data")


@app.function(image=halo_image, cpu=32, memory=65536, timeout=CPU_HOURS * 3600)
def halo_cpu(module_args: list[str], api_key: str = "", inputs: bytes = b"") -> dict:
    """A postluminal module in the public Halo image after the eval command's setup, as the organisers run it; it
    writes under /tmp/out, which comes back as a tarball with the exit code. `inputs`, a tarball of an `out/` tree,
    is unpacked to /tmp/out first, for a module that continues an earlier run."""
    if inputs:
        _extract(inputs, Path("/tmp"))
    command = ["bash", "postluminal/eval/inside.sh", *module_args]
    done = subprocess.run(command, cwd="/src", env=os.environ | {KEY_ENV: api_key})
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        if Path("/tmp/out").exists():
            tar.add("/tmp/out", arcname="out")
        if Path("/tmp/postluminal-setup.json").exists():
            tar.add("/tmp/postluminal-setup.json", arcname="out/setup.json")
    return {"returncode": done.returncode, "archive": archive.getvalue()}


@app.function(image=lm_eval_image, cpu=4, memory=8192, timeout=CPU_HOURS * 3600)
def ifeval_remote(url: str, api_key: str, served_name: str, system_prompt: str, limit: int) -> bytes:
    """lm-eval's IFEval against the served model, with per-sample logs."""
    model_args = (
        f"model={served_name},base_url={url}/chat/completions,num_concurrent=32,max_retries=5,tokenized_requests=False"
    )
    command = [
        "lm_eval", "--model", "local-chat-completions", "--model_args", model_args, "--tasks", "ifeval",
        "--limit", str(limit), "--apply_chat_template", "--system_instruction", system_prompt, "--log_samples",
        "--output_path", "/tmp/ifeval", "--gen_kwargs", "temperature=0,max_gen_toks=1280", "--seed", "0",
    ]  # fmt: skip
    subprocess.run(command, check=True, env=os.environ | {"OPENAI_API_KEY": api_key})
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        tar.add("/tmp/ifeval", arcname="ifeval")
    return archive.getvalue()


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()
    }


@app.function(image=halo_image, cpu=32, memory=65536, timeout=CLEAN_HOURS * 3600)
def clean_run(checkout: bytes, model: str, url: str, api_key: str, eval_args: str, seeds: str) -> dict:
    """The organisers' command, `bash postluminal/eval/run.sh MODEL SEEDS`, from a `git archive HEAD` checkout in the
    public Halo image, scoring the server at VLLM_URL; it reports every checkout file the run created, changed or
    removed, and how long the command ran."""
    root = Path("/clean")
    with tarfile.open(fileobj=io.BytesIO(checkout), mode="r:gz") as tar:
        tar.extractall(root, filter="data")
    before = _tree_hashes(root)
    env = os.environ | {"VLLM_URL": url, KEY_ENV: api_key, "POSTLUMINAL_EVAL_ARGS": eval_args}
    started = time.monotonic()
    done = subprocess.run(["bash", "postluminal/eval/run.sh", model, seeds, "/tmp/out"], cwd=root, env=env)
    elapsed = round(time.monotonic() - started)
    after = _tree_hashes(root)
    changed = sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path))
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        if Path("/tmp/out").exists():
            tar.add("/tmp/out", arcname="out")
    return {
        "returncode": done.returncode,
        "checkout_changed": changed,
        "elapsed_s": elapsed,
        "archive": archive.getvalue(),
    }


def _server(run_id: str) -> dict:
    return json.loads((SERVERS_DIR / f"{run_id}.json").read_text())


@app.local_entrypoint()
def start(
    run_id: str,
    model: str,
    served_name: str = "",
    max_hours: float = SERVE_HOURS,
    variant: str = "",
    extra_args: str = "",
) -> None:
    """Run with `modal run --detach`: the server lives in this app run, which a plain `modal run` ends on return.
    The server is named after the model unless `served_name` says otherwise, as the eval command's check expects."""
    if max_hours > SERVE_HOURS:
        raise SystemExit(f"--max-hours is at most {SERVE_HOURS}, the serve function's timeout; start another server")
    variant = variant or (PKG / "configs" / "chosen.txt").read_text().strip()
    vllm_args = (PKG / "configs" / variant / "vllm.args").read_text().split() + shlex.split(extra_args)
    if servers.get(run_id) is not None:
        raise SystemExit(f"run id {run_id} was used before; pick a new one")
    api_key = secrets.token_urlsafe(24)
    stage = spend.reserve_stage(f"serve {run_id}", SERVE_HOURS, h100s=1, cores=8, memory_gib=32)
    serve.spawn(run_id, model, served_name or model, vllm_args, api_key, max_hours)
    deadline = time.monotonic() + 1800
    while (state := servers.get(run_id)) is None:
        if time.monotonic() > deadline:
            servers[f"{run_id}/stop"] = True
            raise SystemExit(f"no server for {run_id} after 30 minutes; check `modal app logs postluminal-serve`")
        time.sleep(10)
    if "error" in state:
        spend.end_stage(stage)
        raise SystemExit(state["error"])
    SERVERS_DIR.mkdir(parents=True, exist_ok=True)
    path = SERVERS_DIR / f"{run_id}.json"
    path.write_text(json.dumps(state | {"key": api_key, "stage": stage}))
    path.chmod(0o600)
    print(json.dumps({"run_id": run_id, "url": state["url"], "load_s": state["load_s"], "key_file": str(path)}))


def _fetch_result(result: dict, destination: Path) -> None:
    _extract(result["archive"], destination)
    print(json.dumps({"out": str(destination / "out"), "returncode": result["returncode"]}))
    if result["returncode"]:
        raise SystemExit(result["returncode"])


@app.local_entrypoint()
def evaluate(run_id: str, label: str, eval_args: str = "", item_files: str = "") -> None:
    """`item_files` is space-separated `SET=LOCAL_PATH` entries: each file is shipped and passed as `--items SET=...`."""
    server = _server(run_id)
    module_args = ["postluminal.evalcmd", "run", "--base-url", server["url"], "--api-key-env", KEY_ENV]
    module_args += ["--model", server["served_name"], "--label", label, "--out", "/tmp/out", *shlex.split(eval_args)]
    inputs = io.BytesIO()
    with tarfile.open(fileobj=inputs, mode="w:gz") as tar:
        for entry in item_files.split():
            name, _, path = entry.partition("=")
            tar.add(Path(path).resolve(), arcname=f"items/{name}.jsonl")
            module_args += ["--items", f"{name}=/tmp/items/{name}.jsonl"]
    stage = spend.reserve_stage(f"evaluate {run_id} {label}", CPU_HOURS, **CPU_STAGE)
    try:
        result = halo_cpu.remote(module_args, server["key"], inputs.getvalue() if item_files else b"")
    finally:
        spend.end_stage(stage)
    _fetch_result(result, PKG / "work" / "eval" / run_id / label.replace("/", "_"))


@app.local_entrypoint()
def extend(run_id: str, run_dir: str, sets: str = "", compile_attempts: int = 10) -> None:
    """Continues a finished eval run (`run_dir`, its `out` directory) to `compile_attempts` against the server `run_id`.
    The extended copy lands beside it as `<label>-c<N>/out`; the original stays as the 3-attempt record."""
    server = _server(run_id)
    source = Path(run_dir).resolve()
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        tar.add(source, arcname="out")
    module_args = ["postluminal.evalcmd", "extend", "--out", "/tmp/out", "--base-url", server["url"]]
    module_args += ["--api-key-env", KEY_ENV, "--model", server["served_name"]]
    module_args += ["--compile-attempts", str(compile_attempts), *(["--sets", *sets.split()] if sets else [])]
    stage = spend.reserve_stage(f"extend {run_id} {source.parent.name}", CPU_HOURS, **CPU_STAGE)
    try:
        result = halo_cpu.remote(module_args, server["key"], archive.getvalue())
    finally:
        spend.end_stage(stage)
    _fetch_result(result, source.parent.with_name(f"{source.parent.name}-c{compile_attempts}"))


@app.local_entrypoint()
def clean(run_id: str, eval_args: str = "--fresh 20 --sets set3", seeds: str = "1") -> None:
    """The organisers' command from the committed tree (`git archive HEAD`, so uncommitted files stay behind) against
    the server `run_id`; fails when the run leaves the checkout different."""
    server = _server(run_id)
    archive = ["git", "-C", str(PKG.parent), "archive", "--format=tar.gz", "HEAD", PKG.name]
    checkout = subprocess.run(archive, capture_output=True, check=True).stdout
    stage = spend.reserve_stage(f"clean {run_id}", CLEAN_HOURS, **CPU_STAGE)
    try:
        call = clean_run.spawn(checkout, server["served_name"], server["url"], server["key"], eval_args, seeds)
        # With `modal run --detach` the app outlives a dropped laptop connection but this entrypoint does not; the
        # call's result stays fetchable by id (collect_clean) for days.
        print(f"function call id: {call.object_id}", flush=True)
        result = call.get()
    finally:
        spend.end_stage(stage)
    _report_clean(run_id, result)


def _report_clean(run_id: str, result: dict) -> None:
    print(json.dumps({"checkout_changed": result["checkout_changed"], "elapsed_s": result["elapsed_s"]}))
    _fetch_result(result, PKG / "work" / "clean" / run_id)
    if result["checkout_changed"]:
        raise SystemExit("the eval command changed the checkout")


@app.local_entrypoint()
def collect_clean(run_id: str, call_id: str) -> None:
    """Unpack the result of a spawned `clean_run` whose entrypoint died with the laptop's connection."""
    _report_clean(run_id, modal.FunctionCall.from_id(call_id).get())


@app.local_entrypoint()
def cpu(name: str, module_args: str) -> None:
    """Any postluminal module in the Halo image on 32 CPUs, such as `postluminal.cli gen ... --out /tmp/out/x.jsonl`."""
    stage = spend.reserve_stage(f"cpu {name}", CPU_HOURS, **CPU_STAGE)
    try:
        result = halo_cpu.remote(shlex.split(module_args))
    finally:
        spend.end_stage(stage)
    _fetch_result(result, PKG / "work" / "cpu" / name)


@app.local_entrypoint()
def ifeval(run_id: str, limit: int = 300, variant: str = "") -> None:
    server = _server(run_id)
    variant = variant or (PKG / "configs" / "chosen.txt").read_text().strip()
    system_prompt = (PKG / "configs" / variant / "general_system.txt").read_text().rstrip("\n")
    stage = spend.reserve_stage(f"ifeval {run_id}", CPU_HOURS, cores=4, memory_gib=8)
    try:
        archive = ifeval_remote.remote(server["url"], server["key"], server["served_name"], system_prompt, limit)
    finally:
        spend.end_stage(stage)
    destination = PKG / "work" / "general" / "ifeval" / run_id
    _extract(archive, destination)
    samples = sorted(destination.rglob("samples_ifeval_*.jsonl"))
    print(json.dumps({"samples": [str(path) for path in samples]}))


@app.local_entrypoint()
def stop(run_id: str) -> None:
    servers[f"{run_id}/stop"] = True
    stage = _server(run_id).get("stage") if (SERVERS_DIR / f"{run_id}.json").exists() else None
    if stage:
        spend.end_stage(stage)
    print(json.dumps({"stopping": run_id}))
