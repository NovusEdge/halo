"""Halo training on Modal, in the public Halo image with the checkout's Halo (base_commit) laid over the image's copy,
as `whitehalo launch` from the checkout root runs it: the SFT rows check (entrypoint check), then LoRA SFT
on one H100 with the python launcher (entrypoint train), then the adapter merged into its base on CPU as its own
call with its own reservation, so a long training stage cannot lose its merge.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

PKG = Path(__file__).parents[1]
REPO = PKG.parent
# Modal imports this file in a container that carries no postluminal; only the laptop's entrypoints use spend.
if modal.is_local():
    sys.path.insert(0, str(PKG / "src"))
    from postluminal import spend
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SCRIPTS = {"sft": "scripts/training/sft.py"}

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/cache/hf",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(REPO / "halo", "/workspace/halo", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "scripts", "/workspace/scripts", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "jinja-templates", "/workspace/jinja-templates")
    .add_local_dir(PKG / "configs", "/pkg/configs")
    .add_local_dir(PKG / "modal" / "inside", "/pkg/inside")
)
hf_cache = modal.Volume.from_name("postluminal-hf-cache", create_if_missing=True, version=2)
runs = modal.Volume.from_name("postluminal-runs", create_if_missing=True, version=2)
app = modal.App("postluminal-train", image=image)
VOLUMES = {"/cache": hf_cache, "/mnt/pl": runs}


# Each stage's timeout; plan 3's Modal cap reserves the stage at this length before it starts.
CHECK_HOURS = 1
TRAIN_HOURS = 4
MERGE_HOURS = 1
MERGE_STAGE = {"cores": 8, "memory_gib": 64}


def _variant(name: str) -> dict:
    name = name or (PKG / "configs" / "chosen.txt").read_text().strip()
    return json.loads((PKG / "configs" / name / "variant.json").read_text()) | {"name": name}


def _run_logged(command: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as out:
        out.write(f"$ {' '.join(command)}\n")
        out.flush()
        return subprocess.run(command, cwd="/workspace", stdout=out, stderr=subprocess.STDOUT).returncode


@app.function(cpu=8, memory=32768, timeout=CHECK_HOURS * 3600, volumes=VOLUMES)
def check_rows(variant: dict, config: str, rows: str) -> dict:
    runs.reload()
    command = [
        "python3", "/pkg/inside/rows_check.py", "--config", f"/pkg/configs/{variant['name']}/{config}", "--rows", rows,
        "--serve-kwargs", json.dumps(variant.get("serve_chat_template_kwargs", {})),
    ]  # fmt: skip
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(done.stderr[-3000:])
    return json.loads(done.stdout.strip().splitlines()[-1])


@app.function(gpu="H100", cpu=8, memory=98304, timeout=TRAIN_HOURS * 3600, volumes=VOLUMES)
def train_run(variant: dict, method: str, config: str, run_name: str, smoke: bool, overrides: list[str]) -> dict:
    runs.reload()
    out = Path("/mnt/pl/ckpt") / (run_name + ("-smoke" if smoke else ""))
    log = Path("/mnt/pl/logs") / f"{out.name}.log"
    command = ["python", SCRIPTS[method], f"/pkg/configs/{variant['name']}/{config}", f"--output_dir={out}"]
    command += ["--report_to=none", *overrides] + (["--max_steps=10", "--save_strategy=no"] if smoke else [])
    start = time.monotonic()
    returncode = _run_logged(command, log)
    result = {"returncode": returncode, "train_seconds": round(time.monotonic() - start), "output_dir": str(out)}
    runs.commit()
    result["log_tail"] = log.read_text()[-4000:]
    return result


@app.function(cpu=8, memory=65536, timeout=MERGE_HOURS * 3600, volumes=VOLUMES)
def merge_adapter(run_name: str) -> dict:
    """Folds the run's last adapter into its base on CPU: Halo's merge loads on the host and needs no GPU."""
    runs.reload()
    out = Path("/mnt/pl/ckpt") / run_name
    log = Path("/mnt/pl/logs") / f"{out.name}.log"
    checkpoints = sorted(out.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))
    adapter = out if (out / "adapter_config.json").exists() else checkpoints[-1]
    merged = Path("/mnt/pl/merged") / run_name
    merge = ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(adapter)]
    returncode = _run_logged([*merge, "--output_dir", str(merged)], log)
    runs.commit()
    return {"merge_returncode": returncode, "merged": str(merged) if returncode == 0 else None}


def _merge(run_name: str) -> dict:
    stage = spend.reserve_stage(f"merge {run_name}", MERGE_HOURS, **MERGE_STAGE)
    try:
        return merge_adapter.remote(run_name)
    finally:
        spend.end_stage(stage)


@app.local_entrypoint()
def check(rows: str, config: str = "sft.yaml", variant: str = "", out: str = "") -> None:
    stage = spend.reserve_stage(f"check {rows}", CHECK_HOURS, cores=8, memory_gib=32)
    try:
        report = check_rows.remote(_variant(variant), config, rows)
    finally:
        spend.end_stage(stage)
    if out:
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
    summary = {k: (len(v) if isinstance(v, list | dict) else v) for k, v in report.items()}
    print(json.dumps(summary))


@app.local_entrypoint()
def train(
    method: str, config: str, run_name: str, smoke: bool = False, variant: str = "", overrides: str = ""
) -> None:
    """`overrides` holds extra `--key=value` flags for the Halo script, such as `--num_train_epochs=1`."""
    stage = spend.reserve_stage(f"{method} {run_name}", TRAIN_HOURS, h100s=1, cores=8, memory_gib=96)
    try:
        result = train_run.remote(_variant(variant), method, config, run_name, smoke, overrides.split())
    finally:
        spend.end_stage(stage)
    print(result.pop("log_tail"))
    if result["returncode"] == 0 and not smoke:
        result |= _merge(run_name)
    print(json.dumps(result))
    if result["returncode"] or result.get("merge_returncode"):
        raise SystemExit(1)


@app.local_entrypoint()
def merge(run_name: str) -> None:
    """Merges a trained run's adapter again, without retraining."""
    result = _merge(run_name)
    print(json.dumps(result))
    if result["merge_returncode"]:
        raise SystemExit(1)
