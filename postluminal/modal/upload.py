"""Model uploads to private Hugging Face repos from the runs Volume. Its own app because Modal looks up every secret an
app's functions name when any of them runs, and the upload secret exists only around the upload steps.
Entrypoint: upload. Nothing here makes a repo public.
"""

# Modal loads each app file alone in its containers, so the blocks this file shares with ship.py stay copies.
# jscpd:ignore-start  # noqa: ERA001
import json
import shlex
import subprocess
import sys
from pathlib import Path

import modal

PKG = Path(__file__).parents[1]
# Modal imports this file in containers that carry no postluminal; only the laptop's entrypoints use spend.
if modal.is_local():
    sys.path.insert(0, str(PKG / "src"))
    from postluminal import spend
# jscpd:ignore-end  # noqa: ERA001
HF_HUB = "huggingface_hub==1.21.0"
# The stage's timeout; the Modal cap reserves the stage at this length before it starts.
STAGE_HOURS = 1
UPLOAD_STAGE = {"cores": 4, "memory_gib": 16}

upload_image = modal.Image.debian_slim(python_version="3.12").pip_install(HF_HUB)
runs = modal.Volume.from_name("postluminal-runs", create_if_missing=True, version=2)
app = modal.App("postluminal-upload")


# jscpd:ignore-start  # noqa: ERA001
def _logged(command: list[str], log: list[str]) -> str:
    done = subprocess.run(command, capture_output=True, text=True)
    log.append(f"$ {shlex.join(command)}\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    if done.returncode:
        raise RuntimeError("\n".join(log)[-6000:])
    return done.stdout


# jscpd:ignore-end  # noqa: ERA001


@app.function(
    image=upload_image,
    cpu=4,
    memory=16384,
    timeout=STAGE_HOURS * 3600,
    volumes={"/mnt/pl": runs},
    secrets=[modal.Secret.from_name("postluminal-hf-upload")],
)
def upload_model(repo_id: str, folder: str, card: bytes, include: list[str]) -> dict:
    """Uploads `folder` from the Volume, then the card, to a model repo it creates private; refuses a repo that
    exists and is public, since making anything public is the owner's step."""
    runs.reload()
    log: list[str] = []
    _logged(["hf", "repos", "create", repo_id, "--repo-type", "model", "--private", "--exist-ok"], log)
    info = _logged(["hf", "models", "info", repo_id, "--expand", "private", "--json"], log)
    if json.loads(info)["private"] is not True:
        raise RuntimeError(f"{repo_id} exists and is public; uploads go to private repos only")
    patterns = [arg for pattern in include for arg in ("--include", pattern)]
    message = f"Upload {Path(folder).name}"
    # `hf upload` creates a missing repo public unless it gets --private, so each upload carries it as well.
    _logged(
        [
            "hf",
            "upload",
            repo_id,
            folder,
            ".",
            "--repo-type",
            "model",
            "--private",
            *patterns,
            "--commit-message",
            message,
        ],
        log,
    )
    card_path = Path("/tmp/README.md")
    card_path.write_bytes(card)
    _logged(
        [
            "hf",
            "upload",
            repo_id,
            str(card_path),
            "README.md",
            "--repo-type",
            "model",
            "--private",
            "--commit-message",
            "Card",
        ],
        log,
    )
    return {"log_tail": "\n".join(log)[-4000:]}


@app.local_entrypoint()
def upload(repo: str, folder: str, card: str, include: str = "") -> None:
    """Uploads a Volume folder such as /mnt/pl/merged/sft-b and a local card to a private model repo."""
    patterns = [p for p in include.split(",") if p]
    stage = spend.reserve_stage(f"upload {repo}", STAGE_HOURS, **UPLOAD_STAGE)
    try:
        result = upload_model.remote(repo, folder, Path(card).read_bytes(), patterns)
    finally:
        spend.end_stage(stage)
    print(result["log_tail"])
