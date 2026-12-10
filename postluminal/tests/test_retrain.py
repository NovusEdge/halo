import os
import shutil
import subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT / "scripts" / "retrain.sh"
VOLUME_ROWS = "/mnt/pl/data/sft/train.jsonl"


def _retrain(tmp_path, *args, **env):
    root = tmp_path / "root"
    shutil.copytree(PROJECT / "configs", root / "postluminal" / "configs")
    out = tmp_path / "out"
    done = subprocess.run(
        ["bash", str(SCRIPT), str(out), *args], cwd=root, capture_output=True, text=True,
        env={**os.environ, "DRY_RUN": "1", **env},
    )  # fmt: skip
    return done, out


def test_default_run_downloads_the_published_rows_and_trains_on_them(tmp_path):
    done, out = _retrain(tmp_path)
    assert done.returncode == 0, done.stderr
    rows = f"{out}/data/sft/train.jsonl"
    assert "hf download NovusEdge/postluminal-ports sft/train.jsonl --repo-type dataset" in done.stdout
    assert f"rows: {rows}" in done.stdout
    config = (out / "sft.yaml").read_text()
    assert f"- {rows}\n" in config and "/mnt/pl/data" not in config
    assert f"scripts/training/sft.py {out}/sft.yaml --output_dir={out}/sft" in done.stdout


def test_rows_override_skips_the_download(tmp_path):
    done, out = _retrain(tmp_path, "--max_steps=2", ROWS="/somewhere/train.jsonl")
    assert done.returncode == 0, done.stderr
    assert "hf download" not in done.stdout
    assert "- /somewhere/train.jsonl\n" in (out / "sft.yaml").read_text()
    train_line = next(line for line in done.stdout.splitlines() if "sft.py" in line)
    assert "--max_steps=2" in train_line
    assert "--max_steps" not in next(line for line in done.stdout.splitlines() if "merge_peft" in line)


def test_the_committed_config_keeps_the_volume_path_for_modal_runs():
    for config in (PROJECT / "configs").glob("*/sft.yaml"):
        assert f"- {VOLUME_ROWS}\n" in config.read_text()
