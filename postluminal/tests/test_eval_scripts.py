import re
import shutil
import subprocess
from pathlib import Path

import pytest

PKG = Path(__file__).parents[1]
REPO = PKG.parent
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
GODOT_VERSION = "4.7.2.stable.official.ed1daf0bf"


def _bin(tmp_path, **scripts):
    """A PATH of stub commands plus the shell tools the scripts use, and no real docker or GPU tools."""
    directory = tmp_path / "bin"
    directory.mkdir()
    for tool in ("sh", "cat", "mkdir", "tr", "dirname", "basename", "head", "printf", "date", "rm", "tail"):
        (directory / tool).symlink_to(shutil.which(tool))
    for name, body in ({"uname": "echo x86_64"} | scripts).items():
        stub = directory / name.replace("_", "-")
        stub.write_text(f"#!/bin/sh\n{body}\n")
        stub.chmod(0o755)
    return str(directory)


def _run(tmp_path, path, env, *args):
    base = {"PATH": path, "HOME": str(tmp_path), "HF_HOME": str(tmp_path / "hf"), "POSTLUMINAL_DRY_RUN": "1"}
    done = subprocess.run(
        ["sh", str(PKG / "eval" / "run.sh"), *args], env=base | env, capture_output=True, text=True, check=True
    )
    return done.stdout.splitlines()


def test_docker_mode_serves_the_model_through_the_vllm_entrypoint_and_scores_beside_it(tmp_path):
    path = _bin(tmp_path, docker="exit 0", nvidia_smi="echo 'NVIDIA H100 80GB HBM3'")
    out = tmp_path / "out"
    lines = _run(tmp_path, path, {"POSTLUMINAL_VARIANT": "ministral3-8b"}, "org/m", "1 2", str(out))
    vllm_args = " ".join((PKG / "configs" / "ministral3-8b" / "vllm.args").read_text().split())
    assert [re.sub(r"postluminal-vllm-\d+", "postluminal-vllm-N", line) for line in lines] == [
        "docker run -d --rm --name postluminal-vllm-N --gpus all --ipc=host --network host -e VLLM_SERVER_DEV_MODE=0 "
        f"-v {tmp_path}/hf:/root/.cache/huggingface --entrypoint vllm {VLLM_IMAGE} serve org/m --port 8000 {vllm_args}",
        f"docker run --rm --network host -e POSTLUMINAL_NO_INSTALL -v {REPO}:/src:ro -v {out}:/out -w /src "
        f"public.ecr.aws/whitecircle/halo:hopper-1.3.0 sh {PKG.name}/eval/inside.sh postluminal.evalcmd run "
        "--model org/m --label org/m --seeds 1 2 --out /out",
        f"results: {out}/summary.json",
    ]


def test_docker_mode_takes_the_client_image_and_extra_flags(tmp_path):
    path = _bin(tmp_path, docker="exit 0", nvidia_smi="echo 'NVIDIA B200'")
    env = {
        "POSTLUMINAL_VARIANT": "qwen3.5-9b",
        "POSTLUMINAL_CLIENT_IMAGE": "ghcr.io/x/render@sha256:abc",
        "POSTLUMINAL_EVAL_ARGS": "--fresh 20 --sets set3",
    }
    client = _run(tmp_path, path, env, "org/m", "1", str(tmp_path / "out"))[1]
    assert f" ghcr.io/x/render@sha256:abc sh {PKG.name}/eval/inside.sh " in client
    assert client.endswith("--seeds 1 --out /out --fresh 20 --sets set3")


def test_in_image_mode_scores_the_given_server_with_its_key(tmp_path):
    path = _bin(tmp_path, docker="exit 0")
    env = {"VLLM_URL": "https://t.modal.run/v1", "POSTLUMINAL_VLLM_KEY": "k", "POSTLUMINAL_EVAL_ARGS": "--fresh 20"}
    out = tmp_path / "out"
    assert _run(tmp_path, path, env, "org/m", "1", str(out))[0] == (
        f"sh {PKG}/eval/inside.sh postluminal.evalcmd run --base-url https://t.modal.run/v1 "
        f"--model org/m --label org/m --seeds 1 --out {out} --api-key-env POSTLUMINAL_VLLM_KEY --fresh 20"
    )


def test_setup_installs_nothing_when_the_renderers_are_present(tmp_path):
    python = tmp_path / "python3"
    path = _bin(tmp_path, godot=f"echo {GODOT_VERSION}", Xvfb="exit 0", python3="echo 5.13.0", dpkg_query="exit 1")
    record = tmp_path / "setup.json"
    env = {"PATH": path, "POSTLUMINAL_SETUP_RECORD": str(record), "POSTLUMINAL_NO_INSTALL": "1"}
    subprocess.run(["sh", str(PKG / "eval" / "setup.sh")], env=env, capture_output=True, check=True)
    assert '"apt_snapshot": "preinstalled"' in record.read_text() and not python.exists()


def test_run_refuses_a_host_other_than_x86_64_before_serving_the_model(tmp_path):
    path = _bin(tmp_path, uname="echo aarch64", docker="echo docker must not run; exit 9", nvidia_smi="echo GB200")
    base = {"PATH": path, "HOME": str(tmp_path), "POSTLUMINAL_DRY_RUN": "1"}
    done = subprocess.run(["sh", str(PKG / "eval" / "run.sh"), "org/m"], env=base, capture_output=True, text=True)
    assert done.returncode == 3 and done.stdout == ""
    assert done.stderr.strip() == "postluminal renders on x86_64 only; run the eval command on an x86_64 host"


def test_setup_refuses_a_host_other_than_x86_64_before_installing_anything(tmp_path):
    path = _bin(tmp_path, uname="echo aarch64", apt_get="echo apt-get must not run; exit 9", godot="exit 9")
    env = {"PATH": path, "POSTLUMINAL_SETUP_RECORD": str(tmp_path / "setup.json")}
    done = subprocess.run(["sh", str(PKG / "eval" / "setup.sh")], env=env, capture_output=True, text=True)
    assert done.returncode == 3
    assert done.stderr.strip() == "postluminal renders on x86_64 only; run the eval command on an x86_64 host"
    assert "apt-get" not in done.stdout and not (tmp_path / "setup.json").exists()


def test_setup_without_install_names_what_is_missing_and_exits_3(tmp_path):
    path = _bin(tmp_path, Xvfb="exit 0", python3="exit 1", apt_get="echo apt-get must not run; exit 9")
    env = {"PATH": path, "POSTLUMINAL_SETUP_RECORD": str(tmp_path / "setup.json"), "POSTLUMINAL_NO_INSTALL": "1"}
    done = subprocess.run(["sh", str(PKG / "eval" / "setup.sh")], env=env, capture_output=True, text=True)
    assert done.returncode == 3 and "missing: godot moderngl" in done.stderr and "apt-get" not in done.stdout


@pytest.mark.parametrize(
    ("godot", "moderngl", "named"),
    [
        (
            "4.7.1.stable.official.abc",
            "5.13.0",
            "godot(found 4.7.1.stable.official.abc, need 4.7.2.stable.official.ed1daf0bf)",
        ),
        (GODOT_VERSION, "5.12.0", "moderngl(found 5.12.0, need 5.13.0)"),
    ],
)
def test_a_preinstalled_godot_or_moderngl_of_another_version_counts_as_missing(tmp_path, godot, moderngl, named):
    path = _bin(tmp_path, godot=f"echo {godot}", Xvfb="exit 0", python3=f"echo {moderngl}", apt_get="exit 9")
    env = {"PATH": path, "POSTLUMINAL_SETUP_RECORD": str(tmp_path / "setup.json"), "POSTLUMINAL_NO_INSTALL": "1"}
    done = subprocess.run(["sh", str(PKG / "eval" / "setup.sh")], env=env, capture_output=True, text=True)
    assert done.returncode == 3 and named in done.stderr
