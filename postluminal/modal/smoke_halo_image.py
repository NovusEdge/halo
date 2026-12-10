"""Can the public Halo image install Xvfb, Mesa and Godot 4.7.2 and run the render tests, and how long does setup take?"""

import json
import subprocess
import time
from pathlib import Path

import modal

PKG = Path(__file__).parents[1]
GODOT_URL = "https://github.com/godotengine/godot/releases/download/4.7.2-stable/Godot_v4.7.2-stable_linux.x86_64.zip"
GODOT_SHA512 = "9aa00f7a605200940bce3027a567b782f49bd8e940dd06ae9e987bd65aee1b1467edd56ed84fcdcbdd44354bf613bdbb4e5d2913e925850368e150c59ed54c65"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .add_local_dir(PKG, "/pkg", ignore=[".venv", "results"])
)
app = modal.App("postluminal-smoke-halo", image=image)

# The probe never fails: `ls -d` returns non-zero for a missing header directory, and that is the answer it records.
# moderngl builds glcontext from source when no wheel fits, so gcc and the GL/EGL/X11 headers decide the install.
ENV = "LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless PYTHONPATH=/pkg/src"
SETUP = [
    (
        "apt",
        "apt-get update && apt-get install -y --no-install-recommends xvfb xauth libgl1-mesa-dri libegl-mesa0 libegl1 libgles2 libxcursor1 libxinerama1 libxrandr2 libxi6 libfontconfig1 unzip",
    ),
    (
        "godot",
        f"curl -fsSL -o /tmp/godot.zip {GODOT_URL} && echo '{GODOT_SHA512}  /tmp/godot.zip' | sha512sum -c - && unzip -q /tmp/godot.zip -d /opt && mv /opt/Godot_v4.7.2-stable_linux.x86_64 /usr/local/bin/godot",
    ),
    (
        "build_probe",
        "command -v gcc; ls -d /usr/include/GL /usr/include/EGL /usr/include/X11; dpkg-query -W libgl1-mesa-dri; lscpu | sed -n 's/^Model name:[[:space:]]*//p'; grep -E '^(vendor_id|cpu family|model|model name)[[:space:]]*:' /proc/cpuinfo | head -4; nproc; true",
    ),
    ("python_deps", "python3 -m pip install --no-cache-dir moderngl"),
    (
        "render_tests",
        f"cd /pkg && {ENV} python3 -m pytest -q tests/test_reference.py tests/test_godot_renderer.py -k 'flat or origin or time or 01_ or 03_' && {ENV} python3 -m pytest -q tests/test_handports.py",
    ),
    (
        "dump_frames",
        f"cd /pkg && mkdir -p results && {ENV} python3 scripts/dump_frames.py /tmp/frames_modal.npz /pkg/results/frames_modal.json",
    ),
]


@app.function(cpu=4, memory=8192, timeout=3600)
def smoke() -> dict:
    report = {}
    for name, command in SETUP:
        start = time.perf_counter()
        done = subprocess.run(["bash", "-lc", command], capture_output=True, text=True)
        report[name] = {
            "seconds": round(time.perf_counter() - start, 1),
            "returncode": done.returncode,
            "tail": done.stdout[-1500:] + done.stderr[-1500:],
        }
        # A failed python_deps or render_tests is a finding, not a stop: the later steps still run.
        if done.returncode != 0 and name in ("apt", "godot"):
            break
    return {
        "steps": report,
        "frames_npz": Path("/tmp/frames_modal.npz").read_bytes() if Path("/tmp/frames_modal.npz").exists() else None,
        "frames_json": Path("/pkg/results/frames_modal.json").read_text()
        if Path("/pkg/results/frames_modal.json").exists()
        else None,
    }


@app.local_entrypoint()
def main():
    result = smoke.remote()
    report = result["steps"]
    (PKG / "results" / "smoke_halo_image.json").write_text(json.dumps(report, indent=2) + "\n")
    if result["frames_npz"]:
        (PKG / "results" / "frames").mkdir(exist_ok=True)
        (PKG / "results" / "frames" / "frames_modal.npz").write_bytes(result["frames_npz"])
        (PKG / "results" / "frames_modal.json").write_text(result["frames_json"])
    print(json.dumps({k: (v["seconds"], v["returncode"]) for k, v in report.items()}, indent=2))
