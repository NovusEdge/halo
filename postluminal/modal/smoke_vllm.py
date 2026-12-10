"""Serve Ministral 3 8B from Halo's public vLLM image, port the 30 hand-port sources once, and measure speed."""

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

PKG = Path(__file__).parents[1]
MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
SYSTEM = "You port Shadertoy GLSL fragment shaders to Godot 4 canvas_item shaders. Reply with only the complete .gdshader source in one ```glsl code block."
RULES = (
    "Rules:\n"
    "- Start with `shader_type canvas_item;` and put the body of mainImage in `void fragment()`.\n"
    "- Write the colour to COLOR with alpha 1.0.\n"
    "- Use TIME for iTime. Compute the resolution as `1.0 / SCREEN_PIXEL_SIZE`; never hard-code sizes.\n"
    "- {origin_rule}\n"
    "- If the shader uses iMouse, declare `uniform vec4 iMouse;` and keep Shadertoy's meaning.\n"
)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        'command -v python || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/cache/hf"})
)
cache = modal.Volume.from_name("postluminal-hf-cache", create_if_missing=True, version=2)
app = modal.App("postluminal-smoke-vllm", image=vllm_image)


@app.function(gpu="H100", timeout=3600, volumes={"/cache": cache}, secrets=[modal.Secret.from_name("postluminal-hf")])
def port_all(sources: dict[str, str], origin_rule: str) -> dict:
    command = ["vllm", "serve", MODEL, "--max-model-len", "8192", "--port", "8000"]
    server = subprocess.Popen(command)
    start = time.perf_counter()
    while True:
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=2)
            break
        except OSError:
            if server.poll() is not None or time.perf_counter() - start > 1800:
                return {"error": "vLLM did not become healthy", "returncode": server.poll(), "command": command}
            time.sleep(5)
    load_s = time.perf_counter() - start
    outputs, tokens, gen_start = {}, 0, time.perf_counter()
    for slug, glsl in sources.items():
        body = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": RULES.format(origin_rule=origin_rule) + "\n```glsl\n" + glsl + "\n```"},
            ],
            "temperature": 0.0,
            "max_tokens": 2048,
            "seed": 0,
        }
        request = urllib.request.Request(
            "http://localhost:8000/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        reply = json.loads(urllib.request.urlopen(request, timeout=600).read())
        outputs[slug] = reply["choices"][0]["message"]["content"]
        tokens += reply["usage"]["completion_tokens"]
    gen_s = time.perf_counter() - gen_start
    server.terminate()
    return {
        "command": command,
        "load_seconds": round(load_s, 1),
        "completion_tokens": tokens,
        "sequential_tokens_per_second": round(tokens / gen_s, 1),
        "outputs": outputs,
    }


@app.local_entrypoint()
def main(origin: str):
    rule = {
        "top": "Shadertoy's fragCoord origin is bottom-left and Godot's FRAGCOORD origin is top-left: use `vec2(FRAGCOORD.x, res.y - FRAGCOORD.y)`.",
        "bottom": "Shadertoy's fragCoord and Godot's FRAGCOORD share the bottom-left origin: use `FRAGCOORD.xy`.",
    }[origin]
    sources = {p.stem: p.read_text() for p in sorted((PKG / "handports").glob("*.glsl"))}
    report = port_all.remote(sources, rule)
    out_dir = PKG / "results" / "smoke_vllm_ports"
    out_dir.mkdir(parents=True, exist_ok=True)
    for slug, text in report.pop("outputs", {}).items():
        (out_dir / f"{slug}.txt").write_text(text)
    (PKG / "results" / "smoke_vllm.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
