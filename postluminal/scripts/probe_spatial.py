"""Probes which spatial shader features the renderer supports, how long renders take and whether shadows stay on.

Run once on the render box, in the render image, with the Mesa and display environment `eval/inside.sh` exports.
Writes results/spatial_support.json.
"""

import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from postluminal import PROJECT_DIR
from postluminal.create import render_mask
from postluminal.godot_renderer import SPATIAL_SCENE, GodotRenderer
from postluminal.reference import ReferenceRenderer
from postluminal.render_spec import CREATE_SIZE, RenderSpec, create_spec_for
from postluminal.score import STATIC_MEAN_ABS, mean_abs_on
from postluminal.spatial_support import (
    SUPPORT_PATH,
    allowed_hints,
    create_timeout_s,
    feature_verdict,
    refused_names,
    shadows_allowed,
)

GODOT_SOURCE = PROJECT_DIR / "godot"
WORK_DIR = PROJECT_DIR / "results" / "staging" / "create" / "probe"
SCENE_FILE = "test_scene_3d.tscn"
SHADOWS_OFF_LINE = "shadow_enabled = false"
SHADOWS_ON_LINE = "shadow_enabled = true"
# Far above any real render time: a slow feature must be measured, not cut off.
PROBE_TIMEOUT_S = 120.0
LARGE_SIZE = (960, 540)


def material(
    fragment: str = "", vertex: str = "", declarations: str = "", render_mode: str = "", light: str = ""
) -> str:
    """The control material plus the given parts. `shader_type spatial;` stays alone on line 1: the time uniform is declared there."""
    parts = ["shader_type spatial;"]
    if render_mode:
        parts.append(f"render_mode {render_mode};")
    if declarations:
        parts.append(declarations)
    if vertex:
        parts.append(f"void vertex() {{\n{vertex}\n}}")
    parts.append(f"void fragment() {{\nALBEDO = vec3(0.5);\nROUGHNESS = 0.5;\n{fragment}\n}}")
    if light:
        parts.append(f"void light() {{\n{light}\n}}")
    return "\n".join(parts) + "\n"


CONTROL = material()
ANIMATED = material("EMISSION = vec3(0.4, 0.2, 0.1) * (0.5 + 0.5 * sin(TIME * 3.0));")
METAL = material("METALLIC = 1.0;")
MIRRORED = "VERTEX = -VERTEX;"


@dataclass(frozen=True)
class Feature:
    name: str
    test: str
    # The material the test is compared against, for a feature that shows only beside a setting the control lacks.
    control: str = CONTROL


# Spec 4.2 items 1 to 25, in order. `name` is the key SPATIAL_REFUSED uses.
FEATURES = (
    Feature("VERTEX", material(vertex="VERTEX.y += 0.5 * sin(VERTEX.x * 6.0 + TIME * 3.0);")),
    Feature(
        "NORMAL",
        material(vertex="NORMAL = normalize(vec3(sin(VERTEX.x * 5.0 + TIME * 2.0), 1.0, cos(VERTEX.z * 5.0)));"),
    ),
    Feature(
        "NORMAL_MAP",
        material(
            "NORMAL_MAP = vec3(0.5 + 0.5 * sin(UV.x * 40.0 + TIME * 2.0), 0.5 + 0.5 * cos(UV.y * 40.0), 1.0);\n"
            "NORMAL_MAP_DEPTH = 2.0;"
        ),
    ),
    Feature("ROUGHNESS", material("METALLIC = 1.0;\nROUGHNESS = 0.05;"), METAL),
    Feature("METALLIC", material("METALLIC = 1.0;")),
    Feature("SPECULAR", material("ROUGHNESS = 0.1;\nSPECULAR = 1.0;"), material("ROUGHNESS = 0.1;")),
    Feature("EMISSION", material("EMISSION = vec3(2.0, 0.6, 0.1) * (0.5 + 0.5 * sin(TIME * 3.0));")),
    Feature("RIM", material("RIM = 1.0;\nRIM_TINT = 0.0;")),
    Feature("CLEARCOAT", material("CLEARCOAT = 1.0;\nCLEARCOAT_ROUGHNESS = 0.0;")),
    Feature(
        "ANISOTROPY",
        material("METALLIC = 1.0;\nROUGHNESS = 0.3;\nANISOTROPY = 1.0;\nANISOTROPY_FLOW = vec2(1.0, 0.0);"),
        material("METALLIC = 1.0;\nROUGHNESS = 0.3;"),
    ),
    Feature("SSS_STRENGTH", material("SSS_STRENGTH = 1.0;")),
    Feature("BACKLIGHT", material("BACKLIGHT = vec3(1.0, 0.0, 0.0);")),
    Feature("AO", material("AO = 0.0;\nAO_LIGHT_AFFECT = 1.0;")),
    Feature("ALPHA", material("ALPHA = 0.3;", render_mode="blend_mix")),
    Feature(
        "ALPHA_SCISSOR_THRESHOLD",
        material("ALPHA = 0.5 + 0.5 * sin(UV.x * 30.0 + TIME * 2.0);\nALPHA_SCISSOR_THRESHOLD = 0.5;"),
    ),
    Feature(
        "hint_screen_texture",
        material(
            "ALBEDO = vec3(1.0) - texture(screen_tex, SCREEN_UV).rgb;",
            declarations="uniform sampler2D screen_tex : hint_screen_texture, filter_linear_mipmap;",
        ),
    ),
    Feature(
        "hint_depth_texture",
        material(
            "ALBEDO = vec3(fract(texture(depth_tex, SCREEN_UV).r * 40.0));",
            declarations="uniform sampler2D depth_tex : hint_depth_texture, filter_nearest;",
        ),
    ),
    Feature(
        "hint_normal_roughness_texture",
        material(
            "ALBEDO = texture(normal_tex, SCREEN_UV).xyz;",
            declarations="uniform sampler2D normal_tex : hint_normal_roughness_texture, filter_nearest;",
        ),
    ),
    Feature("light()", material(light="DIFFUSE_LIGHT += vec3(1.0, 0.0, 0.0) * ATTENUATION;")),
    Feature("unshaded", material("ALBEDO = vec3(0.9, 0.2, 0.2);", render_mode="unshaded")),
    # Mirroring flips the winding: culled, the plane vanishes and the sphere shows its inside; uncull and both return.
    Feature(
        "cull_disabled",
        material(vertex=MIRRORED, render_mode="cull_disabled"),
        material(vertex=MIRRORED),
    ),
    Feature("blend_add", material("ALBEDO = vec3(0.5);", render_mode="blend_add")),
    Feature("diffuse_toon", material(render_mode="diffuse_toon, specular_toon")),
    Feature(
        "varying",
        material(
            "ALBEDO = vec3(0.5 + 0.5 * wave);",
            vertex="wave = sin(VERTEX.x * 8.0 + TIME * 2.0);",
            declarations="varying float wave;",
        ),
    ),
    Feature("FRAGCOORD", material("ALBEDO = vec3(fract(FRAGCOORD.x * 0.05), fract(VIEW.y * 4.0), SCREEN_UV.x);")),
    Feature(
        "CAMERA_POSITION_WORLD",
        material(
            "ALBEDO = vec3(fract(length(CAMERA_POSITION_WORLD)), fract(NODE_POSITION_WORLD.x), "
            "fract(MODEL_MATRIX[3].x * 0.5 + INV_VIEW_MATRIX[3].y));"
        ),
    ),
    Feature(
        "instance uniform",
        material("ALBEDO = tint;", declarations="instance uniform vec3 tint : source_color = vec3(1.0, 0.2, 0.2);"),
    ),
)


@dataclass(frozen=True)
class Request:
    frames: list[np.ndarray] | None
    seconds: float
    first_error: str | None


class Prober:
    """Renders in a fresh Godot process per request, on one copy of the project, and keeps each request's time."""

    def __init__(self, project_dir: Path):
        self.project_dir = project_dir
        self.request_seconds: list[float] = []
        self.gl_renderer = ""

    def open(self) -> GodotRenderer:
        return GodotRenderer(self.project_dir, WORK_DIR, PROBE_TIMEOUT_S, SPATIAL_SCENE)

    def render(self, source: str, spec: RenderSpec) -> Request:
        with self.open() as renderer:
            start = time.perf_counter()
            result = renderer.render(source, spec, "spatial")
            seconds = time.perf_counter() - start
            self.gl_renderer = renderer.gl_renderer
        if result.timed_out:
            raise RuntimeError(f"a request timed out after {PROBE_TIMEOUT_S} s:\n{source}")
        self.request_seconds.append(seconds)
        error = result.compile_errors[0].message if result.compile_errors else None
        return Request(result.frames, seconds, error)


def frames_equal(a: list[np.ndarray], b: list[np.ndarray]) -> bool:
    return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def require_frames(request: Request, what: str) -> list[np.ndarray]:
    if request.frames is None:
        raise RuntimeError(f"{what} did not render: {request.first_error}")
    return request.frames


def project_copy(parent: Path, shadows: bool) -> Path:
    """The godot project with the Sun's shadows set, so the repository's scene is never edited."""
    project = parent / f"shadows_{'on' if shadows else 'off'}"
    shutil.copytree(GODOT_SOURCE, project, ignore=shutil.ignore_patterns(".godot"))
    scene = project / SCENE_FILE
    text = scene.read_text()
    if text.count(SHADOWS_OFF_LINE) != 1:
        raise RuntimeError(f"{SCENE_FILE} must hold exactly one '{SHADOWS_OFF_LINE}' line (the Sun's)")
    if shadows:
        scene.write_text(text.replace(SHADOWS_OFF_LINE, SHADOWS_ON_LINE))
    return project


def probe_shadows(spec: RenderSpec, parent: Path) -> tuple[dict, Path]:
    """Times the animated material with shadows off and on, two processes each; returns the verdict and the project to use."""
    runs = {}
    projects = {}
    for shadows in (False, True):
        projects[shadows] = project_copy(parent, shadows)
        prober = Prober(projects[shadows])
        first, second = (prober.render(ANIMATED, spec) for _ in range(2))
        frames = [
            require_frames(r, f"the animated material with shadows {'on' if shadows else 'off'}")
            for r in (first, second)
        ]
        runs[shadows] = (min(first.seconds, second.seconds) / len(frames[0]), frames_equal(*frames))
    (seconds_off, _), (seconds_on, deterministic) = runs[False], runs[True]
    allowed = shadows_allowed(deterministic, seconds_on, seconds_off)
    verdict = {
        "allowed": allowed,
        "deterministic": deterministic,
        "seconds_per_frame_on": seconds_on,
        "seconds_per_frame_off": seconds_off,
    }
    return verdict, projects[allowed]


def probe_features(prober: Prober, spec: RenderSpec, mask: np.ndarray) -> list[dict]:
    controls: dict[str, list[np.ndarray]] = {}
    rows = []
    for feature in FEATURES:
        if feature.control not in controls:
            controls[feature.control] = require_frames(
                prober.render(feature.control, spec), f"the control of {feature.name}"
            )
        first = prober.render(feature.test, spec)
        compiled = first.frames is not None
        visible = deterministic = False
        if compiled:
            second = prober.render(feature.test, spec)
            visible = any(
                mean_abs_on(a, b, mask) > STATIC_MEAN_ABS
                for a, b in zip(first.frames, controls[feature.control], strict=True)
            )
            deterministic = frames_equal(first.frames, require_frames(second, feature.name))
        allowed, reason = feature_verdict(compiled, visible, deterministic)
        rows.append(
            {
                "name": feature.name,
                "compiled": compiled,
                "visible": visible,
                "deterministic": deterministic,
                "seconds_per_frame": first.seconds / len(spec.frame_keys()),
                "allowed": allowed,
                "reason": reason,
                "compile_error": first.first_error,
            }
        )
    Image.fromarray(controls[CONTROL][0]).save(WORK_DIR / "control.png")
    return rows


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    spec = create_spec_for(0, False)
    with tempfile.TemporaryDirectory(dir=WORK_DIR) as scratch:
        shadows, project = probe_shadows(spec, Path(scratch))
        prober = Prober(project)
        with prober.open() as renderer:
            mask = render_mask(renderer, CREATE_SIZE)
        features = probe_features(prober, spec, mask)
        seconds_per_frame = {}
        for size in (CREATE_SIZE, LARGE_SIZE):
            sized = replace(spec, sizes=(size,))
            request = prober.render(ANIMATED, sized)
            seconds_per_frame[f"{size[0]}x{size[1]}"] = request.seconds / len(sized.frame_keys())
        slowest = max(prober.request_seconds)
    # GodotRenderer reports only the GL renderer; the Mesa build comes from the reference renderer's GL context, as in refcache.
    with ReferenceRenderer() as reference:
        mesa_version = reference.mesa_version
    support = {
        "scene": {
            "sun_shadows": shadows["allowed"],
            "changes": ["Sun shadow_enabled false -> true"] if shadows["allowed"] else [],
        },
        "features": features,
        "shadows": shadows,
        "seconds_per_frame": seconds_per_frame,
        "slowest_request_s": slowest,
        "create_timeout_s": create_timeout_s(slowest),
        "godot": subprocess.run(["godot", "--version"], capture_output=True, text=True, check=True).stdout.strip(),
        "mesa": mesa_version,
        "renderer": prober.gl_renderer,
    }
    SUPPORT_PATH.write_text(json.dumps(support, indent=2) + "\n")
    print(
        json.dumps(
            {
                "allowed": [f["name"] for f in features if f["allowed"]],
                "refused": refused_names(support),
                "allowed_hints": allowed_hints(support),
                "create_timeout_s": support["create_timeout_s"],
            }
        )
    )


if __name__ == "__main__":
    main()
