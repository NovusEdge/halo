"""The GLSL parts the generator composes: hashes, noises, SDF shapes, palettes, domain warps and raymarched scenes."""

import random
from collections.abc import Callable
from dataclasses import dataclass

# Parts hash lattice inputs only (integer-valued floor() results), which rounding cannot move (d13).
HASH_VARIANT = "sin"
HASH_VARIANTS = ("sin", "int")

_HASHES = {
    "sin": (
        ("hash12", "float hash12(vec2 p) {\n    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);\n}"),
        (
            "hash22",
            "vec2 hash22(vec2 p) {\n"
            "    vec2 q = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));\n"
            "    return fract(sin(q) * 43758.5453);\n"
            "}",
        ),
    ),
    "int": (
        (
            "pcg",
            "uint pcg(uint v) {\n"
            "    uint state = v * 747796405u + 2891336453u;\n"
            "    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;\n"
            "    return (word >> 22u) ^ word;\n"
            "}",
        ),
        (
            "hash12",
            "float hash12(vec2 p) {\n"
            "    uvec2 q = uvec2(ivec2(floor(p)) + 65536);\n"
            "    return float(pcg(q.x + pcg(q.y))) / 4294967295.0;\n"
            "}",
        ),
        (
            "hash22",
            "vec2 hash22(vec2 p) {\n"
            "    uvec2 q = uvec2(ivec2(floor(p)) + 65536);\n"
            "    uint h = pcg(q.x + pcg(q.y));\n"
            "    return vec2(float(h & 65535u), float(h >> 16u)) / 65535.0;\n"
            "}",
        ),
    ),
}
VALUE_NOISE = (
    "valueNoise",
    "float valueNoise(vec2 x) {\n"
    "    vec2 i = floor(x);\n"
    "    vec2 f = fract(x);\n"
    "    vec2 u = f * f * (3.0 - 2.0 * f);\n"
    "    float a = hash12(i);\n"
    "    float b = hash12(i + vec2(1.0, 0.0));\n"
    "    float c = hash12(i + vec2(0.0, 1.0));\n"
    "    float d = hash12(i + vec2(1.0, 1.0));\n"
    "    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);\n"
    "}",
)
GRADIENT_NOISE = (
    "gradientNoise",
    "float gradientNoise(vec2 x) {\n"
    "    vec2 i = floor(x);\n"
    "    vec2 f = fract(x);\n"
    "    vec2 u = f * f * (3.0 - 2.0 * f);\n"
    "    float va = dot(hash22(i) * 2.0 - 1.0, f);\n"
    "    float vb = dot(hash22(i + vec2(1.0, 0.0)) * 2.0 - 1.0, f - vec2(1.0, 0.0));\n"
    "    float vc = dot(hash22(i + vec2(0.0, 1.0)) * 2.0 - 1.0, f - vec2(0.0, 1.0));\n"
    "    float vd = dot(hash22(i + vec2(1.0, 1.0)) * 2.0 - 1.0, f - vec2(1.0, 1.0));\n"
    "    return 0.5 + 0.5 * mix(mix(va, vb, u.x), mix(vc, vd, u.x), u.y);\n"
    "}",
)
ROT2 = (
    "rot2",
    "mat2 rot2(float a) {\n    float c = cos(a);\n    float s = sin(a);\n    return mat2(vec2(c, s), vec2(-s, c));\n}",
)


@dataclass(frozen=True)
class Snippet:
    helpers: tuple[tuple[str, str], ...]
    expr: str

    def call(self, arg: str = "") -> str:
        return self.expr.replace("{arg}", arg)


@dataclass(frozen=True)
class Part:
    kind: str
    name: str
    build: Callable[[random.Random], Snippet]

    @property
    def label(self) -> str:
        return f"{self.kind}:{self.name}"


def glsl_float(x: float) -> str:
    """A GLSL float literal; ES 3.00 has no implicit int-to-float conversion, so every literal keeps its point."""
    return f"{x:.3f}"


def rand_float(rng: random.Random, low: float, high: float) -> str:
    return glsl_float(rng.uniform(low, high))


def rand_vec3(rng: random.Random, low: float, high: float) -> str:
    return f"vec3({rand_float(rng, low, high)}, {rand_float(rng, low, high)}, {rand_float(rng, low, high)})"


def hash_helpers() -> tuple[tuple[str, str], ...]:
    return _HASHES[HASH_VARIANT]


def _noise_value(rng: random.Random) -> Snippet:
    return Snippet((*hash_helpers(), VALUE_NOISE), "valueNoise({arg})")


def _noise_gradient(rng: random.Random) -> Snippet:
    return Snippet((*hash_helpers(), GRADIENT_NOISE), "gradientNoise({arg})")


def _noise_cellular(rng: random.Random) -> Snippet:
    text = (
        "float cellNoise(vec2 x) {\n"
        "    vec2 i = floor(x);\n"
        "    vec2 f = fract(x);\n"
        "    float best = 8.0;\n"
        "    for (int j = -1; j <= 1; j++) {\n"
        "        for (int k = -1; k <= 1; k++) {\n"
        "            vec2 cell = vec2(float(k), float(j));\n"
        "            vec2 r = cell + hash22(i + cell) - f;\n"
        "            best = min(best, dot(r, r));\n"
        "        }\n"
        "    }\n"
        "    return sqrt(best);\n"
        "}"
    )
    return Snippet((*hash_helpers(), ("cellNoise", text)), "cellNoise({arg})")


def _noise_fbm(rng: random.Random) -> Snippet:
    text = (
        "float fbm(vec2 x) {\n"
        "    float v = 0.0;\n"
        "    float a = 0.5;\n"
        f"    for (int i = 0; i < {rng.randint(4, 6)}; i++) {{\n"
        "        v += a * valueNoise(x);\n"
        "        x = mat2(vec2(1.6, 1.2), vec2(-1.2, 1.6)) * x;\n"
        "        a *= 0.5;\n"
        "    }\n"
        "    return v;\n"
        "}"
    )
    return Snippet((*hash_helpers(), VALUE_NOISE, ("fbm", text)), "fbm({arg})")


def _noise_ridged(rng: random.Random) -> Snippet:
    text = (
        "float ridgedNoise(vec2 x) {\n"
        "    float v = 0.0;\n"
        "    float a = 0.5;\n"
        "    for (int i = 0; i < 4; i++) {\n"
        "        float n = 1.0 - abs(2.0 * gradientNoise(x) - 1.0);\n"
        "        v += a * n * n;\n"
        "        x = mat2(vec2(1.7, 1.1), vec2(-1.1, 1.7)) * x;\n"
        "        a *= 0.5;\n"
        "    }\n"
        "    return v / 0.9375;\n"
        "}"
    )
    return Snippet((*hash_helpers(), GRADIENT_NOISE, ("ridgedNoise", text)), "ridgedNoise({arg})")


def _shape_circle(rng: random.Random) -> Snippet:
    text = "float sdCircle(vec2 p, float r) {\n    return length(p) - r;\n}"
    radius = f"{rand_float(rng, 0.3, 0.6)} + {rand_float(rng, 0.03, 0.1)} * sin(iTime * {rand_float(rng, 0.5, 2.0)})"
    return Snippet((("sdCircle", text),), f"sdCircle({{arg}}, {radius})")


def _shape_box(rng: random.Random) -> Snippet:
    text = (
        "float sdBox(vec2 p, vec2 b) {\n"
        "    vec2 d = abs(p) - b;\n"
        "    return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);\n"
        "}"
    )
    return Snippet(
        (("sdBox", text),), f"sdBox({{arg}}, vec2({rand_float(rng, 0.2, 0.6)}, {rand_float(rng, 0.15, 0.5)}))"
    )


def _shape_rounded_box(rng: random.Random) -> Snippet:
    text = (
        "float sdRoundBox(vec2 p, vec2 b, float r) {\n"
        "    vec2 d = abs(p) - b + r;\n"
        "    return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - r;\n"
        "}"
    )
    size = f"vec2({rand_float(rng, 0.3, 0.6)}, {rand_float(rng, 0.25, 0.5)})"
    return Snippet((("sdRoundBox", text),), f"sdRoundBox({{arg}}, {size}, {rand_float(rng, 0.05, 0.2)})")


def _shape_segment(rng: random.Random) -> Snippet:
    text = (
        "float sdSegment(vec2 p, vec2 a, vec2 b, float w) {\n"
        "    vec2 pa = p - a;\n"
        "    vec2 ba = b - a;\n"
        "    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);\n"
        "    return length(pa - ba * h) - w;\n"
        "}"
    )
    x, y = rand_float(rng, 0.2, 0.6), rand_float(rng, 0.1, 0.4)
    return Snippet(
        (("sdSegment", text),), f"sdSegment({{arg}}, vec2(-{x}, -{y}), vec2({x}, {y}), {rand_float(rng, 0.03, 0.12)})"
    )


def _shape_triangle(rng: random.Random) -> Snippet:
    text = (
        "float sdTriangle(vec2 p, float r) {\n"
        "    float k = 1.7320508;\n"
        "    p.x = abs(p.x) - r;\n"
        "    p.y = p.y + r / k;\n"
        "    if (p.x + k * p.y > 0.0) {\n"
        "        p = vec2(p.x - k * p.y, -k * p.x - p.y) / 2.0;\n"
        "    }\n"
        "    p.x -= clamp(p.x, -2.0 * r, 0.0);\n"
        "    return -length(p) * sign(p.y);\n"
        "}"
    )
    return Snippet((("sdTriangle", text),), f"sdTriangle({{arg}}, {rand_float(rng, 0.3, 0.6)})")


def _shape_hexagon(rng: random.Random) -> Snippet:
    text = (
        "float sdHexagon(vec2 p, float r) {\n"
        "    vec3 k = vec3(-0.866025404, 0.5, 0.577350269);\n"
        "    p = abs(p);\n"
        "    p -= 2.0 * min(dot(k.xy, p), 0.0) * k.xy;\n"
        "    p -= vec2(clamp(p.x, -k.z * r, k.z * r), r);\n"
        "    return length(p) * sign(p.y);\n"
        "}"
    )
    return Snippet((("sdHexagon", text),), f"sdHexagon({{arg}}, {rand_float(rng, 0.3, 0.55)})")


def _shape_star5(rng: random.Random) -> Snippet:
    text = (
        "float sdStar5(vec2 p, float r, float rf) {\n"
        "    vec2 k1 = vec2(0.809016994, -0.587785252);\n"
        "    vec2 k2 = vec2(-0.809016994, -0.587785252);\n"
        "    p.x = abs(p.x);\n"
        "    p -= 2.0 * max(dot(k1, p), 0.0) * k1;\n"
        "    p -= 2.0 * max(dot(k2, p), 0.0) * k2;\n"
        "    p.x = abs(p.x);\n"
        "    p.y -= r;\n"
        "    vec2 ba = rf * vec2(-k1.y, k1.x) - vec2(0.0, 1.0);\n"
        "    float h = clamp(dot(p, ba) / dot(ba, ba), 0.0, r);\n"
        "    return length(p - ba * h) * sign(p.y * ba.x - p.x * ba.y);\n"
        "}"
    )
    return Snippet(
        (("sdStar5", text),), f"sdStar5({{arg}}, {rand_float(rng, 0.35, 0.6)}, {rand_float(rng, 0.35, 0.6)})"
    )


def _shape_ring(rng: random.Random) -> Snippet:
    text = "float sdRing(vec2 p, float r, float w) {\n    return abs(length(p) - r) - w;\n}"
    radius = f"{rand_float(rng, 0.3, 0.6)} + {rand_float(rng, 0.02, 0.08)} * sin(iTime * {rand_float(rng, 0.5, 2.0)})"
    return Snippet((("sdRing", text),), f"sdRing({{arg}}, {radius}, {rand_float(rng, 0.03, 0.1)})")


def _shape_cross(rng: random.Random) -> Snippet:
    text = (
        "float sdCross(vec2 p, vec2 b, float r) {\n"
        "    p = abs(p);\n"
        "    p = (p.y > p.x) ? p.yx : p.xy;\n"
        "    vec2 q = p - b;\n"
        "    float k = max(q.y, q.x);\n"
        "    vec2 w = (k > 0.0) ? q : vec2(b.y - p.x, -k);\n"
        "    return sign(k) * length(max(w, 0.0)) + r;\n"
        "}"
    )
    arms = f"vec2({rand_float(rng, 0.4, 0.6)}, {rand_float(rng, 0.1, 0.2)})"
    return Snippet((("sdCross", text),), f"sdCross({{arg}}, {arms}, {rand_float(rng, 0.0, 0.05)})")


def _shape_rhombus(rng: random.Random) -> Snippet:
    ndot = ("ndot", "float ndot(vec2 a, vec2 b) {\n    return a.x * b.x - a.y * b.y;\n}")
    text = (
        "float sdRhombus(vec2 p, vec2 b) {\n"
        "    p = abs(p);\n"
        "    float h = clamp(ndot(b - 2.0 * p, b) / dot(b, b), -1.0, 1.0);\n"
        "    float d = length(p - 0.5 * b * vec2(1.0 - h, 1.0 + h));\n"
        "    return d * sign(p.x * b.y + p.y * b.x - b.x * b.y);\n"
        "}"
    )
    size = f"vec2({rand_float(rng, 0.4, 0.7)}, {rand_float(rng, 0.25, 0.5)})"
    return Snippet((ndot, ("sdRhombus", text)), f"sdRhombus({{arg}}, {size})")


def _palette_cosine(rng: random.Random) -> Snippet:
    text = (
        "vec3 palCosine(float t) {\n"
        f"    return {rand_vec3(rng, 0.4, 0.6)} + {rand_vec3(rng, 0.3, 0.5)} * cos(6.28318 * ({rand_vec3(rng, 0.5, 1.5)} * t + {rand_vec3(rng, 0.0, 1.0)}));\n"
        "}"
    )
    return Snippet((("palCosine", text),), "palCosine({arg})")


def _palette_gradient(rng: random.Random) -> Snippet:
    text = (
        "vec3 palGradient(float t) {\n"
        f"    return mix({rand_vec3(rng, 0.0, 0.5)}, {rand_vec3(rng, 0.5, 1.0)}, 0.5 + 0.5 * sin(t));\n"
        "}"
    )
    return Snippet((("palGradient", text),), "palGradient({arg})")


def _palette_hsv(rng: random.Random) -> Snippet:
    text = (
        "vec3 palHsv(float t) {\n"
        "    vec3 k = vec3(1.0, 2.0 / 3.0, 1.0 / 3.0);\n"
        f"    vec3 h = abs(fract(vec3(t * {rand_float(rng, 0.1, 0.4)} + {rand_float(rng, 0.0, 1.0)}) + k) * 6.0 - 3.0);\n"
        f"    return {rand_float(rng, 0.7, 1.0)} * mix(vec3(1.0), clamp(h - 1.0, 0.0, 1.0), {rand_float(rng, 0.5, 0.9)});\n"
        "}"
    )
    return Snippet((("palHsv", text),), "palHsv({arg})")


def _palette_ramp(rng: random.Random) -> Snippet:
    text = (
        "vec3 palRamp(float t) {\n"
        f"    float x = fract(t * {rand_float(rng, 0.1, 0.4)});\n"
        f"    vec3 c = mix({rand_vec3(rng, 0.0, 0.4)}, {rand_vec3(rng, 0.3, 0.8)}, smoothstep(0.0, 0.5, x));\n"
        f"    return mix(c, {rand_vec3(rng, 0.6, 1.0)}, smoothstep(0.5, 1.0, x));\n"
        "}"
    )
    return Snippet((("palRamp", text),), "palRamp({arg})")


def _palette_heat(rng: random.Random) -> Snippet:
    text = (
        "vec3 palHeat(float t) {\n"
        f"    float x = 0.5 + 0.5 * sin(t * {rand_float(rng, 0.5, 1.5)});\n"
        f"    return vec3(smoothstep(0.0, 0.5, x), smoothstep(0.3, 0.8, x), smoothstep(0.6, 1.0, x)) * {rand_float(rng, 0.8, 1.0)};\n"
        "}"
    )
    return Snippet((("palHeat", text),), "palHeat({arg})")


def _palette_bands(rng: random.Random) -> Snippet:
    levels = f"{rng.randint(3, 7)}.0"
    text = (
        "vec3 palBands(float t) {\n"
        f"    float level = floor(fract(t * {rand_float(rng, 0.1, 0.4)}) * {levels}) / {levels};\n"
        f"    return {rand_vec3(rng, 0.4, 0.6)} + {rand_vec3(rng, 0.3, 0.5)} * cos(6.28318 * (level + {rand_vec3(rng, 0.0, 1.0)}));\n"
        "}"
    )
    return Snippet((("palBands", text),), "palBands({arg})")


def _warp_polar(rng: random.Random) -> Snippet:
    text = (
        "vec2 warpPolar(vec2 p) {\n"
        # abs() folds the angle so it is continuous across the negative x axis; the parts that read it do not wrap.
        f"    return vec2(length(p) * {rand_float(rng, 1.0, 2.0)}, abs(atan(p.y, p.x)) / 3.14159265 + iTime * {rand_float(rng, 0.05, 0.3)});\n"
        "}"
    )
    return Snippet((("warpPolar", text),), "warpPolar({arg})")


def _warp_kaleidoscope(rng: random.Random) -> Snippet:
    text = (
        "vec2 warpKaleido(vec2 p) {\n"
        f"    float sector = 6.28318531 / {rng.randint(3, 8)}.0;\n"
        f"    float a = atan(p.y, p.x) + iTime * {rand_float(rng, 0.1, 0.5)};\n"
        # abs() mirrors each sector, so neighbouring sectors meet without a seam.
        "    a = abs(mod(a, sector) - 0.5 * sector);\n"
        "    return length(p) * vec2(cos(a), sin(a));\n"
        "}"
    )
    return Snippet((("warpKaleido", text),), "warpKaleido({arg})")


def _warp_swirl(rng: random.Random) -> Snippet:
    text = (
        "vec2 warpSwirl(vec2 p) {\n"
        "    float r = length(p);\n"
        f"    float a = {rand_float(rng, 1.0, 3.0)} * (1.0 - smoothstep(0.0, {rand_float(rng, 0.8, 1.5)}, r)) * sin(iTime * {rand_float(rng, 0.3, 1.0)});\n"
        "    float c = cos(a);\n"
        "    float s = sin(a);\n"
        "    return mat2(vec2(c, s), vec2(-s, c)) * p;\n"
        "}"
    )
    return Snippet((("warpSwirl", text),), "warpSwirl({arg})")


def _warp_tile(rng: random.Random) -> Snippet:
    cell = rng.uniform(0.5, 1.0)
    text = (
        "vec2 warpTile(vec2 p) {\n"
        f"    vec2 cell = vec2({glsl_float(cell)});\n"
        f"    vec2 shift = vec2(iTime * {rand_float(rng, 0.05, 0.3)}, -iTime * {rand_float(rng, 0.05, 0.3)});\n"
        f"    return (mod(p + shift, cell) - 0.5 * cell) * {glsl_float(2.0 / cell)};\n"
        "}"
    )
    return Snippet((("warpTile", text),), "warpTile({arg})")


def _warp_mirror(rng: random.Random) -> Snippet:
    text = (
        "vec2 warpMirror(vec2 p) {\n"
        f"    p = abs(p) - vec2({rand_float(rng, 0.1, 0.4)}, {rand_float(rng, 0.1, 0.4)});\n"
        f"    float a = iTime * {rand_float(rng, 0.1, 0.5)};\n"
        "    return mat2(vec2(cos(a), sin(a)), vec2(-sin(a), cos(a))) * abs(p);\n"
        "}"
    )
    return Snippet((("warpMirror", text),), "warpMirror({arg})")


def _warp_fbm(rng: random.Random) -> Snippet:
    noise = (
        "warpNoise",
        "float warpNoise(vec2 x) {\n"
        "    float v = 0.0;\n"
        "    float a = 0.5;\n"
        "    for (int i = 0; i < 4; i++) {\n"
        "        v += a * valueNoise(x);\n"
        "        x = 2.0 * x + vec2(1.7, 9.2);\n"
        "        a *= 0.5;\n"
        "    }\n"
        "    return v;\n"
        "}",
    )
    freq, speed = rand_float(rng, 1.0, 2.5), rand_float(rng, 0.1, 0.4)
    text = (
        "vec2 warpFbm(vec2 p) {\n"
        f"    vec2 o = vec2(warpNoise(p * {freq} + vec2(0.0, iTime * {speed})), warpNoise(p * {freq} + vec2(5.2, 1.3) - vec2(iTime * {speed}, 0.0)));\n"
        f"    return p + {rand_float(rng, 0.3, 0.9)} * (o - 0.5);\n"
        "}"
    )
    return Snippet((*hash_helpers(), VALUE_NOISE, noise, ("warpFbm", text)), "warpFbm({arg})")


_SCENE_NORMAL = (
    "sceneNormal",
    "vec3 sceneNormal(vec3 p) {\n"
    "    vec2 e = vec2(0.001, 0.0);\n"
    "    return normalize(vec3(\n"
    "        sceneMap(p + e.xyy) - sceneMap(p - e.xyy),\n"
    "        sceneMap(p + e.yxy) - sceneMap(p - e.yxy),\n"
    "        sceneMap(p + e.yyx) - sceneMap(p - e.yyx)));\n"
    "}",
)


def _scene_sphere_plane(rng: random.Random) -> Snippet:
    text = (
        "float sceneMap(vec3 p) {\n"
        f"    float sphere = length(p - vec3(0.0, 0.3 * sin(iTime * {rand_float(rng, 0.8, 2.0)}), 0.0)) - {rand_float(rng, 0.6, 0.9)};\n"
        "    float plane = p.y + 1.0;\n"
        "    return min(sphere, plane);\n"
        "}"
    )
    return Snippet((("sceneMap", text), _SCENE_NORMAL), "vec3(0.0, 0.3, -3.0)")


def _scene_repeat_boxes(rng: random.Random) -> Snippet:
    text = (
        "float sceneMap(vec3 p) {\n"
        f"    p.z += iTime * {rand_float(rng, 0.5, 1.5)};\n"
        "    vec3 q = mod(p + 1.0, 2.0) - 1.0;\n"
        f"    vec3 d = abs(q) - vec3({rand_float(rng, 0.2, 0.4)});\n"
        "    return length(max(d, 0.0)) + min(max(d.x, max(d.y, d.z)), 0.0) - 0.05;\n"
        "}"
    )
    return Snippet((("sceneMap", text), _SCENE_NORMAL), "vec3(1.0, 1.0, 0.0)")


def _scene_twisted_torus(rng: random.Random) -> Snippet:
    text = (
        "float sceneMap(vec3 p) {\n"
        f"    float a = p.y * {rand_float(rng, 0.5, 1.5)} + iTime * {rand_float(rng, 0.3, 1.0)};\n"
        "    p.xz = mat2(vec2(cos(a), sin(a)), vec2(-sin(a), cos(a))) * p.xz;\n"
        f"    vec2 q = vec2(length(p.xy) - {rand_float(rng, 0.8, 1.1)}, p.z);\n"
        f"    return 0.7 * (length(q) - {rand_float(rng, 0.2, 0.35)});\n"
        "}"
    )
    return Snippet((("sceneMap", text), _SCENE_NORMAL), "vec3(0.0, 0.0, -3.5)")


def _scene_smooth_blobs(rng: random.Random) -> Snippet:
    smin = (
        "smin",
        "float smin(float a, float b, float k) {\n"
        "    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);\n"
        "    return mix(b, a, h) - k * h * (1.0 - h);\n"
        "}",
    )
    w1, w2, w3 = (rand_float(rng, 0.5, 1.5) for _ in range(3))
    k = rand_float(rng, 0.2, 0.5)
    text = (
        "float sceneMap(vec3 p) {\n"
        f"    float d = length(p - vec3(0.8 * sin(iTime * {w1}), 0.3 * cos(iTime * {w2}), 0.0)) - 0.5;\n"
        f"    d = smin(d, length(p - vec3(-0.6 * cos(iTime * {w2}), 0.5 * sin(iTime * {w1}), 0.2)) - 0.45, {k});\n"
        f"    d = smin(d, length(p - vec3(0.2, -0.6 * sin(iTime * {w3}), -0.3)) - 0.4, {k});\n"
        "    return d;\n"
        "}"
    )
    return Snippet((smin, ("sceneMap", text), _SCENE_NORMAL), "vec3(0.0, 0.0, -3.0)")


def _library(kind: str, builders: dict[str, Callable[[random.Random], Snippet]]) -> dict[str, Part]:
    return {name: Part(kind, name, build) for name, build in builders.items()}


LIBRARY: dict[str, dict[str, Part]] = {
    "shape": _library(
        "shape",
        {
            "circle": _shape_circle,
            "box": _shape_box,
            "rounded_box": _shape_rounded_box,
            "segment": _shape_segment,
            "triangle": _shape_triangle,
            "hexagon": _shape_hexagon,
            "star5": _shape_star5,
            "ring": _shape_ring,
            "cross": _shape_cross,
            "rhombus": _shape_rhombus,
        },
    ),
    "noise": _library(
        "noise",
        {
            "value": _noise_value,
            "gradient": _noise_gradient,
            "cellular": _noise_cellular,
            "fbm": _noise_fbm,
            "ridged": _noise_ridged,
        },
    ),
    "palette": _library(
        "palette",
        {
            "cosine": _palette_cosine,
            "gradient": _palette_gradient,
            "hsv": _palette_hsv,
            "ramp": _palette_ramp,
            "heat": _palette_heat,
            "bands": _palette_bands,
        },
    ),
    "warp": _library(
        "warp",
        {
            "polar": _warp_polar,
            "kaleidoscope": _warp_kaleidoscope,
            "swirl": _warp_swirl,
            "tile": _warp_tile,
            "mirror": _warp_mirror,
            "fbm": _warp_fbm,
        },
    ),
    "scene": _library(
        "scene",
        {
            "sphere_plane": _scene_sphere_plane,
            "repeat_boxes": _scene_repeat_boxes,
            "twisted_torus": _scene_twisted_torus,
            "smooth_blobs": _scene_smooth_blobs,
        },
    ),
}
