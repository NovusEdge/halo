"""Composes Shadertoy-style shaders from parts, plants the porting constructs, and enforces the compositional split."""

import random
from collections.abc import Callable
from dataclasses import dataclass, field

from postluminal.constructs import CONSTRUCTS, detect_constructs
from postluminal.gen import parts
from postluminal.gen.parts import ROT2, rand_float, rand_vec3

SPLITS = ("train", "eval")
TEMPLATES = ("sdf2d", "field", "raymarch")
TEMPLATE_WEIGHTS = (0.45, 0.30, 0.25)
TEMPLATE_KINDS = {
    "sdf2d": ("warp", "shape", "palette", "noise"),
    "field": ("warp", "noise", "palette"),
    "raymarch": ("scene", "palette", "noise"),
}
HELD_OUT_PARTS = ("shape:hexagon", "shape:star5", "noise:cellular", "palette:hsv", "warp:swirl")
HELD_OUT_PAIRS = (("struct", "define_function"), ("const_array", "loop_nonconst"), ("mutable_global", "imouse"))
EVAL_ANCHORS: tuple[str | tuple[str, str], ...] = (*HELD_OUT_PARTS, *HELD_OUT_PAIRS)
INJECTED_COUNT_WEIGHTS = (0.15, 0.35, 0.30, 0.20)
OPTIONAL_NOISE = 0.5


@dataclass
class Program:
    defines: list[str] = field(default_factory=list)
    globals: list[str] = field(default_factory=list)
    helpers: dict[str, str] = field(default_factory=dict)
    setup: list[str] = field(default_factory=list)
    body: list[str] = field(default_factory=list)
    post: list[str] = field(default_factory=list)

    def add_helpers(self, helpers: tuple[tuple[str, str], ...]) -> None:
        for name, text in helpers:
            self.helpers.setdefault(name, text)

    def source(self) -> str:
        blocks = []
        if self.defines or self.globals:
            blocks.append("\n".join([*self.defines, *self.globals]))
        blocks.extend(self.helpers.values())
        statements = "".join(_indent(s) for s in (*self.setup, *self.body, *self.post))
        blocks.append(
            "void mainImage(out vec4 fragColor, in vec2 fragCoord) {\n"
            "    vec2 uv = fragCoord / iResolution.xy;\n"
            "    vec2 p = (2.0 * fragCoord - iResolution.xy) / iResolution.y;\n"
            f"{statements}"
            "    fragColor = vec4(col, 1.0);\n"
            "}"
        )
        return "\n\n".join(blocks) + "\n"


def _indent(statement: str) -> str:
    return "".join(f"    {line}\n" for line in statement.splitlines())


class _Picker:
    """Draws one part per kind: held-out parts never in train, a forced held-out part first in eval."""

    def __init__(self, rng: random.Random, split: str, forced: tuple[str, ...]):
        self.rng, self.split, self.forced = rng, split, forced
        self.labels: list[str] = []

    def forces(self, kind: str) -> bool:
        return any(label.startswith(f"{kind}:") for label in self.forced)

    def __call__(self, kind: str) -> parts.Snippet:
        library = parts.LIBRARY[kind]
        forced = [label for label in self.forced if label.startswith(f"{kind}:")]
        if forced:
            part = library[forced[0].split(":", 1)[1]]
        else:
            allowed = [p for p in library.values() if self.split == "eval" or p.label not in HELD_OUT_PARTS]
            part = self.rng.choice(allowed)
        self.labels.append(part.label)
        return part.build(self.rng)


def _sdf2d(rng: random.Random, program: Program, pick: _Picker) -> None:
    warp, shape, palette = pick("warp"), pick("shape"), pick("palette")
    program.add_helpers((ROT2, *warp.helpers, *shape.helpers, *palette.helpers))
    warped = warp.call(f"p * {rand_float(rng, 0.8, 1.6)}")
    tone = f"d * {rand_float(rng, 1.0, 4.0)} + iTime * {rand_float(rng, 0.1, 0.5)}"
    program.body += [
        f"vec2 q = rot2(iTime * {rand_float(rng, 0.1, 0.6)}) * {warped};",
        f"float d = {shape.call('q')};",
    ]
    if pick.forces("noise") or rng.random() < OPTIONAL_NOISE:
        noise = pick("noise")
        program.add_helpers(noise.helpers)
        arg = f"q * {rand_float(rng, 2.0, 5.0)} + vec2(0.0, iTime * {rand_float(rng, 0.2, 0.6)})"
        program.body.append(f"float nz = {noise.call(arg)};")
        tone += f" + nz * {rand_float(rng, 0.5, 2.0)}"
    program.body += [
        f"vec3 col = {palette.call(tone)};",
        f"col *= {rand_float(rng, 0.25, 0.45)} + {rand_float(rng, 0.55, 0.75)} * (1.0 - smoothstep(0.0, {rand_float(rng, 0.005, 0.03)}, d));",
        f"col += vec3({rand_float(rng, 0.1, 0.4)}) * (1.0 - smoothstep(0.0, {rand_float(rng, 0.01, 0.04)}, abs(d)));",
    ]


def _field(rng: random.Random, program: Program, pick: _Picker) -> None:
    warp, noise, palette = pick("warp"), pick("noise"), pick("palette")
    program.add_helpers((*warp.helpers, *noise.helpers, *palette.helpers))
    arg = f"q * {rand_float(rng, 2.0, 5.0)} + vec2(iTime * {rand_float(rng, 0.1, 0.4)}, iTime * {rand_float(rng, 0.1, 0.4)})"
    program.body += [
        f"vec2 q = {warp.call(f'p * {rand_float(rng, 0.8, 1.6)}')};",
        f"float nz = {noise.call(arg)};",
        f"vec3 col = {palette.call(f'nz * {rand_float(rng, 1.5, 4.0)} + iTime * {rand_float(rng, 0.05, 0.3)}')};",
        f"col *= {rand_float(rng, 0.55, 0.75)} + {rand_float(rng, 0.3, 0.45)} * nz;",
    ]


def _raymarch(rng: random.Random, program: Program, pick: _Picker) -> None:
    scene, palette = pick("scene"), pick("palette")
    program.add_helpers((*scene.helpers, *palette.helpers))
    background = f"vec3 bg = mix({rand_vec3(rng, 0.0, 0.2)}, {rand_vec3(rng, 0.1, 0.4)}, uv.y);"
    program.body += [
        f"vec3 ro = {scene.call()};",
        f"vec3 rd = normalize(vec3(p, {rand_float(rng, 1.4, 2.0)}));",
        "float tm = 0.0;",
        "float hit = 0.0;",
        "for (int i = 0; i < 80; i++) {\n"
        "    float d = sceneMap(ro + rd * tm);\n"
        "    if (d < 0.001) {\n"
        "        hit = 1.0;\n"
        "        break;\n"
        "    }\n"
        "    tm += d;\n"
        "    if (tm > 20.0) {\n"
        "        break;\n"
        "    }\n"
        "}",
        background,
    ]
    if pick.forces("noise") or rng.random() < OPTIONAL_NOISE:
        noise = pick("noise")
        program.add_helpers(noise.helpers)
        program.body.append(
            f"bg *= 0.7 + 0.6 * {noise.call(f'p * {rand_float(rng, 2.0, 5.0)} + vec2(iTime * 0.1, 0.0)')};"
        )
    program.body += [
        "vec3 col = bg;",
        "if (hit > 0.5) {\n"
        "    vec3 nor = sceneNormal(ro + rd * tm);\n"
        "    float diff = max(dot(nor, normalize(vec3(0.6, 0.8, -0.5))), 0.0);\n"
        f"    col = {palette.call(f'dot(nor, vec3(0.3, 0.5, 0.2)) * {rand_float(rng, 1.0, 3.0)} + iTime * {rand_float(rng, 0.1, 0.4)}')} * (0.25 + 0.75 * diff);\n"
        "    col = mix(col, bg, 1.0 - exp(-0.01 * tm * tm));\n"
        "}",
    ]


TEMPLATE_BUILDERS: dict[str, Callable[[random.Random, Program, _Picker], None]] = {
    "sdf2d": _sdf2d,
    "field": _field,
    "raymarch": _raymarch,
}


def _inject_int_float(rng: random.Random, program: Program) -> None:
    size = rng.choice((12, 16, 20, 24, 32))
    variant = rng.randrange(3)
    if variant == 1:
        program.post += [
            f"int band = int(fragCoord.y) / {size} + int(iTime * {rand_float(rng, 0.5, 2.0)});",
            "col *= 0.9 + 0.05 * float(band % 3);",
        ]
        return
    program.post += [f"ivec2 cellId = ivec2(fragCoord) / {size};", "int parity = (cellId.x + cellId.y) % 2;"]
    if variant == 0:
        program.post.append(f"col *= {rand_float(rng, 0.8, 0.9)} + {rand_float(rng, 0.1, 0.2)} * float(parity);")
    else:
        # Int-typed arguments mixed into vec3 arithmetic: valid ES 3.00 constructors, a porting case on purpose.
        program.post.append("col *= vec3(1, 1, 1) - vec3(parity, 0, parity) * 0.12;")


def _inject_mod(rng: random.Random, program: Program) -> None:
    period = rng.uniform(0.3, 0.8)
    program.post += [
        f"float stripe = mod(p.x * {rand_float(rng, 0.5, 1.5)} - p.y * {rand_float(rng, 0.5, 1.5)} - iTime * {rand_float(rng, 0.2, 0.6)}, {parts.glsl_float(period)});",
        f"col *= {rand_float(rng, 0.75, 0.85)} + {rand_float(rng, 0.15, 0.25)} * smoothstep(0.0, {parts.glsl_float(period / 2)}, stripe);",
    ]


def _inject_atan2(rng: random.Random, program: Program) -> None:
    program.post += [
        "float ang = atan(p.y, p.x);",
        f"col *= {rand_float(rng, 0.8, 0.9)} + {rand_float(rng, 0.1, 0.2)} * cos(ang * {rng.randint(3, 9)}.0 + iTime * {rand_float(rng, 0.3, 1.5)});",
    ]


def _inject_const_array(rng: random.Random, program: Program) -> None:
    name = rng.choice(("TINTS", "SHADES", "GLOWS"))
    colors = ", ".join(rand_vec3(rng, 0.6, 1.0) for _ in range(3))
    program.globals.append(f"const vec3 {name}[3] = vec3[3]({colors});")
    program.post.append(
        "vec3 tint = vec3(0.0);\n"
        "for (int i = 0; i < 3; i++) {\n"
        f"    tint += {name}[i] * (0.5 + 0.5 * sin(iTime * {rand_float(rng, 0.5, 1.5)} + float(i) * 2.094));\n"
        "}\n"
        "col *= tint / 1.5;"
    )


def _inject_mutable_global(rng: random.Random, program: Program) -> None:
    program.globals.append("float gEnergy;")
    program.add_helpers((("addGlow", "void addGlow(vec2 c, float w) {\n    gEnergy += w / (0.05 + dot(c, c));\n}"),))
    program.post += [
        "gEnergy = 0.0;",
        f"addGlow(p - vec2({rand_float(rng, 0.2, 0.6)}, {rand_float(rng, 0.1, 0.4)}) * sin(iTime * {rand_float(rng, 0.5, 1.5)}), {rand_float(rng, 0.01, 0.04)});",
        f"addGlow(p + vec2({rand_float(rng, 0.2, 0.6)}, {rand_float(rng, 0.1, 0.4)}) * cos(iTime * {rand_float(rng, 0.5, 1.5)}), {rand_float(rng, 0.01, 0.04)});",
        f"col += {rand_vec3(rng, 0.4, 1.0)} * min(gEnergy, 2.0) * 0.25;",
    ]


def _inject_struct(rng: random.Random, program: Program) -> None:
    program.globals.append("struct Light {\n    vec2 pos;\n    vec3 color;\n    float radius;\n};")
    program.add_helpers(
        (
            (
                "shadeLight",
                "vec3 shadeLight(Light l, vec2 at) {\n"
                "    float d = length(at - l.pos);\n"
                "    return l.color * (1.0 - smoothstep(0.0, l.radius, d));\n"
                "}",
            ),
        )
    )
    position = f"vec2({rand_float(rng, 0.3, 0.7)} * cos(iTime * {rand_float(rng, 0.4, 1.2)}), {rand_float(rng, 0.2, 0.5)} * sin(iTime * {rand_float(rng, 0.4, 1.2)}))"
    program.post += [
        f"Light lamp = Light({position}, {rand_vec3(rng, 0.5, 1.0)}, {rand_float(rng, 0.5, 1.0)});",
        f"col += {rand_float(rng, 0.2, 0.5)} * shadeLight(lamp, p);",
    ]


def _inject_define_object(rng: random.Random, program: Program) -> None:
    if rng.random() < 0.5:
        program.defines += ["#define PI 3.14159265", f"#define SPEED {rand_float(rng, 0.1, 0.4)}"]
        program.post.append(
            f"col *= {rand_float(rng, 0.85, 0.95)} + {rand_float(rng, 0.05, 0.15)} * sin(2.0 * PI * (uv.x + iTime * SPEED));"
        )
    else:
        program.defines += [f"#define RINGS {rng.randint(4, 9)}.0", f"#define FADE {rand_float(rng, 0.2, 0.5)}"]
        program.post.append("col *= 1.0 - FADE * (0.5 + 0.5 * cos(length(p) * RINGS - iTime));")


def _inject_define_function(rng: random.Random, program: Program) -> None:
    if rng.random() < 0.5:
        program.defines.append("#define ROT(a) mat2(vec2(cos(a), sin(a)), vec2(-sin(a), cos(a)))")
        program.setup.append(f"p = ROT({rand_float(rng, 0.1, 0.5)} * sin(iTime * {rand_float(rng, 0.3, 1.0)})) * p;")
    else:
        program.defines.append("#define SAT(x) clamp(x, 0.0, 1.0)")
        program.post.append(f"col = SAT(col * {rand_float(rng, 1.05, 1.3)} - {rand_float(rng, 0.02, 0.1)});")


def _inject_imouse(rng: random.Random, program: Program) -> None:
    if rng.random() < 0.5:
        program.post += [
            "vec2 mouse = (2.0 * iMouse.xy - iResolution.xy) / iResolution.y;",
            f"col += {rand_vec3(rng, 0.2, 0.5)} * (1.0 - smoothstep(0.0, {rand_float(rng, 0.25, 0.5)}, length(p - mouse)));",
        ]
    else:
        program.post.append(
            "if (iMouse.z > 0.0) {\n"
            "    float ripple = length(fragCoord - iMouse.zw) / iResolution.y;\n"
            f"    col += {rand_float(rng, 0.1, 0.2)} * (0.5 + 0.5 * cos(ripple * {rand_float(rng, 20.0, 50.0)} - iTime * {rand_float(rng, 3.0, 8.0)})) * (1.0 - smoothstep(0.0, 0.6, ripple));\n"
            "}"
        )


def _inject_loop_nonconst(rng: random.Random, program: Program) -> None:
    if rng.random() < 0.5:
        program.post.append(f"int ringCount = 2 + int(fract(iTime * {rand_float(rng, 0.1, 0.3)}) * 3.0);")
        bound = "ringCount"
    else:
        bound = f"int(iResolution.y) / {rng.choice((40, 48, 60))}"
    centre = f"vec2({rand_float(rng, -0.6, 0.6)}, {rand_float(rng, -0.3, 0.3)})"
    program.post.append(
        f"for (int i = 0; i < {bound}; i++) {{\n"
        f"    float r = {rand_float(rng, 0.1, 0.3)} + {rand_float(rng, 0.08, 0.2)} * float(i);\n"
        f"    col += {rand_vec3(rng, 0.4, 1.0)} * 0.12 * (1.0 - smoothstep(0.0, 0.015, abs(length(p - {centre}) - r)));\n"
        "}"
    )


def _inject_resolution_in_helper(rng: random.Random, program: Program) -> None:
    program.add_helpers(
        (
            (
                "gridLine",
                "float gridLine(vec2 fc) {\n"
                f"    vec2 g = abs(fract(fc / iResolution.y * {rand_float(rng, 6.0, 14.0)}) - 0.5);\n"
                f"    return 1.0 - smoothstep(0.0, {rand_float(rng, 0.02, 0.05)}, min(g.x, g.y));\n"
                "}",
            ),
        )
    )
    program.post.append(
        f"col = mix(col, {rand_vec3(rng, 0.7, 1.0)}, {rand_float(rng, 0.1, 0.2)} * gridLine(fragCoord));"
    )


def _inject_mat_scalars(rng: random.Random, program: Program) -> None:
    angle = f"{rand_float(rng, 0.1, 0.4)} * sin(iTime * {rand_float(rng, 0.3, 1.0)})"
    program.setup.append(f"p = mat2(cos({angle}), sin({angle}), -sin({angle}), cos({angle})) * p;")


INJECTORS: dict[str, Callable[[random.Random, Program], None]] = {
    "int_float": _inject_int_float,
    "mod": _inject_mod,
    "atan2": _inject_atan2,
    "const_array": _inject_const_array,
    "mutable_global": _inject_mutable_global,
    "struct": _inject_struct,
    "define_object": _inject_define_object,
    "define_function": _inject_define_function,
    "imouse": _inject_imouse,
    "loop_nonconst": _inject_loop_nonconst,
    "resolution_in_helper": _inject_resolution_in_helper,
    "mat_scalars": _inject_mat_scalars,
}


def _choose_template(rng: random.Random, forced_kinds: tuple[str, ...]) -> str:
    allowed = [
        (t, w)
        for t, w in zip(TEMPLATES, TEMPLATE_WEIGHTS, strict=True)
        if all(k in TEMPLATE_KINDS[t] for k in forced_kinds)
    ]
    return rng.choices([t for t, _ in allowed], weights=[w for _, w in allowed])[0]


def _choose_constructs(rng: random.Random, split: str, forced: tuple[str, ...]) -> list[str]:
    while True:
        count = rng.choices(range(len(INJECTED_COUNT_WEIGHTS)), weights=INJECTED_COUNT_WEIGHTS)[0]
        chosen = [*forced, *rng.sample([c for c in CONSTRUCTS if c not in forced], count)]
        if split == "eval" or not any(set(pair) <= set(chosen) for pair in HELD_OUT_PAIRS):
            return chosen


def held_out_in(labels: list[str], constructs: list[str]) -> list[str]:
    """The held-out parts and construct pairs an item contains, as labels such as 'shape:hexagon' or 'struct+define_function'."""
    found = [label for label in labels if label in HELD_OUT_PARTS]
    found += ["+".join(pair) for pair in HELD_OUT_PAIRS if set(pair) <= set(constructs)]
    return found


def compose_item(seed: int, split: str) -> dict:
    """One generator item; the same (seed, split) gives the same item in every process."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    rng = random.Random(f"postluminal-gen:{split}:{seed}")
    anchor = rng.choice(EVAL_ANCHORS) if split == "eval" else None
    forced_parts = (anchor,) if isinstance(anchor, str) else ()
    forced_constructs = anchor if isinstance(anchor, tuple) else ()
    template = _choose_template(rng, tuple(label.split(":")[0] for label in forced_parts))
    pick = _Picker(rng, split, forced_parts)
    program = Program()
    TEMPLATE_BUILDERS[template](rng, program, pick)
    for construct in _choose_constructs(rng, split, forced_constructs):
        INJECTORS[construct](rng, program)
    source = program.source()
    constructs = detect_constructs(source)
    held_out = held_out_in(pick.labels, constructs)
    if (split == "train") == bool(held_out):
        raise RuntimeError(f"{split} item {seed} has held-out content {held_out}; a part or injector breaks the split")
    return {
        "id": f"{split}-{seed}",
        "split": split,
        "seed": seed,
        "source": source,
        "template": template,
        "parts": pick.labels,
        "constructs": constructs,
        "uses_mouse": "imouse" in constructs,
        "hash": parts.HASH_VARIANT,
        "held_out": held_out,
    }
