"""Reference renders of Shadertoy-style GLSL with moderngl on EGL, in a worker process that can be killed."""

import contextlib
import multiprocessing as mp
import os
import platform
import re
from dataclasses import dataclass
from pathlib import Path

import moderngl
import numpy as np

from postluminal.render_spec import RenderSpec

_VERTEX = "#version 330 core\nin vec2 in_pos;\nvoid main() { gl_Position = vec4(in_pos, 0.0, 1.0); }\n"
# `#line 1` makes driver errors count lines from the user's first line.
_FRAGMENT = (
    "#version 330 core\n"
    "uniform vec3 iResolution;\nuniform float iTime;\nuniform vec4 iMouse;\n"
    "out vec4 pl_FragColor;\n"
    "#line 1\n"
    "{src}\n"
    "void main() {{ vec4 c = vec4(0.0, 0.0, 0.0, 1.0); mainImage(c, gl_FragCoord.xy); pl_FragColor = vec4(c.rgb, 1.0); }}\n"
)
# Shadertoy runs WebGL 2, so its code is GLSL ES 3.00: no implicit int-to-float conversion, which 330 core allows.
_VERTEX_ES = "#version 300 es\nin vec2 in_pos;\nvoid main() { gl_Position = vec4(in_pos, 0.0, 1.0); }\n"
_FRAGMENT_ES = _FRAGMENT.replace(
    "#version 330 core\n", "#version 300 es\nprecision highp float;\nprecision highp int;\n"
)
# The same render with fragCoord shifted by 1/8192 px: a port that rounds differently sits within that of the original.
_PERTURBATION = "mainImage(c, gl_FragCoord.xy + vec2(1.0 / 8192.0))"
_FRAGMENT_PERTURBED = _FRAGMENT.replace("mainImage(c, gl_FragCoord.xy)", _PERTURBATION)
_ERROR_LINE = re.compile(r"\d+:(\d+)\(\d+\)|\b0:(\d+):")
_MESA = re.compile(r"Mesa \S+")
STARTUP_TIMEOUT_S = 60.0
# Reference pixels were measured on Mesa's software rasterizer; a GPU driver renders different bits.
REQUIRED_RENDERER = "llvmpipe"
# llvmpipe picks its vector width from the CPU (128, 256 or 512 bits). Every measurement ran at 256, including on an
# AVX-512 host, and no other width was ever compared, so both renderers pin it.
LLVMPIPE_VECTOR_WIDTH = "256"
PINNED_RENDER_ENV = {"LP_NATIVE_VECTOR_WIDTH": LLVMPIPE_VECTOR_WIDTH}
CPUINFO = Path("/proc/cpuinfo")
REQUIRED_CPU_FLAGS = ("avx2", "fma")


class UnsupportedHost(RuntimeError):
    pass


def verify_host() -> None:
    """Raises UnsupportedHost off x86_64, or on a CPU without AVX2 and FMA: the pinned Godot build is x86_64, LLVM on
    another architecture contracts multiply-adds differently, and without AVX2 the 256-bit pin is emulated with
    128-bit operations while llvmpipe still reports 256 bits."""
    if platform.machine() != "x86_64":
        raise UnsupportedHost("postluminal renders on x86_64 only; run the eval command on an x86_64 host")
    flags_line = re.search(r"^flags\s*:(.*)$", CPUINFO.read_text(), re.MULTILINE)
    flags = set(flags_line.group(1).split()) if flags_line else set()
    missing = [flag for flag in REQUIRED_CPU_FLAGS if flag not in flags]
    if missing:
        raise UnsupportedHost(
            f"postluminal renders on CPUs with AVX2 and FMA only; this one lacks {', '.join(missing)}; "
            "run the eval command on such an x86_64 host"
        )


def verify_renderer(gl_renderer: str, who: str) -> None:
    """Raises unless `gl_renderer` is llvmpipe at the pinned vector width."""
    if REQUIRED_RENDERER not in gl_renderer or f", {LLVMPIPE_VECTOR_WIDTH} bits)" not in gl_renderer:
        raise RuntimeError(
            f"{who} GL renderer is {gl_renderer!r}, not Mesa {REQUIRED_RENDERER} at {LLVMPIPE_VECTOR_WIDTH} bits"
        )


class ReferenceLost(RuntimeError):
    """The reference worker timed out during a check that has no result to report."""


@dataclass(frozen=True)
class _Lost:
    reason: str
    timed_out: bool


@dataclass(frozen=True)
class ReferenceResult:
    frames: list[np.ndarray] | None
    error: str | None
    error_line: int | None
    timed_out: bool


def _error_line(message: str) -> int | None:
    match = _ERROR_LINE.search(message)
    if match is None:
        return None
    return int(match.group(1) or match.group(2))


def _render(ctx, glsl_src: str, spec: RenderSpec, template: str = _FRAGMENT) -> ReferenceResult:
    try:
        program = ctx.program(vertex_shader=_VERTEX, fragment_shader=template.format(src=glsl_src))
    except moderngl.Error as error:
        return ReferenceResult(None, str(error), _error_line(str(error)), False)
    vbo = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], dtype="f4").tobytes())
    vao = ctx.vertex_array(program, [(vbo, "2f", "in_pos")])
    frames = []
    for key in spec.frame_keys():
        fbo = ctx.simple_framebuffer((key.width, key.height), components=4)
        fbo.use()
        fbo.clear(0.0, 0.0, 0.0, 1.0)
        for name, value in (("iResolution", (key.width, key.height, 1.0)), ("iTime", key.t), ("iMouse", key.mouse)):
            if name in program:
                program[name].value = value
        vao.render()
        raw = np.frombuffer(fbo.read(components=3, alignment=1), dtype=np.uint8)
        frames.append(raw.reshape(key.height, key.width, 3)[::-1].copy())
        fbo.release()
    vao.release()
    vbo.release()
    program.release()
    return ReferenceResult(frames, None, None, False)


def _render_perturbed(ctx, glsl_src: str, spec: RenderSpec) -> ReferenceResult:
    return _render(ctx, glsl_src, spec, _FRAGMENT_PERTURBED)


def _es300_errors(ctx, glsl_src: str) -> str | None:
    try:
        program = ctx.program(vertex_shader=_VERTEX_ES, fragment_shader=_FRAGMENT_ES.format(src=glsl_src))
    except moderngl.Error as error:
        return str(error)
    program.release()
    return None


_OPERATIONS = {"render": _render, "perturbed": _render_perturbed, "es300": _es300_errors}


def _serve(conn) -> None:
    # The GL context is created here, never in the parent process.
    os.environ.update(PINNED_RENDER_ENV)
    ctx = moderngl.create_standalone_context(backend="egl")
    conn.send((ctx.info["GL_VERSION"], ctx.info["GL_RENDERER"]))
    while True:
        request = conn.recv()
        if request is None:
            return
        operation, *args = request
        conn.send(_OPERATIONS[operation](ctx, *args))


class ReferenceRenderer:
    """Renders GLSL in a spawned worker; a render past the timeout, or a dead worker, restarts it."""

    def __init__(self, timeout_s: float = 20.0):
        verify_host()
        self.timeout_s = timeout_s
        self._ctx = mp.get_context("spawn")
        self._start()

    def _start(self) -> None:
        self._conn, child = self._ctx.Pipe()
        self._proc = self._ctx.Process(target=_serve, args=(child,), daemon=True)
        self._proc.start()
        child.close()
        # The worker's first message is its GL_VERSION and GL_RENDERER, sent once its context exists.
        if not self._conn.poll(STARTUP_TIMEOUT_S):
            self._proc.kill()
            self._proc.join()
            raise RuntimeError(f"reference worker made no GL context within {STARTUP_TIMEOUT_S:.0f} s")
        self.gl_version, self.gl_renderer = self._conn.recv()
        try:
            verify_renderer(self.gl_renderer, "reference")
        except RuntimeError:
            self._proc.kill()
            self._proc.join()
            raise

    def _restart(self) -> None:
        self._conn.close()
        self._proc.kill()
        self._proc.join()
        self._start()

    @property
    def mesa_version(self) -> str:
        """The Mesa build, such as "Mesa 25.2.8-0ubuntu0.24.04.5": reference pixels depend on it, not on the CPU (c7)."""
        match = _MESA.search(self.gl_version)
        return match.group(0) if match else self.gl_version

    def _call(self, request: tuple) -> object:
        """The worker's reply, or a _Lost after a timeout or a dead worker, which is then restarted."""
        try:
            self._conn.send(request)
            if self._conn.poll(self.timeout_s):
                return self._conn.recv()
            lost = _Lost("timed out", timed_out=True)
        except (EOFError, OSError):
            lost = _Lost("reference worker died", timed_out=False)
        self._restart()
        return lost

    def render(self, glsl_src: str, spec: RenderSpec, *, perturbed: bool = False) -> ReferenceResult:
        reply = self._call(("perturbed" if perturbed else "render", glsl_src, spec))
        if isinstance(reply, _Lost):
            return ReferenceResult(None, reply.reason, None, reply.timed_out)
        return reply

    def es300_errors(self, glsl_src: str) -> str | None:
        """The compiler log when the source is not valid GLSL ES 3.00 (WebGL 2) code, else None; a dead worker is reported
        as the log, as a render reports it. Raises ReferenceLost on a timeout, which can be host load, not the source."""
        reply = self._call(("es300", glsl_src))
        if isinstance(reply, _Lost):
            if reply.timed_out:
                raise ReferenceLost("es300 check timed out")
            return reply.reason
        return reply

    def close(self) -> None:
        if self._proc.is_alive():
            with contextlib.suppress(OSError):
                self._conn.send(None)
            self._proc.join(timeout=5)
            if self._proc.is_alive():
                self._proc.kill()

    def __enter__(self) -> "ReferenceRenderer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
