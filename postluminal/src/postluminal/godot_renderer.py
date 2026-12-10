"""Client for the long-running Godot render server: renders ports, collects compile errors, restarts on hangs."""

import json
import os
import re
import select
import shutil
import socket
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from postluminal.contract import TIME_UNIFORM, ContractError, MalformedShaderType, check_spatial, rewrite_time
from postluminal.feedback import CompileError
from postluminal.reference import PINNED_RENDER_ENV, verify_host, verify_renderer
from postluminal.render_spec import RenderSpec

READY_TIMEOUT_S = 60
DONE_TIMEOUT_S = 5.0
XVFB_STOP_TIMEOUT_S = 5
LOG_TAIL_LINES = 20
SPATIAL_SCENE = "res://render_server_3d.tscn"
XVFB_SCREEN = "1280x1024x24"
_READY = re.compile(r"PL_READY (\d+)")
_RENDERER = re.compile(r"PL_RENDERER (.*)")
# The model never wrote the harness uniform, so its name must not reach the feedback text.
_HARNESS_UNIFORM = re.compile(rf"\b{TIME_UNIFORM}\b")
_ERROR_LOCATION = re.compile(r"at: \(null\) \(.*:(\d+)\)")


@dataclass(frozen=True)
class GodotResult:
    frames: list[np.ndarray] | None
    compile_errors: list[CompileError]
    timed_out: bool


def parse_compile_errors(log: str) -> list[CompileError]:
    """Shader errors from Godot's log; warnings are ignored. The line sits in the `at: (...:LINE)` line after the message; a scene-embedded shader prints `res://x.tscn::1:3`, a runtime one `:3`."""
    errors = []
    lines = log.splitlines()
    for i, line in enumerate(lines):
        if "SHADER ERROR:" not in line:
            continue
        message = _HARNESS_UNIFORM.sub("TIME", line.split("SHADER ERROR:", 1)[1].strip())
        number = None
        for follow in lines[i + 1 : i + 3]:
            match = _ERROR_LOCATION.search(follow)
            if match:
                number = int(match.group(1))
                break
        errors.append(CompileError(number, message, None))
    return errors


class _ServerLog:
    """The lines a Godot process prints, collected by a reader thread."""

    def __init__(self, stream):
        self._lines: list[str] = []
        self._changed = threading.Condition()
        self.port: int | None = None
        self.renderer: str | None = None
        self.ready = threading.Event()
        threading.Thread(target=self._read, args=(stream,), daemon=True).start()

    def _read(self, stream) -> None:
        for raw in stream:
            line = raw.rstrip("\n")
            with self._changed:
                self._lines.append(line)
                self._changed.notify_all()
            renderer = _RENDERER.fullmatch(line)
            if renderer:
                self.renderer = renderer.group(1)
            match = _READY.fullmatch(line)
            if match:
                self.port = int(match.group(1))
                self.ready.set()
        self.ready.set()

    def clear(self) -> None:
        with self._changed:
            self._lines.clear()

    def take_through(self, marker: str, timeout_s: float) -> list[str]:
        """Removes and returns the lines up to and including `marker`, or all of them if it does not appear in time."""
        with self._changed:
            self._changed.wait_for(lambda: marker in self._lines, timeout_s)
            end = self._lines.index(marker) + 1 if marker in self._lines else len(self._lines)
            taken = self._lines[:end]
            del self._lines[:end]
        return taken

    def tail(self) -> str:
        with self._changed:
            return "\n".join(self._lines[-LOG_TAIL_LINES:])


class GodotRenderer:
    def __init__(self, project_dir: Path, work_dir: Path, timeout_s: float = 20.0, scene: str | None = None):
        verify_host()
        self.project_dir = Path(project_dir)
        self.timeout_s = timeout_s
        self.scene = scene
        self._request_id = 0
        self._proc: subprocess.Popen | None = None
        self._xvfb: subprocess.Popen | None = None
        # One directory per instance: renderers sharing a work_dir must not touch each other's frames.
        self._frame_dir = Path(tempfile.mkdtemp(dir=work_dir)).resolve()
        try:
            self._start()
        except BaseException:
            shutil.rmtree(self._frame_dir, ignore_errors=True)
            raise

    def _start_display(self) -> str:
        """Starts a private Xvfb on a display number the X server picks itself; it exits when its last client does."""
        read_fd, write_fd = os.pipe()
        self._xvfb = subprocess.Popen(
            ["Xvfb", "-displayfd", str(write_fd), "-screen", "0", XVFB_SCREEN, "-nolisten", "tcp", "-terminate"],
            pass_fds=(write_fd,),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.close(write_fd)
        with os.fdopen(read_fd) as announced:
            # An Xvfb that exits closes the pipe, which also makes it readable, with no number.
            readable, _, _ = select.select([announced], [], [], READY_TIMEOUT_S)
            number = announced.readline().strip() if readable else ""
        if not number:
            self._stop_xvfb()
            reason = (
                "exited before announcing a display"
                if readable
                else f"did not announce a display in {READY_TIMEOUT_S} s"
            )
            raise RuntimeError(f"Xvfb {reason}")
        self._display_number = number
        return f":{number}"

    def _start(self) -> None:
        display = self._start_display()
        try:
            argv = [
                "godot",
                "--path",
                str(self.project_dir),
                "--rendering-driver",
                "opengl3",
                "--audio-driver",
                "Dummy",
            ]
            self._proc = subprocess.Popen(
                [*argv, *([self.scene] if self.scene else [])],
                env={**os.environ, **PINNED_RENDER_ENV, "DISPLAY": display},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            self._log = _ServerLog(self._proc.stdout)
            self._log.ready.wait(READY_TIMEOUT_S)
            if self._log.port is None:
                raise RuntimeError(f"Godot render server did not print PL_READY; last log lines:\n{self._log.tail()}")
            self.gl_renderer = self._log.renderer or ""
            verify_renderer(self.gl_renderer, "Godot")
            self._sock = socket.create_connection(("127.0.0.1", self._log.port), timeout=self.timeout_s)
            self._reader = self._sock.makefile("r")
        except BaseException:
            self._kill()
            raise

    def _stop_xvfb(self) -> None:
        # SIGTERM lets Xvfb remove its /tmp/.X<n>-lock and socket; a SIGKILLed one leaves them behind.
        self._xvfb.terminate()
        try:
            self._xvfb.wait(XVFB_STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self._xvfb.kill()
            self._xvfb.wait()

    def _kill(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
        self._stop_xvfb()

    def _restart(self) -> None:
        self._reader.close()
        self._sock.close()
        self._kill()
        self._start()

    def render(self, gd_src: str, spec: RenderSpec, shader_type: str = "canvas_item") -> GodotResult:
        try:
            code = rewrite_time(gd_src, shader_type)
            if shader_type == "spatial":
                check_spatial(gd_src)
        except MalformedShaderType:
            code = gd_src
        except ContractError as error:
            return GodotResult(None, [CompileError(error.line, str(error), None)], False)
        self._request_id += 1
        keys = spec.frame_keys()
        paths = [self._frame_dir / f"{self._request_id}_{i}.png" for i in range(len(keys))]
        request = {
            "id": self._request_id,
            "code": code,
            "frames": [
                {"w": k.width, "h": k.height, "t": k.t, "mouse": list(k.mouse), "path": str(p)}
                for k, p in zip(keys, paths, strict=False)
            ],
        }
        try:
            return self._render(request, paths)
        finally:
            for path in paths:
                path.unlink(missing_ok=True)

    def _render(self, request: dict, paths: list[Path]) -> GodotResult:
        if self._proc.poll() is not None:
            # Died between requests: this port is not to blame, so start afresh instead of charging it a timeout.
            self._restart()
        self._log.clear()
        try:
            self._sock.sendall((json.dumps(request) + "\n").encode())
            reply = json.loads(self._reader.readline())
        except (OSError, ValueError):
            # A hang, a Godot that died between requests, and one that died mid-render all end up here.
            self._restart()
            return GodotResult(None, [], True)
        log = self._log.take_through(f"PL_DONE {request['id']}", DONE_TIMEOUT_S)
        errors = parse_compile_errors("\n".join(log))
        if errors or not reply["ok"]:
            return GodotResult(None, errors, False)
        frames = []
        for path in paths:
            with Image.open(path) as image:
                frames.append(np.asarray(image.convert("RGB")))
        return GodotResult(frames, [], False)

    def close(self) -> None:
        self._reader.close()
        self._sock.close()
        self._kill()
        shutil.rmtree(self._frame_dir, ignore_errors=True)

    def __enter__(self) -> "GodotRenderer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
