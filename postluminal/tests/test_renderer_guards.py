"""Guards of the two renderers that need no GL context to test: the llvmpipe refusals and the es300 check's losses."""

import multiprocessing as mp

import pytest

from postluminal import godot_renderer, reference
from postluminal.godot_renderer import GodotRenderer
from postluminal.reference import ReferenceLost, ReferenceRenderer, UnsupportedHost, _Lost, verify_renderer


@pytest.mark.parametrize(
    "name", ["llvmpipe (LLVM 20.1.2, 128 bits)", "llvmpipe (LLVM 20.1.2, 512 bits)", "NVIDIA GeForce RTX 4090"]
)
def test_a_renderer_off_llvmpipe_at_256_bits_is_refused(name):
    with pytest.raises(RuntimeError, match="not Mesa llvmpipe at 256 bits"):
        verify_renderer(name, "reference")


def test_llvmpipe_at_256_bits_is_accepted():
    verify_renderer("llvmpipe (LLVM 20.1.2, 256 bits)", "Godot")


@pytest.mark.parametrize(
    "start", [lambda tmp_path: ReferenceRenderer(timeout_s=1.0), lambda tmp_path: GodotRenderer(tmp_path, tmp_path)]
)
def test_both_renderers_refuse_a_host_other_than_x86_64_before_starting_anything(tmp_path, monkeypatch, start):
    def must_not_start(*args, **kwargs):
        raise AssertionError("a renderer process started on an unsupported host")

    monkeypatch.setattr(reference.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(reference.mp, "get_context", must_not_start)
    monkeypatch.setattr(godot_renderer.subprocess, "Popen", must_not_start)
    with pytest.raises(
        UnsupportedHost, match="postluminal renders on x86_64 only; run the eval command on an x86_64 host"
    ):
        start(tmp_path)


@pytest.mark.parametrize(
    ("flags", "lacks"), [("sse4_2 avx fma", "avx2"), ("sse4_2 avx avx2", "fma"), ("", "avx2, fma")]
)
def test_a_cpu_without_avx2_and_fma_is_refused(tmp_path, monkeypatch, flags, lacks):
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(f"processor\t: 0\nflags\t\t: fpu {flags}\n")
    monkeypatch.setattr(reference.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(reference, "CPUINFO", cpuinfo)
    with pytest.raises(UnsupportedHost, match=f"AVX2 and FMA only; this one lacks {lacks}"):
        reference.verify_host()


def test_a_cpu_with_avx2_and_fma_is_accepted(tmp_path, monkeypatch):
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nflags\t\t: fpu sse4_2 avx avx2 fma avx512f\n")
    monkeypatch.setattr(reference.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(reference, "CPUINFO", cpuinfo)
    reference.verify_host()


class _FakeGodot:
    def __init__(self, lines):
        self.stdout = iter(lines)
        self.killed = False

    def kill(self):
        self.killed = True

    def wait(self):
        pass


def test_godot_refuses_to_render_on_a_gpu_renderer(tmp_path, monkeypatch):
    godot = _FakeGodot(["PL_RENDERER NVIDIA GeForce RTX 4090/PCIe/SSE2\n", "PL_READY 4242\n"])
    monkeypatch.setattr(GodotRenderer, "_start_display", lambda self: ":99")
    monkeypatch.setattr(GodotRenderer, "_stop_xvfb", lambda self: None)
    monkeypatch.setattr(godot_renderer.subprocess, "Popen", lambda *args, **kwargs: godot)
    with pytest.raises(RuntimeError, match="NVIDIA GeForce.*not Mesa llvmpipe"):
        GodotRenderer(tmp_path, tmp_path)
    assert godot.killed


class _FakeProcess:
    def __init__(self, target, args, daemon):
        self.child = args[0]
        self.killed = False

    def start(self):
        self.child.send(("4.5 (Core Profile) Mesa 25.2.8", "NVIDIA GeForce RTX 4090"))

    def kill(self):
        self.killed = True

    def join(self, timeout=None):
        pass


def test_the_reference_worker_on_a_gpu_renderer_is_refused(monkeypatch):
    class Context:
        processes = []

        def Pipe(self):
            return mp.Pipe()

        def Process(self, target, args, daemon):
            self.processes.append(_FakeProcess(target, args, daemon))
            return self.processes[-1]

    context = Context()
    monkeypatch.setattr(reference.mp, "get_context", lambda method: context)
    with pytest.raises(RuntimeError, match="NVIDIA GeForce.*not Mesa llvmpipe"):
        ReferenceRenderer(timeout_s=1.0)
    assert context.processes[0].killed


def _renderer_that_loses(monkeypatch, lost):
    renderer = ReferenceRenderer.__new__(ReferenceRenderer)
    monkeypatch.setattr(renderer, "_call", lambda request: lost, raising=False)
    return renderer


def test_an_es300_check_that_times_out_raises_but_a_dead_worker_reports_it_like_a_render(monkeypatch):
    with pytest.raises(ReferenceLost, match="timed out"):
        _renderer_that_loses(monkeypatch, _Lost("timed out", timed_out=True)).es300_errors("SRC")
    died = _renderer_that_loses(monkeypatch, _Lost("reference worker died", timed_out=False))
    assert died.es300_errors("SRC") == "reference worker died"
