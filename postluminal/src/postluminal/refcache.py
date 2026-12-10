"""Reference frames on disk, keyed by sha256 of the source, the render spec, the harness version and the Mesa build.

The key leaves out the CPU: reference renders are byte-identical across CPUs on the same Mesa build (docket c7).
"""

import hashlib
import json
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np

from postluminal import HARNESS_VERSION, PROJECT_DIR
from postluminal.reference import ReferenceRenderer
from postluminal.render_spec import RenderSpec

DEFAULT_CACHE = PROJECT_DIR / "cache" / "ref"


class SourceRenderError(RuntimeError):
    """The source shader itself did not compile or render in the reference renderer."""


class SourceRenderTimeout(SourceRenderError):
    """The reference worker timed out, which can be host load rather than the shader."""


def cache_key(source: str, spec: RenderSpec, mesa: str, perturbed: bool = False) -> str:
    payload = json.dumps(
        {"source": source, "spec": asdict(spec), "harness": HARNESS_VERSION, "mesa": mesa, "perturbed": perturbed},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class RefCache:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def frames(
        self, renderer: ReferenceRenderer, source: str, spec: RenderSpec, *, perturbed: bool = False
    ) -> list[np.ndarray]:
        """Cached frames, or a fresh render that is then cached; raises SourceRenderError when the source fails."""
        path = self.root / f"{cache_key(source, spec, renderer.mesa_version, perturbed)}.npz"
        if path.exists():
            with np.load(path) as data:
                return [data[f"arr_{i}"] for i in range(len(data.files))]
        result = renderer.render(source, spec, perturbed=perturbed)
        if result.frames is None:
            if result.timed_out:
                raise SourceRenderTimeout(result.error or "timed out")
            raise SourceRenderError(result.error or "no frames")
        # Written under a unique name and renamed, so a parallel worker never reads half a file.
        partial = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.partial.npz")
        np.savez_compressed(partial, *result.frames)
        partial.replace(path)
        return result.frames
