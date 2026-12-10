"""Create mode's harness: verdicts on generated shaders, edit metrics, the compile loop, and the requests and score commands.

create_data and create_eval both import this module, so it imports neither.
"""

import argparse
import contextlib
import difflib
import functools
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from postluminal import PROJECT_DIR, score
from postluminal.batch import GODOT_PROJECT, require_covering_verdicts
from postluminal.feedback import compile_text, format_feedback
from postluminal.glsl_text import strip_comments
from postluminal.godot_renderer import SPATIAL_SCENE, GodotRenderer
from postluminal.llm import Request, is_overflow, is_transport_error, read_rows, write_requests
from postluminal.loop import ATTEMPTS, COMPILE_ATTEMPTS, ItemRun
from postluminal.prompts import (
    COMPILE_FALLBACK_FEEDBACK,
    CREATE_TEACHER_ADDENDA,
    NO_SHADER_FEEDBACK,
    SHADER_TYPE_OF_KIND,
    BriefError,
    brief_retry_messages,
    create_messages,
    create_retry_messages,
    edit_messages,
    extract_port,
    has_code_block,
    parse_brief,
)
from postluminal.records import read_jsonl, write_jsonl
from postluminal.reference import ReferenceRenderer
from postluminal.render_spec import CREATE_SIZE, RenderSpec, create_spec_for
from postluminal.spatial_support import load_support

CREATE_HARNESS_VERSION = "create-1"
MASK_RED = "shader_type spatial;\nrender_mode unshaded;\nvoid fragment() {\n    ALBEDO = vec3(1.0, 0.0, 0.0);\n}\n"
MASK_BLUE = "shader_type spatial;\nrender_mode unshaded;\nvoid fragment() {\n    ALBEDO = vec3(0.0, 0.0, 1.0);\n}\n"
MASK_TIME_S = 0.5
# Failures the model's next attempt can fix. Blank and static are measured, not fed back; a harness, transport or
# overflow failure is not the model's to repair.
CREATE_RETRY_FAILURES = frozenset({"no_shader", "compile", "timeout"})
EDIT_MIN_KEPT_SHARE = 0.6
EDIT_EXTRA_LINES = 10
TASKS = ("create", "edit")
# The box's sync deletes everything outside results/, so scratch that must survive a sync goes to STAGING.
WORK = PROJECT_DIR / "work" / "create"
STAGING = PROJECT_DIR / "results" / "staging" / "create"
MATERIAL_THEMES_PATH = PROJECT_DIR / "runs" / "create_material_themes.json"
STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "from",
        "by",
        "into",
        "onto",
        "over",
        "under",
        "through",
        "across",
        "around",
        "between",
        "without",
        "like",
        "near",
        "above",
        "below",
        "material",
        "shader",
        "effect",
        "animated",
        "with",
        "that",
    ]
)

CreateGenerate = Callable[[int, list[Request]], list[dict]]
CreateScore = Callable[[int, list[dict], list[dict]], list[dict]]


def content_words(text: str) -> frozenset[str]:
    """Lowercase letter-only words without STOP_WORDS, a final "s" stripped from those over 3 letters."""
    words = (word for word in re.findall(r"\w+", text.lower()) if word.isalpha() and word not in STOP_WORDS)
    return frozenset(word[:-1] if len(word) > 3 and word.endswith("s") else word for word in words)


def request_overlaps_theme(request: str, theme: str) -> bool:
    """True when every content word of `theme` is in `request`'s; a theme with no content words overlaps nothing."""
    theme_words = content_words(theme)
    return bool(theme_words) and theme_words <= content_words(request)


def themes_overlap(a: str, b: str) -> bool:
    """True when either theme's content words all appear in the other's."""
    return request_overlaps_theme(a, b) or request_overlaps_theme(b, a)


def collect_briefs(
    requests: Sequence[Request], replies: Sequence[dict], kinds: dict[str, str]
) -> tuple[dict[str, dict], list[Request], dict]:
    """(parsed briefs by id, one retry request per unusable reply, counts).

    A reply that fails `parse_brief` is retried with its text and the error shown; an id with no reply text is asked
    again unchanged. `kinds` maps each id to the kind its brief must carry.
    """
    reply_text = {row["id"]: row.get("raw") for row in replies}
    briefs: dict[str, dict] = {}
    retries: list[Request] = []
    counts = {"parsed": 0, "brief_errors": 0, "no_reply": 0}
    for request in requests:
        raw = reply_text.get(request.row_id)
        if not raw:
            counts["no_reply"] += 1
            retries.append(request)
            continue
        try:
            briefs[request.row_id] = parse_brief(raw, kinds[request.row_id])
        except BriefError as error:
            counts["brief_errors"] += 1
            messages = brief_retry_messages(request.messages, raw, str(error))
            retries.append(Request(request.row_id, messages, request.seed, request.meta))
    counts["parsed"] = len(briefs)
    return briefs, retries, counts


def render_mask(renderer: GodotRenderer, size: tuple[int, int]) -> np.ndarray:
    """The pixels the test scene's plane and sphere cover at `size`, from two unshaded harness materials.

    Raises RuntimeError naming the shader when either does not render.
    """
    spec = RenderSpec(sizes=(size,), times=(MASK_TIME_S,), mouse_fracs=())
    frames = []
    for name, source in (("MASK_RED", MASK_RED), ("MASK_BLUE", MASK_BLUE)):
        result = renderer.render(source, spec, "spatial")
        if result.frames is None:
            raise RuntimeError(
                f"the harness shader {name} did not render: {result.compile_errors}, timed out: {result.timed_out}"
            )
        frames.append(result.frames[0])
    return score.mesh_mask(*frames)


def _lines(src: str) -> list[str]:
    return [line.strip() for line in strip_comments(src).split("\n") if line.strip()]


def kept_share(start: str, edited: str) -> float:
    """The share of the start's code lines (comments and blank lines dropped) that the edit keeps, in order."""
    a, b = _lines(start), _lines(edited)
    if not a:
        return 0.0
    blocks = difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    return sum(block.size for block in blocks) / len(a)


def is_bounded(start: str, edited: str) -> bool:
    a, b = _lines(start), _lines(edited)
    return a != b and kept_share(start, edited) >= EDIT_MIN_KEPT_SHARE and len(b) <= 2 * len(a) + EDIT_EXTRA_LINES


def frames_changed(start_frames: Sequence[np.ndarray], frames: Sequence[np.ndarray], mask: np.ndarray | None) -> bool:
    distance = score.mean_abs if mask is None else functools.partial(score.mean_abs_on, mask=mask)
    return any(distance(a, b) > score.STATIC_MEAN_ABS for a, b in zip(start_frames, frames, strict=True))


def reply_shader(row: dict | None) -> tuple[str | None, str | None]:
    """(shader, None), or (None, failure) with failure "transport", "overflow" or "no_shader".

    The fence is checked first because `extract_port` returns the whole reply when it finds none.
    """
    if row is None or is_transport_error(row):
        return None, "transport"
    if is_overflow(row):
        return None, "overflow"
    reply = row.get("raw") or ""
    if not has_code_block(reply):
        return None, "no_shader"
    return extract_port(reply), None


def _verdict(
    item: dict,
    attempt: int,
    *,
    failure: str | None,
    feedback: str,
    compiled: bool = False,
    blank: bool = False,
    static: bool = False,
    frames: Sequence[str] = (),
    shader: str | None = None,
    changed: bool = False,
) -> dict:
    valid = failure is None
    result = {
        "item_id": item["id"],
        "attempt": attempt,
        "kind": item["kind"],
        "task": item["task"],
        "compiled": compiled,
        "failure": failure,
        "feedback": feedback,
        "blank": blank,
        "static": static,
        "valid": valid,
        # Shared helpers (loop.ItemRun, the summaries) read `passed`.
        "passed": valid,
        "frames": list(frames),
        "harness_version": CREATE_HARNESS_VERSION,
    }
    if item["task"] == "edit":
        bounded = shader is not None and is_bounded(item["start_shader"], shader)
        result |= {
            "changed": changed,
            "kept_share": None if shader is None else kept_share(item["start_shader"], shader),
            "bounded": bounded,
            "edit_ok": valid and changed and bounded,
        }
    return result


def _save_frames(frames: Sequence[np.ndarray], directory: Path, stem: str) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, frame in enumerate(frames):
        path = directory / f"{stem}_{k}.png"
        Image.fromarray(frame).save(path)
        # The box checkout is /app and the laptop reads these paths, so they never hold the checkout's own location.
        paths.append(os.path.relpath(path, PROJECT_DIR))
    return paths


def create_verdict(
    item: dict,
    attempt: int,
    row: dict | None,
    renderer: GodotRenderer,
    mask: np.ndarray | None,
    frames_dir: Path,
    start_frames: list | None = None,
) -> dict:
    """The verdict on one reply. A material item needs its `mask`, an edit item its `start_frames`.

    Frames go to frames_dir/<item id>/a<attempt>_<k>.png. A renderer error propagates; `score_items` turns it into a
    "harness" verdict.
    """
    if item["kind"] == "material" and mask is None:
        raise ValueError("a material item needs the mesh mask of its renderer")
    if item["task"] == "edit" and start_frames is None:
        raise ValueError("an edit item needs the frames of its starting shader")
    shader, failure = reply_shader(row)
    if shader is None:
        text = NO_SHADER_FEEDBACK if failure == "no_shader" else (row or {}).get("error") or "no reply row"
        return _verdict(item, attempt, failure=failure, feedback=text)
    spec = create_spec_for(item["seed"], item.get("uses_mouse", False))
    result = renderer.render(shader, spec, SHADER_TYPE_OF_KIND[item["kind"]])
    if result.timed_out:
        text = format_feedback(shader, [], None, [], [], None, timed_out=True, timeout_s=renderer.timeout_s)
        return _verdict(item, attempt, failure="timeout", feedback=text, shader=shader)
    if result.frames is None:
        text = compile_text(shader, result.compile_errors) or COMPILE_FALLBACK_FEEDBACK
        return _verdict(item, attempt, failure="compile", feedback=text, shader=shader)
    keys = spec.frame_keys()
    if mask is None:
        blank, static = score.is_blank(result.frames), score.is_static(result.frames, keys)
    else:
        blank, static = score.is_blank_on(result.frames, mask), score.is_static_on(result.frames, keys, mask)
    failure = "blank" if blank else "static" if static else None
    return _verdict(
        item,
        attempt,
        failure=failure,
        feedback="" if failure is None else failure,
        compiled=True,
        blank=blank,
        static=static,
        frames=_save_frames(result.frames, Path(frames_dir) / item["id"], f"a{attempt}"),
        shader=shader,
        changed=start_frames is not None and frames_changed(start_frames, result.frames, mask),
    )


def wants_create_retry(verdict: dict) -> bool:
    return not verdict["valid"] and verdict["failure"] in CREATE_RETRY_FAILURES


def _first_messages(item: dict, addendum: str | None) -> list[dict]:
    if item["task"] == "create":
        messages = create_messages(item["brief"], item["kind"])
    else:
        messages = edit_messages(item["start_shader"], item["change_request"], item["kind"])
    if addendum is None:
        return messages
    first_user = messages[1] | {"content": f"{messages[1]['content']}\n\n{CREATE_TEACHER_ADDENDA[addendum]}"}
    return [messages[0], first_user, *messages[2:]]


def next_create_requests(
    items: list[dict],
    attempt: int,
    *,
    last_rows: Sequence[dict] = (),
    last_verdicts: Sequence[dict] = (),
    seed: int = 0,
    meta: dict | None = None,
    addendum: str | None = None,
    verdicts_path: Path | str = "the last verdicts",
) -> list[Request]:
    """Attempt 1 asks every item. A later attempt asks only items whose last verdict has a CREATE_RETRY_FAILURES
    failure, showing the last reply and its feedback; an item whose last reply is missing or empty starts over, and one
    whose last request ended on a transport error gets no later attempt. `addendum` names a CREATE_TEACHER_ADDENDA
    entry, appended to the first user turn only. Every retry failure is a compile failure, so past ATTEMPTS the ask
    narrows to nothing more; those attempts carry the seed `request_seed` (else `seed`) plus the attempt and, when the last
    reply was cut off at the cap, no token cap (`fill_context`), as loop.next_requests does. The caller sends them at
    loop.EXPLORE_TEMPERATURE. Raises ValueError when a reply has no verdict."""
    meta = (meta or {}) | ({"teacher_addendum": addendum} if addendum else {})
    if attempt == 1:
        return [
            Request(item["id"], _first_messages(item, addendum), item.get("request_seed", seed), meta)
            for item in items
        ]
    replies = {row["id"]: row.get("raw") for row in last_rows}
    cut_off = {row["id"] for row in last_rows if row.get("finish_reason") == "length"}
    verdicts = {verdict["item_id"]: verdict for verdict in last_verdicts}
    require_covering_verdicts(
        list(last_verdicts), sorted(replies.keys() & {item["id"] for item in items}), verdicts_path, "replies"
    )
    requests = []
    for item in items:
        verdict = verdicts.get(item["id"])
        if verdict is None or not wants_create_retry(verdict):
            continue
        first = _first_messages(item, addendum)
        reply = replies.get(item["id"])
        messages = create_retry_messages(first, reply, verdict["feedback"]) if reply else first
        exploring = attempt > ATTEMPTS
        request_seed = item.get("request_seed", seed) + (attempt if exploring else 0)
        # A reply cut off at the cap fails the same way at the same cap, whatever the sample.
        fill_context = exploring and item["id"] in cut_off
        requests.append(Request(item["id"], messages, request_seed, meta, None, fill_context))
    return requests


def run_create_rounds(
    items: list[dict], *, generate: CreateGenerate, score: CreateScore, attempts: int = ATTEMPTS
) -> dict[str, ItemRun]:
    """Rounds of generate, then score, until no item wants a retry or `attempts` is used.

    `generate(attempt, requests)` returns reply rows; `score(attempt, items, rows)` returns verdicts in item order.
    """
    by_id = {item["id"]: item for item in items}
    runs = {item["id"]: ItemRun(item["id"], []) for item in items}
    rows: list[dict] = []
    verdicts: list[dict] = []
    for attempt in range(1, attempts + 1):
        requests = next_create_requests(items, attempt, last_rows=rows, last_verdicts=verdicts)
        if not requests:
            break
        pending = [by_id[request.row_id] for request in requests]
        rows = generate(attempt, requests)
        verdicts = score(attempt, pending, rows)
        last_row = {row["id"]: row for row in rows}
        for item, verdict in zip(pending, verdicts, strict=True):
            runs[item["id"]].rows.append(last_row.get(item["id"], {"id": item["id"], "raw": None}))
            runs[item["id"]].verdicts.append(verdict)
    return runs


def open_godot(kind: str, *, work_root: Path, timeout_s: float) -> GodotRenderer:
    work_root.mkdir(parents=True, exist_ok=True)
    return GodotRenderer(GODOT_PROJECT, work_root, timeout_s, scene=SPATIAL_SCENE if kind == "material" else None)


class _WorkerRenderers:
    """One worker's renderers, opened on first use: at most one per item kind, a material's with its mesh mask."""

    def __init__(self, open_renderer: Callable[[str], GodotRenderer]):
        self._open_renderer = open_renderer
        self._by_kind: dict[str, tuple[GodotRenderer, np.ndarray | None]] = {}

    def get(self, kind: str) -> tuple[GodotRenderer, np.ndarray | None]:
        if kind not in self._by_kind:
            renderer = self._open_renderer(kind)
            try:
                mask = render_mask(renderer, CREATE_SIZE) if kind == "material" else None
            except BaseException:
                renderer.close()
                raise
            self._by_kind[kind] = (renderer, mask)
        return self._by_kind[kind]

    def close(self) -> None:
        for renderer, _ in self._by_kind.values():
            # A renderer whose process already died can raise on close; the set is being discarded either way.
            with contextlib.suppress(Exception):
                renderer.close()
        self._by_kind.clear()


def _start_frames(item: dict, renderer: GodotRenderer, directory: Path) -> list[np.ndarray]:
    """The starting shader's frames: read from `directory` when an earlier attempt rendered them, else rendered now."""
    spec = create_spec_for(item["seed"], item.get("uses_mouse", False))
    paths = [directory / f"start_{k}.png" for k in range(len(spec.frame_keys()))]
    if all(path.is_file() for path in paths):
        return [np.asarray(Image.open(path).convert("RGB")) for path in paths]
    result = renderer.render(item["start_shader"], spec, SHADER_TYPE_OF_KIND[item["kind"]])
    if result.frames is None:
        raise RuntimeError(
            f"the starting shader of {item['id']} did not render: {result.compile_errors}, timed out: {result.timed_out}"
        )
    _save_frames(result.frames, directory, "start")
    return result.frames


def score_items(
    items: list[dict],
    rows: list[dict],
    attempt: int,
    *,
    workers: int,
    work_root: Path,
    frames_dir: Path,
    timeout_s: float,
    open_renderer: Callable[[str], GodotRenderer] | None = None,
) -> list[dict]:
    """Verdicts in item order, from at most `workers` threads that each own their renderers. An item with no row in
    `rows` is a transport failure; a renderer that raises makes its item a "harness" failure and is replaced.
    `work_root` must not be under work/: the box's sync deletes it."""
    if not items:
        return []
    open_renderer = open_renderer or functools.partial(open_godot, work_root=Path(work_root), timeout_s=timeout_s)
    last_row = {row["id"]: row for row in rows}
    count = min(workers, len(items))
    worker_renderers = [_WorkerRenderers(open_renderer) for _ in range(count)]
    idle: queue.Queue[int] = queue.Queue()
    for index in range(count):
        idle.put(index)

    def score_item(item: dict) -> dict:
        index = idle.get()
        try:
            renderer, mask = worker_renderers[index].get(item["kind"])
            start_frames = None
            if item["task"] == "edit":
                start_frames = _start_frames(item, renderer, Path(frames_dir) / item["id"])
            return create_verdict(item, attempt, last_row.get(item["id"]), renderer, mask, frames_dir, start_frames)
        except Exception as error:  # one broken renderer must not end a batch
            worker_renderers[index].close()
            return _verdict(item, attempt, failure="harness", feedback=f"harness: {type(error).__name__}: {error}")
        finally:
            idle.put(index)

    try:
        with ThreadPoolExecutor(count) as pool:
            return list(pool.map(score_item, items))
    finally:
        for renderers in worker_renderers:
            renderers.close()


def create_summary(runs: dict[str, ItemRun], items: list[dict]) -> dict:
    """Shares of all items that compiled at attempt 1, compiled within 3 attempts, and ended valid; when a run went past
    3 attempts, also the shares that compiled within 10 and were valid within 3 (`valid` then counts any attempt); the count of
    items by their last failure; and, when any item is an edit, the shares whose last verdict is changed, bounded and
    edit_ok. An item whose last request got no usable answer counts in `request_failures`, apart from the model's."""
    n = len(items)
    last = [runs[item["id"]].verdicts[-1] for item in items if runs[item["id"]].verdicts]

    def share(count: int) -> float:
        return round(count / n, 4) if n else 0.0

    selected = [runs[item["id"]] for item in items]
    failures: dict[str, int] = {}
    for verdict in last:
        if verdict["failure"]:
            failures[verdict["failure"]] = failures.get(verdict["failure"], 0) + 1
    summary = {
        "n": n,
        "compile_at_1": share(sum(bool(run.verdicts) and run.verdicts[0]["compiled"] for run in selected)),
        "compile_within_3": share(sum(any(v["compiled"] for v in run.verdicts[:ATTEMPTS]) for run in selected)),
        "valid": share(sum(run.passed_at is not None for run in selected)),
        "failures": failures,
        "request_failures": failures.get("transport", 0),
    }
    if any(len(run.verdicts) > ATTEMPTS for run in selected):
        summary["compile_within_10"] = share(
            sum(any(v["compiled"] for v in run.verdicts[:COMPILE_ATTEMPTS]) for run in selected)
        )
        summary["valid_within_3"] = share(sum((run.passed_at or COMPILE_ATTEMPTS + 1) <= ATTEMPTS for run in selected))
    if any(item["task"] == "edit" for item in items):
        for key in ("changed", "bounded", "edit_ok"):
            summary[key] = share(sum(bool(verdict.get(key)) for verdict in last))
    return summary


def host_stamp() -> dict:
    """The renderer strings and Godot version the verdicts were produced under (conditions reads them)."""
    reference = ReferenceRenderer()
    try:
        stamp = {
            "gl_renderer": reference.gl_renderer,
            "gl_version": reference.gl_version,
            "mesa_version": reference.mesa_version,
        }
    finally:
        reference.close()
    godot = subprocess.run(["godot", "--version"], capture_output=True, text=True, check=True)
    return stamp | {"godot_version": godot.stdout.strip()}


def host_sidecar_path(verdicts_path: Path) -> Path:
    return verdicts_path.with_name(verdicts_path.name + ".host.json")


def _requests(args: argparse.Namespace) -> int:
    items = read_jsonl(args.items)
    requests = next_create_requests(
        items,
        args.attempt,
        last_rows=read_rows(args.rows) if args.rows else [],
        last_verdicts=read_jsonl(args.verdicts) if args.verdicts else [],
        seed=args.seed,
        meta=json.loads(args.meta),
        addendum=args.teacher_addendum,
        verdicts_path=args.verdicts,
    )
    asked = {request.row_id for request in requests}
    write_requests(args.out, requests)
    write_jsonl(args.items_out, [item for item in items if item["id"] in asked])
    print(json.dumps({"attempt": args.attempt, "requests": len(requests)}))
    return 0


def _score(args: argparse.Namespace) -> int:
    items = read_jsonl(args.items)
    timeout_s = args.timeout if args.timeout is not None else load_support()["create_timeout_s"]
    with tempfile.TemporaryDirectory() as work_root:
        verdicts = score_items(
            items,
            read_rows(args.rows),
            args.attempt,
            workers=args.workers,
            work_root=Path(work_root),
            frames_dir=args.frames_dir,
            timeout_s=timeout_s,
        )
    write_jsonl(args.out, verdicts)
    host_sidecar_path(args.out).write_text(json.dumps(host_stamp(), indent=2) + "\n")
    print(json.dumps({"attempt": args.attempt, "scored": len(verdicts), "valid": sum(v["valid"] for v in verdicts)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.create")
    sub = parser.add_subparsers(dest="command", required=True)
    requests = sub.add_parser("requests", help="one attempt's requests, and the items they ask about for scoring")
    requests.add_argument("--items", type=Path, required=True)
    requests.add_argument("--attempt", type=int, required=True)
    requests.add_argument("--rows", type=Path, help="the last attempt's replies (attempt 2 and later)")
    requests.add_argument("--verdicts", type=Path, help="the last attempt's verdicts (attempt 2 and later)")
    requests.add_argument("--seed", type=int, default=0)
    requests.add_argument("--meta", default="{}", help="JSON copied into every reply row")
    requests.add_argument("--teacher-addendum", choices=sorted(CREATE_TEACHER_ADDENDA), help="teacher requests only")
    requests.add_argument("--out", type=Path, required=True)
    requests.add_argument("--items-out", type=Path, required=True)
    requests.set_defaults(handler=_requests)
    scoring = sub.add_parser("score", help="render one attempt's replies and write their verdicts")
    scoring.add_argument("--items", type=Path, required=True)
    scoring.add_argument("--rows", type=Path, required=True)
    scoring.add_argument("--attempt", type=int, required=True)
    scoring.add_argument("--out", type=Path, required=True, help="verdicts; <out>.host.json records the renderer")
    scoring.add_argument("--frames-dir", type=Path, required=True)
    scoring.add_argument("--workers", type=int, default=4)
    scoring.add_argument("--timeout", type=float, help="seconds per render; default: create_timeout_s of the probe")
    scoring.set_defaults(handler=_score)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
