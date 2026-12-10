"""Create mode's training data: rows A (briefs for full-screen ports), rows B (teacher-written materials), rows C
(edits of a row A or B shader), and the assembly of every row kind into SFT-D's training file.

Each stage reads and writes fixed files under WORK, prints one JSON line of counts, and records them in its own block
of runs/create_data.json.
"""

import argparse
import json
import os
import random
import re
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from urllib.parse import unquote, urlparse

from PIL import Image

from postluminal import PROJECT_DIR, evalsets, godot_facts
from postluminal.batch import require_covering_verdicts
from postluminal.converter import ConversionError, convert
from postluminal.create import (
    CREATE_HARNESS_VERSION,
    MATERIAL_THEMES_PATH,
    STAGING,
    WORK,
    collect_briefs,
    request_overlaps_theme,
    themes_overlap,
)
from postluminal.glsl_text import strip_comments
from postluminal.llm import Request, read_requests, read_rows, write_requests
from postluminal.neardup import NearDupIndex
from postluminal.prompts import (
    BRIEF_TEXT_FIELDS,
    BRIEF_TEXT_LABELS,
    CREATE_TEACHER_ADDENDA,
    EDIT_KINDS,
    IMOUSE_UNUSED_ERROR,
    IMOUSE_USED_ERROR,
    brief_from_material_messages,
    brief_from_shader_messages,
    brief_retry_messages,
    brief_text,
    create_messages,
    edit_messages,
    edit_teacher_messages,
    extract_port,
    has_code_block,
    material_themes_messages,
    parse_change_request,
    parse_edit_teacher_reply,
    parse_json_list,
    parse_json_reply,
    planner_messages,
    theme_match_messages,
)
from postluminal.records import read_jsonl, write_jsonl
from postluminal.refcache import DEFAULT_CACHE, RefCache, SourceRenderError
from postluminal.reference import ReferenceRenderer
from postluminal.render_spec import RenderSpec, create_spec_for, render_spec_for
from postluminal.sft_data import (
    ROW_KEYS,
    build_row,
    drop_near_duplicates,
    fenced,
    order_for_halo,
    read_rounds,
    teacher_pairs,
)

FS_FRAME_SIZE = (320, 180)
RUNS_FILE = PROJECT_DIR / "runs" / "create_data.json"
POOL_PATH = PROJECT_DIR / "work" / "grpo" / "teacher" / "pool.jsonl"
LOOP_DIR = PROJECT_DIR / "work" / "sftc" / "loop"
KIMI_DIR = PROJECT_DIR / "work" / "sftc" / "kimi"
LOOP_MODEL = "/mnt/pl/merged/sft-b2"
KIMI_MODEL = "moonshotai/Kimi-K3.1-Pro"
KIMI_OPENROUTER_MODEL = "moonshotai/kimi-k3.1-pro"
SPEND_FILE = PROJECT_DIR / "runs" / "create_spend.json"
# `paid` logs each answered request file here as <path below WORK, slashes as underscores>.log, ending in a counts line.
LOG_DIR = PROJECT_DIR / "work" / "logs"
# Stage directories under WORK whose rows.jsonl the assembly reads.
ROW_STAGES = ("fs-briefs", "mat-pilot", "mat-shaders", "mat-topup", "edits")
THEME_TARGET = 170
RESERVED_THEMES = 20
REQUESTS_PER_THEME = 8
TRAIN_REQUESTS_PER_THEME = 7
RESERVED_REQUESTS_PER_THEME = 3
PILOT_THEMES = 40
PILOT_KEEP_MIN = 0.5
MATERIAL_MAX_LINES = 250
MAT_TEACHER_SEED_BASE = 530_000
MATERIAL_ADDENDUM = "material-quality-v1"
MATERIAL_STAGES = {
    "reserved": "mat-reserved",
    "pilot": "mat-pilot",
    "training": "mat-shaders",
    "topup": "mat-topup",
}
EDIT_ROWS_TARGET = 1000
EDIT_FS_SHARE = 0.6
EDIT_PILOT_STARTS = 40
EDIT_TEACHER_SEED_BASE = 540_000
PILOT_MARGIN = 0.10
EDIT_TEACHER_MODELS = {"mistral": "mistral-large-2512", "kimi": "moonshotai/kimi-k3.1-pro"}
_START_KIND_OF_ROW_KIND = {"create_fullscreen": "fullscreen", "create_material": "material"}
_IMOUSE_DECLARATION = re.compile(r"\buniform\s+vec4\s+iMouse\b")
_MATERIAL_REQUEST_ID = re.compile(r"mreq-(\d+)-")
G_SEED_BASE = 550_000
G_DESCRIPTION_CHARS = 500
GODOTSHADERS_POSTS = PROJECT_DIR / "work" / "external" / "godotshaders" / "posts.jsonl"
GODOTSHADERS_ATTRIBUTION = WORK / "g-rows" / "attribution.jsonl"
EVAL_RUNS_DIR = PROJECT_DIR / "work" / "eval"
_G_KIND_OF_SHADER_TYPE = {"canvas_item": "fullscreen", "spatial": "material"}
# Leading \b only: "iTimeDelta" is a marker, "maritime" is not.
_SHADERTOY_MARKERS = re.compile(r"\b(?:shadertoy|mainimage|itime|iresolution)", re.IGNORECASE)
_GODOT4_VERSION = re.compile(r"godot_version_4\d|4-\d")
_ATTEMPT_FILE = re.compile(r"attempt\d+\.jsonl")


def recorded_blocks() -> dict:
    return json.loads(RUNS_FILE.read_text()) if RUNS_FILE.exists() else {}


def record_block(name: str, values: dict) -> None:
    """Merges `values` into block `name` of runs/create_data.json and leaves every other block as it is."""
    recorded = recorded_blocks()
    recorded[name] = recorded.get(name, {}) | values
    RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RUNS_FILE.write_text(json.dumps(recorded, indent=2) + "\n")


def fs_ports(pool: list[dict], loop_dir: Path, kimi_dir: Path) -> dict[str, dict]:
    """Pool id -> its first passing port and who wrote it: SFT-B2's loop, else Kimi's fix. An item neither passed is absent."""
    ports: dict[str, dict] = {}
    for directory, model, target_source in (
        (loop_dir, LOOP_MODEL, "sftb2-loop"),
        (kimi_dir, KIMI_MODEL, "kimi-fix"),
    ):
        pairs, _ = teacher_pairs(pool, read_rounds(directory, directory), model, target_source=target_source)
        for pair in pairs:
            ports.setdefault(
                pair["item"]["id"],
                {
                    "port": pair["port"],
                    "target_source": target_source,
                    "teacher_model": model,
                    "attempt": pair["attempt"],
                },
            )
    return ports


def load_fs_pool() -> tuple[list[dict], dict[str, dict]]:
    """(the pool items that have a port, their ports by id)."""
    pool = read_jsonl(POOL_PATH)
    ports = fs_ports(pool, LOOP_DIR, KIMI_DIR)
    return [item for item in pool if item["id"] in ports], ports


def declares_imouse(port: str) -> bool:
    return bool(_IMOUSE_DECLARATION.search(strip_comments(port)))


def imouse_matches(port: str, brief: dict) -> bool:
    """True when the port declares the iMouse uniform exactly when the brief's interaction is not "none"."""
    return declares_imouse(port) == (brief["interaction"] != "none")


BriefCheck = Callable[[str, dict], str | None]


def collect_checked_briefs(
    requests: Sequence[Request],
    replies: Sequence[dict],
    retry_replies: Sequence[dict] | None,
    kind: str | Mapping[str, str],
    check: BriefCheck | None = None,
) -> tuple[dict[str, dict], list[Request], dict]:
    """(accepted briefs in request order, retry requests, counts) for brief requests of one `kind`, or of the kind
    `kind` maps each id to.

    A reply that fails `parse_brief`, or that `check(id, brief)` answers with an error text, is asked once more with
    the error shown. With `retry_replies` the second answers are read and an id still unusable is dropped, so no
    retries remain.
    """
    kinds = {request.row_id: kind if isinstance(kind, str) else kind[request.row_id] for request in requests}
    order = {request.row_id: index for index, request in enumerate(requests)}
    asked = {request.row_id: request for request in requests}
    parsed, retries, counts = collect_briefs(requests, replies, kinds)
    counts |= {"check_failures": 0, "dropped": 0}
    raw = {row["id"]: row["raw"] for row in replies}
    accepted = {}
    for row_id, brief in parsed.items():
        error = check(row_id, brief) if check else None
        if error is None:
            accepted[row_id] = brief
            continue
        counts["check_failures"] += 1
        request = asked[row_id]
        messages = brief_retry_messages(request.messages, raw[row_id], error)
        retries.append(Request(row_id, messages, request.seed, request.meta))
    retries.sort(key=lambda request: order[request.row_id])
    if retry_replies is not None:
        retried, _, _ = collect_briefs(retries, retry_replies, kinds)
        accepted |= {row_id: brief for row_id, brief in retried.items() if not check or check(row_id, brief) is None}
        counts["dropped"] = len(requests) - len(accepted)
        retries = []
    return {row_id: accepted[row_id] for row_id in order if row_id in accepted}, retries, counts


def collect_fs_briefs(
    requests: Sequence[Request],
    replies: Sequence[dict],
    retry_replies: Sequence[dict] | None,
    ports: dict[str, str],
    kinds: Mapping[str, str] | None = None,
) -> tuple[dict[str, dict], list[Request], dict]:
    """`collect_checked_briefs` for rows A: the brief's interaction must agree with the iMouse declaration of the
    id's port in `ports`. With `kinds`, an id of kind material is parsed as a material brief and skips that check:
    its interaction names tunable uniforms, not the mouse."""

    def interaction_error(row_id: str, brief: dict) -> str | None:
        if kinds and kinds[row_id] == "material":
            return None
        if imouse_matches(ports[row_id], brief):
            return None
        return IMOUSE_USED_ERROR if declares_imouse(ports[row_id]) else IMOUSE_UNUSED_ERROR

    return collect_checked_briefs(requests, replies, retry_replies, kinds or "fullscreen", interaction_error)


def create_row(
    row_id: str,
    kind: str,
    messages: list[dict],
    shader: str,
    *,
    item_id: str,
    seed: int,
    target_source: str,
    teacher_model: str | None,
    attempt: int,
    dataset_source: str,
    teacher_addendum: str | None = None,
) -> dict:
    """A row whose prompt is `messages` and whose trained reply is `fenced(shader)`; `teacher_model` is None for a
    shader a person wrote.

    Raises ValueError when a prompt turn holds a teacher addendum: `messages` must come from `create_messages` or
    `edit_messages`, never from a request that carried one.
    """
    for name, text in CREATE_TEACHER_ADDENDA.items():
        if any(text in message["content"] for message in messages):
            raise ValueError(f"row {row_id}: the prompt holds the teacher addendum {name}; build it without")
    return build_row(
        row_id,
        kind,
        [*messages, {"role": "assistant", "content": fenced(shader)}],
        item_id=item_id,
        seed=seed,
        target_source=target_source,
        teacher_model=teacher_model,
        attempt=attempt,
        dataset_source=dataset_source,
        teacher_addendum=teacher_addendum,
        harness_version=CREATE_HARNESS_VERSION,
    )


def leaks(rows: Sequence[dict], *, eval_item_ids: set[str], reserved_theme_indexes: set[int]) -> list[str]:
    """Ids of rows built from an eval item or edit start, or from a request of a reserved material theme."""

    def leaked(row: dict) -> bool:
        item_id = row["item_id"] or ""
        theme = _MATERIAL_REQUEST_ID.match(item_id)
        return item_id in eval_item_ids or (theme is not None and int(theme[1]) in reserved_theme_indexes)

    return [row["id"] for row in rows if leaked(row)]


def assemble(
    base_rows: list[dict], new_rows: list[dict], *, eval_item_ids: set[str], reserved_theme_indexes: set[int]
) -> tuple[list[dict], dict[str, int]]:
    """(all rows in `order_for_halo` order, row count per kind).

    Raises ValueError for a row whose keys are not exactly ROW_KEYS, a repeated id, or a leak into an eval set.
    """
    rows = base_rows + new_rows
    for row in rows:
        if set(row) != set(ROW_KEYS):
            raise ValueError(f"row {row.get('id')} has keys other than ROW_KEYS: {sorted(set(row) ^ set(ROW_KEYS))}")
    repeated = sorted(row_id for row_id, n in Counter(row["id"] for row in rows).items() if n > 1)
    if repeated:
        raise ValueError(f"{len(repeated)} rows share an id, such as {repeated[0]}")
    leaked = leaks(rows, eval_item_ids=eval_item_ids, reserved_theme_indexes=reserved_theme_indexes)
    if leaked:
        raise ValueError(f"{len(leaked)} rows come from an eval item or a reserved theme, such as {leaked[0]}")
    return order_for_halo(rows), dict(Counter(row["kind"] for row in rows))


def fs_frame_spec(item: dict) -> RenderSpec:
    """The item's own times, at FS_FRAME_SIZE, with its first mouse position only."""
    spec = render_spec_for(item["seed"], item["uses_mouse"])
    return replace(spec, sizes=(FS_FRAME_SIZE,), mouse_fracs=spec.mouse_fracs[:1])


def _fs_frame_path(item_id: str, frame: int) -> Path:
    return STAGING / "fs-frames" / item_id / f"{frame}.png"


def _fs_frames(args: argparse.Namespace) -> int:
    items, _ = load_fs_pool()
    cache = RefCache(args.cache)
    unrendered = []
    with ReferenceRenderer() as renderer:
        for item in items:
            try:
                frames = cache.frames(renderer, item["source"], fs_frame_spec(item))
            except SourceRenderError as error:
                unrendered.append({"id": item["id"], "error": str(error)})
                continue
            for k, frame in enumerate(frames):
                path = _fs_frame_path(item["id"], k)
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(frame).save(path)
    print(json.dumps({"items": len(items), "unrendered": unrendered}))
    return 1 if unrendered else 0


def _fs_brief_requests(items: list[dict]) -> tuple[list[Request], list[str]]:
    """(one request per item with all three frames, the ids without them)."""
    requests, missing = [], []
    for item in items:
        times = list(fs_frame_spec(item).times)
        files = [_fs_frame_path(item["id"], k) for k in range(len(times))]
        if not all(file.is_file() for file in files):
            missing.append(item["id"])
            continue
        # Paths are relative to the project, so a request file reads the same on the box and the laptop.
        paths = [os.path.relpath(file, PROJECT_DIR) for file in files]
        messages = brief_from_shader_messages(item["theme"], item["source"], paths, times)
        requests.append(Request(item["id"], messages, item["seed"]))
    return requests, missing


BriefCollector = Callable[[list[Request], list[dict], list[dict] | None], tuple[dict[str, dict], list[Request], dict]]


def _collect_stage_briefs(directory: Path, collect: BriefCollector) -> tuple[dict[str, dict], list[Request], dict]:
    """Runs `collect` on the stage's requests, replies and, once the file exists, retry replies. While retries remain
    they are written to retry.requests.jsonl; the counts gain `retry_requests`."""
    retry_path = directory / "retry.replies.jsonl"
    briefs, retries, counts = collect(
        read_requests(directory / "requests.jsonl"),
        read_rows(directory / "replies.jsonl"),
        read_rows(retry_path) if retry_path.exists() else None,
    )
    counts["retry_requests"] = len(retries)
    if retries:
        write_requests(directory / "retry.requests.jsonl", retries)
    return briefs, retries, counts


def _fs_briefs(args: argparse.Namespace) -> int:
    directory = WORK / "fs-briefs"
    items, ports = load_fs_pool()
    if args.phase == "requests":
        requests, missing = _fs_brief_requests(items)
        write_requests(directory / "requests.jsonl", requests)
        counts = {"requests": len(requests), "without_frames": len(missing)}
        record_block("rows_a", {"pool_items_with_port": len(items)} | counts)
        print(json.dumps(counts))
        return 1 if missing else 0
    port_texts = {item_id: port["port"] for item_id, port in ports.items()}
    briefs, retries, counts = _collect_stage_briefs(directory, partial(collect_fs_briefs, ports=port_texts))
    record_block("rows_a", {"briefs": counts})
    print(json.dumps(counts))
    if retries:
        return 0
    seeds = {item["id"]: item["seed"] for item in items}
    candidates = [
        {
            "id": item_id,
            "kind": "fullscreen",
            "task": "create",
            "seed": seeds[item_id],
            "uses_mouse": brief["interaction"] != "none",
            "theme": brief["subject"],
            "brief": brief,
        }
        for item_id, brief in briefs.items()
    ]
    write_jsonl(directory / "check.items.jsonl", candidates)
    write_jsonl(
        directory / "check.rows.jsonl",
        [{"id": item["id"], "raw": fenced(ports[item["id"]]["port"]), "error": None} for item in candidates],
    )
    return 0


def _fs_rows(args: argparse.Namespace) -> int:
    directory = WORK / "fs-briefs"
    candidates = read_jsonl(directory / "check.items.jsonl")
    verdicts_path = STAGING / "fs-briefs" / "attempt1.verdicts.jsonl"
    verdicts = read_jsonl(verdicts_path)
    require_covering_verdicts(verdicts, [item["id"] for item in candidates], verdicts_path, "candidates")
    valid = {verdict["item_id"] for verdict in verdicts if verdict["valid"]}
    _, ports = load_fs_pool()
    rows = [
        create_row(
            f"brief-fs-{item['id']}",
            "create_fullscreen",
            create_messages(item["brief"], "fullscreen"),
            ports[item["id"]]["port"],
            item_id=item["id"],
            seed=item["seed"],
            target_source=ports[item["id"]]["target_source"],
            teacher_model=ports[item["id"]]["teacher_model"],
            attempt=ports[item["id"]]["attempt"],
            dataset_source="create-fullscreen",
        )
        for item in candidates
        if item["id"] in valid
    ]
    write_jsonl(directory / "rows.jsonl", rows)
    counts = {
        "candidates": len(candidates),
        "kept": len(rows),
        "keep_rate": round(len(rows) / len(candidates), 4) if candidates else 0.0,
        "by_target_source": dict(Counter(row["target_source"] for row in rows)),
    }
    record_block("rows_a", counts)
    print(json.dumps(counts))
    return 0


def _edit_start_ids() -> set[str]:
    path = evalsets.EVALSETS_DIR / "create_edit.jsonl"
    return {item["start_id"] for item in read_jsonl(path)} if path.exists() else set()


def _brief_of_row(row: dict, kind: str) -> dict:
    """The brief in a row's user turn, read back by `brief_text`'s labels. Raises ValueError when the turn does not
    hold a brief that `brief_text` writes back unchanged."""
    text = row["prompt"][1]["content"].rpartition("Brief:\n")[2]
    marks, position = [], 0
    for label in BRIEF_TEXT_LABELS:
        position = text.index(label, position)
        marks.append(position)
        position += len(label)
    ends = [mark - 1 for mark in marks[1:]] + [len(text)]
    brief = {
        field: text[mark + len(label) : end]
        for field, label, mark, end in zip(BRIEF_TEXT_FIELDS, BRIEF_TEXT_LABELS, marks, ends, strict=True)
    } | {"kind": kind}
    if brief_text(brief) != text:
        raise ValueError(f"row {row['id']}: its brief does not read back from the prompt")
    return brief


def _edit_start(row: dict) -> dict:
    kind = _START_KIND_OF_ROW_KIND[row["kind"]]
    brief = _brief_of_row(row, kind)
    return {
        "id": row["id"],
        "item_id": row["item_id"],
        "kind": kind,
        "brief": brief,
        "shader": extract_port(row["prompt"][-1]["content"]),
        "seed": row["seed"],
        "uses_mouse": kind == "fullscreen" and brief["interaction"] != "none",
    }


def edit_starts(
    rows_a: Sequence[dict], rows_b: Sequence[dict], excluded_item_ids: set[str], seed: int = 0
) -> list[dict]:
    """Every row of A (full-screen) and B (material) as an edit start, in a seeded order whose running share of
    full-screen starts stays within half a start of EDIT_FS_SHARE until one kind runs out.

    Raises ValueError when a row's `item_id` is in `excluded_item_ids` (the `create_edit` starts, the reserved materials).
    """
    leaked = [row["id"] for row in (*rows_a, *rows_b) if row["item_id"] in excluded_item_ids]
    if leaked:
        raise ValueError(f"{len(leaked)} rows are an eval start or a reserved material, such as {leaked[0]}")
    rng = random.Random(seed)
    fullscreen = [_edit_start(row) for row in rng.sample(list(rows_a), len(rows_a))]
    material = [_edit_start(row) for row in rng.sample(list(rows_b), len(rows_b))]
    starts: list[dict] = []
    fullscreen_taken = 0
    while fullscreen or material:
        take_fullscreen = bool(fullscreen) and (
            not material or fullscreen_taken + 0.5 <= EDIT_FS_SHARE * (len(starts) + 1)
        )
        starts.append((fullscreen if take_fullscreen else material).pop())
        fullscreen_taken += take_fullscreen
    return starts


def edit_teacher_requests(starts: Sequence[dict], first_index: int) -> list[Request]:
    """One request per start. The kind of change is drawn from the request's seed, EDIT_TEACHER_SEED_BASE plus the
    start's running index, so two teachers asked about the same starts get the same kinds."""
    requests = []
    for index, start in enumerate(starts, start=first_index):
        seed = EDIT_TEACHER_SEED_BASE + index
        edit_kind = random.Random(seed).choice(list(EDIT_KINDS))
        messages = edit_teacher_messages(start["shader"], start["brief"], start["kind"], edit_kind)
        requests.append(Request(start["id"], messages, seed, {"edit_kind": edit_kind}))
    return requests


def collect_edits(starts: Sequence[dict], replies: Sequence[dict]) -> tuple[list[dict], list[dict], dict]:
    """(edit items for `create score`, their synthetic reply rows, counts) for the teacher's `replies` to `starts`.

    A reply that is missing, lacks the change request line or a code block, or whose change request fails
    `parse_change_request` is dropped and counted. The item keeps the edited shader for `edit_rows`; the reply row
    holds it fenced, as the coder's reply would.
    """
    reply_of = {row["id"]: row for row in replies}
    items, reply_rows, dropped = [], [], 0
    for start in starts:
        reply = reply_of.get(start["id"], {})
        try:
            change_request, shader = parse_edit_teacher_reply(reply.get("raw") or "")
            change_request = parse_change_request(change_request)
        except ValueError:
            dropped += 1
            continue
        item_id = f"edit-{start['id']}"
        items.append(
            {
                "id": item_id,
                "kind": start["kind"],
                "task": "edit",
                "seed": start["seed"],
                "uses_mouse": start["uses_mouse"],
                "brief": start["brief"],
                "start_shader": start["shader"],
                "change_request": change_request,
                "edit_kind": reply["edit_kind"],
                "start_item_id": start["item_id"],
                "edited_shader": shader,
            }
        )
        reply_rows.append({"id": item_id, "raw": fenced(shader), "error": None})
    return items, reply_rows, {"asked": len(starts), "kept": len(items), "dropped": dropped}


def pilot_winner(keep_mistral: float, keep_kimi: float) -> str:
    """The winner's key in EDIT_TEACHER_MODELS: Mistral unless its keep rate is under Kimi's by more than PILOT_MARGIN."""
    # The rounding keeps a gap of exactly PILOT_MARGIN (4 of 40 starts) on Mistral's side despite float error.
    return "mistral" if round(keep_kimi - keep_mistral, 9) <= PILOT_MARGIN else "kimi"


def edit_rows(items: Sequence[dict], verdicts: Sequence[dict], teacher_model: str) -> list[dict]:
    """Rows C: the items whose verdict is `edit_ok`. Raises KeyError for an item with no verdict."""
    edit_ok = {verdict["item_id"]: verdict["edit_ok"] for verdict in verdicts}
    return [
        create_row(
            item["id"],
            "edit",
            edit_messages(item["start_shader"], item["change_request"], item["kind"]),
            item["edited_shader"],
            item_id=item["start_item_id"],
            seed=item["seed"],
            target_source="teacher",
            teacher_model=teacher_model,
            attempt=1,
            dataset_source="create-edit",
        )
        for item in items
        if edit_ok[item["id"]]
    ]


def _load_edit_starts() -> list[dict]:
    rows_a = read_jsonl(WORK / "fs-briefs" / "rows.jsonl")
    rows_b = [row for stage in ("mat-pilot", "mat-shaders") for row in read_jsonl(WORK / stage / "rows.jsonl")]
    reserved = {row["id"] for row in read_jsonl(WORK / MATERIAL_STAGES["reserved"] / "kept.jsonl")}
    return edit_starts(rows_a, rows_b, _edit_start_ids() | reserved)


def _collect_edit_stage(directory: Path, starts: dict[str, dict], requests_path: Path, replies_path: Path) -> dict:
    """Writes the stage's items, attempt-1 items and synthetic attempt-1 replies for `create score`."""
    asked = [starts[request.row_id] for request in read_requests(requests_path)]
    if not replies_path.exists():
        raise FileNotFoundError(f"no replies at {replies_path}")
    items, reply_rows, counts = collect_edits(asked, read_rows(replies_path))
    write_jsonl(directory / "items.jsonl", items)
    write_jsonl(directory / "attempt1.items.jsonl", items)
    write_jsonl(directory / "attempt1.jsonl", reply_rows)
    return counts


def _scored_edit_rows(stage: str, teacher_model: str) -> list[dict]:
    items = read_jsonl(WORK / stage / "items.jsonl")
    verdicts_path = STAGING / stage / "attempt1.verdicts.jsonl"
    verdicts = read_jsonl(verdicts_path)
    require_covering_verdicts(verdicts, [item["id"] for item in items], verdicts_path, "items")
    return edit_rows(items, verdicts, teacher_model)


def _kept_edit_rows() -> list[dict]:
    path = WORK / "edits" / "rows.jsonl"
    return read_jsonl(path) if path.exists() else []


def _append_edit_rows(rows: list[dict]) -> int:
    """Adds the rows whose id is not kept yet to WORK/edits/rows.jsonl and returns how many it holds."""
    kept = _kept_edit_rows()
    known = {row["id"] for row in kept}
    kept += [row for row in rows if row["id"] not in known]
    write_jsonl(WORK / "edits" / "rows.jsonl", kept)
    return len(kept)


def _edit_pilot(args: argparse.Namespace) -> int:
    directory = WORK / "edit-pilot"
    starts = _load_edit_starts()
    pilot = [start for start in starts if start["kind"] == "fullscreen"][:EDIT_PILOT_STARTS]
    if len(pilot) < EDIT_PILOT_STARTS:
        raise ValueError(f"the pilot needs {EDIT_PILOT_STARTS} full-screen starts; rows A give {len(pilot)}")
    requests_path = {teacher: directory / f"{teacher}.requests.jsonl" for teacher in EDIT_TEACHER_MODELS}
    if args.phase == "requests":
        requests = edit_teacher_requests(pilot, 0)
        for path in requests_path.values():
            write_requests(path, requests)
        counts = {"requests": len(requests)}
    elif args.phase == "collect":
        by_id = {start["id"]: start for start in starts}
        counts = {
            teacher: _collect_edit_stage(
                directory / teacher, by_id, requests_path[teacher], directory / f"{teacher}.replies.jsonl"
            )
            for teacher in EDIT_TEACHER_MODELS
        }
    else:
        kept = {
            teacher: _scored_edit_rows(f"edit-pilot/{teacher}", model)
            for teacher, model in EDIT_TEACHER_MODELS.items()
        }
        keep_rates = {teacher: round(len(rows) / len(pilot), 4) for teacher, rows in kept.items()}
        winner = pilot_winner(keep_rates["mistral"], keep_rates["kimi"])
        _append_edit_rows(kept[winner])
        counts = {"keep_rates": keep_rates, "winner": winner, "kept": len(kept[winner])}
    record_block("edit_pilot", {args.phase: counts})
    print(json.dumps(counts))
    return 0


def _requested_edit_start_ids() -> set[str]:
    """Ids of the starts the pilot and the batches so far asked about."""
    paths = [*(WORK / "edit-pilot").glob("*.requests.jsonl"), *(WORK / "edits").glob("requests_*.jsonl")]
    return {request.row_id for path in paths for request in read_requests(path)}


def _edit_batch_requests(args: argparse.Namespace, starts: list[dict]) -> dict:
    if args.batch is None:
        raise ValueError("the requests phase needs --batch N, the number of starts to ask about")
    kept = len(_kept_edit_rows())
    if kept >= EDIT_ROWS_TARGET:
        raise ValueError(f"{kept} edit rows are kept already; the target is {EDIT_ROWS_TARGET}")
    if not list((WORK / "edit-pilot").glob("*.requests.jsonl")):
        raise ValueError(
            "no pilot requests yet: run `edit-pilot --phase requests` first, as it takes the first starts"
        )
    requested = _requested_edit_start_ids()
    unused = [start for start in starts if start["id"] not in requested][: args.batch]
    directory = WORK / "edits"
    number = len(list(directory.glob("requests_*.jsonl"))) + 1
    write_requests(directory / f"requests_{number}.jsonl", edit_teacher_requests(unused, len(requested)))
    return {"batch": number, "requests": len(unused), "starts_left": len(starts) - len(requested) - len(unused)}


def _edit_teacher_model() -> str:
    winner = recorded_blocks().get("edit_pilot", {}).get("rows", {}).get("winner")
    if winner is None:
        raise ValueError("no edit pilot winner is recorded: run `edit-pilot --phase rows` first")
    return EDIT_TEACHER_MODELS[winner]


def _edits(args: argparse.Namespace) -> int:
    directory = WORK / "edits"
    if args.phase == "requests":
        counts = _edit_batch_requests(args, _load_edit_starts())
    elif args.phase == "collect":
        by_id = {start["id"]: start for start in _load_edit_starts()}
        numbers = sorted(int(path.stem.removeprefix("requests_")) for path in directory.glob("requests_*.jsonl"))
        counts = {
            f"b{number}": _collect_edit_stage(
                directory / f"b{number}",
                by_id,
                directory / f"requests_{number}.jsonl",
                directory / f"replies_{number}.jsonl",
            )
            for number in numbers
            if (directory / f"replies_{number}.jsonl").exists()
        }
    else:
        teacher_model = _edit_teacher_model()
        rows = [
            row
            for items_path in sorted(directory.glob("b*/items.jsonl"))
            for row in _scored_edit_rows(f"edits/{items_path.parent.name}", teacher_model)
        ]
        counts = {"kept": _append_edit_rows(rows), "target": EDIT_ROWS_TARGET}
    record_block("rows_c", {args.phase: counts})
    print(json.dumps(counts))
    return 0


def _rows(args: argparse.Namespace) -> int:
    base = read_jsonl(args.base)
    new_rows = [row for stage in ROW_STAGES for row in read_jsonl(WORK / stage / "rows.jsonl")]
    new_rows += [row for path in args.also for row in read_jsonl(path)]
    set4_ids = {item["id"] for item in read_jsonl(evalsets.EVALSETS_DIR / "set4.jsonl")}
    reserved = set(json.loads(MATERIAL_THEMES_PATH.read_text())["reserved"])
    rows, counts = assemble(
        base, new_rows, eval_item_ids=set4_ids | _edit_start_ids(), reserved_theme_indexes=reserved
    )
    write_jsonl(args.out, rows)
    summary = {"base_rows": len(base), "new_rows": len(new_rows), "rows": len(rows), "rows_by_kind": counts}
    record_block("assembly", summary)
    print(json.dumps(summary))
    return 0


def load_themes(path: Path) -> dict:
    """The themes file, or an empty one before the first call has added anything."""
    return json.loads(path.read_text()) if path.exists() else {"themes": [], "dropped": []}


def _theme_refusal(entry: object, known: set[str], set4_themes: Sequence[str]) -> str | None:
    """Why a teacher's theme entry is not kept, or None."""
    theme = entry.get("theme") if isinstance(entry, dict) else None
    requests = entry.get("requests") if isinstance(entry, dict) else None
    if not isinstance(theme, str) or not theme.strip():
        return "no theme text"
    if not (
        isinstance(requests, list)
        and len(requests) == REQUESTS_PER_THEME
        and all(isinstance(request, str) and request.strip() for request in requests)
    ):
        return f"requests are not {REQUESTS_PER_THEME} non-empty strings"
    if theme.strip().lower() in known:
        return "duplicate of an earlier theme"
    overlapped = next((other for other in set4_themes if themes_overlap(theme, other)), None)
    return None if overlapped is None else f"overlaps set 4 theme {overlapped!r}"


def add_themes(themes_file: Path, reply: str, set4_themes: Sequence[str]) -> dict:
    """Appends the themes of one teacher reply to `themes_file`, up to THEME_TARGET in all, and returns
    {"added", "dropped" (this call's, each with its reason), "surplus" (entries past the target), "need"}.

    An entry is dropped for malformed requests, an exact duplicate (lowercase) of a kept theme, or a content-word
    overlap with a set 4 theme. Raises ValueError when `reply` holds no JSON list.
    """
    saved = load_themes(themes_file)
    known = {entry["theme"].lower() for entry in saved["themes"]}
    added, surplus, dropped = 0, 0, []
    for entry in parse_json_list(reply):
        if len(saved["themes"]) >= THEME_TARGET:
            surplus += 1
            continue
        why = _theme_refusal(entry, known, set4_themes)
        if why:
            dropped.append({"theme": str(entry.get("theme") if isinstance(entry, dict) else entry), "why": why})
            continue
        theme = entry["theme"].strip()
        saved["themes"].append({"theme": theme, "requests": entry["requests"]})
        known.add(theme.lower())
        added += 1
    saved["dropped"] += dropped
    themes_file.parent.mkdir(parents=True, exist_ok=True)
    themes_file.write_text(json.dumps(saved, indent=2) + "\n")
    return {"added": added, "dropped": dropped, "surplus": surplus, "need": THEME_TARGET - len(saved["themes"])}


def split_themes(n: int = THEME_TARGET, reserved: int = RESERVED_THEMES, seed: int = 0) -> tuple[list[int], list[int]]:
    """(reserved theme indexes, training theme indexes), each sorted: `reserved` of the `n` drawn with `seed`."""
    chosen = sorted(random.Random(seed).sample(range(n), reserved))
    return chosen, sorted(set(range(n)) - set(chosen))


def material_requests(themes: dict) -> list[dict]:
    """The request records `mreq-TTT-R` of a split themes file: the first TRAIN_REQUESTS_PER_THEME requests of each
    training theme, then the first RESERVED_REQUESTS_PER_THEME of each reserved one. `request_seed` counts up from
    MAT_TEACHER_SEED_BASE in that order."""
    requests = []
    for is_reserved, indexes, per_theme in (
        (False, themes["training"], TRAIN_REQUESTS_PER_THEME),
        (True, themes["reserved"], RESERVED_REQUESTS_PER_THEME),
    ):
        for theme_index in indexes:
            for number, text in enumerate(themes["themes"][theme_index]["requests"][:per_theme]):
                requests.append(
                    {
                        "id": f"mreq-{theme_index:03d}-{number}",
                        "request": text,
                        "theme_index": theme_index,
                        "reserved": is_reserved,
                        "request_seed": MAT_TEACHER_SEED_BASE + len(requests),
                    }
                )
    return requests


def material_keep(verdict: dict, shader: str, index: NearDupIndex) -> tuple[bool, str | None]:
    """(True, None) for a shader with a valid verdict, at most MATERIAL_MAX_LINES lines and no near-duplicate in
    `index`; else (False, "invalid" | "too_long" | "near_duplicate"). The caller adds a kept shader to `index`."""
    if not verdict["valid"]:
        return False, "invalid"
    if len(shader.splitlines()) > MATERIAL_MAX_LINES:
        return False, "too_long"
    if index.is_near_dup(shader):
        return False, "near_duplicate"
    return True, None


def pilot_continues(kept: int, asked: int) -> bool:
    return asked > 0 and kept / asked >= PILOT_KEEP_MIN


def final_replies(rounds: list[tuple[list[dict], list[dict]]]) -> dict[str, tuple[dict, str, int]]:
    """Item id -> (verdict, shader, attempt) of its first valid attempt, else of its last; `rounds` holds (reply rows,
    verdicts) per attempt. The shader is empty when the attempt has no reply text."""
    chosen: dict[str, tuple[dict, str, int]] = {}
    for attempt, (rows, verdicts) in enumerate(rounds, start=1):
        replies = {row["id"]: row for row in rows}
        for verdict in verdicts:
            item_id = verdict["item_id"]
            if item_id in chosen and chosen[item_id][0]["valid"]:
                continue
            raw = replies.get(item_id, {}).get("raw")
            chosen[item_id] = (verdict, extract_port(raw) if raw else "", attempt)
    return chosen


def _mat_themes(args: argparse.Namespace) -> int:
    directory = WORK / "mat-themes"
    if args.phase == "add":
        (reply,) = read_rows(directory / f"replies_{args.call}.jsonl")
        set4_themes = json.loads((evalsets.EVALSETS_DIR / "set4_themes.json").read_text())
        summary = add_themes(MATERIAL_THEMES_PATH, reply["raw"] or "", set4_themes)
        record_block("rows_b", {"themes": {"kept": THEME_TARGET - summary["need"]}})
        print(json.dumps(summary))
        return 0
    spends = []
    for replies in sorted(directory.glob("replies_*.jsonl")):
        log = LOG_DIR / f"mat-themes_{replies.stem}.log"
        spends.append(json.loads(log.read_text().splitlines()[-1])["spent_usd_estimate"])
    cap = json.loads(SPEND_FILE.read_text())["caps"]["mat-themes"]
    dearest = max(spends, default=0.0)
    # The next call is assumed to cost as much as the dearest one so far.
    if sum(spends) + dearest > cap:
        raise ValueError(
            f"mat-themes cap ${cap}: ${sum(spends):.4f} spent over {len(spends)} calls, and the next may cost "
            f"${dearest:.4f}"
        )
    saved = load_themes(MATERIAL_THEMES_PATH)
    earlier = [entry["theme"] for entry in saved["themes"]] + [entry["theme"] for entry in saved["dropped"]]
    request = Request(f"mt-{args.call}", material_themes_messages(earlier, first_call=not earlier), args.call)
    write_requests(directory / f"requests_{args.call}.jsonl", [request])
    print(json.dumps({"need": THEME_TARGET - len(saved["themes"])}))
    return 0


def _mat_split(args: argparse.Namespace) -> int:
    saved = load_themes(MATERIAL_THEMES_PATH)
    if len(saved["themes"]) != THEME_TARGET:
        raise ValueError(f"the split needs exactly {THEME_TARGET} themes; the file holds {len(saved['themes'])}")
    saved["reserved"], saved["training"] = split_themes()
    MATERIAL_THEMES_PATH.write_text(json.dumps(saved, indent=2) + "\n")
    counts = {"reserved": len(saved["reserved"]), "training": len(saved["training"])}
    record_block("rows_b", {"split": counts})
    print(json.dumps(counts))
    return 0


def _mat_briefs(args: argparse.Namespace) -> int:
    directory = WORK / "mat-briefs"
    if args.phase == "requests":
        requests = [
            Request(record["id"], planner_messages(record["request"], "material"), record["request_seed"])
            for record in material_requests(load_themes(MATERIAL_THEMES_PATH))
        ]
        write_requests(directory / "requests.jsonl", requests)
        counts = {"requests": len(requests)}
    else:
        briefs, retries, counts = _collect_stage_briefs(directory, partial(collect_checked_briefs, kind="material"))
        if not retries:
            write_jsonl(
                directory / "briefs.jsonl", [{"id": row_id, "brief": brief} for row_id, brief in briefs.items()]
            )
    record_block("rows_b", {"briefs": counts})
    print(json.dumps(counts))
    return 0


def _material_requests_of(set_name: str) -> list[dict]:
    """The request records a `mat-shaders --set` stage writes: the reserved ones; the first request of each of
    PILOT_THEMES seeded training themes; or every other training request."""
    themes = load_themes(MATERIAL_THEMES_PATH)
    requests = material_requests(themes)
    if set_name == "reserved":
        return [record for record in requests if record["reserved"]]
    training = [record for record in requests if not record["reserved"]]
    pilot_themes = set(random.Random(0).sample(themes["training"], PILOT_THEMES))
    first_request: dict[int, str] = {}
    for record in training:
        if record["theme_index"] in pilot_themes:
            first_request.setdefault(record["theme_index"], record["id"])
    pilot_ids = set(first_request.values())
    if set_name == "topup":
        answered = {
            row["id"]
            for row in read_jsonl(WORK / MATERIAL_STAGES["training"] / "attempt1.jsonl")
            if row["error"] is None
        }
        return [record for record in training if record["id"] not in pilot_ids and record["id"] not in answered]
    return [record for record in training if (record["id"] in pilot_ids) == (set_name == "pilot")]


def _material_items(set_name: str) -> int:
    briefs = {row["id"]: row["brief"] for row in read_jsonl(WORK / "mat-briefs" / "briefs.jsonl")}
    theme_names = [entry["theme"] for entry in load_themes(MATERIAL_THEMES_PATH)["themes"]]
    asked = _material_requests_of(set_name)
    requests = [record for record in asked if record["id"] in briefs]
    items = [
        {
            "id": record["id"],
            "kind": "material",
            "task": "create",
            "seed": record["request_seed"],
            "request_seed": record["request_seed"],
            "uses_mouse": False,
            "theme": theme_names[record["theme_index"]],
            "brief": briefs[record["id"]],
        }
        for record in requests
    ]
    write_jsonl(WORK / MATERIAL_STAGES[set_name] / "items.jsonl", items)
    counts = {"items": len(items), "without_brief": len(asked) - len(items)}
    record_block("rows_b", {set_name: counts})
    print(json.dumps(counts))
    return 0


def _material_rows(set_name: str) -> int:
    stage = MATERIAL_STAGES[set_name]
    directory, verdict_dir = WORK / stage, STAGING / stage
    items = read_jsonl(directory / "items.jsonl")
    chosen = final_replies(read_rounds(directory, verdict_dir))
    require_covering_verdicts(
        [verdict for verdict, _, _ in chosen.values()], [item["id"] for item in items], verdict_dir, "items"
    )
    index = NearDupIndex()
    # The reserved materials are written first, and every later one is checked against them and the kept ones before it.
    if set_name != "reserved":
        for row in read_jsonl(WORK / MATERIAL_STAGES["reserved"] / "kept.jsonl"):
            index.add(row["shader"])
    earlier_stages = {"training": ("pilot",), "topup": ("pilot", "training")}.get(set_name, ())
    for earlier in earlier_stages:
        for row in read_jsonl(WORK / MATERIAL_STAGES[earlier] / "rows.jsonl"):
            index.add(extract_port(row["prompt"][-1]["content"]))
    kept, dropped = [], Counter()
    for item in sorted(items, key=lambda item: item["id"]):
        verdict, shader, attempt = chosen[item["id"]]
        keep, why = material_keep(verdict, shader, index)
        if not keep:
            dropped[why] += 1
            continue
        index.add(shader)
        kept.append((item, shader, attempt))
    if set_name == "reserved":
        rows = [{"id": item["id"], "shader": shader, "attempt": attempt} for item, shader, attempt in kept]
        write_jsonl(directory / "kept.jsonl", rows)
    else:
        rows = [
            create_row(
                f"brief-mat-{item['id']}",
                "create_material",
                create_messages(item["brief"], "material"),
                shader,
                item_id=item["id"],
                seed=item["request_seed"],
                target_source="teacher",
                teacher_model=KIMI_OPENROUTER_MODEL if set_name == "topup" else KIMI_MODEL,
                attempt=attempt,
                dataset_source="create-material",
                teacher_addendum=MATERIAL_ADDENDUM,
            )
            for item, shader, attempt in kept
        ]
        write_jsonl(directory / "rows.jsonl", rows)
    counts = {
        "items": len(items),
        "kept": len(kept),
        "keep_rate": round(len(kept) / len(items), 4) if items else 0.0,
        "dropped": dict(dropped),
    }
    if set_name == "pilot":
        counts["continues"] = pilot_continues(len(kept), len(items))
    record_block("rows_b", {set_name: counts})
    print(json.dumps(counts))
    return 1 if counts.get("continues") is False else 0


def _mat_shaders(args: argparse.Namespace) -> int:
    return _material_items(args.set) if args.phase == "items" else _material_rows(args.set)


def is_shadertoy_port(post: dict) -> bool:
    """True when a Shadertoy marker is in the post's title, description, tags or code: such a post is likely a port
    whose origin licence is unknown."""
    text = "\n".join([post["title"], post["description"], *post["tags"], post["code"]])
    return bool(_SHADERTOY_MARKERS.search(text))


def is_godot4(post: dict) -> bool:
    """True when the post's site version tags are unset or name some Godot 4 version."""
    return not post["godot_version"] or any(_GODOT4_VERSION.fullmatch(tag) for tag in post["godot_version"])


def overlapped_eval_request(post: dict, requests: Sequence[str]) -> str | None:
    """The first of `requests` the spec's word check finds in the post, or None. The title is a theme-sized text, so
    it is compared both ways; a description holds the request's content words or it does not."""
    return next(
        (
            request
            for request in requests
            if themes_overlap(post["title"], request) or request_overlaps_theme(post["description"], request)
        ),
        None,
    )


def _g_slug(url: str, number: int, taken: set[str]) -> str:
    last = unquote(urlparse(url).path.rstrip("/").rsplit("/", 1)[-1])
    base = re.sub(r"[^a-z0-9]+", "-", last.lower()).strip("-") or f"post{number}"
    slug, suffix = base, 1
    while slug in taken:
        suffix += 1
        slug = f"{base}-{suffix}"
    return slug


def select_g_items(
    posts: Sequence[dict], eval_sources: Sequence[str], eval_requests: Sequence[str]
) -> tuple[list[dict], dict]:
    """(rows G's items, the count each guard dropped). The guards run in this order and a post counts under the first
    that drops it: a Shadertoy marker, a Godot 3 version, a near-duplicate of an eval port, a word overlap with an eval
    request. Item ids are g-<slug of the post's url>, seeds count up from G_SEED_BASE."""
    counts = {"posts": len(posts), "shadertoy": 0, "not_godot4": 0, "near_duplicate": 0, "eval_overlap": 0}
    alive = [post for post in posts if not is_shadertoy_port(post)]
    counts["shadertoy"] = len(posts) - len(alive)
    after_version = [post for post in alive if is_godot4(post)]
    counts["not_godot4"] = len(alive) - len(after_version)
    stubs = [{"id": number, "source": post["code"]} for number, post in enumerate(after_version)]
    _, report = drop_near_duplicates(stubs, list(eval_sources))
    near = set(report["dropped_ids"])
    after_near = [post for number, post in enumerate(after_version) if number not in near]
    counts["near_duplicate"] = len(after_version) - len(after_near)
    kept = [post for post in after_near if overlapped_eval_request(post, eval_requests) is None]
    counts["eval_overlap"] = len(after_near) - len(kept)
    counts["kept"] = len(kept)
    items, taken = [], set()
    for number, post in enumerate(kept):
        slug = _g_slug(post["url"], number, taken)
        taken.add(slug)
        kind = _G_KIND_OF_SHADER_TYPE[post["shader_type"]]
        code = post["code"].strip() + "\n"
        items.append(
            {
                "id": f"g-{slug}",
                "kind": kind,
                "task": "create",
                "seed": G_SEED_BASE + number,
                "uses_mouse": kind == "fullscreen" and declares_imouse(code),
                "theme": post["title"],
                "code": code,
                "title": post["title"],
                "description": post["description"],
                "author": post["author"],
                "author_url": post["author_url"],
                "url": post["url"],
                "license": post["license"],
                "license_text": post["license_text"],
            }
        )
    return items, counts


def eval_port_sources(eval_root: Path, evalsets_dir: Path) -> list[str]:
    """Every Godot-side port of a porting eval item, each once: the fenced ports in the model and converter-then-model
    attempt files under `eval_root`, and the converter's port of every item in the eval sets and the fresh sets."""
    sources: dict[str, None] = {}
    for system in ("model", "converter_then_model"):
        for path in sorted(eval_root.glob(f"*/*/out/*/{system}/attempt*.jsonl")):
            if not _ATTEMPT_FILE.fullmatch(path.name):
                continue
            for row in read_jsonl(path):
                if row.get("raw") and has_code_block(row["raw"]):
                    sources[extract_port(row["raw"])] = None
    item_paths = [evalsets_dir / f"set{number}.jsonl" for number in range(1, 5)]
    item_paths = [path for path in item_paths if path.exists()]
    item_paths += sorted(eval_root.glob("*/*/out/fresh-s*/items.jsonl"))
    glsl_sources = dict.fromkeys(item["source"] for path in item_paths for item in read_jsonl(path))
    for glsl in glsl_sources:
        try:
            sources[convert(glsl, godot_facts.FRAGCOORD_Y_BELOW_1_IS)] = None
        except ConversionError:
            continue
    return list(sources)


def frozen_mat_requests() -> list[str] | None:
    """create_mat's requests, or None while the set is not frozen."""
    path = evalsets.EVALSETS_DIR / "create_mat.jsonl"
    return [item["request"] for item in read_jsonl(path)] if path.exists() else None


def eval_requests(include_mat: bool = True) -> tuple[list[str], list[str]]:
    """(every Create eval request the word check reads, the shorter list the planner's meaning check compares).

    Both hold create_fs's requests, set 4's themes, the reserved material themes and, with `include_mat`, create_mat's
    requests once it is frozen; the word check list adds the reserved themes' own requests. g-meaning's `requests`
    phase passes `include_mat=False` because its replies were answered against the list without create_mat, and a
    resumed run reuses replies by id.
    """
    directory = evalsets.EVALSETS_DIR
    saved = load_themes(MATERIAL_THEMES_PATH)
    reserved = [saved["themes"][index] for index in saved["reserved"]]
    names = [
        *(item["request"] for item in read_jsonl(directory / "create_fs.jsonl")),
        *json.loads((directory / "set4_themes.json").read_text()),
        *(entry["theme"] for entry in reserved),
    ]
    mat = (frozen_mat_requests() or []) if include_mat else []
    reserved_requests = [request for entry in reserved for request in entry["requests"]]
    return list(dict.fromkeys([*names, *reserved_requests, *mat])), list(dict.fromkeys([*names, *mat]))


def _g_items(args: argparse.Namespace) -> int:
    requests, _ = eval_requests()
    sources = eval_port_sources(EVAL_RUNS_DIR, evalsets.EVALSETS_DIR)
    items, counts = select_g_items(read_jsonl(GODOTSHADERS_POSTS), sources, requests)
    counts |= {"eval_ports": len(sources), "by_kind": dict(Counter(item["kind"] for item in items))}
    directory = WORK / "g-items"
    write_jsonl(directory / "items.jsonl", items)
    write_jsonl(
        directory / "check.rows.jsonl",
        [{"id": item["id"], "raw": fenced(item["code"]), "error": None} for item in items],
    )
    record_block("rows_g", {"items": counts})
    print(json.dumps(counts))
    return 0


def _g_brief_requests(items: list[dict], verdicts: list[dict]) -> tuple[list[Request], dict]:
    """(one request per valid item with its three frames, counts). A material item is briefed from the frozen
    material prompt, a full-screen item from the full-screen one."""
    by_id = {verdict["item_id"]: verdict for verdict in verdicts}
    valid = [item for item in items if by_id[item["id"]]["valid"]]
    requests = []
    for item in valid:
        times = list(create_spec_for(item["seed"], item["uses_mouse"]).times)
        # An item that uses the mouse renders its times at two mouse positions; the brief shows the first position.
        paths = by_id[item["id"]]["frames"][: len(times)]
        missing = [path for path in paths if not (PROJECT_DIR / path).is_file()]
        if missing:
            raise ValueError(
                f"{item['id']} has {len(missing)} frames missing, such as {missing[0]}; sync results/ first"
            )
        build = brief_from_material_messages if item["kind"] == "material" else brief_from_shader_messages
        requests.append(Request(item["id"], build(item["theme"], item["code"], paths, times), item["seed"]))
    failures = Counter(by_id[item["id"]]["failure"] for item in items if not by_id[item["id"]]["valid"])
    counts = {
        "items": len(items),
        "valid": len(valid),
        "invalid": dict(failures),
        "requests": len(requests),
        "by_kind": dict(Counter(item["kind"] for item in valid)),
    }
    return requests, counts


def _g_briefs(args: argparse.Namespace) -> int:
    directory = WORK / "g-briefs"
    items = read_jsonl(WORK / "g-items" / "items.jsonl")
    if args.phase == "requests":
        verdicts_path = STAGING / "g-items" / "attempt1.verdicts.jsonl"
        verdicts = read_jsonl(verdicts_path)
        require_covering_verdicts(verdicts, [item["id"] for item in items], verdicts_path, "items")
        requests, counts = _g_brief_requests(items, verdicts)
        write_requests(directory / "requests.jsonl", requests)
        record_block("rows_g", {"box_check": counts})
        print(json.dumps(counts))
        return 0
    codes = {item["id"]: item["code"] for item in items}
    kinds = {item["id"]: item["kind"] for item in items}
    briefs, retries, counts = _collect_stage_briefs(directory, partial(collect_fs_briefs, ports=codes, kinds=kinds))
    record_block("rows_g", {"briefs": counts})
    print(json.dumps(counts))
    if not retries:
        write_jsonl(directory / "briefs.jsonl", [{"id": item_id, "brief": brief} for item_id, brief in briefs.items()])
    return 0


def _g_meaning_text(item: dict, brief: dict) -> str:
    return f"{item['title']}. {item['description'][:G_DESCRIPTION_CHARS]}\n{brief_text(brief)}"


def _same_verdict(answers: dict[str, dict], row_id: str) -> bool | None:
    try:
        return parse_json_reply(answers[row_id]["raw"] or "").get("same")
    except (KeyError, ValueError):
        return None


def _g_meaning(args: argparse.Namespace) -> int:
    directory = WORK / "g-meaning"
    items = {item["id"]: item for item in read_jsonl(WORK / "g-items" / "items.jsonl")}
    briefs = read_jsonl(WORK / "g-briefs" / "briefs.jsonl")
    mat_requests = frozen_mat_requests()
    if args.phase in ("requests", "mat-requests"):
        if args.phase == "requests":
            _, themes = eval_requests(include_mat=False)
            path = directory / "requests.jsonl"
        else:
            if mat_requests is None:
                raise ValueError("create_mat is not frozen; mat-requests compares rows G against its requests")
            themes = mat_requests
            path = directory / "mat.requests.jsonl"
        requests = [
            Request(row["id"], theme_match_messages(_g_meaning_text(items[row["id"]], row["brief"]), themes), 0)
            for row in briefs
        ]
        write_requests(path, requests)
        counts = {"requests": len(requests), "themes": len(themes)}
    else:
        answers = {row["id"]: row for row in read_rows(directory / "replies.jsonl")}
        mat_path = directory / "mat.replies.jsonl"
        if mat_requests is not None and not mat_path.exists():
            raise ValueError(f"create_mat is frozen but {mat_path} is missing; run g-meaning --phase mat-requests")
        mat_answers = {row["id"]: row for row in read_rows(mat_path)} if mat_requests is not None else {}
        survivors, counts = [], {"asked": len(briefs), "same": 0, "unanswered": 0}
        if mat_requests is not None:
            counts |= {"mat_word_overlaps": 0, "mat_same": 0, "mat_unanswered": 0}
        for row in briefs:
            same = _same_verdict(answers, row["id"])
            if same is True:
                counts["same"] += 1
                continue
            if same is None:
                counts["unanswered"] += 1
                continue
            item = items[row["id"]]
            if mat_requests is not None:
                if overlapped_eval_request(item, mat_requests) is not None:
                    counts["mat_word_overlaps"] += 1
                    continue
                mat_same = _same_verdict(mat_answers, row["id"])
                if mat_same is not False:
                    counts["mat_same" if mat_same else "mat_unanswered"] += 1
                    continue
            survivors.append(item | {"brief": row["brief"]})
        counts["survivors"] = len(survivors)
        write_jsonl(WORK / "g-rows" / "check.items.jsonl", survivors)
        write_jsonl(
            WORK / "g-rows" / "check.rows.jsonl",
            [{"id": item["id"], "raw": fenced(item["code"]), "error": None} for item in survivors],
        )
    record_block("rows_g", {"meaning": counts})
    print(json.dumps(counts))
    return 0


def _g_rows(args: argparse.Namespace) -> int:
    directory = WORK / "g-rows"
    candidates = read_jsonl(directory / "check.items.jsonl")
    verdicts_path = STAGING / "g-rows" / "attempt1.verdicts.jsonl"
    verdicts = read_jsonl(verdicts_path)
    require_covering_verdicts(verdicts, [item["id"] for item in candidates], verdicts_path, "candidates")
    valid = {verdict["item_id"] for verdict in verdicts if verdict["valid"]}
    kept = [item for item in candidates if item["id"] in valid]
    rows = [
        create_row(
            f"brief-{item['id']}",
            f"create_{item['kind']}",
            create_messages(item["brief"], item["kind"]),
            item["code"],
            item_id=item["id"],
            seed=item["seed"],
            target_source="godotshaders",
            teacher_model=None,
            attempt=1,
            dataset_source="godotshaders",
        )
        for item in kept
    ]
    write_jsonl(directory / "rows.jsonl", rows)
    # Halo's row schema (ROW_KEYS) has no field for a source's author, so the card and notices read this file.
    write_jsonl(
        GODOTSHADERS_ATTRIBUTION,
        [
            {"id": row["id"], "item_id": item["id"]}
            | {key: item[key] for key in ("author", "author_url", "url", "license", "license_text")}
            for row, item in zip(rows, kept, strict=True)
        ],
    )
    counts = {
        "candidates": len(candidates),
        "kept": len(rows),
        "keep_rate": round(len(rows) / len(candidates), 4) if candidates else 0.0,
        "by_license": dict(Counter(item["license"] for item in kept)),
    }
    record_block("rows_g", {"rows": counts})
    print(json.dumps(counts))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.create_data")
    sub = parser.add_subparsers(dest="command", required=True)
    frames = sub.add_parser("fs-frames", help="box: three reference frames per full-screen item with a passing port")
    frames.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    frames.set_defaults(handler=_fs_frames)
    briefs = sub.add_parser("fs-briefs", help="the planner's brief requests for the ports, then the briefs to score")
    briefs.add_argument("--phase", choices=("requests", "collect"), required=True)
    briefs.set_defaults(handler=_fs_briefs)
    fs_rows = sub.add_parser("fs-rows", help="rows A from the candidates `create score` found valid")
    fs_rows.set_defaults(handler=_fs_rows)
    themes = sub.add_parser(
        "mat-themes", help="one teacher call's request for new material themes, or its reply added"
    )
    themes.add_argument("--phase", choices=("next", "add"), required=True)
    themes.add_argument("--call", type=int, required=True, help="the call's number; its seed")
    themes.set_defaults(handler=_mat_themes)
    split = sub.add_parser("mat-split", help="reserve themes for the edit eval; the rest are for training")
    split.set_defaults(handler=_mat_split)
    mat_briefs = sub.add_parser("mat-briefs", help="the planner's briefs for every material request")
    mat_briefs.add_argument("--phase", choices=("requests", "collect"), required=True)
    mat_briefs.set_defaults(handler=_mat_briefs)
    shaders = sub.add_parser("mat-shaders", help="teacher material items, then their kept rows, for one request set")
    shaders.add_argument("--set", choices=list(MATERIAL_STAGES), required=True)
    shaders.add_argument("--phase", choices=("items", "rows"), required=True)
    shaders.set_defaults(handler=_mat_shaders)
    g_items = sub.add_parser(
        "g-items", help="rows G: the godotshaders.com posts that pass the guards, and their box check"
    )
    g_items.set_defaults(handler=_g_items)
    g_briefs = sub.add_parser(
        "g-briefs", help="rows G: the planner's brief requests for the items that rendered, then the briefs"
    )
    g_briefs.add_argument("--phase", choices=("requests", "collect"), required=True)
    g_briefs.set_defaults(handler=_g_briefs)
    g_meaning = sub.add_parser(
        "g-meaning", help="rows G: the planner's meaning check against the eval themes, then the survivors"
    )
    g_meaning.add_argument("--phase", choices=("requests", "mat-requests", "collect"), required=True)
    g_meaning.set_defaults(handler=_g_meaning)
    g_rows = sub.add_parser(
        "g-rows", help="rows G: the rows of the candidates `create score` found valid, and their attribution"
    )
    g_rows.set_defaults(handler=_g_rows)
    pilot = sub.add_parser(
        "edit-pilot", help="edit pilot: both teachers on the same full-screen starts, then the winner's rows"
    )
    pilot.add_argument("--phase", choices=("requests", "collect", "rows"), required=True)
    pilot.set_defaults(handler=_edit_pilot)
    edits = sub.add_parser("edits", help="rows C: one batch of edit requests, its replies collected, its kept rows")
    edits.add_argument("--phase", choices=("requests", "collect", "rows"), required=True)
    edits.add_argument("--batch", type=int, help="requests: the number of unused starts to ask about")
    edits.set_defaults(handler=_edits)
    rows = sub.add_parser("rows", help="SFT-D's training file: the base rows plus every stage's rows")
    rows.add_argument("--base", type=Path, required=True, help="SFT-C's finalized train rows")
    rows.add_argument("--out", type=Path, required=True)
    rows.add_argument("--also", type=Path, action="append", default=[], help="a late set's row file; repeatable")
    rows.set_defaults(handler=_rows)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
