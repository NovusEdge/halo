"""Create eval sets and their runs: item builders, the freezes of create_fs, create_mat, create_edit and
create_critique, run summaries, the critique round, paired comparisons and the SFT-D gate record, and their CLI.

Each command phase reads and writes fixed stage files and prints one JSON line. A freeze `write` phase adds nothing to
evalsets.FROZEN_FILES: the run task edits the tuple first, then calls it, in one commit.

A run's stage is `eval/<set>/<system>` (the critique round's is `eval/critique/<system>`): replies, items and judge
files under EVAL_ROOT on the laptop, verdicts, their `.host.json` sidecars and frames under EVAL_STAGING on the box.
"""

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from postluminal import PROJECT_DIR, evalsets, judge
from postluminal.batch import paired_bootstrap, require_covering_verdicts, wilson_interval
from postluminal.create import (
    MATERIAL_THEMES_PATH,
    STAGING,
    WORK,
    collect_briefs,
    content_words,
    create_summary,
    host_sidecar_path,
    request_overlaps_theme,
)
from postluminal.llm import Request, read_requests, read_rows, write_requests
from postluminal.loop import ATTEMPTS, ItemRun
from postluminal.prompts import (
    EDIT_KINDS,
    create_prompt_sha256,
    critic_messages,
    eval_change_request_messages,
    eval_material_requests_messages,
    extract_port,
    parse_change_request,
    parse_json_list,
    parse_json_reply,
    planner_messages,
    theme_match_messages,
    theme_pair_messages,
    theme_pair_prompt_sha256,
)
from postluminal.records import read_jsonl, write_jsonl
from postluminal.render_spec import create_spec_for
from postluminal.sft_data import fenced

FS_SEED_BASE = 500_000
MAT_SEED_BASE = 510_000
EDIT_SEED_BASE = 520_000
CRITIQUE_FS = 25
CRITIQUE_MAT = 15
MAT_ITEMS = 60
MAT_WRITER_CALLS = 6
EDIT_FS_STARTS = 60
EDIT_MAT_STARTS = 40
MAT_STARTS_PER_THEME = 2
SFT_B2_SET4_DIR = PROJECT_DIR / "work" / "eval" / "sftb2-1" / "sft-b2-set4" / "out" / "set4" / "model"
CHANGE_REQUEST_RETRY_TEMPLATE = (
    "Your change request did not pass the check: {error}\nReply with only the corrected JSON object."
)
SYSTEMS = ("base", "winner", "sftd")
SETS = ("create_fs", "create_mat", "create_edit")
CRITIQUE_STAGE = "critique"
EVAL_ROOT = WORK / "eval"
EVAL_STAGING = STAGING / "eval"
RUNS_DIR = PROJECT_DIR / "runs"
CONTROL_DIR = WORK / "control"
CODER_DECODING = {"temperature": 0, "max_tokens": 4096, "seed": 0, "attempts": ATTEMPTS}
NOT_MEASURED = "not measured"
JUDGE_KIND_OF_SET = {"create_fs": "fullscreen", "create_mat": "material", "create_edit": "edit"}
CONTROL_SIZES = {"fullscreen": 100, "material": 50, "edit": 50}
# Stage glob (relative to WORK) and item file of each control row source. The items carry `theme` (`edit_kind` for
# edits), and each stage's verdicts and frames sit under STAGING/<stage>/. Edits come in one stage per batch plus the
# pilot's two arms, which score the same starts: an item id found in several stages is drawn once.
CONTROL_SOURCES = {
    "fullscreen": (("fs-briefs", "check.items.jsonl"),),
    "material": (("mat-pilot", "items.jsonl"), ("mat-shaders", "items.jsonl")),
    "edit": (("edits/b*", "items.jsonl"), ("edit-pilot/*", "items.jsonl")),
}
# Gate thresholds of spec 8.3, in points except the count slack.
GATE_SET4_LOWER_BOUND_MIN = -2.0
GATE_FRESH_DIFFERENCE_MIN = -1.0
GATE_SET3_COUNT_SLACK = 1


class FreezeError(ValueError):
    """A freeze cannot go on: the message names what is missing or refused."""


def brief_requests(entries: Sequence[tuple[str, str, str]]) -> list[Request]:
    """One planner request per (id, request text, kind), seed 0."""
    return [Request(row_id, planner_messages(text, kind), 0) for row_id, text, kind in entries]


def _create_items(
    id_format: str, kind: str, requests: Sequence[str], briefs: dict[str, dict], brief_model: str, seed_base: int
) -> list[dict]:
    items = []
    for index, request in enumerate(requests):
        item_id = id_format.format(index)
        brief = briefs[item_id]
        items.append(
            {
                "id": item_id,
                "kind": kind,
                "task": "create",
                "request": request,
                "brief": brief,
                "brief_model": brief_model,
                "seed": seed_base + index,
                "uses_mouse": kind == "fullscreen" and brief["interaction"] != "none",
            }
        )
    return items


def fs_items(themes: Sequence[str], briefs: dict[str, dict], brief_model: str) -> list[dict]:
    return _create_items("cfs-{:03d}", "fullscreen", themes, briefs, brief_model, FS_SEED_BASE)


def mat_items(requests: Sequence[str], briefs: dict[str, dict], brief_model: str) -> list[dict]:
    return _create_items("cmat-{:02d}", "material", requests, briefs, brief_model, MAT_SEED_BASE)


def edit_items(
    starts: Sequence[dict], change_requests: Sequence[str], edit_kinds: Sequence[str], request_model: str
) -> list[dict]:
    return [
        {
            "id": f"cedit-{index:03d}",
            "kind": start["kind"],
            "task": "edit",
            "seed": EDIT_SEED_BASE + index,
            "uses_mouse": start["uses_mouse"],
            "start_id": start["start_id"],
            "start_shader": start["start_shader"],
            "start_source": start["start_source"],
            "change_request": change_request,
            "edit_kind": edit_kind,
            "request_model": request_model,
        }
        for index, (start, change_request, edit_kind) in enumerate(
            zip(starts, change_requests, edit_kinds, strict=True)
        )
    ]


def critique_ids(fs: Sequence[dict], mat: Sequence[dict], seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    return sorted(rng.sample([item["id"] for item in fs], CRITIQUE_FS)) + sorted(
        rng.sample([item["id"] for item in mat], CRITIQUE_MAT)
    )


def _frozen_text(name: str, content: list) -> str:
    if name.endswith(".jsonl"):
        return "".join(json.dumps(row) + "\n" for row in content)
    return json.dumps(content, indent=2) + "\n"


def freeze(files: dict[str, list], provenance: dict[str, str]) -> dict:
    """Writes each file under evalsets.EVALSETS_DIR and records it in the manifest.

    Raises ValueError for a name outside evalsets.FROZEN_FILES and FreezeError for a file that exists with other
    content: unfreezing a set is a docket decision, not a rerun.
    """
    outside = [name for name in files if name not in evalsets.FROZEN_FILES]
    if outside:
        raise ValueError(f"not in evalsets.FROZEN_FILES: {', '.join(outside)}; add it there before the write phase")
    directory = evalsets.EVALSETS_DIR
    texts = {name: _frozen_text(name, content) for name, content in files.items()}
    for name, text in texts.items():
        if (directory / name).exists() and (directory / name).read_text() != text:
            raise FreezeError(f"{name} exists with other content; it is frozen")
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (directory / name).write_text(text)
    return evalsets.write_manifest(directory, provenance)


def _the_one(values: Iterable, what: str):
    """The one distinct value of `values`; raises FreezeError when there are none or several."""
    found = {json.dumps(value, sort_keys=True): value for value in values}
    if len(found) != 1:
        raise FreezeError(f"{what} has {len(found)} distinct values, expected one: {sorted(found)}")
    return next(iter(found.values()))


def collect_stage_briefs(directory: Path, prefix: str, kind: str) -> tuple[dict[str, dict], dict]:
    """The parsed briefs of a stage: `<prefix>requests.jsonl` answered in `<prefix>replies.jsonl`.

    Unusable replies go to `<prefix>retry.requests.jsonl`, answered in `<prefix>retry.replies.jsonl`. Raises
    FreezeError when an id has no usable brief after its retry.
    """
    requests = read_requests(directory / f"{prefix}requests.jsonl")
    kinds = {request.row_id: kind for request in requests}
    briefs, retries, counts = collect_briefs(requests, read_rows(directory / f"{prefix}replies.jsonl"), kinds)
    retry_replies = directory / f"{prefix}retry.replies.jsonl"
    if retry_replies.exists():
        retried, unusable, _ = collect_briefs(retries, read_rows(retry_replies), kinds)
        if unusable:
            raise FreezeError(f"no usable brief after the retry: {', '.join(r.row_id for r in unusable)}")
        briefs |= retried
        retries = []
    else:
        write_requests(directory / f"{prefix}retry.requests.jsonl", retries)
    return briefs, {"requests": len(requests), **counts, "retry_requests": len(retries)}


def _complete_briefs(directory: Path, prefix: str, kind: str) -> tuple[dict[str, dict], str]:
    """(briefs, the planner model that wrote them), once every request has one."""
    briefs, _ = collect_stage_briefs(directory, prefix, kind)
    requests = read_requests(directory / f"{prefix}requests.jsonl")
    missing = [request.row_id for request in requests if request.row_id not in briefs]
    if missing:
        raise FreezeError(f"no brief yet for: {', '.join(missing)}")
    rows = read_rows(directory / f"{prefix}replies.jsonl")
    retry_replies = directory / f"{prefix}retry.replies.jsonl"
    if retry_replies.exists():
        rows += read_rows(retry_replies)
    return briefs, _the_one((row["model"] for row in rows if row["id"] in briefs), "the briefs' models")


def _provenance_note(args: argparse.Namespace, text: str) -> str:
    return f"{text}; {args.note}" if args.note else text


def _set4_themes() -> list[str]:
    return json.loads((evalsets.EVALSETS_DIR / "set4_themes.json").read_text())


def _freeze_fs_requests(args: argparse.Namespace) -> dict:
    entries = [(f"cfs-{i:03d}", theme, "fullscreen") for i, theme in enumerate(_set4_themes())]
    write_requests(WORK / "eval-fs" / "requests.jsonl", brief_requests(entries))
    return {"requests": len(entries)}


def _freeze_fs_collect(args: argparse.Namespace) -> dict:
    return collect_stage_briefs(WORK / "eval-fs", "", "fullscreen")[1]


def _freeze_fs_write(args: argparse.Namespace) -> dict:
    briefs, model = _complete_briefs(WORK / "eval-fs", "", "fullscreen")
    themes = _set4_themes()
    note = f"set 4's {len(themes)} themes in file order as requests; briefs by {model} under the frozen Create prompts"
    manifest = freeze(
        {"create_fs.jsonl": fs_items(themes, briefs, model)}, {"create_fs.jsonl": _provenance_note(args, note)}
    )
    return {"frozen": manifest["files"]["create_fs.jsonl"]}


def _material_themes() -> list[str]:
    return [entry["theme"] for entry in json.loads(MATERIAL_THEMES_PATH.read_text())["themes"]]


def _freeze_mat_requests(args: argparse.Namespace) -> dict:
    path = WORK / "eval-mat" / "writer.requests.jsonl"
    calls = MAT_WRITER_CALLS if args.more is None else (len(read_requests(path)) if path.exists() else 0) + args.more
    messages = eval_material_requests_messages(_material_themes())
    write_requests(path, [Request(f"wr-{call}", messages, call) for call in range(calls)])
    return {"calls": calls}


def _freeze_mat_collect(args: argparse.Namespace) -> dict:
    directory = WORK / "eval-mat"
    themes = _material_themes()
    counts = {"candidates": 0, "word_overlaps": 0, "repeats": 0, "unusable_replies": 0}
    candidates: list[dict] = []
    seen: set[str] = set()
    for row in sorted(read_rows(directory / "writer.replies.jsonl"), key=lambda row: int(row["id"].split("-")[1])):
        try:
            asked = parse_json_list(row["raw"] or "")
        except ValueError:
            counts["unusable_replies"] += 1
            continue
        for request in asked:
            if not isinstance(request, str) or not request.strip():
                counts["unusable_replies"] += 1
                continue
            if request.lower() in seen:
                counts["repeats"] += 1
            elif any(request_overlaps_theme(request, theme) for theme in themes):
                counts["word_overlaps"] += 1
            else:
                candidates.append({"id": f"mc-{len(candidates):03d}", "request": request})
            seen.add(request.lower())
    counts["candidates"] = len(candidates)
    write_jsonl(directory / "candidates.jsonl", candidates)
    write_requests(
        directory / "meaning.requests.jsonl",
        [Request(c["id"], theme_match_messages(c["request"], themes), 0) for c in candidates],
    )
    return counts


def _freeze_mat_meaning(args: argparse.Namespace) -> dict:
    directory = WORK / "eval-mat"
    listed = {theme.strip().lower(): theme for theme in _material_themes()}
    answers = {row["id"]: row for row in read_rows(directory / "meaning.replies.jsonl")}
    pair_answers = {row["id"]: row for row in read_rows(directory / "pairwise.replies.jsonl")}
    counts = dict.fromkeys(
        ("listwise_same", "unanswered", "theme_not_listed", "pairwise_asked", "pairwise_same", "pairwise_unanswered"),
        0,
    )
    kept: list[dict] = []
    pair_requests: list[Request] = []
    for candidate in read_jsonl(directory / "candidates.jsonl"):
        listwise = _reply_object(answers, candidate["id"])
        if listwise.get("same") is False:
            kept.append(candidate)
            continue
        if listwise.get("same") is not True:
            counts["unanswered"] += 1
            continue
        counts["listwise_same"] += 1
        theme = listed.get(str(listwise.get("theme")).strip().lower())
        if theme is None:
            counts["theme_not_listed"] += 1
            continue
        counts["pairwise_asked"] += 1
        pair_requests.append(Request(candidate["id"], theme_pair_messages(candidate["request"], theme), 0))
        pairwise = _reply_object(pair_answers, candidate["id"]).get("same")
        if pairwise is False:
            kept.append({**candidate, "matched_theme": theme})
        elif pairwise is True:
            counts["pairwise_same"] += 1
        else:
            counts["pairwise_unanswered"] += 1
    write_requests(directory / "pairwise.requests.jsonl", pair_requests)
    survivors, counts["rule1_dropped"], counts["rule2_dropped"] = _apply_word_rules(kept)
    write_jsonl(directory / "survivors.jsonl", survivors)
    counts["survivors"] = len(survivors)
    (directory / "meaning.counts.json").write_text(json.dumps(counts))
    return counts


# Normalized with content_words, so "seamless" is stored as "seamles" and matches the text's own stripping.
_MOTION_WORDS = content_words(
    "shifting drifting breathing rippling migrating wandering flowing undulating pulsing rolling living reactive "
    "looping creeping swaying glowing growing spreading roiling"
)
_GENERIC_WORDS = content_words(
    "generate make create build design produce craft code render simulate animate form construct procedural seamless "
    "loop texture surface mesh pattern animation visualization showing motion and"
)


def core_words(text: str) -> frozenset[str]:
    return content_words(text) - _MOTION_WORDS - _GENERIC_WORDS


def _apply_word_rules(kept: list[dict]) -> tuple[list[dict], int, int]:
    """Rule 1 drops a pairwise rescue sharing a core word with its matched theme; rule 2 drops a request sharing two
    core words with an earlier survivor. Returns (survivors, rule1_dropped, rule2_dropped)."""
    survivors: list[dict] = []
    rule1_dropped = rule2_dropped = 0
    for candidate in kept:
        words = core_words(candidate["request"])
        if "matched_theme" in candidate and words & core_words(candidate["matched_theme"]):
            rule1_dropped += 1
        elif any(len(words & core_words(earlier["request"])) >= 2 for earlier in survivors):
            rule2_dropped += 1
        else:
            survivors.append(candidate)
    return survivors, rule1_dropped, rule2_dropped


def _reply_object(answers: dict[str, dict], row_id: str) -> dict:
    try:
        reply = parse_json_reply(answers[row_id]["raw"] or "")
    except (KeyError, ValueError):
        return {}
    return reply if isinstance(reply, dict) else {}


def _mat_survivors() -> list[dict]:
    survivors = read_jsonl(WORK / "eval-mat" / "survivors.jsonl")
    if len(survivors) < MAT_ITEMS:
        raise FreezeError(
            f"{len(survivors)} survivors, need {MAT_ITEMS}: add writer calls with `requests --more N`, then collect "
            "and meaning for them"
        )
    slots = survivors[:MAT_ITEMS]
    for replacement in _mat_replacements():
        slot = int(replacement["id"].removeprefix("cmat-"))
        if slots[slot]["id"] != replacement["was"]:
            raise FreezeError(f"{replacement['id']} holds {slots[slot]['id']}, not {replacement['was']}")
        candidate = next((s for s in survivors if s["id"] == replacement["candidate"]), None)
        if candidate is None:
            raise FreezeError(f"{replacement['candidate']} is not a survivor")
        if any(s["id"] == candidate["id"] for s in slots):
            raise FreezeError(f"{candidate['id']} already sits in the first {MAT_ITEMS} survivors")
        slots[slot] = candidate
    return slots


def _mat_replacements() -> list[dict]:
    """The recorded in-place swaps: [{"id": "cmat-42", "was": "mc-333", "candidate": "mc-510", "reason": ...}]."""
    path = WORK / "eval-mat" / "replacements.json"
    return json.loads(path.read_text()) if path.exists() else []


def _mat_brief_ids() -> list[str]:
    """Brief request id per slot. A replaced slot's id carries its candidate: `llm run` resumes by id, and the
    replies file still holds the answer to the slot's first request."""
    swapped = {r["id"]: f"{r['id']}~{r['candidate']}" for r in _mat_replacements()}
    return [swapped.get(f"cmat-{i:02d}", f"cmat-{i:02d}") for i in range(MAT_ITEMS)]


def _freeze_mat_briefs(args: argparse.Namespace) -> dict:
    entries = [
        (brief_id, s["request"], "material") for brief_id, s in zip(_mat_brief_ids(), _mat_survivors(), strict=True)
    ]
    write_requests(WORK / "eval-mat" / "briefs.requests.jsonl", brief_requests(entries))
    return {"requests": len(entries)}


def _freeze_mat_briefs_collect(args: argparse.Namespace) -> dict:
    return collect_stage_briefs(WORK / "eval-mat", "briefs.", "material")[1]


def _freeze_mat_write(args: argparse.Namespace) -> dict:
    all_briefs, model = _complete_briefs(WORK / "eval-mat", "briefs.", "material")
    stale = [brief_id for brief_id in _mat_brief_ids() if brief_id not in all_briefs]
    if stale:
        raise FreezeError(f"briefs.requests.jsonl predates replacements.json; rerun the briefs phase: {stale}")
    briefs = {f"cmat-{i:02d}": all_briefs[brief_id] for i, brief_id in enumerate(_mat_brief_ids())}
    mat = mat_items([s["request"] for s in _mat_survivors()], briefs, model)
    critique = critique_ids(read_jsonl(evalsets.EVALSETS_DIR / "create_fs.jsonl"), mat)
    counts = json.loads((WORK / "eval-mat" / "meaning.counts.json").read_text())
    note = (
        f"{len(mat)} requests word- and meaning-checked against the {len(_material_themes())} training themes: "
        f"{len(read_jsonl(WORK / 'eval-mat' / 'candidates.jsonl'))} candidates after the word check; the listwise "
        f"meaning check judged {counts['listwise_same']} the same as a training theme; a pairwise recheck "
        f"(THEME_PAIR_TEMPLATE sha {theme_pair_prompt_sha256()[:8]}) kept {counts['pairwise_asked'] - counts['pairwise_same'] - counts['pairwise_unanswered']} of them; "
        f"word rule 1 dropped {counts['rule1_dropped']} pairwise rescues sharing a core word with their theme and "
        f"rule 2 dropped {counts['rule2_dropped']} requests sharing two core words with an earlier one; "
        f"briefs by {model}"
    )
    for r in _mat_replacements():
        note += f"; {r['id']} replaced {r['was']} with {r['candidate']}: {r['reason']}"
    manifest = freeze(
        {"create_mat.jsonl": mat, "create_critique.json": critique},
        {
            "create_mat.jsonl": _provenance_note(args, note),
            "create_critique.json": f"{CRITIQUE_FS} create_fs and {CRITIQUE_MAT} create_mat ids, seed 0",
        },
    )
    return {"frozen": manifest["files"]["create_mat.jsonl"]}


def _passing_set4_ports() -> dict[str, tuple[str, str]]:
    """Set 4 id -> (port, source): the converter's port when it passed, else SFT-B2's first-attempt passing port."""
    converter = STAGING / "eval-edit"
    ports = {}
    converter_rows = {row["id"]: row for row in read_jsonl(converter / "converter.jsonl")}
    for verdict in read_jsonl(converter / "converter.verdicts.jsonl"):
        if verdict["passed"]:
            ports[verdict["item_id"]] = (converter_rows[verdict["item_id"]]["raw"], "converter")
    replies = {row["id"]: row for row in read_jsonl(SFT_B2_SET4_DIR / "attempt1.jsonl")}
    for run in read_jsonl(SFT_B2_SET4_DIR / "runs.jsonl"):
        if run["item_id"] not in ports and run["verdicts"][0]["passed"]:
            ports[run["item_id"]] = (replies[run["item_id"]]["raw"], "sftb2-set4")
    return ports


def _start(start_id: str, kind: str, theme: str, shader: str, source: str, uses_mouse: bool) -> dict:
    return {
        "start_id": start_id,
        "kind": kind,
        "theme": theme,
        "start_shader": extract_port(shader),
        "start_source": source,
        "uses_mouse": uses_mouse,
    }


def _fullscreen_start_groups() -> list[list[dict]]:
    """Candidate starts per set 4 theme, themes in a seeded order, items in file order."""
    themes = _set4_themes()
    ports = _passing_set4_ports()
    by_theme: dict[str, list[dict]] = {theme: [] for theme in themes}
    for item in read_jsonl(evalsets.EVALSETS_DIR / "set4.jsonl"):
        if item["id"] in ports:
            port, source = ports[item["id"]]
            by_theme[item["theme"]].append(
                _start(item["id"], "fullscreen", item["theme"], port, source, item["uses_mouse"])
            )
    return [by_theme[theme] for theme in random.Random(0).sample(themes, len(themes))]


def _material_start_groups() -> list[list[dict]]:
    """Candidate starts per reserved theme in the themes file's reserved order, requests in id order."""
    themes_file = json.loads(MATERIAL_THEMES_PATH.read_text())
    by_index: dict[int, list[dict]] = defaultdict(list)
    for row in sorted(read_jsonl(WORK / "mat-reserved" / "kept.jsonl"), key=lambda row: row["id"]):
        index = int(row["id"].split("-")[1])
        theme = themes_file["themes"][index]["theme"]
        by_index[index].append(_start(row["id"], "material", theme, row["shader"], "teacher-reserved", False))
    return [by_index[index] for index in themes_file["reserved"]]


def take_starts(groups: Sequence[Sequence[dict]], count: int, per_group: int, *, refill: bool) -> list[dict]:
    """The first `per_group` starts of each group in order; with `refill`, the rest of each group follow, so a short
    group is made up from later ones. Raises FreezeError when fewer than `count` exist."""
    picked = [start for group in groups for start in group[:per_group]]
    if refill:
        picked += [start for group in groups for start in group[per_group:]]
    if len(picked) < count:
        raise FreezeError(f"{len(picked)} usable starts, need {count}")
    return picked[:count]


def _select_starts(rejected: set[str]) -> list[dict]:
    def usable(groups: list[list[dict]]) -> list[list[dict]]:
        return [[start for start in group if start["start_id"] not in rejected] for group in groups]

    fullscreen = take_starts(usable(_fullscreen_start_groups()), EDIT_FS_STARTS, 1, refill=False)
    material = take_starts(usable(_material_start_groups()), EDIT_MAT_STARTS, MAT_STARTS_PER_THEME, refill=True)
    return [start | {"seed": EDIT_SEED_BASE + index} for index, start in enumerate(fullscreen + material)]


def _read_json_set(path: Path) -> set[str]:
    return set(json.loads(path.read_text())) if path.exists() else set()


def _freeze_edit_starts(args: argparse.Namespace) -> dict:
    directory = WORK / "eval-edit"
    state_path, rejected_path = directory / "starts.jsonl", directory / "rejected.json"
    before = {start["start_id"]: start for start in read_jsonl(state_path)} if state_path.exists() else {}
    verdicts = read_jsonl(args.verdicts) if args.verdicts else []
    valid = {verdict["item_id"] for verdict in verdicts if verdict["valid"]}
    rejected = _read_json_set(rejected_path) | {verdict["item_id"] for verdict in verdicts if not verdict["valid"]}
    starts = _select_starts(rejected)
    for start in starts:
        earlier = before.get(start["start_id"])
        # A verdict covers the seed its item carried when it was scored.
        start["rendered"] = (
            bool(earlier) and earlier["seed"] == start["seed"] and (earlier["rendered"] or start["start_id"] in valid)
        )
    write_jsonl(state_path, starts)
    rejected_path.write_text(json.dumps(sorted(rejected)) + "\n")
    write_jsonl(
        directory / "items.jsonl",
        [
            {key: start[key] for key in ("kind", "seed", "uses_mouse", "start_shader")}
            | {"id": start["start_id"], "task": "edit", "change_request": ""}
            for start in starts
        ],
    )
    write_jsonl(
        directory / "attempt1.jsonl",
        [{"id": start["start_id"], "raw": fenced(start["start_shader"]), "error": None} for start in starts],
    )
    return {
        "starts": len(starts),
        "unrendered": sum(not start["rendered"] for start in starts),
        "rejected": len(rejected),
        "sources": dict(Counter(start["start_source"] for start in starts)),
    }


def _rendered_starts() -> list[dict]:
    starts = read_jsonl(WORK / "eval-edit" / "starts.jsonl")
    unrendered = [start["start_id"] for start in starts if not start["rendered"]]
    if unrendered:
        raise FreezeError(
            f"starts not rendered yet: {', '.join(unrendered)}; score items.jsonl, then run starts again"
        )
    return starts


def _freeze_edit_requests(args: argparse.Namespace) -> dict:
    directory = WORK / "eval-edit"
    if args.retry:
        return _write_change_request_retries(directory)
    rng = random.Random(0)
    requests = []
    for index, start in enumerate(_rendered_starts()):
        edit_kind = rng.choice(list(EDIT_KINDS))
        messages = eval_change_request_messages(start["start_shader"], start["theme"], edit_kind)
        requests.append(Request(f"cedit-{index:03d}", messages, index, {"edit_kind": edit_kind}))
    write_requests(directory / "requests.jsonl", requests)
    return {"requests": len(requests)}


def _read_change_requests(
    requests: Sequence[Request], replies: Sequence[dict]
) -> tuple[dict[str, str], dict[str, str]]:
    """(change request by id, error by id) for the requests' replies."""
    by_id = {row["id"]: row for row in replies}
    parsed, errors = {}, {}
    for request in requests:
        try:
            raw = (by_id.get(request.row_id) or {}).get("raw")
            if not raw:
                raise ValueError("no reply")
            value = parse_json_reply(raw).get("change_request")
            if not isinstance(value, str):
                raise ValueError('the reply has no "change_request" string')
            parsed[request.row_id] = parse_change_request(value)
        except ValueError as error:
            errors[request.row_id] = str(error)
    return parsed, errors


def _write_change_request_retries(directory: Path) -> dict:
    requests = read_requests(directory / "requests.jsonl")
    replies = read_rows(directory / "replies.jsonl")
    _, errors = _read_change_requests(requests, replies)
    raw = {row["id"]: row.get("raw") for row in replies}
    retries = []
    for request in requests:
        if request.row_id not in errors:
            continue
        retry_turn = CHANGE_REQUEST_RETRY_TEMPLATE.format(error=errors[request.row_id])
        messages = request.messages
        if raw.get(request.row_id):
            messages = [
                *messages,
                {"role": "assistant", "content": raw[request.row_id]},
                {"role": "user", "content": retry_turn},
            ]
        retries.append(Request(request.row_id, messages, request.seed, request.meta))
    write_requests(directory / "retry.requests.jsonl", retries)
    return {"requests": len(requests), "retry_requests": len(retries)}


def _freeze_edit_write(args: argparse.Namespace) -> dict:
    directory = WORK / "eval-edit"
    starts = _rendered_starts()
    requests = read_requests(directory / "requests.jsonl")
    replies = read_rows(directory / "replies.jsonl")
    change_requests, errors = _read_change_requests(requests, replies)
    if errors:
        retry_path, retry_replies_path = directory / "retry.requests.jsonl", directory / "retry.replies.jsonl"
        retry_requests = [r for r in read_requests(retry_path) if r.row_id in errors] if retry_path.exists() else []
        retry_replies = read_rows(retry_replies_path)
        retried, _ = _read_change_requests(retry_requests, retry_replies)
        unresolved = sorted(errors.keys() - retried.keys())
        if unresolved:
            raise FreezeError(f"no usable change request after the retry: {', '.join(unresolved)}")
        change_requests |= retried
        replies = replies + retry_replies
    model = _the_one((row["model"] for row in replies if row["id"] in change_requests), "the change requests' models")
    items = edit_items(
        starts,
        [change_requests[request.row_id] for request in requests],
        [request.meta["edit_kind"] for request in requests],
        model,
    )
    sources = dict(Counter(start["start_source"] for start in starts))
    note = f"{len(items)} edits; starts by source {sources}; change requests by {model}, edit kinds seeded (seed 0)"
    manifest = freeze({"create_edit.jsonl": items}, {"create_edit.jsonl": _provenance_note(args, note)})
    return {"frozen": manifest["files"]["create_edit.jsonl"], "sources": sources}


class RetryPending(ValueError):
    """Judge replies that did not parse wait for their retry replies."""

    def __init__(self, retry_path: Path, count: int):
        super().__init__(f"{count} judge replies did not parse; answer {retry_path}, then collect again")
        self.count = count


def _read_record(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _write_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")


def _stage_dirs(set_name: str, system: str) -> tuple[Path, Path]:
    """(laptop directory, box directory) of one run's stage."""
    return EVAL_ROOT / set_name / system, EVAL_STAGING / set_name / system


def _attempt_count(staging: Path) -> int:
    count = 0
    while (staging / f"attempt{count + 1}.verdicts.jsonl").exists():
        count += 1
    if not count:
        raise FileNotFoundError(f"{staging / 'attempt1.verdicts.jsonl'} is missing; score the run's first attempt")
    return count


def _frozen_sha256(set_name: str) -> str:
    name = f"{set_name}.jsonl"
    manifest = json.loads((evalsets.EVALSETS_DIR / evalsets.MANIFEST).read_text())
    if name not in manifest["files"]:
        raise FreezeError(f"{name} is not frozen")
    if name in evalsets.manifest_mismatches(evalsets.EVALSETS_DIR):
        raise FreezeError(f"{name} changed since it was frozen")
    return manifest["files"][name]["sha256"]


def eval_items(set_name: str) -> list[dict]:
    """The frozen items of `set_name` as `create score` reads them. Raises FreezeError for a set that is not frozen or
    differs from its manifest entry."""
    _frozen_sha256(set_name)
    return read_jsonl(evalsets.EVALSETS_DIR / f"{set_name}.jsonl")


def conditions(set_name: str, system: str) -> dict:
    """What a run was made under. `set_sha256` and `prompt_sha256` are the hashes `items` recorded when the run began;
    the coder's temperature comes from its reply rows, the harness version from the verdicts, and the renderer, Mesa
    and Godot from the sidecars `create score` wrote. Raises FreezeError when one run holds two values of any of them.
    """
    directory, staging = _stage_dirs(set_name, system)
    frozen = json.loads((directory / "frozen.json").read_text())
    attempts = range(1, _attempt_count(staging) + 1)
    verdict_paths = [staging / f"attempt{k}.verdicts.jsonl" for k in attempts]
    hosts = [json.loads(host_sidecar_path(path).read_text()) for path in verdict_paths]
    temperatures = (row["temperature"] for k in attempts for row in read_rows(directory / f"attempt{k}.jsonl"))
    harness_versions = (v["harness_version"] for path in verdict_paths for v in read_jsonl(path))
    return {
        "set_sha256": frozen["set_sha256"],
        "prompt_sha256": frozen["prompt_sha256"],
        "coder": CODER_DECODING | {"temperature": _the_one(temperatures, "the coder temperatures")},
        "create_harness_version": _the_one(harness_versions, "the verdicts' harness versions"),
        "mesa": _the_one((host["mesa_version"] for host in hosts), "the Mesa builds"),
        "godot": _the_one((host["godot_version"] for host in hosts), "the Godot versions"),
        "renderer": _the_one((host["gl_renderer"] for host in hosts), "the GL renderers"),
    }


def load_runs(set_name: str, system: str) -> tuple[list[dict], dict[str, ItemRun]]:
    """The stage's items and each item's replies and verdicts over its attempts. Raises ValueError when attempt 1 has no
    verdict for some item."""
    directory, staging = _stage_dirs(set_name, system)
    items = read_jsonl(directory / "items.jsonl")
    runs = {item["id"]: ItemRun(item["id"], []) for item in items}
    for attempt in range(1, _attempt_count(staging) + 1):
        path = staging / f"attempt{attempt}.verdicts.jsonl"
        verdicts = read_jsonl(path)
        if attempt == 1:
            require_covering_verdicts(verdicts, list(runs), path, "items")
        replies = {row["id"]: row for row in read_rows(directory / f"attempt{attempt}.jsonl")}
        for verdict in verdicts:
            run = runs[verdict["item_id"]]
            run.rows.append(replies.get(run.item_id, {"id": run.item_id, "raw": None}))
            run.verdicts.append(verdict)
    return items, runs


def _step_frames(item: dict, frames: list[str]) -> tuple[list[str], list[float]]:
    """The frames at the item's times for the judge; an item that uses the mouse renders every position and the judge
    sees the first."""
    times = list(create_spec_for(item["seed"], item.get("uses_mouse", False)).times)
    return frames[: len(times)], times


def _before_frame_paths(staging: Path, item_id: str, count: int) -> list[str]:
    return [os.path.relpath(staging / "frames" / item_id / f"start_{k}.png", PROJECT_DIR) for k in range(count)]


def judge_requests(set_name: str, system: str) -> list[Request]:
    """One judge request per item whose last attempt is a valid render, in item order. `create_edit` items go to the
    edit judge with their before and after frames; every other stage is judged against the item's brief."""
    _, staging = _stage_dirs(set_name, system)
    items, runs = load_runs(set_name, system)
    requests = []
    for item in items:
        last = runs[item["id"]].verdicts[-1]
        if not last["valid"]:
            continue
        after, times = _step_frames(item, last["frames"])
        if set_name == "create_edit":
            before = _before_frame_paths(staging, item["id"], len(times))
            requests.append(judge.judge_edit_request(item["id"], item["change_request"], before, after, times))
        else:
            requests.append(judge.judge_request(item["id"], item["brief"], after, times))
    return requests


def _judge_verdicts(requests_path: Path, replies_path: Path, edit: bool) -> dict[str, dict | None]:
    """The verdicts of the requests in `requests_path`, answered in `replies_path`. A reply that does not parse is asked
    again through `<requests>.retry.jsonl`, answered in `<replies>.retry.jsonl`; RetryPending until that file exists."""
    requests = read_requests(requests_path)
    retry_replies_path = replies_path.with_suffix(".retry.jsonl")
    retry_replies = read_rows(retry_replies_path) if retry_replies_path.exists() else None
    retry_path = requests_path.with_suffix(".retry.jsonl")
    verdicts = judge.collect(requests, read_rows(replies_path), retry_replies, edit, retry_path)
    if len(verdicts) < len(requests):
        raise RetryPending(retry_path, len(requests) - len(verdicts))
    return verdicts


def judge_scores(set_name: str, system: str) -> dict[str, tuple[int, int] | None]:
    """Each item's judge (pass, score): (0, 0) without a valid last render, None for a judge error."""
    directory, _ = _stage_dirs(set_name, system)
    items, runs = load_runs(set_name, system)
    edit = set_name == "create_edit"
    verdicts = _judge_verdicts(directory / "judge.requests.jsonl", directory / "judge.jsonl", edit)
    valid = {item_id for item_id, run in runs.items() if run.verdicts[-1]["valid"]}
    return judge.item_scores([item["id"] for item in items], valid, verdicts, edit)


def _judge_metrics(scores: dict[str, tuple[int, int] | None] | None) -> dict:
    """The judge entries of a summary; judge errors are left out of both rates, and `scores` None is a kind whose
    control failed."""
    if scores is None:
        return {"judge_pass": NOT_MEASURED, "judge_score": NOT_MEASURED, "judge_errors": None}
    scored = [score for score in scores.values() if score is not None]
    if not scored:
        raise ValueError("every judge reply was an error")
    passes = sum(passed for passed, _ in scored)
    return {
        "judge_pass": {
            "rate": round(passes / len(scored), 4),
            "ci95": list(wilson_interval(passes, len(scored))),
            "n": len(scored),
        },
        "judge_score": round(sum(score for _, score in scored) / len(scored), 4),
        "judge_errors": len(scores) - len(scored),
    }


def _run_rows(runs: dict[str, ItemRun], scores: dict[str, tuple[int, int] | None] | None) -> list[dict]:
    rows = []
    for run in runs.values():
        row = {
            "item_id": run.item_id,
            "passed_at": run.passed_at,
            "completion_tokens": run.completion_tokens,
            "verdicts": run.verdicts,
        }
        if scores is not None:
            score = scores[run.item_id]
            row["judge"] = None if score is None else {"pass": score[0], "score": score[1]}
        rows.append(row)
    return rows


def summarize(set_name: str, system: str, control: dict[str, dict]) -> dict:
    """The run's summary: `create_summary`, the judge's pass rate (Wilson interval) and mean score when the set's kind
    passed its control (`control` is the standing run's verdict per judge kind), and its conditions. Writes it under
    `set_name` in runs/create_eval_<system>.json and one summary per item in the stage's runs.jsonl."""
    directory, _ = _stage_dirs(set_name, system)
    items, runs = load_runs(set_name, system)
    measured = JUDGE_KIND_OF_SET[set_name] in judge.reported_kinds(control)
    scores = judge_scores(set_name, system) if measured else None
    block = {
        "set": set_name,
        "system": system,
        "served_model": _the_one(
            (row["model"] for run in runs.values() for row in run.rows if "model" in row), "models"
        ),
        "conditions": conditions(set_name, system),
        "create_summary": create_summary(runs, items),
    } | _judge_metrics(scores)
    write_jsonl(directory / "runs.jsonl", _run_rows(runs, scores))
    path = RUNS_DIR / f"create_eval_{system}.json"
    _write_record(path, _read_record(path) | {set_name: block})
    return block


HARNESS_METRICS: dict[str, Callable[[ItemRun], bool]] = {
    "compile_at_1": lambda run: run.verdicts[0]["compiled"],
    "valid": lambda run: run.passed_at is not None,
}
EDIT_METRICS: dict[str, Callable[[ItemRun], bool]] = {"edit_ok": lambda run: run.verdicts[-1]["edit_ok"]}


def _paired_judge(set_name: str, a: str, b: str, control: dict[str, dict]) -> dict:
    if JUDGE_KIND_OF_SET[set_name] not in judge.reported_kinds(control):
        return {"judge_pass": NOT_MEASURED, "judge_score": NOT_MEASURED}
    scores_a, scores_b = judge_scores(set_name, a), judge_scores(set_name, b)
    ids, passes_a, passes_b, points_a, points_b = judge.paired(scores_a, scores_b)
    return {
        "judge_pass": paired_bootstrap(passes_a, passes_b),
        "judge_score": paired_bootstrap(points_a, points_b),
        "judge_errors_left_out": len(scores_a) - len(ids),
    }


def compare(set_name: str, a: str, b: str, control: dict[str, dict]) -> dict:
    """Paired bootstrap over the set's items of every metric, each difference being b minus a, written to
    runs/compare_create_<set>_<a>_vs_<b>.json. The judge metrics are paired over items without a judge error on either
    side, and are not measured for a kind whose control failed. Raises ValueError naming the first condition in which
    the two runs differ, or when they ran different items."""
    conditions_a, conditions_b = conditions(set_name, a), conditions(set_name, b)
    for key, value in conditions_a.items():
        if conditions_b[key] != value:
            raise ValueError(f"{key} differs: {a}: {value}; {b}: {conditions_b[key]}")
    items, runs_a = load_runs(set_name, a)
    _, runs_b = load_runs(set_name, b)
    ids = [item["id"] for item in items]
    if set(runs_b) != set(ids):
        raise ValueError(f"{a} and {b} ran different items of {set_name}")
    report = {"set": set_name, "a": a, "b": b, "difference": f"{b} minus {a}", "conditions": conditions_a}
    for name, value in (HARNESS_METRICS | (EDIT_METRICS if set_name == "create_edit" else {})).items():
        report[name] = paired_bootstrap([int(value(runs_a[i])) for i in ids], [int(value(runs_b[i])) for i in ids])
    report |= _paired_judge(set_name, a, b, control)
    _write_record(RUNS_DIR / f"compare_create_{set_name}_{a}_vs_{b}.json", report)
    return report


def _critique_sources(system: str) -> list[tuple[dict, ItemRun]]:
    """The 40 frozen critique ids' items and runs, in the frozen order."""
    by_id = {}
    for set_name in ("create_fs", "create_mat"):
        items, runs = load_runs(set_name, system)
        by_id |= {item["id"]: (item, runs[item["id"]]) for item in items}
    ids = json.loads((evalsets.EVALSETS_DIR / "create_critique.json").read_text())
    return [by_id[item_id] for item_id in ids]


def _critic_requests(sources: Sequence[tuple[dict, ItemRun]]) -> list[Request]:
    """One request per item whose last attempt compiled, showing that attempt's frames; an item that never compiled
    has none."""
    requests = []
    for item, run in sources:
        last = run.verdicts[-1]
        if last["compiled"]:
            frames, times = _step_frames(item, last["frames"])
            requests.append(Request(item["id"], critic_messages(item["brief"], frames, times), 0))
    return requests


def critique_requests(system: str) -> list[Request]:
    return _critic_requests(_critique_sources(system))


def critique_items(system: str, replies: Sequence[dict]) -> list[dict]:
    """Edit items for the critique round, one per critique request whose reply gave a usable change request: the step's
    final shader is the start. An item without one is left out and keeps its before as its after in `critique_gain`."""
    sources = _critique_sources(system)
    change_requests, _ = _read_change_requests(_critic_requests(sources), replies)
    return [
        {
            "id": item["id"],
            "kind": item["kind"],
            "task": "edit",
            "seed": item["seed"],
            "uses_mouse": item["uses_mouse"],
            "brief": item["brief"],
            "start_shader": extract_port(run.rows[-1]["raw"]),
            "change_request": change_requests[item["id"]],
        }
        for item, run in sources
        if item["id"] in change_requests
    ]


def critique_gain(system: str, control: dict[str, dict]) -> dict:
    """Per critique item the judge's score and pass after the critique round minus before, over the items of the kinds
    whose control passed and without a judge error. An item with no critiqued shader has its before as its after."""
    reported = judge.reported_kinds(control)
    before: dict[str, tuple[int, int] | None] = {}
    for set_name in ("create_fs", "create_mat"):
        if JUDGE_KIND_OF_SET[set_name] in reported:
            before |= judge_scores(set_name, system)
    ids = [item["id"] for item, _ in _critique_sources(system) if item["id"] in before]
    critiqued = judge_scores(CRITIQUE_STAGE, system)
    asked = {item_id: before[item_id] for item_id in ids}
    answered = {item_id: critiqued.get(item_id, before[item_id]) for item_id in ids}
    paired_ids, passes_before, passes_after, scores_before, scores_after = judge.paired(asked, answered)
    rows = [
        {
            "id": item_id,
            "critiqued": item_id in critiqued,
            "score_before": score_before,
            "score_after": score_after,
            "score_gain": score_after - score_before,
            "pass_before": pass_before,
            "pass_after": pass_after,
            "pass_gain": pass_after - pass_before,
        }
        for item_id, pass_before, pass_after, score_before, score_after in zip(
            paired_ids, passes_before, passes_after, scores_before, scores_after, strict=True
        )
    ]
    return {
        "n": len(rows),
        "critiqued": sum(row["critiqued"] for row in rows),
        "judge_errors": len(ids) - len(rows),
        "score": paired_bootstrap(scores_before, scores_after),
        "pass": paired_bootstrap(passes_before, passes_after),
        "items": rows,
    }


def _control_pool(kind: str) -> list[dict]:
    """Rows of the kind's source stages whose last verdict is valid (and, for edits, `edit_ok`), each with the frames
    the judge sees."""
    pool: dict[str, dict] = {}
    for pattern, items_file in CONTROL_SOURCES[kind]:
        for items_path in sorted(WORK.glob(f"{pattern}/{items_file}")):
            staging = STAGING / items_path.parent.relative_to(WORK)
            last_verdict: dict[str, dict] = {}
            for path in sorted(staging.glob("attempt*.verdicts.jsonl")):
                last_verdict |= {verdict["item_id"]: verdict for verdict in read_jsonl(path)}
            for item in read_jsonl(items_path):
                verdict = last_verdict.get(item["id"])
                if verdict and verdict["valid"] and (kind != "edit" or verdict["edit_ok"]) and item["id"] not in pool:
                    after, times = _step_frames(item, verdict["frames"])
                    before = _before_frame_paths(staging, item["id"], len(times))
                    pool[item["id"]] = item | {"after": after, "before": before, "times": times}
    return list(pool.values())


def _draw_control(kind: str) -> list[dict]:
    pool = sorted(_control_pool(kind), key=lambda item: item["id"])
    if len(pool) < CONTROL_SIZES[kind]:
        raise FreezeError(f"{len(pool)} usable {kind} rows for the control, need {CONTROL_SIZES[kind]}")
    return random.Random(0).sample(pool, CONTROL_SIZES[kind])


def control_requests(control: str) -> list[Request]:
    """Own and shuffled requests of the brief control (`control` "brief": full-screen and material rows, shuffled
    against another row's brief of the same kind and another theme) or the edit control ("edit": shuffled against
    another row's change request of another edit kind). Ids are `<own|shuffled>:<kind>:<item id>`."""
    edit = control == "edit"
    drawn = _draw_control("edit") if edit else _draw_control("fullscreen") + _draw_control("material")
    other = judge.derangement(drawn, within=None, differ="edit_kind") if edit else judge.derangement(drawn)
    by_id = {item["id"]: item for item in drawn}
    requests = []
    for item in drawn:
        for role, asked in (("own", item), ("shuffled", by_id[other[item["id"]]])):
            request_id = f"{role}:{'edit' if edit else item['kind']}:{item['id']}"
            if edit:
                request = judge.judge_edit_request(
                    request_id, asked["change_request"], item["before"], item["after"], item["times"]
                )
            else:
                request = judge.judge_request(request_id, asked["brief"], item["after"], item["times"])
            requests.append(request)
    return requests


def control_result(requests_path: Path, replies_path: Path, edit: bool) -> dict[str, dict]:
    """`judge.control_verdict` per kind with its row count and judge errors. A judge error counts against the judge: not
    a pass on an own request, a pass on a shuffled one."""
    own, shuffled, errors = defaultdict(list), defaultdict(list), Counter()
    for request_id, verdict in _judge_verdicts(requests_path, replies_path, edit).items():
        role, kind, _ = request_id.split(":", 2)
        errors[kind] += verdict is None
        passed = role == "shuffled" if verdict is None else all(verdict[flag] for flag in judge.VERDICT_BOOLS[edit])
        (own if role == "own" else shuffled)[kind].append(passed)
    return {
        kind: judge.control_verdict(own[kind], shuffled[kind]) | {"n": len(own[kind]), "judge_errors": errors[kind]}
        for kind in own
    }


def standing_control(record: dict) -> dict[str, dict]:
    """The verdict per judge kind of the run that stands in runs/judge_control.json; an edit control not run yet has not
    passed."""
    return record[record["standing"]] | {"edit": record.get("edit", {"passed": False})}


def gate(porting: dict, create_compare: dict, control: dict[str, dict]) -> dict:
    """Spec 8.3's five conditions with each value and verdict. `porting` is runs/sftd_porting.json, in points:
    `set4_ci95_low_points` (lower bound of SFT-D minus winner, first attempt), `fresh_diff_points` (pooled over the
    fresh sets), `set3_sftd_passes`, `set3_winner_passes` and `general_check_passed`. `create_compare` is `compare`'s
    report for create_fs with winner as a and sftd as b, whose differences are fractions. Raises ValueError for any
    other comparison."""
    if (create_compare["set"], create_compare["a"], create_compare["b"]) != ("create_fs", "winner", "sftd"):
        raise ValueError("the gate reads the create_fs comparison with winner as a and sftd as b")
    judge_pass = create_compare["judge_pass"]
    has_judge_metric = judge_pass != NOT_MEASURED and control["fullscreen"]["passed"]
    lower_bound = judge_pass["ci95"][0] if has_judge_metric else None
    sftd_passes, winner_passes = porting["set3_sftd_passes"], porting["set3_winner_passes"]
    rows = [
        (
            1,
            "set 4, first attempt: lower bound of sftd minus winner",
            porting["set4_ci95_low_points"],
            "points",
            f">= {GATE_SET4_LOWER_BOUND_MIN}",
            porting["set4_ci95_low_points"] >= GATE_SET4_LOWER_BOUND_MIN,
        ),
        (
            2,
            "fresh, first attempt, pooled: sftd minus winner",
            porting["fresh_diff_points"],
            "points",
            f">= {GATE_FRESH_DIFFERENCE_MIN}",
            porting["fresh_diff_points"] >= GATE_FRESH_DIFFERENCE_MIN,
        ),
        (
            3,
            "set 3 in budget: passes of sftd and winner",
            {"sftd": sftd_passes, "winner": winner_passes},
            "passes",
            f"sftd >= winner - {GATE_SET3_COUNT_SLACK}",
            sftd_passes >= winner_passes - GATE_SET3_COUNT_SLACK,
        ),
        (4, "general check", porting["general_check_passed"], "verdict", "passes", porting["general_check_passed"]),
        (
            5,
            "create_fs judge_pass: lower bound of sftd minus winner",
            None if lower_bound is None else round(lower_bound * 100, 4),
            "points",
            "> 0, and the full-screen brief control passed",
            lower_bound is not None and lower_bound > 0,
        ),
    ]
    verdicts = [dict(zip(("id", "name", "value", "unit", "threshold", "passed"), row, strict=True)) for row in rows]
    return {"conditions": verdicts, "all_pass": all(verdict["passed"] for verdict in verdicts)}


def _load_control() -> dict[str, dict]:
    return standing_control(json.loads((RUNS_DIR / "judge_control.json").read_text()))


def _items(args: argparse.Namespace) -> dict:
    directory, _ = _stage_dirs(args.set, args.system)
    items = eval_items(args.set)
    frozen = {"set_sha256": _frozen_sha256(args.set), "prompt_sha256": create_prompt_sha256()}
    frozen_path = directory / "frozen.json"
    if frozen_path.exists() and json.loads(frozen_path.read_text()) != frozen:
        raise FreezeError(f"{frozen_path} records other hashes; this run began under another set or other prompts")
    write_jsonl(directory / "items.jsonl", items)
    frozen_path.write_text(json.dumps(frozen) + "\n")
    return {"items": len(items)}


def _collect_judge(requests_path: Path, replies_path: Path, edit: bool) -> dict:
    try:
        verdicts = _judge_verdicts(requests_path, replies_path, edit)
    except RetryPending as pending:
        return {"retry_requests": pending.count}
    return {"verdicts": len(verdicts), "judge_errors": sum(verdict is None for verdict in verdicts.values())}


def _judge(args: argparse.Namespace) -> dict:
    directory, _ = _stage_dirs(args.set, args.system)
    requests_path = directory / "judge.requests.jsonl"
    if args.phase == "requests":
        requests = judge_requests(args.set, args.system)
        write_requests(requests_path, requests)
        return {"requests": len(requests)}
    return _collect_judge(requests_path, directory / "judge.jsonl", args.set == "create_edit")


def _control(args: argparse.Namespace) -> dict:
    prefix = "edit" if args.kind == "edit" else f"brief{'_on' if args.thinking else ''}"
    requests_path, replies_path = CONTROL_DIR / f"{prefix}.requests.jsonl", CONTROL_DIR / f"{prefix}.replies.jsonl"
    if args.phase == "requests":
        requests = control_requests(args.kind)
        write_requests(requests_path, requests)
        return {"requests": len(requests)}
    try:
        result = control_result(requests_path, replies_path, args.kind == "edit")
    except RetryPending as pending:
        return {"retry_requests": pending.count}
    path = RUNS_DIR / "judge_control.json"
    record = _read_record(path) | (
        {"edit": result["edit"]} if args.kind == "edit" else {args.thinking or "off": result}
    )
    if "off" in record:
        record["standing"] = judge.standing_run(record["off"], record.get("on"))
    _write_record(path, record)
    return result


def _critique(args: argparse.Namespace) -> dict:
    directory, _ = _stage_dirs(CRITIQUE_STAGE, args.system)
    if args.phase == "requests":
        requests = critique_requests(args.system)
        write_requests(directory / "critic.requests.jsonl", requests)
        return {"requests": len(requests)}
    if args.phase == "items":
        items = critique_items(args.system, read_rows(directory / "critic.jsonl"))
        write_jsonl(directory / "items.jsonl", items)
        return {"items": len(items)}
    if args.phase == "judge":
        requests = judge_requests(CRITIQUE_STAGE, args.system)
        write_requests(directory / "judge.requests.jsonl", requests)
        return {"requests": len(requests)}
    collected = _collect_judge(directory / "judge.requests.jsonl", directory / "judge.jsonl", False)
    if "retry_requests" in collected:
        return collected
    gain = critique_gain(args.system, _load_control())
    path = RUNS_DIR / f"create_eval_{args.system}.json"
    _write_record(path, _read_record(path) | {CRITIQUE_STAGE: gain})
    return gain


def _summarize(args: argparse.Namespace) -> dict:
    return summarize(args.set, args.system, _load_control())


def _compare(args: argparse.Namespace) -> dict:
    return compare(args.set, args.a, args.b, _load_control())


def _gate(args: argparse.Namespace) -> dict:
    porting = json.loads((RUNS_DIR / "sftd_porting.json").read_text())
    create_compare = json.loads((RUNS_DIR / "compare_create_create_fs_winner_vs_sftd.json").read_text())
    report = gate(porting, create_compare, _load_control())
    _write_record(RUNS_DIR / "gate_sftd.json", report)
    return report


FREEZE_PHASES: dict[str, dict[str, Callable[[argparse.Namespace], dict]]] = {
    "freeze-fs": {"requests": _freeze_fs_requests, "collect": _freeze_fs_collect, "write": _freeze_fs_write},
    "freeze-mat": {
        "requests": _freeze_mat_requests,
        "collect": _freeze_mat_collect,
        "meaning": _freeze_mat_meaning,
        "briefs": _freeze_mat_briefs,
        "briefs-collect": _freeze_mat_briefs_collect,
        "write": _freeze_mat_write,
    },
    "freeze-edit": {"starts": _freeze_edit_starts, "requests": _freeze_edit_requests, "write": _freeze_edit_write},
}


def _freeze(args: argparse.Namespace) -> dict:
    return FREEZE_PHASES[args.command][args.phase](args)


def _add_run_arguments(parser: argparse.ArgumentParser, *, set_name: bool = True, system: bool = True) -> None:
    if set_name:
        parser.add_argument("--set", choices=SETS, required=True)
    if system:
        parser.add_argument("--system", choices=SYSTEMS, required=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.create_eval")
    sub = parser.add_subparsers(dest="command", required=True)
    for command, phases in FREEZE_PHASES.items():
        freezing = sub.add_parser(command, help=f"build and freeze the {command.removeprefix('freeze-')} eval set")
        freezing.add_argument("--phase", choices=list(phases), required=True)
        freezing.add_argument("--note", default="", help="appended to the manifest provenance (write phases)")
        if command == "freeze-mat":
            freezing.add_argument("--more", type=int, help="requests: add N eval-writer calls after the earlier ones")
        if command == "freeze-edit":
            freezing.add_argument("--verdicts", type=Path, help="starts: `create score` verdicts of items.jsonl")
            freezing.add_argument("--retry", action="store_true", help="requests: re-ask the unusable change requests")
        freezing.set_defaults(handler=_freeze)
    items = sub.add_parser(
        "items", help="write a run's items.jsonl and record the set and prompt hashes it begins under"
    )
    _add_run_arguments(items)
    items.set_defaults(handler=_items)
    judging = sub.add_parser("judge", help="judge requests for a run's valid renders, then collect the replies")
    _add_run_arguments(judging)
    judging.add_argument("--phase", choices=("requests", "collect"), required=True)
    judging.set_defaults(handler=_judge)
    controlling = sub.add_parser("control", help="the judge's brief or edit control")
    controlling.add_argument("--kind", choices=("brief", "edit"), required=True)
    controlling.add_argument("--phase", choices=("requests", "collect"), required=True)
    controlling.add_argument("--thinking", choices=("on",), help="brief control only: the thinking-on run")
    controlling.set_defaults(handler=_control)
    critiquing = sub.add_parser("critique", help="the critique round: critic requests, edit items, judge, gain")
    _add_run_arguments(critiquing, set_name=False)
    critiquing.add_argument("--phase", choices=("requests", "items", "judge", "collect"), required=True)
    critiquing.set_defaults(handler=_critique)
    summarizing = sub.add_parser("summarize", help="a run's summary into runs/create_eval_<system>.json")
    _add_run_arguments(summarizing)
    summarizing.set_defaults(handler=_summarize)
    comparing = sub.add_parser("compare", help="paired comparison of two runs, differences b minus a")
    comparing.add_argument("--set", choices=SETS, required=True)
    comparing.add_argument("--a", choices=SYSTEMS, required=True)
    comparing.add_argument("--b", choices=SYSTEMS, required=True)
    comparing.set_defaults(handler=_compare)
    sub.add_parser("gate", help="spec 8.3's five conditions into runs/gate_sftd.json").set_defaults(handler=_gate)
    args = parser.parse_args(argv)
    print(json.dumps(args.handler(args)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
