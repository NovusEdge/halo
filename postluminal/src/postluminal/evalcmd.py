"""The eval command (spec 8): one served model on fresh generator items and the frozen transfer sets, rendered and
compared on this host, as single attempts, the three-attempt loop and the converter followed by model repairs; the
continuation of a finished run's model system to ten attempts (`extend`); and the paired comparison of two runs. It
runs in the public Halo image beside Halo's vLLM image and needs no key.
Module CLI: `python3 -m postluminal.evalcmd {run,extend,compare}`.
"""

import argparse
import json
import os
import re
import shlex
import sys
import tempfile
import urllib.request
from collections.abc import Callable, Collection
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

from postluminal import HARNESS_VERSION, PROJECT_DIR, godot_facts, reference
from postluminal.batch import paired_bootstrap, renderer_names
from postluminal.cli import convert_rows
from postluminal.evalsets import EVALSETS_DIR, MANIFEST, manifest_mismatches
from postluminal.gen.filter import generate_items
from postluminal.llm import Endpoint, chat, endpoint, read_rows
from postluminal.loop import (
    ATTEMPTS,
    COMPILE_ATTEMPTS,
    Generate,
    ItemRun,
    Score,
    endpoint_generator,
    first_compiled_attempt,
    loop_summary,
    renderer_scorer,
    run_rounds,
)
from postluminal.prompts import PROMPT_STYLES, first_messages
from postluminal.records import read_jsonl, write_jsonl
from postluminal.refcache import RefCache
from postluminal.reference import UnsupportedHost

CONFIGS_DIR = PROJECT_DIR / "configs"
FRESH_SEED_BASE = 1000
FRESH_COUNT = 600
TRANSFER_SETS = ("set2", "set3")
SYSTEMS = ("model", "converter_then_model")
# Plan 1 measured byte-identical frames across CPUs on this Mesa build only.
MEASURED_MESA = "25.2.8-0ubuntu0.24.04.5"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
# The window the numbers were measured at. Not every item fits it: a source of about 4,000 tokens or more leaves no
# room for a port of its own length in --max-tokens, and a later attempt adds the last reply to the prompt. The
# summary lists, per set, the items whose last attempt ended on the token cap or on the window (`overflow`).
MIN_MODEL_LEN = 16384
# What a run on a renderer other than Mesa llvmpipe needs; eval/inside.sh sets it.
RENDERER_FIX = (
    "run it through `sh postluminal/eval/inside.sh postluminal.evalcmd run ...` (or eval/run.sh), which sets "
    "__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json __GLX_VENDOR_LIBRARY_NAME=mesa "
    "LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless"
)
# Run settings that change what a score means; `compare` refuses runs that differ in any of them.
BUDGET_FILE = "budget.json"
COMPARED_SETTINGS = (
    "prompt",
    "temperature",
    "attempts",
    "compile_attempts",
    "extension_max_model_len",
    "harness_version",
    "max_tokens",
    "extra_body",
)
EXTENSION_SETTINGS = ("compile_attempts", "extension_max_model_len")
CANARY_SOURCE = "void mainImage(out vec4 fragColor, in vec2 fragCoord) {\n    fragColor = vec4(fragCoord / iResolution.xy, 0.0, 1.0);\n}\n"
REFUSED = 3


class ServerMismatch(Exception):
    """The server or the runs to compare are not set up the way the reported numbers assume."""


class RequestsFailed(Exception):
    """Requests got no usable answer, so the scores would measure the outage and not the model."""


def chosen_name() -> str:
    return (CONFIGS_DIR / "chosen.txt").read_text().strip()


def chosen_variant() -> dict:
    return json.loads((CONFIGS_DIR / chosen_name() / "variant.json").read_text())


def server_command(model: str) -> str:
    """How to serve `model` the way the reported numbers assume, in Halo's public vLLM image."""
    args = (CONFIGS_DIR / chosen_name() / "vllm.args").read_text().split()
    command = ["docker", "run", "--gpus", "all", "--ipc=host", "-p", "8000:8000", "--entrypoint", "vllm", VLLM_IMAGE]
    return shlex.join([*command, "serve", model, *args])


def canary_messages(origin: str) -> list[dict[str, str]]:
    return first_messages(CANARY_SOURCE, "rulebook", origin)


def _get_json(url: str, api_key_env: str | None) -> dict:
    request = urllib.request.Request(url)
    if api_key_env and os.environ.get(api_key_env):
        request.add_header("Authorization", f"Bearer {os.environ[api_key_env]}")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def verify_server(ep: Endpoint, origin: str, expected_prompt_tokens: int | None) -> dict:
    """What the server is, checked against what the numbers assume: it serves `ep.model` with a window of at least
    MIN_MODEL_LEN, and tokenizes the canary prompt to the count measured on the route the variant pins."""
    models = _get_json(f"{ep.base_url}/models", ep.api_key_env)["data"]
    served = next((m for m in models if m["id"] == ep.model), None)
    fix = f"serve it as:\n  {server_command(ep.model)}"
    if served is None:
        raise ServerMismatch(f"the server does not serve {ep.model} (it serves {[m['id'] for m in models]}); {fix}")
    if (served.get("max_model_len") or 0) < MIN_MODEL_LEN:
        raise ServerMismatch(f"max_model_len is {served.get('max_model_len')}, under {MIN_MODEL_LEN}; {fix}")
    root = ep.base_url.removesuffix("/v1")
    try:
        version = _get_json(f"{root}/version", ep.api_key_env).get("version")
    except OSError:
        version = None
    if expected_prompt_tokens is None:
        raise ServerMismatch("variant.json has no canary_prompt_tokens; measure it with `postluminal.evalcmd canary`")
    canary = chat(ep, canary_messages(origin), temperature=0.0, max_tokens=1, seed=0).prompt_tokens
    if canary != expected_prompt_tokens:
        raise ServerMismatch(
            f"the canary prompt is {canary} tokens on this server and {expected_prompt_tokens} on the pinned route, "
            f"so the chat template or tokenizer differs; {fix}"
        )
    return {"vllm_version": version, "max_model_len": served.get("max_model_len"), "canary_prompt_tokens": canary}


def frozen_items(name: str) -> list[dict]:
    changed = manifest_mismatches(EVALSETS_DIR)
    if changed:
        raise ValueError(f"frozen eval files changed since the manifest was written: {', '.join(changed)}")
    known = sorted(
        Path(file).stem
        for file in json.loads((EVALSETS_DIR / MANIFEST).read_text())["files"]
        if file.endswith(".jsonl")
    )
    if name not in known:
        raise ValueError(f"no frozen set named {name!r}; the sets are {', '.join(known)}")
    return read_jsonl(EVALSETS_DIR / f"{name}.jsonl")


def item_file_sets(files: list[tuple[str, Path]], taken: Collection[str]) -> dict[str, list[dict]]:
    """The items of each `--items LABEL=PATH` file by label. Raises ValueError for a label that a frozen set, a fresh
    set or an earlier file already has, and for a missing file."""
    sets: dict[str, list[dict]] = {}
    for label, path in files:
        if label in taken or label in sets or label.startswith("fresh-"):
            raise ValueError(f"set label {label} is taken; --items needs a label no frozen or fresh set has")
        if not path.exists():
            raise ValueError(f"--items {label}={path}: no such file")
        sets[label] = read_jsonl(path)
    return sets


def _label_and_path(text: str) -> tuple[str, Path]:
    label, separator, path = text.partition("=")
    if not (label and separator and path):
        raise argparse.ArgumentTypeError(f"{text!r} is not LABEL=PATH")
    return label, Path(path)


def _first_prompt_tokens(run: ItemRun) -> int | None:
    """The server's count for the first prompt; none when that request got no answer to count."""
    first = run.rows[0] if run.rows else {}
    return None if first.get("error") else first.get("prompt_tokens")


def load_budget() -> dict:
    """The controller's list of frozen items whose converter port is longer than the completion budget."""
    path = EVALSETS_DIR / BUDGET_FILE
    if not path.exists():
        raise ValueError(f"{path} is missing; the converter-vs-model comparison cannot be split by the token budget")
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as failure:
        raise ValueError(f"{path} is unreadable: {failure}") from failure


def budget_note(budget: dict, max_tokens: int) -> dict:
    """Which tokenizer measured the budget, and whether this run's --max-tokens is the budget it was measured at;
    the split is made only then."""
    applies = max_tokens == budget["completion_budget"]
    note = {
        "tokenizer": budget["tokenizer"],
        "tokenizer_revision": budget["tokenizer_revision"],
        "completion_budget": budget["completion_budget"],
        "split_applied": applies,
    }
    if not applies:
        note["reason"] = (
            f"--max-tokens is {max_tokens}, not the {budget['completion_budget']} the over-budget items were "
            "measured against, so each set is reported whole"
        )
    return note


def _runs_rows(runs: dict[str, ItemRun]) -> list[dict]:
    return [
        {
            "item_id": run.item_id,
            "constructs": run.constructs,
            "passed_at": run.passed_at,
            "completion_tokens": run.completion_tokens,
            "first_prompt_tokens": _first_prompt_tokens(run),
            "verdicts": run.verdicts,
        }
        for run in runs.values()
    ]


def refuse_request_failures(runs: dict[str, dict[str, ItemRun]], out: Path) -> None:
    """Raises RequestsFailed when an item's last request got no usable answer (the server stopped, the tunnel dropped).
    Answers already received stay in `out`, and a rerun into it asks only the rest."""
    failed = [
        run
        for system_runs in runs.values()
        for run in system_runs.values()
        if run.verdicts and run.verdicts[-1]["failure"] == "transport"
    ]
    if failed:
        raise RequestsFailed(
            f"{len(failed)} item runs in {out} ended on a request that got no usable answer (the first: "
            f"{failed[0].item_id}: {failed[0].rows[-1].get('error')}); rerun into the same --out to resume"
        )


def evaluate_set(
    items: list[dict],
    out: Path,
    *,
    generator_for,
    score,
    origin: str,
    style: str,
    attempts: int,
    seed: int,
    over_budget: list[str] = (),
) -> dict:
    """The model alone, and the converter's port followed by model repairs, on one item set. With `over_budget` ids
    (items whose converter port does not fit the completion budget) the summary also holds `budget_split`: the same
    two systems on the items that fit, and on the whole set."""
    write_jsonl(out / "items.jsonl", items)
    converter = {row["id"]: row for row in convert_rows(items, origin)}
    common = {"score": score, "style": style, "origin": origin, "attempts": attempts, "seed": seed}
    runs = {
        "model": run_rounds(items, generate=generator_for(out / "model"), **common),
        "converter_then_model": run_rounds(
            items, generate=generator_for(out / "converter_then_model"), first_rows=converter, **common
        ),
    }
    refuse_request_failures(runs, out)
    for system, system_runs in runs.items():
        write_jsonl(out / system / "runs.jsonl", _runs_rows(system_runs))
    converter_failed = {item_id for item_id, run in runs["converter_then_model"].items() if run.passed_at != 1}
    repair = loop_summary(runs["converter_then_model"], attempts)
    over_budget = sorted(set(over_budget) & runs["model"].keys())
    split = None
    if over_budget:
        fits = {
            system: {k: v for k, v in system_runs.items() if k not in over_budget}
            for system, system_runs in runs.items()
        }

        def pair(by_system: dict) -> dict:
            return {system: loop_summary(by_system[system], attempts) for system in SYSTEMS}

        split = {
            "over_budget_ids": over_budget,
            "fits_the_budget": {"n": len(fits["model"]), **pair(fits)},
            "full_set": {"n": len(items), **pair(runs)},
        }
    return {
        **({"budget_split": split} if split else {}),
        "n": len(items),
        "converter": {
            "pass_at_1": repair["pass_at_1"],
            "by_construct": {c: {"n": v["n"], "pass_at_1": v["pass_at_1"]} for c, v in repair["by_construct"].items()},
        },
        "model": loop_summary(runs["model"], attempts),
        "model_on_converter_failures": loop_summary(
            {k: v for k, v in runs["model"].items() if k in converter_failed}, attempts
        ),
        "converter_then_model": repair,
    }


def cpu_record() -> dict:
    """The CPU's vendor and model, and whether it lists avx2 and fma: recorded so a cross-vendor comparison shows."""
    text = reference.CPUINFO.read_text()

    def field(key: str) -> str | None:
        found = re.search(rf"^{key}\s*:(.*)$", text, re.MULTILINE)
        return found.group(1).strip() if found else None

    flags = (field("flags") or "").split()
    return {"vendor_id": field("vendor_id"), "model_name": field("model name")} | {
        flag: flag in flags for flag in reference.REQUIRED_CPU_FLAGS
    }


def environment(renderers: dict[str, str], server: dict) -> dict:
    record_path = Path(os.environ.get("POSTLUMINAL_SETUP_RECORD") or "/tmp/postluminal-setup.json")
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    return record | {
        "mesa_measured_cross_host": MEASURED_MESA,
        "mesa_matches_measured": record.get("mesa") == MEASURED_MESA,
        "renderers": renderers,
        "cpu": cpu_record(),
        "server": server,
    }


def fresh_pooled(sets: dict[str, dict], attempts: int) -> dict | None:
    """The model's pass rates over every fresh set, weighted by set size: the headline number."""
    fresh = [summary["model"] for label, summary in sets.items() if label.startswith("fresh-")]
    n = sum(s["n"] for s in fresh)
    if not n:
        return None
    within = str(attempts)
    return {
        "n": n,
        "pass_at_1": round(sum(s["pass_at_1"] * s["n"] for s in fresh) / n, 4),
        f"pass_within_{attempts}": round(sum(s["pass_within"][within] * s["n"] for s in fresh) / n, 4),
    }


class Serving(NamedTuple):
    """What a command that asks the served model and renders the ports on this host works with."""

    generator_for: Callable[[Path], Generate]
    score: Score
    cache: RefCache
    renderers: dict[str, str]
    server: dict


def open_serving(
    args: argparse.Namespace, *, extra_body: dict, temperature: float, max_tokens: int, work: Path
) -> Serving:
    """Checks the server and this host's renderers and returns the generator and scorer built on them. Raises
    ServerMismatch, whose message is what to print, when either is not set up the way the numbers assume."""
    origin = godot_facts.FRAGCOORD_Y_BELOW_1_IS
    ep = endpoint("vllm", args.model, base_url=args.base_url, extra_body=extra_body)
    if args.api_key_env:
        ep = replace(ep, api_key_env=args.api_key_env)
    server = verify_server(ep, origin, chosen_variant().get("canary_prompt_tokens"))
    try:
        renderers = renderer_names(work, args.timeout)
    except UnsupportedHost as failure:
        raise ServerMismatch(str(failure)) from failure
    except RuntimeError as failure:
        raise ServerMismatch(f"{failure}; {RENDERER_FIX}") from failure
    cache = RefCache(args.cache)

    def generator_for(directory: Path) -> Generate:
        return endpoint_generator(
            ep, directory, temperature=temperature, max_tokens=max_tokens, concurrency=args.concurrency
        )

    score = renderer_scorer(workers=args.workers, cache=cache, work_root=work, timeout_s=args.timeout)
    return Serving(generator_for, score, cache, renderers, server)


def _run(args: argparse.Namespace) -> int:
    origin = godot_facts.FRAGCOORD_Y_BELOW_1_IS
    extra_body = json.loads(args.extra_body) if args.extra_body else chosen_variant().get("request_extra_body", {})
    with tempfile.TemporaryDirectory(prefix="postluminal-eval-") as work:
        try:
            serving = open_serving(
                args, extra_body=extra_body, temperature=args.temperature, max_tokens=args.max_tokens, work=Path(work)
            )
        except ServerMismatch as mismatch:
            print(f"refusing to score: {mismatch}", file=sys.stderr)
            return REFUSED
        cache, generator_for, score = serving.cache, serving.generator_for, serving.score
        try:
            budget_list = load_budget() if args.sets else None
            frozen = {name: frozen_items(name) for name in args.sets}
            from_files = item_file_sets(args.items, args.sets)
        except ValueError as failure:
            print(f"refusing to score: {failure}", file=sys.stderr)
            return REFUSED
        budget = budget_note(budget_list, args.max_tokens) if budget_list else None
        over_budget = budget_list["over_budget"] if budget and budget["split_applied"] else {}
        sets = {}
        for seed in args.seeds:
            if args.fresh:
                items, *_ = generate_items(
                    "eval",
                    FRESH_SEED_BASE + seed,
                    args.fresh,
                    workers=args.workers,
                    cache=cache,
                    timeout_s=args.timeout,
                )
                sets[f"fresh-s{seed}"] = (items, seed)
        for name in args.sets:
            sets[name] = (frozen[name], args.seeds[0])
        for label, items in from_files.items():
            sets[label] = (items, args.seeds[0])
        try:
            summary = {
                "model": args.label or args.model,
                "seeds": args.seeds,
                "prompt": args.prompt,
                "temperature": args.temperature,
                "attempts": args.attempts,
                "harness_version": HARNESS_VERSION,
                "max_tokens": args.max_tokens,
                "extra_body": extra_body,
                "timeout": args.timeout,
                "budget": budget,
                "environment": environment(serving.renderers, serving.server),
                "sets": {
                    label: evaluate_set(
                        items,
                        args.out / label,
                        generator_for=generator_for,
                        score=score,
                        origin=origin,
                        style=args.prompt,
                        attempts=args.attempts,
                        seed=seed,
                        over_budget=over_budget.get(label, []),
                    )
                    for label, (items, seed) in sets.items()
                },
            }
        except RequestsFailed as failure:
            print(f"refusing to score: {failure}", file=sys.stderr)
            return REFUSED
        summary["fresh_pooled"] = fresh_pooled(summary["sets"], args.attempts)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    headline = {label: s["model"]["pass_at_1"] for label, s in summary["sets"].items()}
    print(json.dumps(headline | {"fresh_pooled": summary["fresh_pooled"]}))
    return 0


def load_model_runs(model_dir: Path, first_rows: dict[str, dict] | None = None) -> dict[str, ItemRun]:
    """A system's runs as `run_rounds` left them: each verdict from runs.jsonl, each reply row from the
    attempt<k>.jsonl it was filed in. `first_rows` are the attempt-1 rows of the converter system, which no file
    holds (see `run_rounds`). Raises ValueError for a verdict whose reply row is gone."""
    filed: dict[int, dict[str, dict]] = {}
    runs = {}
    for record in read_jsonl(model_dir / "runs.jsonl"):
        run = ItemRun(record["item_id"], record["constructs"], verdicts=record["verdicts"])
        for attempt in range(1, len(run.verdicts) + 1):
            if attempt == 1 and first_rows is not None:
                run.rows.append(first_rows[run.item_id])
                continue
            if attempt not in filed:
                filed[attempt] = {row["id"]: row for row in read_rows(model_dir / f"attempt{attempt}.jsonl")}
            if run.item_id not in filed[attempt]:
                raise ValueError(
                    f"{model_dir}/attempt{attempt}.jsonl has no reply for {run.item_id}, which runs.jsonl scored; "
                    "the run directory is incomplete, so rerun `evalcmd run` into a fresh --out"
                )
            run.rows.append(filed[attempt][run.item_id])
        runs[run.item_id] = run
    return runs


def require_extendable(summary: dict, labels: list[str] | None, compile_attempts: int) -> list[str]:
    """The set labels `extend` will continue (`labels`, or every set of the run). Raises ServerMismatch for a run that
    did not make ATTEMPTS attempts, and ValueError for a limit that adds none or a label the run does not have."""
    if summary["attempts"] != ATTEMPTS:
        raise ServerMismatch(
            f"attempts is {summary['attempts']}, and `extend` continues runs of {ATTEMPTS}; "
            f"make the run with `evalcmd run --attempts {ATTEMPTS}` first"
        )
    if compile_attempts <= ATTEMPTS:
        raise ValueError(f"--compile-attempts {compile_attempts} is not above the {ATTEMPTS} attempts the run made")
    labels = labels or list(summary["sets"])
    unknown = [label for label in labels if label not in summary["sets"]]
    if unknown:
        raise ValueError(f"no set named {', '.join(unknown)}; the run has {', '.join(summary['sets'])}")
    return labels


def _extended_model_parts(set_summary: dict, runs: dict, compile_attempts: int) -> list[tuple[str, dict, dict]]:
    """(where, the published `model` summary, its summary over the extended `runs`) for the set and, when it has
    one, each half of its budget split."""
    parts = [("", set_summary["model"], runs)]
    split = set_summary.get("budget_split")
    if split:
        fits = {item_id: run for item_id, run in runs.items() if item_id not in split["over_budget_ids"]}
        parts += [
            (" fits_the_budget", split["fits_the_budget"]["model"], fits),
            (" full_set", split["full_set"]["model"], runs),
        ]
    return [(where, published, loop_summary(part_runs, compile_attempts)) for where, published, part_runs in parts]


def extend_runs(
    out: Path,
    labels: list[str],
    *,
    generator_for,
    score,
    origin: str,
    compile_attempts: int,
    max_model_len: int | None,
) -> dict:
    """Continues the `model` system of each set in `out` to `compile_attempts` attempts (see `require_extendable`):
    only items whose last verdict did not compile are asked again, their attempt<k>.jsonl files for k past ATTEMPTS
    are written beside the old ones, and attempts already made are neither asked nor scored again. Rewrites each
    set's runs.jsonl, and `pass_within`, `compiled_within` and `cut_off_attempts` in summary.json with
    `compile_attempts` and the server's `max_model_len` (a retry after a cut-off reply fills it) beside `attempts`.
    Raises RequestsFailed for an item that ended on a request with no usable answer, and ServerMismatch, writing
    nothing, when a number already in the summary would move. Returns the summary it wrote."""
    summary = json.loads((out / "summary.json").read_text())
    extended = {}
    for label in labels:
        set_dir = out / label
        prior = load_model_runs(set_dir / "model")
        refuse_request_failures({"model": prior}, set_dir)
        seed = int(label.removeprefix("fresh-s")) if label.startswith("fresh-s") else summary["seeds"][0]
        extended[label] = run_rounds(
            read_jsonl(set_dir / "items.jsonl"),
            generate=generator_for(set_dir / "model"),
            score=score,
            style=summary["prompt"],
            origin=origin,
            attempts=compile_attempts,
            seed=seed,
            prior=prior,
        )
        refuse_request_failures({"model": extended[label]}, set_dir)
    parts = {
        label: _extended_model_parts(summary["sets"][label], runs, compile_attempts)
        for label, runs in extended.items()
    }
    for label, label_parts in parts.items():
        for where, published_model, new in label_parts:
            for key in ("pass_within", "compiled_within"):
                for within, published in published_model.get(key, {}).items():
                    if new[key][within] != published:
                        raise ServerMismatch(
                            f'set {label}{where}: {key}["{within}"] is published as {published} and would become '
                            f"{new[key][within]}; the run directory no longer matches its summary"
                        )
    for label, runs in extended.items():
        write_jsonl(out / label / "model" / "runs.jsonl", _runs_rows(runs))
        for _, published_model, new in parts[label]:
            published_model |= {key: new[key] for key in ("pass_within", "compiled_within", "cut_off_attempts")}
    summary["compile_attempts"] = compile_attempts
    summary["extension_max_model_len"] = max_model_len
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _extend(args: argparse.Namespace) -> int:
    summary = json.loads((args.out / "summary.json").read_text())
    max_tokens = args.max_tokens or summary["max_tokens"]
    try:
        if max_tokens != summary["max_tokens"]:
            raise ServerMismatch(f"--max-tokens {max_tokens} differs from the run's {summary['max_tokens']}")
        labels = require_extendable(summary, args.sets, args.compile_attempts)
    except (ServerMismatch, ValueError) as failure:
        print(f"refusing to extend: {failure}", file=sys.stderr)
        return REFUSED
    with tempfile.TemporaryDirectory(prefix="postluminal-eval-") as work:
        try:
            serving = open_serving(
                args,
                extra_body=summary["extra_body"],
                temperature=summary["temperature"],
                max_tokens=max_tokens,
                work=Path(work),
            )
            extended = extend_runs(
                args.out,
                labels,
                generator_for=serving.generator_for,
                score=serving.score,
                origin=godot_facts.FRAGCOORD_Y_BELOW_1_IS,
                compile_attempts=args.compile_attempts,
                max_model_len=serving.server.get("max_model_len"),
            )
        except (ServerMismatch, RequestsFailed, ValueError) as failure:
            print(f"refusing to extend: {failure}", file=sys.stderr)
            return REFUSED
    final = str(args.compile_attempts)
    models = {label: extended["sets"][label]["model"] for label in labels}
    print(
        json.dumps(
            {
                label: {
                    "compiled_within": model["compiled_within"][final],
                    "cut_off_attempts": model["cut_off_attempts"],
                }
                for label, model in models.items()
            }
        )
    )
    return 0


def _set_runs(out: Path, label: str, system: str) -> dict[str, dict]:
    return {row["item_id"]: row for row in read_jsonl(out / label / system / "runs.jsonl")}


def set_dirs(outs: list[Path]) -> dict[str, Path]:
    """Each set label's run directory, over one model's runs (one per seed, say); a label may appear only once."""
    dirs: dict[str, Path] = {}
    for out in outs:
        for label in json.loads((out / "summary.json").read_text())["sets"]:
            if label in dirs:
                raise ValueError(f"set {label} is in both {dirs[label]} and {out}")
            dirs[label] = out
    return dirs


def _harness_fault(run: dict) -> bool:
    verdicts = run.get("verdicts") or []
    return bool(verdicts) and verdicts[-1]["failure"] in ("harness", "source", "transport")


def _passed_at(run: dict) -> int | None:
    return run["passed_at"]


def _compiled_at(run: dict) -> int | None:
    return first_compiled_attempt(run.get("verdicts") or [])


def prompt_mismatches(base: dict[str, dict], tuned: dict[str, dict]) -> list[str]:
    """Items whose first prompt, identical text in both runs, was counted to a different number of tokens."""
    return [
        f"{item_id}: {base[item_id]['first_prompt_tokens']} vs {tuned[item_id]['first_prompt_tokens']}"
        for item_id in sorted(set(base) & set(tuned))
        if None not in (base[item_id].get("first_prompt_tokens"), tuned[item_id].get("first_prompt_tokens"))
        and base[item_id]["first_prompt_tokens"] != tuned[item_id]["first_prompt_tokens"]
    ]


def conditions_mismatch(outs: list[Path], *, mixed_extensions: bool = False) -> str | None:
    """What differs among the runs' settings, renderers and Mesa build, or None when they agree. With
    `mixed_extensions`, runs continued by `extend` may sit beside runs that were not: the extension settings are
    compared only among the extended runs, every other setting among all of them."""
    conditions = {}
    for out in outs:
        summary = json.loads((out / "summary.json").read_text())
        environment = summary.get("environment") or {}
        conditions[out] = {key: summary.get(key) for key in COMPARED_SETTINGS} | {
            "compile_attempts": summary.get("compile_attempts", ATTEMPTS),
            "mesa": environment.get("mesa"),
            "renderers": environment.get("renderers"),
        }
    extended = {out: c for out, c in conditions.items() if c["compile_attempts"] != ATTEMPTS}
    for key in (*COMPARED_SETTINGS, "mesa", "renderers"):
        compared = extended if mixed_extensions and key in EXTENSION_SETTINGS else conditions
        if len({json.dumps(c[key], sort_keys=True) for c in compared.values()}) > 1:
            return f"{key} differs: " + "; ".join(f"{out}: {c[key]}" for out, c in compared.items())
    return None


def compare_runs(base_outs: list[Path], tuned_outs: list[Path]) -> dict:
    """Paired bootstrap of tuned minus base per set, and over every fresh set pooled, matching items by id; each side
    may be split over several run directories. An item that ended on a harness or source failure in either run says
    nothing about the models and is left out. Raises ServerMismatch when the runs differ in a setting, renderer or Mesa
    build, or when the two servers tokenized the same first prompts differently. Each group lists the `labels` it
    pools. Runs extended with `extend` also report `compiled_within_<n>` and `pass_within_<n>` for their limit n."""
    mismatch = conditions_mismatch([*base_outs, *tuned_outs])
    if mismatch:
        raise ServerMismatch(f"the runs were not made under the same conditions: {mismatch}")
    base_dirs, tuned_dirs = set_dirs(base_outs), set_dirs(tuned_outs)
    compile_attempts = json.loads((base_outs[0] / "summary.json").read_text()).get("compile_attempts", ATTEMPTS)
    labels = sorted(set(base_dirs) & set(tuned_dirs))
    mismatched = [
        m
        for label in labels
        for m in prompt_mismatches(
            _set_runs(base_dirs[label], label, "model"), _set_runs(tuned_dirs[label], label, "model")
        )
    ]
    if mismatched:
        raise ServerMismatch(
            f"{len(mismatched)} first prompts tokenize differently for base and tuned (such as {mismatched[0]}); "
            "serve both with the same vllm.args"
        )
    groups = {label: [label] for label in labels}
    fresh = [label for label in labels if label.startswith("fresh-")]
    if fresh:
        groups["fresh"] = fresh
    report = {}
    for group, members in groups.items():
        base, tuned, converter_failed = {}, {}, set()
        for label in members:
            base |= _set_runs(base_dirs[label], label, "model")
            tuned |= _set_runs(tuned_dirs[label], label, "model")
            repair = _set_runs(base_dirs[label], label, "converter_then_model")
            converter_failed |= {item_id for item_id, run in repair.items() if run["passed_at"] != 1}
        faulted = {i for runs in (base, tuned) for i, run in runs.items() if _harness_fault(run)}
        shared = sorted((set(base) & set(tuned)) - faulted)

        def scores(runs: dict, ids: list[str], within: int, reached_at=_passed_at) -> list[float]:
            return [float(reached_at(runs[i]) is not None and reached_at(runs[i]) <= within) for i in ids]

        on_failures = [i for i in shared if i in converter_failed]
        report[group] = {
            "labels": members,
            "pass_at_1": paired_bootstrap(scores(base, shared, 1), scores(tuned, shared, 1)),
            f"pass_within_{ATTEMPTS}": paired_bootstrap(
                scores(base, shared, ATTEMPTS), scores(tuned, shared, ATTEMPTS)
            ),
            "pass_at_1_on_converter_failures": paired_bootstrap(
                scores(base, on_failures, 1), scores(tuned, on_failures, 1)
            )
            if on_failures
            else None,
        }
        if compile_attempts > ATTEMPTS:
            report[group] |= {
                f"compiled_within_{compile_attempts}": paired_bootstrap(
                    scores(base, shared, compile_attempts, _compiled_at),
                    scores(tuned, shared, compile_attempts, _compiled_at),
                ),
                f"pass_within_{compile_attempts}": paired_bootstrap(
                    scores(base, shared, compile_attempts), scores(tuned, shared, compile_attempts)
                ),
            }
    return report


def _compare(args: argparse.Namespace) -> int:
    try:
        report = compare_runs(args.base, args.tuned)
    except ServerMismatch as mismatch:
        print(f"refusing to compare: {mismatch}", file=sys.stderr)
        return REFUSED
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({group: {"labels": r["labels"], "pass_at_1": r["pass_at_1"]} for group, r in report.items()}))
    return 0


def _canary(args: argparse.Namespace) -> int:
    ep = endpoint(
        "vllm", args.model, base_url=args.base_url, extra_body=chosen_variant().get("request_extra_body", {})
    )
    if args.api_key_env:
        ep = replace(ep, api_key_env=args.api_key_env)
    completion = chat(ep, canary_messages(godot_facts.FRAGCOORD_Y_BELOW_1_IS), temperature=0.0, max_tokens=1, seed=0)
    print(json.dumps({"canary_prompt_tokens": completion.prompt_tokens}))
    return 0


def add_serving_arguments(parser: argparse.ArgumentParser) -> None:
    """The arguments `run` and `extend` share: the server to ask and this host's rendering."""
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True, help="the served model name")
    parser.add_argument("--api-key-env", help="the variable holding the server's key, if it has one")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--workers", type=int, default=max(1, len(os.sched_getaffinity(0)) // 2))
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "postluminal-eval-cache")
    parser.add_argument("--timeout", type=float, default=20.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m postluminal.evalcmd")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="score one served model")
    add_serving_arguments(run)
    run.add_argument("--label", help="the model's Hub ID or path, for the report")
    run.add_argument("--extra-body", help="JSON merged into every request; default: the chosen variant's")
    run.add_argument("--seeds", type=int, nargs="+", default=[1])
    run.add_argument("--fresh", type=int, default=FRESH_COUNT, help="fresh --split eval items per seed; 0 for none")
    run.add_argument(
        "--sets",
        type=lambda text: [s for s in text.split(",") if s],
        default=list(TRANSFER_SETS),
        help="frozen sets from evalsets/, comma-separated; evaluated once, at the first seed",
    )
    run.add_argument(
        "--items",
        type=_label_and_path,
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="an item file that is not frozen, evaluated like a frozen set (once, at the first seed, whole); repeatable",
    )
    run.add_argument("--prompt", choices=PROMPT_STYLES, default="rulebook")
    run.add_argument("--attempts", type=int, default=ATTEMPTS)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--max-tokens", type=int, default=4096)
    run.add_argument("--out", type=Path, required=True)
    run.set_defaults(handler=_run)

    extend = sub.add_parser(
        "extend", help="continue a finished three-attempt run's model system to more attempts, without redoing 1 to 3"
    )
    add_serving_arguments(extend)
    extend.add_argument("--out", type=Path, required=True, help="the finished run's directory")
    extend.add_argument("--sets", nargs="+", help="set labels in the run to extend; default: every set")
    extend.add_argument("--compile-attempts", type=int, default=COMPILE_ATTEMPTS)
    extend.add_argument("--max-tokens", type=int, help="must equal the run's; default: the run's")
    extend.set_defaults(handler=_extend)

    compare = sub.add_parser("compare", help="paired bootstrap of a tuned run against a base run")
    compare.add_argument("--base", type=Path, nargs="+", required=True, help="the base model's run directories")
    compare.add_argument("--tuned", type=Path, nargs="+", required=True, help="the tuned model's run directories")
    compare.add_argument("--out", type=Path, required=True)
    compare.set_defaults(handler=_compare)

    canary = sub.add_parser("canary", help="print the canary prompt's token count on a served model")
    canary.add_argument("--base-url", default="http://localhost:8000/v1")
    canary.add_argument("--model", required=True)
    canary.add_argument("--api-key-env", help="the variable holding the server's key, if it has one")
    canary.set_defaults(handler=_canary)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
