"""The postluminal command line: gen, convert, score and port."""

import argparse
import functools
import json
import os
import shutil
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

from postluminal import godot_facts
from postluminal.batch import jobs_from_rows, open_pair, score_jobs, summarize
from postluminal.constructs import detect_constructs
from postluminal.converter import ConversionError, convert
from postluminal.evalsets import EVALSETS_DIR, training_blocker
from postluminal.gen.compose import SPLITS
from postluminal.gen.filter import generate_items
from postluminal.llm import PROVIDERS, add_spend_arguments, endpoint, spend_guard
from postluminal.loop import COMPILE_ATTEMPTS, endpoint_generator, renderer_scorer, run_rounds
from postluminal.prompts import extract_port
from postluminal.records import partial_path, read_jsonl, write_jsonl
from postluminal.refcache import DEFAULT_CACHE, RefCache

DEFAULT_WORKERS = min(4, max(1, (os.cpu_count() or 2) - 1))


def _gen(args: argparse.Namespace) -> int:
    if args.split == "train":
        blocker = training_blocker(EVALSETS_DIR)
        if blocker:
            print(f"refusing to generate training items: {blocker}", file=sys.stderr)
            return 2
    items, reasons, fragile_by_construct = generate_items(
        args.split, args.seed, args.count, workers=args.workers, cache=RefCache(args.cache)
    )
    write_jsonl(args.out, items)
    print(
        json.dumps({"kept": len(items), "rejected": dict(reasons), "fragile_by_construct": dict(fragile_by_construct)})
    )
    return 0


def convert_rows(items: list[dict], origin: str) -> list[dict]:
    """The converter's port of each item as a port row; a refused source has no port and names why."""
    rows = []
    for item in items:
        try:
            raw, error = convert(item["source"], origin), None
        except ConversionError as failure:
            raw, error = None, str(failure)
        rows.append({"id": item["id"], "system": "converter", "raw": raw, "error": error})
    return rows


def _convert(args: argparse.Namespace) -> int:
    rows = convert_rows(read_jsonl(args.items)[: args.limit], godot_facts.FRAGCOORD_Y_BELOW_1_IS)
    write_jsonl(args.out, rows)
    print(
        json.dumps(
            {"converted": sum(r["error"] is None for r in rows), "refused": sum(r["error"] is not None for r in rows)}
        )
    )
    return 0


def score_file(
    items: list[dict], ports_path: Path, out_path: Path, *, workers: int, cache: Path, timeout_s: float
) -> dict:
    """Scores a ports JSONL against its items, writes one verdict row per item, and returns the summary."""
    jobs = jobs_from_rows(items, read_jsonl(ports_path))
    work_root = Path(tempfile.mkdtemp(prefix="postluminal-score-"))
    pair_factory = functools.partial(open_pair, work_root=work_root, timeout_s=timeout_s)
    try:
        verdicts = []
        out_path.parent.mkdir(parents=True, exist_ok=True)
        partial = partial_path(out_path)
        with partial.open("w") as out:
            for verdict in score_jobs(jobs, workers=workers, cache=RefCache(cache), open_pair=pair_factory):
                out.write(json.dumps(asdict(verdict)) + "\n")
                verdicts.append(verdict)
        partial.replace(out_path)
    finally:
        shutil.rmtree(work_root, ignore_errors=True)
    return summarize(verdicts)


def _score(args: argparse.Namespace) -> int:
    summary = score_file(
        read_jsonl(args.items)[: args.limit],
        args.ports,
        args.out,
        workers=args.workers,
        cache=args.cache,
        timeout_s=args.timeout,
    )
    print(json.dumps(summary, indent=2))
    return 1 if summary["failures"]["harness"] or summary["failures"]["source"] else 0


def _port(args: argparse.Namespace) -> int:
    guard = spend_guard(args)
    if guard is None:
        return 2
    source = args.shader.read_text()
    constructs = detect_constructs(source)
    item = {
        "id": args.shader.stem,
        "source": source,
        "seed": args.seed,
        "uses_mouse": "imouse" in constructs,
        "constructs": constructs,
    }
    ep = endpoint(args.provider, args.model, base_url=args.base_url, extra_body=json.loads(args.extra_body))
    if args.api_key_env:
        ep = replace(ep, api_key_env=args.api_key_env)
    work = Path(tempfile.mkdtemp(prefix="postluminal-port-"))
    try:
        run = run_rounds(
            [item],
            generate=endpoint_generator(
                ep, work, temperature=0.0, max_tokens=args.max_tokens, concurrency=1, guard=guard
            ),
            score=renderer_scorer(workers=1, cache=RefCache(args.cache), work_root=work, timeout_s=args.timeout),
            style="rulebook",
            origin=godot_facts.FRAGCOORD_Y_BELOW_1_IS,
            attempts=args.attempts,
        )[item["id"]]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    out = args.out or args.shader.with_suffix(".gdshader")
    if run.passed_at is not None:
        out.write_text(extract_port(run.rows[run.passed_at - 1]["raw"]))
        print(json.dumps({"passed": True, "attempts": run.passed_at, "out": str(out)}))
        return 0
    last_raw = run.rows[-1].get("raw") if run.rows else None
    failed = out.with_suffix(".failed.gdshader")
    if last_raw:
        failed.write_text(extract_port(last_raw))
    feedback = run.verdicts[-1]["feedback"] if run.verdicts else None
    report = {"passed": False, "attempts": len(run.verdicts), "out": str(failed) if last_raw else None}
    print(json.dumps(report | {"feedback": feedback}))
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="postluminal")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("gen", help="generate filtered Shadertoy-style shaders from parts")
    gen.add_argument("--split", choices=SPLITS, required=True)
    gen.add_argument("--seed", type=int, required=True)
    gen.add_argument("--count", type=int, required=True)
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    gen.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    gen.set_defaults(run=_gen)

    conv = sub.add_parser("convert", help="port items with the rule-based converter")
    conv.add_argument("--items", type=Path, required=True)
    conv.add_argument("--limit", type=int)
    conv.add_argument("--out", type=Path, required=True)
    conv.set_defaults(run=_convert)

    score = sub.add_parser("score", help="score a ports JSONL against its items")
    score.add_argument("--items", type=Path, required=True)
    score.add_argument("--ports", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--limit", type=int)
    score.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    score.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    score.add_argument("--timeout", type=float, default=20.0)
    score.set_defaults(run=_score)

    port = sub.add_parser("port", help="port one Shadertoy shader with a served model and write the checked .gdshader")
    port.add_argument("shader", type=Path)
    port.add_argument("--out", type=Path, help="default: the shader's path with .gdshader")
    port.add_argument("--model", required=True, help="the served model name")
    port.add_argument("--provider", choices=sorted(PROVIDERS), default="vllm")
    port.add_argument("--base-url", help="default: the provider's; a local vLLM server is http://localhost:8000/v1")
    port.add_argument("--api-key-env", help="the variable holding the server's key, if it has one")
    port.add_argument("--extra-body", default="{}", help="JSON merged into every request body")
    port.add_argument("--attempts", type=int, default=COMPILE_ATTEMPTS)
    port.add_argument("--seed", type=int, default=0, help="seeds the checked sizes, times and mouse positions")
    port.add_argument("--max-tokens", type=int, default=4096)
    add_spend_arguments(port)
    port.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    port.add_argument("--timeout", type=float, default=20.0)
    port.set_defaults(run=_port)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
