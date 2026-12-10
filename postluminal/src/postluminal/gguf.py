"""The GGUF side of shipping: the Ollama Modelfile, the canary request that checks Ollama's chat template against the
pinned vLLM route, and the paired comparison of a GGUF's single-attempt ports with the merged model's.
Module CLI: `python -m postluminal.gguf {modelfile,canary,compare}`.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from postluminal import godot_facts
from postluminal.batch import require_covering_verdicts
from postluminal.evalcmd import MIN_MODEL_LEN, canary_messages
from postluminal.llm import Request, write_requests
from postluminal.prompts import SYSTEM_PROMPT
from postluminal.records import read_jsonl

CANARY_ID = "canary"
# A GGUF ships as the Ollama default when it passes at most this many fewer of the compared items than the merged
# model: on 100 paired items about 1.6 standard deviations of the usual discordance.
MAX_ITEMS_LOST = 5
# Outcomes that say nothing about the model, as evalcmd.compare_runs leaves them out.
NOT_THE_MODEL = ("harness", "source", "transport")
# Ollama's ministral-3 template (ollama.com/library/ministral-3:8b, blob 5b74c26b9e0b) less its default system prompt:
# the harness always sends the rulebook's, and the Modelfile's SYSTEM gives a bare `ollama run` the same one.
TEMPLATE = """{{- $lastUserIndex := -1 }}
{{- range $index, $_ := .Messages }}
{{- if eq .Role "user" }}{{ $lastUserIndex = $index }}{{ end }}
{{- end }}
{{- range $index, $_ := .Messages }}
{{- if eq .Role "system" }}[SYSTEM_PROMPT]{{ .Content }}[/SYSTEM_PROMPT]
{{- else if eq .Role "user" }}
{{- if and (eq $lastUserIndex $index) $.Tools }}[AVAILABLE_TOOLS]{{ $.Tools }}[/AVAILABLE_TOOLS]
{{- end }}[INST]{{ .Content }}[/INST]
{{- else if eq .Role "assistant" }}
{{- if .Content }}{{ .Content }}
{{- if and (not .ToolCalls) (not (eq (len (slice $.Messages $index)) 1)) }}</s>
{{- end }}
{{- end }}
{{- if .ToolCalls }}[TOOL_CALLS]
{{- range .ToolCalls }}{{ .Function.Name }}[ARGS]{{ .Function.Arguments }}
{{- end }}</s>
{{- end }}
{{- else if eq .Role "tool" }}[TOOL_RESULTS]{{ .Content }}[/TOOL_RESULTS]
{{- end }}
{{- end }}"""


def modelfile(gguf_file: str) -> str:
    """The Modelfile shipped beside a GGUF: Ministral 3's chat format, the rulebook's system prompt, greedy decoding as
    the eval command decodes, and the window the eval command requires (Ollama's default is 2,048 tokens)."""
    if '"""' in SYSTEM_PROMPT:
        raise ValueError("the system prompt holds a triple quote, which would end the Modelfile string")
    return (
        f"FROM ./{gguf_file}\n"
        f'TEMPLATE """{TEMPLATE}"""\n'
        f'SYSTEM """{SYSTEM_PROMPT}"""\n'
        "PARAMETER temperature 0\n"
        f"PARAMETER num_ctx {MIN_MODEL_LEN}\n"
    )


def canary_request() -> Request:
    return Request(CANARY_ID, canary_messages(godot_facts.FRAGCOORD_Y_BELOW_1_IS), 0)


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_first + only_second
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_first, only_second) + 1)) / 2**n
    return min(1.0, 2 * tail)


def _merged_fault(run: dict) -> bool:
    verdicts = run.get("verdicts") or []
    return bool(verdicts) and verdicts[0]["failure"] in NOT_THE_MODEL


def compare(merged_runs: dict[str, dict], gguf_verdicts: dict[str, dict], ids: list[str]) -> dict:
    """First-attempt pass of the merged model (its eval-command run) and of a GGUF (its scored replies) on the same
    items, leaving out items either side lost to the harness, the source or the transport."""
    kept = [i for i in ids if not _merged_fault(merged_runs[i]) and gguf_verdicts[i]["failure"] not in NOT_THE_MODEL]
    merged = {i: merged_runs[i]["passed_at"] == 1 for i in kept}
    quant = {i: bool(gguf_verdicts[i]["passed"]) for i in kept}
    merged_only = sum(merged[i] and not quant[i] for i in kept)
    gguf_only = sum(quant[i] and not merged[i] for i in kept)
    merged_pass, gguf_pass = sum(merged.values()), sum(quant.values())
    return {
        "n": len(kept),
        "left_out": len(ids) - len(kept),
        "merged_pass": merged_pass,
        "gguf_pass": gguf_pass,
        "merged_only": merged_only,
        "gguf_only": gguf_only,
        "mcnemar_p": round(mcnemar_exact(merged_only, gguf_only), 4),
        "within_tolerance": gguf_pass >= merged_pass - MAX_ITEMS_LOST,
    }


def _modelfile(args: argparse.Namespace) -> int:
    args.out.write_text(modelfile(args.gguf))
    print(json.dumps({"out": str(args.out)}))
    return 0


def _canary(args: argparse.Namespace) -> int:
    write_requests(args.out, [canary_request()])
    print(json.dumps({"out": str(args.out)}))
    return 0


def _compare(args: argparse.Namespace) -> int:
    ids = [item["id"] for item in read_jsonl(args.items)]
    verdict_rows = read_jsonl(args.gguf_verdicts)
    require_covering_verdicts(verdict_rows, ids, args.gguf_verdicts, "items")
    runs = {row["item_id"]: row for row in read_jsonl(args.merged_runs)}
    missing = [i for i in ids if i not in runs]
    if missing:
        raise ValueError(f"{len(missing)} items have no merged-model run in {args.merged_runs}, such as {missing[0]}")
    verdicts = {row["item_id"]: row for row in verdict_rows}
    report = {"gguf": args.gguf_file} | compare(runs, verdicts, ids)
    previous = json.loads(args.out.read_text()) if args.out.exists() else {}
    args.out.write_text(json.dumps(previous | {args.label: report}, indent=1) + "\n")
    print(json.dumps({args.label: report}))
    return 0 if report["within_tolerance"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.gguf")
    sub = parser.add_subparsers(dest="command", required=True)
    model = sub.add_parser("modelfile", help="the Modelfile for one GGUF file")
    model.add_argument("--gguf", required=True, help="the GGUF's file name, which the Modelfile sits beside")
    model.add_argument("--out", type=Path, required=True)
    model.set_defaults(handler=_modelfile)
    canary = sub.add_parser("canary", help="the canary request, for Ollama's first request on a fresh server")
    canary.add_argument("--out", type=Path, required=True)
    canary.set_defaults(handler=_canary)
    paired = sub.add_parser("compare", help="a GGUF's first-attempt pass against the merged model's on the same items")
    paired.add_argument("--items", type=Path, required=True)
    paired.add_argument("--merged-runs", type=Path, required=True, help="runs.jsonl of the merged model's eval run")
    paired.add_argument("--gguf-verdicts", type=Path, required=True)
    paired.add_argument("--label", required=True, help="the key this comparison gets in --out, such as Q4_K_M")
    paired.add_argument("--gguf-file", required=True)
    # The package's common argparse ending; a helper for it would only forward.
    # jscpd:ignore-start  # noqa: ERA001
    paired.add_argument("--out", type=Path, required=True)
    paired.set_defaults(handler=_compare)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
# jscpd:ignore-end  # noqa: ERA001
