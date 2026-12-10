"""Checks competition/submission.yaml against the template on Halo's competition branch, and SUBMISSION.md against the
manifest: the template's keys and value types, quoted strings under extra, every judged field filled for a final
check, and no decimal number in SUBMISSION.md that the manifest lacks. Module CLI: `python -m postluminal.manifest check`.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

from postluminal import PROJECT_DIR

HARDWARE = ("H100", "H200", "B200", "B300", "RTX 6000 PRO")
# The partner track ids the template's own comment lists.
PARTNERS = ("modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle")
# What each list in the template holds; the template's lists are empty, so their item types are written here.
LIST_ITEMS = {
    "partner_tracks": str, "trajectories": str, "builds_on": str, "artifacts": str,
    "finetune.generated_with": str, "result.points": ("label", "baseline", "value"), "agents": ("name", "model"),
}  # fmt: skip
X_POST = re.compile(r"https://x\.com/\w+/status/\d+$")
SPACE = re.compile(r"https://huggingface\.co/spaces/[\w.-]+/[\w.-]+/?$")
HUB = re.compile(r"https://huggingface\.co/(datasets/)?[\w.-]+/[\w.-]+/?$")
COMMIT = re.compile(r"[0-9a-f]{40}$")
# A decimal that is not part of a dotted version (4.7.2, v1.1.1) or an identifier.
DECIMAL = re.compile(r"(?<![\w.])(\d+\.\d+)(%?)(?![\d.]*\.\d|\w)")
SERVICE_MODEL = re.compile(r"[^:]+: \S+")


def _is_number(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _item_problems(path: str, items, kind) -> list[str]:
    if not isinstance(items, list):
        return [f"{path} must be a list"]
    problems = []
    for index, item in enumerate(items):
        where = f"{path}[{index}]"
        if kind is str:
            problems += [] if isinstance(item, str) else [f"{where} must be a string"]
        elif not isinstance(item, dict) or set(item) != set(kind):
            problems.append(f"{where} must have exactly the keys {', '.join(kind)}")
        elif path == "result.points":
            problems += [f"{where}.{k} must be a number" for k in ("baseline", "value") if not _is_number(item[k])]
            problems += [] if isinstance(item["label"], str) else [f"{where}.label must be a string"]
        else:
            problems += [f"{where}.{k} must be a string" for k in kind if not isinstance(item[k], str)]
    return problems


def shape_problems(template, manifest, path: str = "") -> list[str]:
    """Differences in keys and value types; any one makes the organisers' reader refuse the whole file."""
    if path == "extra":
        if not isinstance(manifest, dict):
            return ["extra must be a mapping"]
        return [f"extra.{k} must be a quoted string" for k, v in manifest.items() if not isinstance(v, str)]
    if isinstance(template, dict):
        if not isinstance(manifest, dict):
            return [f"{path or 'the file'} must be a mapping"]
        problems = [f"{path}{k}: the template has no such key" for k in manifest if k not in template]
        problems += [f"{path}{k}: missing" for k in template if k not in manifest]
        for key in template.keys() & manifest.keys():
            child = key if path == "" and key == "extra" else f"{path}{key}."
            problems += shape_problems(template[key], manifest[key], child)
        return problems
    where = path.rstrip(".")
    if where in LIST_ITEMS:
        return _item_problems(where, manifest, LIST_ITEMS[where])
    if isinstance(template, bool):
        return [] if isinstance(manifest, bool) else [f"{where} must be true or false"]
    if template is None or _is_number(template):
        return [] if manifest is None or _is_number(manifest) else [f"{where} must be a number or null, unquoted"]
    if isinstance(template, str):
        return [] if isinstance(manifest, str) else [f"{where} must be a string"]
    return [] if type(manifest) is type(template) else [f"{where} must be a {type(template).__name__}"]


def complete_problems(m: dict, base_model: str) -> list[str]:
    """Fields a final post-training submission must fill."""
    problems = []
    required = ("title", "description", "limitations", "run.command", "result.metric", "result.unit",
                "result.conditions", "finetune.checkpoint", "finetune.recipe", "finetune.command", "finetune.dataset",
                "finetune.dataset_code", "finetune.eval_command", "finetune.eval_data")  # fmt: skip
    for field in required:
        section, _, key = field.rpartition(".")
        value = m[section][key] if section else m[key]
        if not str(value).strip():
            problems.append(f"{field} is empty")
    if not m["track"].startswith("ft-"):
        problems.append("track must be a post-training track")
    if not COMMIT.match(m["base_commit"]):
        problems.append("base_commit must be 40 lowercase hex characters")
    if m["run"]["hardware"] not in HARDWARE:
        problems.append(f"run.hardware must be one of {', '.join(HARDWARE)}")
    if not (_is_number(m["run"]["minutes"]) and m["run"]["minutes"] > 0):
        problems.append("run.minutes must be a measured number")
    if not 1 <= m["run"]["gpus"] <= 8:
        problems.append("run.gpus must be 1 to 8")
    for key in ("baseline", "value", "seed"):
        if not _is_number(m["result"][key]):
            problems.append(f"result.{key} must be a number")
    if not (_is_number(m["result"]["repeats"]) and m["result"]["repeats"] >= 3):
        problems.append("result.repeats must be at least 3")
    if not m["result"]["points"]:
        problems.append("result.points must list every measured point")
    if not m["finetune"]["generated_with"] or not all(
        SERVICE_MODEL.fullmatch(g) for g in m["finetune"]["generated_with"]
    ):
        problems.append('finetune.generated_with must list "<service>: <model>" entries')
    if not X_POST.match(m["finetune"]["post"]):
        problems.append("finetune.post must be an x.com status address")
    for field in ("finetune.checkpoint", "finetune.dataset"):
        section, key = field.split(".")
        if not HUB.match(m[section][key]):
            problems.append(f"{field} must be a https://huggingface.co/ address")
    unknown = [p for p in m["partner_tracks"] if p not in PARTNERS]
    if unknown:
        problems.append(f"partner_tracks has unknown entries: {unknown}")
    if m["partner_tracks"] and not m["partner"]["used"].strip():
        problems.append("partner.used must say what each partner platform was used for")
    if m["final_review"] is not True:
        problems.append("final_review must be true in the judged commit")
    if not SPACE.match(m["writeup"]):
        problems.append("writeup must be a https://huggingface.co/spaces/ address")
    if not m["trajectories"] or not all(HUB.match(t) for t in m["trajectories"]):
        problems.append("trajectories must list https://huggingface.co/ addresses")
    if not m["agents"]:
        problems.append("agents must list the coding agents used")
    if m["extra"].get("model") != base_model:
        problems.append(f"extra.model must be {base_model}")
    return problems


def _numbers(node) -> list[float]:
    if _is_number(node):
        return [float(node)]
    if isinstance(node, str):
        return [float(n) for n, _ in DECIMAL.findall(node)]
    if isinstance(node, dict):
        node = list(node.values())
    if isinstance(node, list):
        return [n for item in node for n in _numbers(item)]
    return []


def number_problems(markdown: str, m: dict) -> list[str]:
    """Decimals in SUBMISSION.md that no manifest number gives at the precision written (a percent may be a fraction)."""
    known = _numbers(m)
    missing = []
    for number, percent in DECIMAL.findall(markdown):
        places = len(number.split(".")[1])
        stated = float(number)
        scales = (100.0, 1.0) if percent else (1.0,)
        if not any(round(value * scale, places) == stated for value in known for scale in scales):
            missing.append(number + percent)
    return missing


def _check(args: argparse.Namespace) -> int:
    template = yaml.safe_load(args.template.read_text())
    m = yaml.safe_load(args.manifest.read_text())
    problems = shape_problems(template, m)
    if not problems and args.final:
        # The template's extra is empty, so the base model comes from the names file the uploads used.
        base_model = json.loads(args.hub_names.read_text())["base_model"]
        problems += complete_problems(m, base_model)
    if not problems:
        problems += [
            f"SUBMISSION.md states {n}, which the manifest does not hold"
            for n in number_problems(args.submission.read_text(), m)
        ]
    print(json.dumps({"problems": problems, "final": args.final}, indent=1))
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.manifest")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="check the manifest and SUBMISSION.md")
    check.add_argument("--template", type=Path, required=True, help="submission.yaml from Halo's competition branch")
    check.add_argument("--manifest", type=Path, required=True)
    check.add_argument("--submission", type=Path, required=True, help="competition/SUBMISSION.md")
    check.add_argument("--hub-names", type=Path, default=PROJECT_DIR / "runs" / "hub_names.json")
    # The package's common argparse ending; a helper for it would only forward.
    # jscpd:ignore-start  # noqa: ERA001
    check.add_argument("--final", action="store_true", help="also require every field the judged commit needs")
    check.set_defaults(handler=_check)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
# jscpd:ignore-end  # noqa: ERA001
