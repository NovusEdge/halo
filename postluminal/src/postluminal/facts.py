"""Fact sections and figures for the owner's writeup, built only from result files: Markdown tables to paste from
and SVG figures for the Space. Nothing here writes prose about what the numbers mean.
Module CLI: `python -m postluminal.facts build`.
"""

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from xml.sax.saxutils import escape

from postluminal import PROJECT_DIR
from postluminal.batch import paired_bootstrap, wilson_interval
from postluminal.evalcmd import conditions_mismatch, load_budget, server_command, set_dirs
from postluminal.loop import ATTEMPTS, COMPILE_ATTEMPTS
from postluminal.records import read_jsonl
from postluminal.render_spec import SIZES
from postluminal.score import (
    BLANK_LEVELS,
    BLANK_SHARE,
    MAX_MEAN_ABS,
    MIN_SHARE_WITHIN,
    PIXEL_TOLERANCE,
    STATIC_MEAN_ABS,
)

FRESH_PREFIX = "fresh-"
REAL_SETS = (
    ("set2", "Set 2 (teacher-written)"),
    ("set3", "Set 3 (real shaders)"),
    ("set4", "Set 4 (held out, new writer)"),
)
WITHIN_BUDGET_TITLE = "Set 3 (real shaders, within the output budget)"
WITHIN_BUDGET_LABEL = "set3 (within budget)"
# Restate the literals in render_spec.render_spec_for; the tests fail if they drift.
TIME_BANDS = ((0.3, 1.5), (1.5, 4.0), (4.0, 9.0))
MOUSE_RANGE = (0.15, 0.85)
PAIRED_METRICS = ("pass_at_1", "pass_within_3", "pass_at_1_on_converter_failures")
# Only runs continued by `evalcmd extend` carry these; a set holding one in one system and not the other shows no cell.
PASSED_WITHIN_LIMIT = ("model", "pass_within", str(COMPILE_ATTEMPTS))
COMPILED_WITHIN_LIMIT = ("model", "compiled_within", str(COMPILE_ATTEMPTS))
ROWS = (
    ("Rule-based converter", "base", ("converter", "pass_at_1")),
    ("Base model, first attempt", "base", ("model", "pass_at_1")),
    ("Base model, within 3 attempts", "base", ("model", "pass_within", "3")),
    (f"Base model, within {COMPILE_ATTEMPTS} attempts", "base", PASSED_WITHIN_LIMIT),
    (f"Base model, compiles within {COMPILE_ATTEMPTS} attempts", "base", COMPILED_WITHIN_LIMIT),
    ("{tuned}, first attempt", "tuned", ("model", "pass_at_1")),
    ("{tuned}, within 3 attempts", "tuned", ("model", "pass_within", "3")),
    (f"{{tuned}}, within {COMPILE_ATTEMPTS} attempts", "tuned", PASSED_WITHIN_LIMIT),
    (f"{{tuned}}, compiles within {COMPILE_ATTEMPTS} attempts", "tuned", COMPILED_WITHIN_LIMIT),
    ("Converter, then {tuned} on its failures", "tuned", ("converter_then_model", "pass_within", "3")),
)
SERIES_COLOURS = ("#8a8f98", "#5b7fd6", "#1f9d74")


def load_sets(outs: list[Path]) -> dict[str, dict]:
    return {
        label: json.loads((out / "summary.json").read_text())["sets"][label] for label, out in set_dirs(outs).items()
    }


def _fresh_labels(sets: dict[str, dict]) -> list[str]:
    return sorted(label for label in sets if label.startswith(FRESH_PREFIX))


def require_comparable(base_outs: list[Path], tuned_outs: list[Path]) -> None:
    """Raises ValueError unless both models hold the same fresh labels and their runs share settings, renderers and Mesa."""
    base_fresh, tuned_fresh = _fresh_labels(load_sets(base_outs)), _fresh_labels(load_sets(tuned_outs))
    if base_fresh != tuned_fresh:
        raise ValueError(f"base and tuned hold different fresh sets: {base_fresh} against {tuned_fresh}")
    mismatch = conditions_mismatch([*base_outs, *tuned_outs], mixed_extensions=True)
    if mismatch:
        raise ValueError(f"the runs were not made under the same conditions: {mismatch}")


def _rate(entry: dict, path: tuple[str, ...]) -> float:
    for key in path:
        entry = entry[key]
    return entry


def pooled(sets: dict[str, dict], path: tuple[str, ...]) -> tuple[int, int]:
    """Passes and items over every fresh set, each set weighted by its size."""
    fresh = [sets[label] for label in _fresh_labels(sets)]
    return sum(round(_rate(v, path) * v["n"]) for v in fresh), sum(v["n"] for v in fresh)


def _fresh_seeds(sets: dict[str, dict]) -> list[int]:
    return sorted(int(label.removeprefix(FRESH_PREFIX).removeprefix("s")) for label in _fresh_labels(sets))


def seeds_text(sets: dict[str, dict]) -> str:
    """The seeds the fresh labels hold and their item count, such as 'seeds 1-3 (n=1,800)'."""
    labels = _fresh_labels(sets)
    seeds = _fresh_seeds(sets)
    n = sum(sets[label]["n"] for label in labels)
    if len(seeds) == 1:
        return f"seed {seeds[0]} only (n={n:,})"
    if seeds == list(range(seeds[0], seeds[-1] + 1)):
        return f"seeds {seeds[0]}-{seeds[-1]} (n={n:,})"
    return f"seeds {', '.join(map(str, seeds))} (n={n:,})"


def _percent(passes: int, n: int) -> str:
    return f"{100 * passes / n:.1f}%"


def _cell(passes: int, n: int) -> str:
    if n == 0:
        return "–"
    low, high = wilson_interval(passes, n)
    return f"{_percent(passes, n)} ({100 * low:.1f}-{100 * high:.1f})"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join([*lines, *("| " + " | ".join(row) + " |" for row in rows)]) + "\n"


def _real_labels(base: dict[str, dict], tuned: dict[str, dict]) -> list[tuple[str, str]]:
    return [(label, title) for label, title in REAL_SETS if label in base and label in tuned]


def _within_budget(entry: dict) -> dict:
    """The set's result on the items that fit the completion budget, shaped like the whole set's (its converter
    result is the converter-then-model system's first attempt); the whole set where no split was made."""
    if "budget_split" not in entry:
        return entry
    fits = entry["budget_split"]["fits_the_budget"]
    return {**fits, "converter": {"pass_at_1": fits["converter_then_model"]["pass_at_1"]}}


def _real_view(sets: dict[str, dict], label: str, title: str) -> tuple[str, dict]:
    if label == "set3" and "budget_split" in sets[label]:
        return WITHIN_BUDGET_TITLE, _within_budget(sets[label])
    return title, sets[label]


@dataclass(frozen=True)
class HeadlineCell:
    label: str
    title: str
    passes: int
    n: int


def _has_path(entry: dict, path: tuple[str, ...]) -> bool:
    for key in path:
        if key not in entry:
            return False
        entry = entry[key]
    return True


def headline_cells(sets: dict[str, dict], path: tuple[str, ...], other: dict[str, dict]) -> list[HeadlineCell]:
    """One system's headline cells in column order, for a metric path: the pooled fresh cell, then each real set
    both systems hold (`other` is the other system's sets), set 3 on the items within the output budget. A cell
    whose sets do not hold the path (the fresh cell: any of its sets) has n = 0."""
    fresh = [sets[label] for label in _fresh_labels(sets)]
    passes, n = pooled(sets, path) if all(_has_path(entry, path) for entry in fresh) else (0, 0)
    cells = [HeadlineCell("fresh", "Fresh items", passes, n)]
    for label, title in _real_labels(sets, other):
        title, entry = _real_view(sets, label, title)
        if _has_path(entry, path):
            cells.append(HeadlineCell(label, title, round(_rate(entry, path) * entry["n"]), entry["n"]))
        else:
            cells.append(HeadlineCell(label, title, 0, 0))
    return cells


def _both_hold(base: dict[str, dict], tuned: dict[str, dict], path: tuple[str, ...]) -> list[bool]:
    """Per headline column, whether both systems' cells for the path have items."""
    return [
        b.n > 0 and t.n > 0
        for b, t in zip(headline_cells(base, path, tuned), headline_cells(tuned, path, base), strict=True)
    ]


def pair_counts(result: dict) -> tuple[int, int]:
    """First and second system's passes from a paired result; those are means rounded to four places, the count
    behind each is exact."""
    return tuple(round(result[side] * result["n"]) for side in ("first", "second"))


def headline(base: dict[str, dict], tuned: dict[str, dict], tuned_label: str) -> str:
    seeds = _fresh_seeds(base)
    header = ["System", f"Fresh items, seed {seeds[0]}" if len(seeds) == 1 else "Fresh items, seeds pooled", "Fresh n"]
    for cell in headline_cells(base, ROWS[0][2], tuned)[1:]:
        header.append(f"{cell.title} (n = {cell.n})")
    rows = []
    for title, side, path in ROWS:
        cells = headline_cells(base if side == "base" else tuned, path, tuned if side == "base" else base)
        if path in (PASSED_WITHIN_LIMIT, COMPILED_WITHIN_LIMIT):
            cells = [
                cell if both_hold else replace(cell, passes=0, n=0)
                for cell, both_hold in zip(cells, _both_hold(base, tuned, path), strict=True)
            ]
            if not any(cell.n for cell in cells):
                continue
        fresh, *real = cells
        rows.append(
            [title.format(tuned=tuned_label), _cell(fresh.passes, fresh.n), f"{fresh.n:,}" if fresh.n else "–"]
            + [_cell(cell.passes, cell.n) for cell in real]
        )
    note = f"Pass rate with its 95% Wilson interval. Fresh items are generator items held out of training, {seeds_text(base)}.\n"
    return "## Headline pass rates\n\n" + _table(header, rows) + "\n" + note


def paired(
    compare: dict, title: str = "Paired change on the same items", base_label: str = "Base", tuned_label: str = "Tuned"
) -> str:
    rows, shown = [], set()
    for group, report in compare.items():
        members = tuple(report.get("labels", [group]))
        if members in shown:
            continue
        shown.add(members)
        for metric in PAIRED_METRICS:
            if not report.get(metric):
                continue
            r = report[metric]
            low, high = r["ci95"]
            change = f"{100 * r['diff']:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})"
            first, second = (_percent(passes, r["n"]) for passes in pair_counts(r))
            rows.append([group, metric, str(r["n"]), first, second, change])
    header = ["Set", "Metric", "Paired items", base_label, tuned_label, "Change, points (95% paired bootstrap)"]
    return f"## {title}\n\n" + _table(header, rows)


def _set3_runs(outs: list[Path], system: str) -> dict[str, dict]:
    path = set_dirs(outs)["set3"] / "set3" / system / "runs.jsonl"
    return {row["item_id"]: row for row in read_jsonl(path)}


def _first_attempt_passed(run: dict) -> bool:
    return run["passed_at"] == 1


def within_budget_compare(compare: dict, base_outs: list[Path], tuned_outs: list[Path], budget: dict) -> dict:
    """The compare report with its set3 group redone on the items that fit the completion budget, from the two runs'
    per-item results with the same paired bootstrap and the same left-out harness faults `evalcmd compare` uses."""
    over = set(budget["over_budget"]["set3"])
    base, tuned = _set3_runs(base_outs, "model"), _set3_runs(tuned_outs, "model")
    repair = _set3_runs(base_outs, "converter_then_model")

    def faulted(run: dict) -> bool:
        verdicts = run.get("verdicts") or []
        return bool(verdicts) and verdicts[-1]["failure"] in ("harness", "source", "transport")

    shared = sorted(i for i in (set(base) & set(tuned)) - over if not (faulted(base[i]) or faulted(tuned[i])))

    def scores(runs: dict, ids: list[str], within: int) -> list[float]:
        return [float(runs[i]["passed_at"] is not None and runs[i]["passed_at"] <= within) for i in ids]

    on_failures = [i for i in shared if not _first_attempt_passed(repair[i])]
    group = {
        "labels": ["set3"],
        "pass_at_1": paired_bootstrap(scores(base, shared, 1), scores(tuned, shared, 1)),
        f"pass_within_{ATTEMPTS}": paired_bootstrap(scores(base, shared, ATTEMPTS), scores(tuned, shared, ATTEMPTS)),
        "pass_at_1_on_converter_failures": paired_bootstrap(
            scores(base, on_failures, 1), scores(tuned, on_failures, 1)
        )
        if on_failures
        else None,
    }
    return {
        (WITHIN_BUDGET_LABEL if name == "set3" else name): group if name == "set3" else r
        for name, r in compare.items()
    }


def over_budget(budget: dict, base_outs: list[Path], tuned_outs: list[Path], tuned_label: str, record: dict) -> str:
    """Set 3's over-budget items with each system's first-attempt result, the frontier's from its record."""
    base, tuned = _set3_runs(base_outs, "model"), _set3_runs(tuned_outs, "model")
    repair = _set3_runs(base_outs, "converter_then_model")
    frontier_failed = set(record["pass_at_1"]["set3"]["failed"])

    def word(passed: bool) -> str:
        return "passed" if passed else "failed"

    items = [
        f"{i}: converter {word(_first_attempt_passed(repair[i]))}, base {word(_first_attempt_passed(base[i]))}, "
        f"{tuned_label} {word(_first_attempt_passed(tuned[i]))}, frontier {word(i not in frontier_failed)}"
        for i in budget["over_budget"]["set3"]
    ]
    return "## Over the output budget\n\n" + "; ".join(items) + ".\n"


def frontier(record: dict, budget: dict) -> str:
    over = set(budget["over_budget"]["set3"])
    rows = []
    for label, v in record["pass_at_1"].items():
        if label == "set3":
            n = v["n"] - len(over)
            passed = n - len(set(v["failed"]) - over)
            rows.append([WITHIN_BUDGET_LABEL, str(n), str(passed), f"{100 * passed / n:.1f}%"])
        else:
            rows.append([label, str(v["n"]), str(v["pass"]), f"{100 * v['rate']:.1f}%"])
    title = f"## Open reference: {record['model']} ({record['provider']}, {record['date']}), first attempt\n\n"
    note = (
        f"\nThis row ran with {record['settings']['max_tokens']:,} output tokens; the models ran with "
        f"{budget['completion_budget']:,}.\n"
    )
    return (
        title + _table(["Items", "n", "Passed", "Rate"], rows) + note + f"\nSpend: ${record['spend_usd_estimate']}.\n"
    )


def shortcuts() -> str:
    sizes = ", ".join(f"{w}×{h}" for w, h in SIZES)
    bands = ", ".join(f"{low}-{high} s" for low, high in TIME_BANDS)
    rows = [
        ["Hard-coded resolution", f"every item renders at {sizes}"],
        ["Hard-coded time", f"one time drawn from each band per item: {bands}"],
        [
            "Ignored mouse",
            f"mouse items render at positions drawn from {MOUSE_RANGE[0]}-{MOUSE_RANGE[1]} of each axis",
        ],
        [
            "Blank output",
            f"fresh items whose reference is blank (in every frame under {BLANK_SHARE:.0%} of pixels more than "
            f"{BLANK_LEVELS} levels from the median colour) are dropped at generation, so a blank port cannot match one",
        ],
        [
            "Frozen output",
            f"fresh items whose frames at different times differ by a mean of at most {STATIC_MEAN_ABS} level are "
            "dropped as static, so a frozen port fails the comparison at the other times",
        ],
        [
            "Ignored alpha",
            f"ports draw on an opaque viewport over a black clear colour, so alpha a < 1.0 draws c·a in place of c "
            f"and fails the comparison, except where the reference is near black and the error stays within "
            f"{PIXEL_TOLERANCE}/255 (measured on two shaders: runs/alpha_check.json)",
        ],
        [
            "Pass rule",
            f"every frame: {MIN_SHARE_WITHIN:.1%} of pixels within {PIXEL_TOLERANCE}/255, mean error ≤ {MAX_MEAN_ABS}",
        ],
    ]
    return "## Shortcuts the harness blocks\n\n" + _table(["Shortcut", "How the check blocks it"], rows)


def _totals_table(title: str, totals: dict) -> str:
    columns = sorted({key for value in totals.values() for key in value})
    rows = [[name, *(str(value.get(c, "")) for c in columns)] for name, value in totals.items()]
    return f"### {title}\n\n" + _table(["Group", *columns], rows)


def validation(results: Path) -> str:
    rule = json.loads((results / "pass_rule_validation.json").read_text())
    cross = json.loads((results / "cross_host.json").read_text())
    agreeing = sum(
        all(v for k, v in pair.items() if k.startswith(("verdict_", "same_host_"))) for pair in cross.values()
    )
    rows = [
        ["Hand ports judged", str(rule["pairs"])],
        ["Controls counted", str(rule["controls_counted"])],
        ["False fails", f"{len(rule['false_fails'])} ({rule['false_fail_rate']:.2%})"],
        ["False passes", f"{len(rule['false_passes'])} ({rule['false_pass_rate']:.2%})"],
        ["Controls set aside (no visible change)", str(len(rule["void_controls"]))],
        ["Cross-host pairs agreeing (Zen 3 against Zen 5)", f"{agreeing} of {len(cross)}"],
    ]
    out = "## Validating the pass rule\n\n" + _table(["Check", "Result"], rows) + "\n"
    for name, title in (("positive_controls", "Pixel-changing rewrites"), ("rounding_controls", "Rounding controls")):
        out += _totals_table(title, json.loads((results / f"{name}.json").read_text())["totals"]) + "\n"
    return out


def by_construct(base: dict[str, dict], tuned: dict[str, dict], tuned_label: str) -> tuple[str, list]:
    pooled_rows = {}
    for side, sets in (("base", base), ("tuned", tuned)):
        for label in _fresh_labels(sets):
            for construct, c in sets[label]["model"]["by_construct"].items():
                passes, n = pooled_rows.setdefault(construct, {}).get(side, (0, 0))
                pooled_rows[construct][side] = (passes + round(c["pass_at_1"] * c["n"]), n + c["n"])
    rows, points = [], []
    for construct in sorted(pooled_rows):
        b, t = pooled_rows[construct].get("base", (0, 0)), pooled_rows[construct].get("tuned", (0, 0))
        rows.append([construct, str(t[1]), _cell(*b), _cell(*t)])
        if b[1] and t[1]:
            points.append((construct, b[0] / b[1], t[0] / t[1]))
    header = ["Construct", "Items", "Base, first attempt", f"{tuned_label}, first attempt"]
    return "## First-attempt pass by construct (fresh items)\n\n" + _table(header, rows), points


def general(verdict: dict) -> tuple[str, list]:
    rows, points = [], []
    for arm, r in verdict.items():
        if not isinstance(r, dict) or "diff" not in r:
            continue
        low, high = r["ci95"]
        rows.append(
            [
                arm,
                str(r["n"]),
                f"{r['first']:.3f}",
                f"{r['second']:.3f}",
                f"{r['diff']:+.3f} ({low:+.3f} to {high:+.3f})",
            ]
        )
        points.append((arm, r["diff"], (low, high)))
    header = ["Skill", "Items", "Base", "Tuned", "Change (95% paired bootstrap)"]
    return "## General skills, base against tuned\n\n" + _table(header, rows), points


def platforms(rows: list[dict]) -> str:
    for row in rows:
        if any(ch.isdigit() for ch in row["spend"]) and not row["source"]:
            raise ValueError(f"{row['platform']}: every number needs the record it comes from")
    table = [[r["platform"], r["used_for"], r["spend"], f"`{r['source']}`" if r["source"] else ""] for r in rows]
    return "## Platforms used\n\n" + _table(["Platform", "Used for", "Spend", "Record"], table)


def third_party(rows: list[dict], set3: list[dict]) -> str:
    table = [[r["name"], r["version"], r["licence"], r["use"], r["url"]] for r in rows]
    out = "## Third-party materials\n\n" + _table(["Material", "Version", "Licence", "Use", "Link"], table)
    shaders = [[i["id"], i["author"], i["license"], i["source_url"]] for i in set3]
    return out + "\n### Real shaders in set 3\n\n" + _table(["Item", "Author", "Licence", "Source"], shaders)


def reproduce(model: str, base_model: str) -> str:
    return f"""## How to reproduce

The submission's eval command, on the tuned model and then on the base model:

```bash
bash postluminal/eval/run.sh {model} "1 2 3"
bash postluminal/eval/run.sh {base_model} "1 2 3"
```

The vLLM server it expects, in Docker-host mode it starts this itself:

```bash
{server_command(model)}
```

Retraining from the published rows:

```bash
bash postluminal/scripts/retrain.sh /path/to/out
```
"""


def _svg(width: int, height: int, body: list[str]) -> str:
    head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
    head += 'font-family="system-ui, sans-serif" font-size="13">'
    return "\n".join([head, f'<rect width="{width}" height="{height}" fill="#ffffff"/>', *body, "</svg>"]) + "\n"


def bars_svg(title: str, groups: list[str], series: list[tuple[str, list[float]]]) -> str:
    """Grouped horizontal bars of rates in [0, 1], one row group per label."""
    left, right, bar, gap = 230, 70, 14, 10
    width = 760
    height = 50 + len(groups) * (len(series) * bar + gap) + 30
    scale = width - left - right
    body = [f'<text x="16" y="24" font-weight="600">{escape(title)}</text>']
    y = 44
    for index, group in enumerate(groups):
        body.append(
            f'<text x="{left - 8}" y="{y + len(series) * bar / 2 + 4}" text-anchor="end">{escape(group)}</text>'
        )
        for (name, values), colour in zip(series, SERIES_COLOURS, strict=False):
            value = values[index]
            body.append(
                f'<rect x="{left}" y="{y}" width="{value * scale:.1f}" height="{bar - 2}" fill="{colour}">'
                f"<title>{escape(name)}: {value:.1%}</title></rect>"
            )
            body.append(
                f'<text x="{left + value * scale + 4:.1f}" y="{y + bar - 4}" font-size="11">{value:.0%}</text>'
            )
            y += bar
        y += gap
    legend_x = left
    for (name, _), colour in zip(series, SERIES_COLOURS, strict=False):
        body.append(f'<rect x="{legend_x}" y="{y + 6}" width="10" height="10" fill="{colour}"/>')
        body.append(f'<text x="{legend_x + 14}" y="{y + 15}">{escape(name)}</text>')
        legend_x += 14 + 8 * len(name) + 24
    return _svg(width, height, body)


def interval_svg(title: str, points: list[tuple[str, float, tuple[float, float]]]) -> str:
    """Point estimates with 95% intervals around a zero line."""
    left, right, row = 160, 40, 28
    width = 640
    height = 60 + len(points) * row
    span = max([0.05, *(max(abs(low), abs(high)) for _, _, (low, high) in points)])
    scale = (width - left - right) / (2 * span)
    zero = left + span * scale
    body = [f'<text x="16" y="24" font-weight="600">{escape(title)}</text>']
    body.append(
        f'<line x1="{zero:.1f}" y1="36" x2="{zero:.1f}" y2="{height - 12}" stroke="#8a8f98" stroke-dasharray="3 3"/>'
    )
    for index, (name, value, (low, high)) in enumerate(points):
        y = 50 + index * row
        body.append(f'<text x="{left - 10}" y="{y + 4}" text-anchor="end">{escape(name)}</text>')
        body.append(
            f'<line x1="{zero + low * scale:.1f}" y1="{y}" x2="{zero + high * scale:.1f}" y2="{y}" '
            'stroke="#5b7fd6" stroke-width="2"/>'
        )
        body.append(
            f'<circle cx="{zero + value * scale:.1f}" cy="{y}" r="4" fill="#1f3f8f"><title>{value:+.3f}</title></circle>'
        )
    return _svg(width, height, body)


def _rates(sets: dict[str, dict], path: tuple[str, ...], real: list[tuple[str, str]]) -> list[float]:
    passes, n = pooled(sets, path)
    return [passes / n if n else 0.0, *(_rate(_real_view(sets, label, title)[1], path) for label, title in real)]


def _build(args: argparse.Namespace) -> int:
    require_comparable(args.base, args.tuned)
    args.out.mkdir(parents=True, exist_ok=True)
    base, tuned = load_sets(args.base), load_sets(args.tuned)
    sections = {"headline.md": headline(base, tuned, args.tuned_label)}
    budget = load_budget()
    record = json.loads((PROJECT_DIR / "runs" / "frontier.json").read_text())
    sections["headline.md"] += "\n" + over_budget(budget, args.base, args.tuned, args.tuned_label, record)
    if args.compare:
        compare = within_budget_compare(json.loads(args.compare.read_text()), args.base, args.tuned, budget)
        sections["headline.md"] += "\n" + paired(compare, tuned_label=args.tuned_label)
    sections["headline.md"] += "\n" + frontier(record, budget)
    sections["validation.md"] = validation(PROJECT_DIR / "results")
    sections["shortcuts.md"] = shortcuts()
    sections["by_construct.md"], construct_points = by_construct(base, tuned, args.tuned_label)
    figures = {}
    if args.general:
        sections["general.md"], general_points = general(json.loads(args.general.read_text()))
        figures["general.svg"] = interval_svg("General skills: tuned minus base", general_points)
    if args.ablation:
        sections["ablation.md"] = paired(json.loads(args.ablation.read_text()), title="Ablation")
    platforms_path = PROJECT_DIR / "runs" / "platforms.json"
    if platforms_path.exists():
        sections["platforms.md"] = platforms(json.loads(platforms_path.read_text()))
    third_party_path = PROJECT_DIR / "runs" / "third_party.json"
    if third_party_path.exists():
        set3 = read_jsonl(PROJECT_DIR / "evalsets" / "set3.jsonl")
        sections["third_party.md"] = third_party(json.loads(third_party_path.read_text()), set3)
    sections["reproduce.md"] = reproduce(args.model, args.base_model)
    real = _real_labels(base, tuned)
    groups = ["Fresh items", *(title for _, title in real)]
    series = [
        ("Converter", _rates(base, ("converter", "pass_at_1"), real)),
        ("Base model", _rates(base, ("model", "pass_at_1"), real)),
        (args.tuned_label, _rates(tuned, ("model", "pass_at_1"), real)),
    ]
    figures["pass_rates.svg"] = bars_svg("First-attempt pass rate", groups, series)
    names = [name for name, _, _ in construct_points]
    by_series = [
        ("Base model", [b for _, b, _ in construct_points]),
        (args.tuned_label, [t for _, _, t in construct_points]),
    ]
    figures["by_construct.svg"] = bars_svg("First-attempt pass by construct, fresh items", names, by_series)
    for name, text in {**sections, **figures}.items():
        (args.out / name).write_text(text)
    print(json.dumps({"out": str(args.out), "files": sorted({**sections, **figures})}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.facts")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="write the fact sections and figures")
    build.add_argument("--base", type=Path, nargs="+", required=True, help="the base model's eval output directories")
    build.add_argument(
        "--tuned", type=Path, nargs="+", required=True, help="the tuned model's eval output directories"
    )
    build.add_argument("--tuned-label", required=True)
    build.add_argument("--compare", type=Path, help="evalcmd compare's report, base against tuned")
    build.add_argument("--general", type=Path, help="the general-skills verdict")
    build.add_argument("--ablation", type=Path, help="evalcmd compare's report for the ablation pair")
    build.add_argument("--model", required=True, help="the Hub id the reproduction section names")
    build.add_argument("--base-model", required=True)
    # The package's common argparse ending; a helper for it would only forward.
    # jscpd:ignore-start  # noqa: ERA001
    build.add_argument("--out", type=Path, required=True)
    build.set_defaults(handler=_build)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
# jscpd:ignore-end  # noqa: ERA001
