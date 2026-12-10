"""Judges positive and negative controls under the strict and original thresholds, and widens the strict ones if a positive fails.

Usage: sweep_thresholds.py POSITIVES_JSON... --negatives PASS_RULE_VALIDATION_JSON [--out OUT_JSON]
A positives file is a positive_controls.json or a cross_host.json.
"""

import argparse
import json
from pathlib import Path

from postluminal.score import ORIGINAL, STRICT
from postluminal.sweep import load_negatives, load_positives, smallest_widening, summarize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("positives", nargs="+", type=Path)
    parser.add_argument("--negatives", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    positives, negatives = load_positives(args.positives), load_negatives(args.negatives)
    report = {"strict": summarize(positives, negatives, STRICT), "original": summarize(positives, negatives, ORIGINAL)}
    if report["strict"]["false_fails"]:
        widening = smallest_widening(positives)
        if widening is None:
            report["widening"] = {"found": False, "still_failing_under_original": report["original"]["false_fails"]}
        else:
            thresholds = tuple(widening["thresholds"].values())
            report["widening"] = {"found": True, **widening, "negatives": summarize(positives, negatives, thresholds)}
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
