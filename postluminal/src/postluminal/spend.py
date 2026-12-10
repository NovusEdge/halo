"""Plan 3's Modal cap, checked on the laptop before every stage starts.

Spent is this month's billing report less the baseline Task 0 recorded. The report trails running work, so every stage
also reserves its most expensive outcome, its timeout at full price, until BILLING_LAG_H after the stage ended (or after
its timeout, when nobody marked it ended). A stage starts only while spent + open reservations + its own reservation
stay within CAP_USD.
Module CLI: `python3 -m postluminal.spend {baseline,status}`.
"""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from postluminal import PROJECT_DIR

# Set by the owner's word (180 on 2026-12-06, 190 on 2026-12-08); stays under the $230 credit and Modal's $200 limit.
CAP_USD = 190.0
LEDGER = PROJECT_DIR / "runs" / "plan3_spend.json"
# The billing report trails the work it bills; a stage keeps its reservation this long after it ended.
BILLING_LAG_H = 1
MODAL = "modal"
# `modal billing rates` on 2026-12-06: one H100, one CPU core and one GiB of memory, per hour.
H100_HOUR = 4.29
CORE_HOUR = 0.0473
GIB_HOUR = 0.008


def stage_usd(hours: float, *, h100s: int = 0, cores: float = 0, memory_gib: float = 0) -> float:
    return round(hours * (h100s * H100_HOUR + cores * CORE_HOUR + memory_gib * GIB_HOUR), 2)


def billing_report(run: Callable = subprocess.run) -> list[dict]:
    done = run(
        [MODAL, "billing", "report", "--for", "this month", "--json"], capture_output=True, text=True, check=True
    )
    return json.loads(done.stdout)


def month_total(rows: list[dict]) -> float:
    return round(sum(float(row["cost"]) for row in rows), 4)


def _holds_until(stage: dict) -> float:
    end = stage.get("ended", stage["started"] + stage["hours"] * 3600)
    return end + BILLING_LAG_H * 3600


def open_reservations(ledger: dict, now: float) -> float:
    return round(sum(s["usd"] for s in ledger["stages"] if now < _holds_until(s)), 2)


def _write_ledger(path: Path, ledger: dict) -> None:
    """Whole file or nothing: a reader never sees a half-written ledger."""
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(ledger, indent=2) + "\n")
    os.replace(partial, path)


@contextmanager
def _locked(ledger_path: Path) -> Iterator[None]:
    """Holds an exclusive flock on a sibling file, so concurrent reserves and ends run one after the other."""
    with ledger_path.with_name(ledger_path.name + ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _read_ledger(ledger_path: Path) -> dict:
    if not ledger_path.exists():
        raise SystemExit(f"{ledger_path} is missing; record the baseline first: python3 -m postluminal.spend baseline")
    return json.loads(ledger_path.read_text())


def reserve(name: str, hours: float, usd: float, *, ledger_path: Path = LEDGER, run=subprocess.run, now=None) -> dict:
    """Records the stage and returns the totals with its `stage_id`, or exits without recording when it would cross
    CAP_USD."""
    now = time.time() if now is None else now
    _read_ledger(ledger_path)
    with _locked(ledger_path):
        ledger = _read_ledger(ledger_path)
        spent = round(month_total(billing_report(run)) - ledger["modal_baseline_usd"], 2)
        reserved = open_reservations(ledger, now)
        totals = {"spent": spent, "reserved": reserved, "stage": usd, "cap": CAP_USD}
        if spent + reserved + usd > CAP_USD:
            raise SystemExit(f"refusing {name}: it would cross the Modal cap: {json.dumps(totals)}")
        stage_id = uuid.uuid4().hex[:8]
        ledger["stages"].append({"id": stage_id, "name": name, "hours": hours, "usd": usd, "started": now})
        _write_ledger(ledger_path, ledger)
    return totals | {"stage_id": stage_id}


def end_stage(stage_id: str, *, ledger_path: Path = LEDGER, now=None) -> None:
    """Marks the stage finished; its reservation then lapses BILLING_LAG_H later instead of at its timeout."""
    now = time.time() if now is None else now
    with _locked(ledger_path):
        ledger = _read_ledger(ledger_path)
        for stage in ledger["stages"]:
            # Stages reserved before ids existed (Task 9's setup smoke) have none.
            if stage.get("id") == stage_id:
                stage["ended"] = now
        _write_ledger(ledger_path, ledger)


def reserve_stage(name: str, hours: float, **resources) -> str:
    """Reserves a stage priced at its timeout, prints the totals and returns its id for `end_stage`."""
    totals = reserve(name, hours, stage_usd(hours, **resources))
    print(json.dumps({"modal_spend": totals}))
    return totals["stage_id"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m postluminal.spend")
    parser.add_argument("command", choices=["baseline", "status"])
    args = parser.parse_args(argv)
    total = month_total(billing_report())
    if args.command == "baseline":
        if LEDGER.exists():
            print(f"{LEDGER} exists; the baseline is recorded once", file=sys.stderr)
            return 2
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        _write_ledger(LEDGER, {"modal_baseline_usd": total, "recorded": time.time(), "stages": []})
        print(json.dumps({"modal_baseline_usd": total}))
        return 0
    ledger = json.loads(LEDGER.read_text())
    spent = round(total - ledger["modal_baseline_usd"], 2)
    print(json.dumps({"spent": spent, "reserved": open_reservations(ledger, time.time()), "cap": CAP_USD}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
