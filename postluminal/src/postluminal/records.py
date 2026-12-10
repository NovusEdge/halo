"""JSONL records: generator and eval-set items, model replies (port rows) and verdicts."""

import json
from collections.abc import Iterable
from pathlib import Path


def partial_path(path: Path) -> Path:
    """Where a JSONL file is written before it is renamed onto `path`, so a reader never sees a short file there."""
    return path.with_name(path.name + ".partial")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_path(path)
    with partial.open("w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    partial.replace(path)
