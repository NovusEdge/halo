from pathlib import Path

import pytest

from postluminal.evalsets import MANIFEST, MAX_FILE_BYTES, manifest_mismatches
from postluminal.records import read_jsonl

EVALSETS = Path(__file__).parents[1] / "evalsets"
pytestmark = pytest.mark.skipif(not (EVALSETS / MANIFEST).exists(), reason="the eval sets are not frozen yet")


def test_frozen_files_are_unchanged():
    assert manifest_mismatches(EVALSETS) == []


def test_ids_are_unique_across_sets_and_committed_files_are_small():
    seen: set[str] = set()
    for name in ("set1.jsonl", "probe.jsonl", "set2.jsonl", "set3.jsonl"):
        if (EVALSETS / name).exists():
            ids = [item["id"] for item in read_jsonl(EVALSETS / name)]
            assert len(ids) == len(set(ids)) and not seen & set(ids)
            seen |= set(ids)
    committed = [p for p in EVALSETS.rglob("*") if p.is_file() and "work" not in p.relative_to(EVALSETS).parts]
    assert all(p.stat().st_size < MAX_FILE_BYTES for p in committed)


def test_quick_eval_is_drawn_from_set_1():
    set1 = {item["id"] for item in read_jsonl(EVALSETS / "set1.jsonl")}
    quick = [item["id"] for item in read_jsonl(EVALSETS / "quick.jsonl")]
    assert len(quick) == 50 and set(quick) <= set1
