import pytest

from postluminal.cli import main, score_file
from postluminal.records import read_jsonl, write_jsonl


def test_convert_writes_port_rows_and_refusals(tmp_path):
    items = tmp_path / "items.jsonl"
    write_jsonl(
        items,
        [
            {
                "id": "a",
                "source": "void mainImage(out vec4 fragColor, in vec2 fragCoord) { fragColor = vec4(fract(iTime)); }",
            },
            {"id": "b", "source": "void main() {}"},
        ],
    )
    assert main(["convert", "--items", str(items), "--out", str(tmp_path / "ports.jsonl")]) == 0
    rows = read_jsonl(tmp_path / "ports.jsonl")
    assert [r["id"] for r in rows] == ["a", "b"] and rows[0]["system"] == "converter"
    assert "fract(TIME)" in rows[0]["raw"] and rows[0]["error"] is None
    assert rows[1]["raw"] is None and "mainImage" in rows[1]["error"]


def test_gen_refuses_training_items_until_the_eval_sets_are_frozen(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("postluminal.cli.EVALSETS_DIR", tmp_path)
    args = ["gen", "--split", "train", "--seed", "100", "--count", "1", "--out", str(tmp_path / "t.jsonl")]
    assert main(args) == 2 and "MANIFEST.json is missing" in capsys.readouterr().err
    assert not (tmp_path / "t.jsonl").exists()


def test_a_score_run_that_dies_leaves_no_file_under_the_final_name(tmp_path, monkeypatch):
    def dies(jobs, **kwargs):
        yield from ()
        raise RuntimeError("box lost")

    monkeypatch.setattr("postluminal.cli.score_jobs", dies)
    write_jsonl(tmp_path / "ports.jsonl", [])
    out = tmp_path / "verdicts.jsonl"
    with pytest.raises(RuntimeError, match="box lost"):
        score_file([], tmp_path / "ports.jsonl", out, workers=1, cache=tmp_path / "ref", timeout_s=1.0)
    assert not out.exists()


def test_write_jsonl_renames_a_finished_file_onto_the_name(tmp_path):
    def rows():
        yield {"a": 1}
        raise RuntimeError("half way")

    with pytest.raises(RuntimeError):
        write_jsonl(tmp_path / "out.jsonl", rows())
    assert not (tmp_path / "out.jsonl").exists()
