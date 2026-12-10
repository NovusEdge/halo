import json

import pytest

from postluminal import cards, create_data, create_eval, evalsets, shadereval
from postluminal.cli import convert_rows
from postluminal.create_data import main as create_data_main
from postluminal.llm import Request, write_requests
from postluminal.prompts import extract_port
from postluminal.records import read_jsonl, write_jsonl
from postluminal.sft_data import ROW_KEYS, build_row, fenced

SOURCE = "void mainImage(out vec4 fragColor, in vec2 fragCoord) {\n    fragColor = vec4(0.25, 0.5, 0.75, 1.0);\n}\n"
PROGRAMS = [
    {
        "id": f"p{i}",
        "url": f"https://www.shadertoy.com/view/p{i}",
        "author": f"author{i}",
        "license": "mit",
        "header_comment": f"// MIT {i}",
        "image_code": SOURCE.replace("0.25", f"0.{i}") if i else SOURCE + "uniform vec4 iMouse;\n",
    }
    for i in range(3)
]


def _port(n: int) -> str:
    return f"void fragment() {{ COLOR = vec4({n}.0, {n}.5); }}\n"


def test_program_candidates_are_loop_items_with_their_attribution_and_a_seed_block_of_their_own():
    items = shadereval.program_candidates(PROGRAMS)
    assert [item["id"] for item in items] == ["sr-p0", "sr-p1", "sr-p2"]
    first = items[0]
    assert (first["set"], first["source"], first["parts"]) == ("r", PROGRAMS[0]["image_code"], [])
    assert (first["author"], first["source_url"], first["license"], first["license_header"]) == (
        "author0",
        "https://www.shadertoy.com/view/p0",
        "mit",
        "// MIT 0",
    )
    assert first == evalsets.candidate_item(
        "sr-p0", "r", first["seed"], PROGRAMS[0]["image_code"],
        author="author0", source_url=first["source_url"], license="mit", license_header="// MIT 0",
    )  # fmt: skip
    taken = [
        evalsets.SET2_SEED_BASE,
        evalsets.SET3_SEED_BASE,
        evalsets.SET4_SEED_BASE,
        create_eval.FS_SEED_BASE,
        create_eval.MAT_SEED_BASE,
        create_eval.EDIT_SEED_BASE,
        create_data.MAT_TEACHER_SEED_BASE,
        create_data.EDIT_TEACHER_SEED_BASE,
    ]
    seeds = {item["seed"] for item in shadereval.program_candidates(PROGRAMS * 100)}
    assert not any(base <= seed < base + 10_000 for base in taken for seed in seeds)


def _verdict(item_id, passed):
    return {"item_id": item_id, "passed": passed, "compiled": True, "failure": None if passed else "mismatch",
            "feedback": "off", "worst_share_within": 1.0, "worst_mean_abs": 0.0}  # fmt: skip


def _write_system(directory, attempts, *, from_attempt=1):
    """`attempts` maps an item to its (port, passed) tries; attempt 1 of the converter system has no reply file."""
    write_jsonl(
        directory / "runs.jsonl",
        [
            {"item_id": item_id, "constructs": [], "verdicts": [_verdict(item_id, ok) for _, ok in tries]}
            for item_id, tries in attempts.items()
        ],
    )
    for k in range(from_attempt, max(len(tries) for tries in attempts.values()) + 1):
        write_jsonl(
            directory / f"attempt{k}.jsonl",
            [
                {"id": item_id, "raw": fenced(tries[k - 1][0])}
                for item_id, tries in attempts.items()
                if len(tries) >= k
            ],
        )


def _fixer_files(set_dir):
    fixer = set_dir / "fixer"
    write_requests(fixer / "attempt1.requests.jsonl", [Request("d", [], 0)])
    write_jsonl(fixer / "attempt1.jsonl", [{"id": "d", "raw": fenced(_port(7)), "model": "fx", "temperature": 0.0}])
    write_jsonl(fixer / "attempt1.verdicts.jsonl", [_verdict("d", True)])


@pytest.fixture
def run_dir(tmp_path):
    """Six items: a the converter passes; b the converter's repair passes; c only the model alone passes; d only the
    fixer; e nothing; f rounding-fragile, passed only by a model port that does not mirror its source."""
    items = [
        {"id": i, "source": SOURCE, "seed": n, "uses_mouse": False, "constructs": [], "set": "r", "parts": [],
         "rounding_fragile": i == "f", "author": f"by-{i}", "source_url": f"https://x/{i}", "license": "mit",
         "license_header": f"// {i}"}
        for n, i in enumerate("abcdef")
    ]  # fmt: skip
    set_dir = tmp_path / "run" / "r"
    write_jsonl(set_dir / "items.jsonl", items)
    fail = [(_port(0), False)]
    _write_system(
        set_dir / "converter_then_model",
        {
            "a": [("", True)],
            "b": [("", False), (_port(1), True)],
            "c": [("", False), *fail * 2],
            "d": [("", False), *fail * 2],
            "e": [("", False), *fail * 2],
            "f": [("", False), *fail * 2],
        },
        from_attempt=2,
    )
    _write_system(
        set_dir / "model",
        {
            "a": [(_port(2), True)],
            "b": [(_port(3), True)],
            "c": [*fail * 4, (_port(4), True)],
            "d": fail * 3,
            "e": fail * 3,
            "f": [("uniform float x;\nvoid fragment() { x = 1.0; }\n", True)],
        },
    )
    _fixer_files(set_dir)
    return tmp_path / "run"


def _port_of(row):
    return row["prompt"][-1]["content"]


def test_a_rows_pass_comes_from_the_converter_then_the_models_repairs_then_the_model_then_the_fixer(run_dir):
    set_dir = run_dir / "r"
    items = read_jsonl(set_dir / "items.jsonl")
    chosen = shadereval.chosen_ports(set_dir, items, model="m", fixer_model="fx", origin="top")
    assert sorted(chosen) == ["a", "b", "c", "d", "f"]
    converted = extract_port(convert_rows(items, "top")[0]["raw"])
    assert (chosen["a"]["port"], chosen["a"]["target_source"], chosen["a"]["teacher_model"]) == (
        converted,
        "converter",
        None,
    )
    assert (chosen["b"]["port"], chosen["b"]["target_source"], chosen["b"]["attempt"]) == (_port(1), "model", 2)
    assert (chosen["c"]["port"], chosen["c"]["target_source"], chosen["c"]["attempt"]) == (_port(4), "model", 5)
    assert (chosen["d"]["port"], chosen["d"]["target_source"], chosen["d"]["teacher_model"]) == (
        _port(7),
        "teacher",
        "fx",
    )


def test_rows_without_a_fixer_directory_use_the_other_two_systems(run_dir):
    for path in (run_dir / "r" / "fixer").iterdir():
        path.unlink()
    (run_dir / "r" / "fixer").rmdir()
    items = read_jsonl(run_dir / "r" / "items.jsonl")
    assert "d" not in shadereval.chosen_ports(run_dir / "r", items, model="m", fixer_model="fx", origin="top")


def test_the_fixer_files_must_be_the_named_fixers(run_dir):
    items = read_jsonl(run_dir / "r" / "items.jsonl")
    with pytest.raises(ValueError, match="answered by fx, not other"):
        shadereval.chosen_ports(run_dir / "r", items, model="m", fixer_model="other", origin="top")


@pytest.fixture
def recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(create_data, "RUNS_FILE", tmp_path / "create_data.json")
    report = tmp_path / "r_neardup.json"
    report.write_text(json.dumps({"items": {"items": 8, "dropped": 2}}))
    return report


def test_the_rows_command_writes_rows_attribution_and_counts(run_dir, recorded, tmp_path, capsys):
    out_dir = tmp_path / "out"
    argv = ["rows", "--run-dir", str(run_dir), "--model-name", "m", "--fixer-model", "fx"]
    assert shadereval.main([*argv, "--neardup-report", str(recorded), "--out-dir", str(out_dir)]) == 0
    rows = read_jsonl(out_dir / "rows.jsonl")
    assert [row["item_id"] for row in rows] == ["a", "b", "c", "d"]
    assert all(set(row) == set(ROW_KEYS) and row["dataset_source"] == "shadereval" for row in rows)
    assert [row["target_source"] for row in rows] == ["converter", "model", "model", "teacher"]
    assert _port_of(rows[1]) == fenced(_port(1))
    assert read_jsonl(out_dir / "attribution.jsonl")[3] == {
        "id": "port-d", "item_id": "d", "author": "by-d", "source_url": "https://x/d", "license": "mit",
        "license_header": "// d",
    }  # fmt: skip
    counts = json.loads((tmp_path / "create_data.json").read_text())["rows_r"]
    assert counts["passed_by_source"] == {"converter": 1, "model": 3, "fixer": 1}
    assert (counts["items_built"], counts["near_dup_dropped"], counts["items_evaluated"]) == (8, 2, 6)
    assert (counts["dropped_by_mirror_filter"], counts["rows"]) == (1, 4)
    assert counts["row_size"]["over_8192_tokens"] == 0 and "characters" in counts["row_size"]["unit"]


def test_rows_keep_only_the_licences_the_dataset_carries_and_count_the_rest():
    licences = {"a": "mit", "b": "cc-by-4.0", "c": "cc0-1.0", "d": "cc-by-3.0", "e": "isc", "f": "libpng"}
    pairs = [{"item": {"id": i, "license": licence}} for i, licence in licences.items()]
    kept, dropped = shadereval.licensed_for_rows(pairs)
    assert [pair["item"]["id"] for pair in kept] == ["a", "c", "e", "f"]
    assert dropped == {"cc-by-4.0": 1, "cc-by-3.0": 1}


def test_row_size_counts_the_rows_past_each_token_limit_in_characters():
    long_row = {"prompt": [{"role": "user", "content": "x" * (8192 * 3 + 1)}]}
    short_row = {"prompt": [{"role": "user", "content": "x"}]}
    size = shadereval.size_in_chars([long_row, short_row])
    assert (size["over_8192_tokens"], size["over_16384_tokens"], size["max"]) == (1, 0, 8192 * 3 + 1)


def _row(row_id, item_id):
    return build_row(row_id, "port", [{"role": "user", "content": "q"}], item_id=item_id, seed=1)


@pytest.fixture
def assembly(tmp_path, monkeypatch):
    monkeypatch.setattr(create_data, "WORK", tmp_path / "work")
    monkeypatch.setattr(create_data, "RUNS_FILE", tmp_path / "create_data.json")
    for stage in create_data.ROW_STAGES:
        write_jsonl(create_data.WORK / stage / "rows.jsonl", [])
    write_jsonl(tmp_path / "evalsets" / "set4.jsonl", [{"id": "s4-0001"}])
    monkeypatch.setattr(create_data.evalsets, "EVALSETS_DIR", tmp_path / "evalsets")
    (tmp_path / "themes.json").write_text(json.dumps({"reserved": []}))
    monkeypatch.setattr(create_data, "MATERIAL_THEMES_PATH", tmp_path / "themes.json")
    write_jsonl(tmp_path / "base.jsonl", [_row("base-1", "gp-1")])
    return tmp_path


def _assemble_with(tmp_path, *also):
    argv = ["rows", "--base", str(tmp_path / "base.jsonl"), "--out", str(tmp_path / "train.jsonl")]
    return create_data_main([*argv, *[arg for path in also for arg in ("--also", str(path))]])


def test_also_adds_a_late_sets_rows_and_leaving_it_out_changes_nothing_else(assembly):
    write_jsonl(assembly / "late.jsonl", [_row("port-sr-1", "sr-1")])
    assert _assemble_with(assembly) == 0
    assert [row["id"] for row in read_jsonl(assembly / "train.jsonl")] == ["base-1"]
    assert _assemble_with(assembly, assembly / "late.jsonl") == 0
    assert [row["id"] for row in read_jsonl(assembly / "train.jsonl")] == ["base-1", "port-sr-1"]


def test_an_also_file_is_held_to_the_same_checks_as_every_other_row(assembly):
    write_jsonl(assembly / "late.jsonl", [_row("port-s4-0001", "s4-0001")])
    with pytest.raises(ValueError, match="eval item.*port-s4-0001"):
        _assemble_with(assembly, assembly / "late.jsonl")
    write_jsonl(assembly / "late.jsonl", [_row("base-1", "sr-1")])
    with pytest.raises(ValueError, match="share an id"):
        _assemble_with(assembly, assembly / "late.jsonl")
    with pytest.raises(FileNotFoundError):
        _assemble_with(assembly, assembly / "missing.jsonl")


def test_the_ports_card_lists_each_shadertoy_rows_author_source_and_licence(tmp_path):
    attribution = tmp_path / "attribution.jsonl"
    write_jsonl(
        attribution,
        [
            {"id": "port-sr-b", "item_id": "sr-b", "author": "iq", "source_url": "https://www.shadertoy.com/view/b",
             "license": "mit", "license_header": "// MIT"},
            {"id": "port-sr-a", "item_id": "sr-a", "author": "bob", "source_url": "https://www.shadertoy.com/view/a",
             "license": "cc0-1.0", "license_header": ""},
        ],
    )  # fmt: skip
    extra = {"rows": {"sft": 5}, "generated_with": ["x"]}
    text = cards.card("ports", tmp_path, extra | {"attribution": str(attribution)})
    assert "| `sr-a` | bob | cc0-1.0 | <https://www.shadertoy.com/view/a> |" in text
    assert "| `sr-b` | iq | mit | <https://www.shadertoy.com/view/b> |" in text
    assert text.index("sr-a") < text.index("sr-b") and "no Shadertoy shader is in the rows" not in text
    assert "no Shadertoy shader is in the rows" in cards.card("ports", tmp_path, extra)
