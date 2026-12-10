import json

import pytest

from postluminal import facts
from postluminal.render_spec import SIZES, render_spec_for
from postluminal.score import PIXEL_TOLERANCE


def _summary(out, sets, **settings):
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps({"sets": sets, **settings}))


def _set(n, model, converter=0.5, within3=None, by_construct=None, compiled10=None, passed10=None):
    return {
        "n": n,
        "converter": {"pass_at_1": converter, "by_construct": {}},
        "model": {
            "n": n,
            "pass_at_1": model,
            "pass_within": {"3": within3 or model} | ({} if compiled10 is None else {"10": passed10 or model}),
            "by_construct": by_construct or {},
        }
        | ({} if compiled10 is None else {"compiled_within": {"3": compiled10 / 2, "10": compiled10}}),
        "converter_then_model": {"n": n, "pass_at_1": converter, "pass_within": {"3": 0.9}},
    }


def test_fresh_rate_weights_sets_by_size(tmp_path):
    _summary(tmp_path / "s1", {"fresh-s1": _set(100, 0.5)})
    _summary(tmp_path / "s2", {"fresh-s2": _set(300, 0.1)})
    sets = facts.load_sets([tmp_path / "s1", tmp_path / "s2"])
    passes, n = facts.pooled(sets, ("model", "pass_at_1"))
    assert (passes, n) == (80, 400)


def test_headline_rows_carry_wilson_intervals(tmp_path):
    _summary(tmp_path / "b", {"fresh-s1": _set(100, 0.25), "set3": _set(27, 0.111)})
    _summary(tmp_path / "t", {"fresh-s1": _set(100, 0.75), "set3": _set(27, 0.5)})
    table = facts.headline(facts.load_sets([tmp_path / "b"]), facts.load_sets([tmp_path / "t"]), "Postluminal")
    assert "| Postluminal, first attempt | 75.0% (65.7-82.5) |" in table
    assert "Set 3" in table and "n = 27" in table


def test_headline_note_names_the_seeds_the_fresh_labels_hold(tmp_path):
    _summary(tmp_path / "one", {"fresh-s1": _set(600, 0.3)})
    _summary(
        tmp_path / "three",
        {"fresh-s1": _set(600, 0.3), "fresh-s2": _set(600, 0.3), "fresh-s3": _set(600, 0.3)},
    )
    assert "seed 1 only (n=600)" in facts.headline(*[facts.load_sets([tmp_path / "one"])] * 2, "T")
    assert "seeds 1-3 (n=1,800)" in facts.headline(*[facts.load_sets([tmp_path / "three"])] * 2, "T")


def test_headline_fresh_column_names_the_seed_when_the_build_holds_one(tmp_path):
    _summary(tmp_path / "one", {"fresh-s2": _set(600, 0.3)})
    _summary(tmp_path / "two", {"fresh-s1": _set(600, 0.3), "fresh-s2": _set(600, 0.3)})
    one = facts.headline(*[facts.load_sets([tmp_path / "one"])] * 2, "T")
    two = facts.headline(*[facts.load_sets([tmp_path / "two"])] * 2, "T")
    assert "| Fresh items, seed 2 |" in one and "pooled" not in one.split("\n")[2]
    assert "| Fresh items, seeds pooled |" in two


def test_mismatched_fresh_labels_raise(tmp_path):
    _summary(tmp_path / "b", {"fresh-s1": _set(600, 0.3), "fresh-s2": _set(600, 0.3), "fresh-s3": _set(600, 0.3)})
    _summary(tmp_path / "t", {"fresh-s1": _set(600, 0.6)})
    with pytest.raises(ValueError, match="different fresh sets"):
        facts.require_comparable([tmp_path / "b"], [tmp_path / "t"])


def test_runs_under_different_conditions_raise(tmp_path):
    _summary(tmp_path / "b", {"fresh-s1": _set(600, 0.3)}, temperature=0.0)
    _summary(tmp_path / "t", {"fresh-s1": _set(600, 0.6)}, temperature=0.7)
    with pytest.raises(ValueError, match="temperature differs"):
        facts.require_comparable([tmp_path / "b"], [tmp_path / "t"])


def test_comparable_runs_pass(tmp_path):
    _summary(tmp_path / "b", {"fresh-s1": _set(600, 0.3)}, temperature=0.0)
    _summary(tmp_path / "t", {"fresh-s1": _set(600, 0.6)}, temperature=0.0)
    facts.require_comparable([tmp_path / "b"], [tmp_path / "t"])


def test_time_and_mouse_bands_match_render_spec():
    table = facts.shortcuts()
    for width, height in SIZES:
        assert f"{width}×{height}" in table
    assert f"{PIXEL_TOLERANCE}/255" in table
    for seed in range(200):
        spec = render_spec_for(seed, uses_mouse=True)
        for t, (low, high) in zip(spec.times, facts.TIME_BANDS, strict=True):
            assert low <= t < high, (seed, t)
        low, high = facts.MOUSE_RANGE
        assert all(low <= frac <= high for point in spec.mouse_fracs for frac in point), seed


def test_interval_figure_is_valid_svg():
    svg = facts.interval_svg("Change", [("Maths", -0.01, (-0.03, 0.01)), ("Tools", 0.02, (0.0, 0.04))])
    assert svg.startswith("<svg") and svg.count("<line") >= 3 and "Maths" in svg


def test_paired_skips_a_metric_that_is_none_and_takes_a_title():
    ci = {"n": 10, "first": 0.1, "second": 0.5, "diff": 0.4, "ci95": [0.2, 0.6]}
    report = {"fresh-s1": {"pass_at_1": ci, "pass_at_1_on_converter_failures": None}}
    table = facts.paired(report, title="Ablation")
    assert table.startswith("## Ablation") and "pass_at_1 |" in table
    assert "converter_failures" not in table


def test_paired_skips_a_pooled_group_that_repeats_a_set_already_shown_and_uses_the_labels():
    ci = {"n": 10, "first": 0.1, "second": 0.5, "diff": 0.4, "ci95": [0.2, 0.6]}
    one_seed = {
        "fresh-s1": {"labels": ["fresh-s1"], "pass_at_1": ci},
        "fresh": {"labels": ["fresh-s1"], "pass_at_1": ci},
    }
    table = facts.paired(one_seed, base_label="Base model", tuned_label="SFT-0 (draft)")
    assert table.count("| fresh |") == 0 and table.count("| fresh-s1 |") == 1
    assert "| Base model | SFT-0 (draft) |" in table
    two_seeds = {
        "fresh-s1": {"labels": ["fresh-s1"], "pass_at_1": ci},
        "fresh-s2": {"labels": ["fresh-s2"], "pass_at_1": ci},
        "fresh": {"labels": ["fresh-s1", "fresh-s2"], "pass_at_1": ci},
    }
    assert facts.paired(two_seeds).count("| fresh |") == 1


def test_platforms_list_needs_a_source_for_every_number():
    rows = [{"platform": "Modal", "used_for": "training", "spend": "$41.20", "source": "runs/plan3_spend.json"}]
    assert "Modal" in facts.platforms(rows)
    with pytest.raises(ValueError):
        facts.platforms([{"platform": "Nebius", "used_for": "teacher", "spend": "$31.30", "source": ""}])


BUDGET = {"completion_budget": 4096, "over_budget": {"set3": ["c", "d"]}}


def _split_set(within_model, within_converter=0.5):
    fits = {"n": 4, **_set(4, within_model, converter=within_converter, within3=0.75)}
    fits.pop("converter")
    return {**_set(6, 0.9, converter=0.9), "budget_split": {"over_budget_ids": ["c", "d"], "fits_the_budget": fits}}


def _runs(out, system, passed_at):
    rows = [{"item_id": i, "passed_at": p, "verdicts": []} for i, p in passed_at.items()]
    path = out / "set3" / system / "runs.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _out_with_runs(path, model, converter_then_model):
    _summary(path, {"set3": _set(6, 0.5)})
    _runs(path, "model", model)
    _runs(path, "converter_then_model", converter_then_model)
    return path


def test_headline_set3_column_counts_the_items_within_the_output_budget(tmp_path):
    _summary(tmp_path / "b", {"fresh-s1": _set(100, 0.25), "set3": _split_set(0.25)})
    _summary(tmp_path / "t", {"fresh-s1": _set(100, 0.75), "set3": _split_set(0.75)})
    table = facts.headline(facts.load_sets([tmp_path / "b"]), facts.load_sets([tmp_path / "t"]), "SFT-B")
    assert "Set 3 (real shaders, within the output budget) (n = 4)" in table
    assert "n = 6" not in table
    assert "| SFT-B, first attempt | 75.0% (65.7-82.5) | 100 | 75.0% (30.1-95.4) |" in table


def test_headline_converter_row_reads_the_within_budget_converter_result(tmp_path):
    _summary(tmp_path / "b", {"fresh-s1": _set(100, 0.25), "set3": _split_set(0.25, within_converter=0.25)})
    sets = facts.load_sets([tmp_path / "b"])
    rows = facts.headline(sets, sets, "T").splitlines()
    converter = next(r for r in rows if r.startswith("| Rule-based converter"))
    assert converter.endswith("| 25.0% (4.6-69.9) |")


def test_over_the_output_budget_line_lists_each_systems_first_attempt(tmp_path):
    base = _out_with_runs(tmp_path / "b", {"c": None, "d": 2}, {"c": None, "d": 1})
    tuned = _out_with_runs(tmp_path / "t", {"c": 1, "d": None}, {"c": 1, "d": 1})
    record = {"pass_at_1": {"set3": {"failed": ["d"]}}}
    text = facts.over_budget(BUDGET, [base], [tuned], "SFT-B", record)
    assert text.startswith("## Over the output budget\n")
    assert (
        "c: converter failed, base failed, SFT-B passed, frontier passed; "
        "d: converter passed, base failed, SFT-B failed, frontier failed"
    ) in text


def test_paired_set3_rows_use_the_within_budget_items(tmp_path):
    base_runs = {"a": None, "b": None, "c": 1, "d": 1}
    base = _out_with_runs(tmp_path / "b", base_runs, base_runs)
    tuned = _out_with_runs(
        tmp_path / "t", {"a": 1, "b": None, "c": None, "d": None}, {"a": 1, "b": None, "c": 1, "d": 1}
    )
    ci = {"n": 4, "first": 0.5, "second": 0.25, "diff": -0.25, "ci95": [-1, 1]}
    compare = {"set2": {"labels": ["set2"], "pass_at_1": ci}, "set3": {"labels": ["set3"], "pass_at_1": ci}}
    report = facts.within_budget_compare(compare, [base], [tuned], BUDGET)
    assert list(report) == ["set2", "set3 (within budget)"]
    row = report["set3 (within budget)"]["pass_at_1"]
    assert (row["n"], row["first"], row["second"]) == (2, 0.0, 0.5)
    assert "| set3 (within budget) | pass_at_1 | 2 |" in facts.paired(report)


def test_four_passes_of_21_read_the_same_in_the_headline_and_the_paired_row(tmp_path):
    sets = {
        "set3": {**_split_set(0.5), "budget_split": {"fits_the_budget": {"n": 21, **_set(21, 0.5, within3=0.1905)}}}
    }
    _summary(tmp_path / "b", {"fresh-s1": _set(100, 0.25), **sets})
    loaded = facts.load_sets([tmp_path / "b"])
    headline = facts.headline(loaded, loaded, "T")
    ci = {"n": 21, "first": 0.1905, "second": 0.5, "diff": 0.3095, "ci95": [0.1, 0.5]}
    paired = facts.paired({"set3": {"pass_within_3": ci}})
    assert "19.0% (7.7-40.0)" in headline
    assert "| 19.0% |" in paired and "19.1%" not in paired


def test_frontier_set3_row_counts_the_within_budget_items_and_notes_its_token_limit():
    record = {
        "model": "m",
        "provider": "p",
        "date": "d",
        "spend_usd_estimate": 1,
        "settings": {"max_tokens": 16000},
        "pass_at_1": {
            "fresh": {"n": 10, "pass": 10, "rate": 1.0},
            "set3": {"n": 6, "pass": 4, "rate": 0.667, "failed": ["a", "d"]},
        },
    }
    text = facts.frontier(record, BUDGET)
    assert "| set3 (within budget) | 4 | 3 | 75.0% |" in text
    assert "16,000 output tokens" in text and "4,096" in text


PINNED_HEADLINE = (
    "## Headline pass rates\n"
    "\n"
    "| System | Fresh items, seeds pooled | Fresh n | Set 2 (teacher-written) (n = 40) | Set 3 (real shaders, within the output budget) (n = 4) |\n"
    "|---|---|---|---|---|\n"
    "| Rule-based converter | 50.0% (42.1-57.9) | 150 | 50.0% (35.2-64.8) | 50.0% (15.0-85.0) |\n"
    "| Base model, first attempt | 33.3% (26.3-41.2) | 150 | 25.0% (14.2-40.2) | 25.0% (4.6-69.9) |\n"
    "| Base model, within 3 attempts | 33.3% (26.3-41.2) | 150 | 25.0% (14.2-40.2) | 75.0% (30.1-95.4) |\n"
    "| T, first attempt | 70.0% (62.2-76.8) | 150 | 50.0% (35.2-64.8) | 75.0% (30.1-95.4) |\n"
    "| T, within 3 attempts | 70.0% (62.2-76.8) | 150 | 50.0% (35.2-64.8) | 75.0% (30.1-95.4) |\n"
    "| Converter, then T on its failures | 90.0% (84.2-93.8) | 150 | 90.0% (77.0-96.0) | 100.0% (51.0-100.0) |\n"
    "\n"
    "Pass rate with its 95% Wilson interval. Fresh items are generator items held out of training, seeds 1-2 (n=150).\n"
)


def _pin_sets(tmp_path):
    base = {"fresh-s1": _set(100, 0.25), "fresh-s2": _set(50, 0.5), "set2": _set(40, 0.25), "set3": _split_set(0.25)}
    tuned = {"fresh-s1": _set(100, 0.75), "fresh-s2": _set(50, 0.6), "set2": _set(40, 0.5), "set3": _split_set(0.75)}
    _summary(tmp_path / "b", base)
    _summary(tmp_path / "t", tuned)
    return facts.load_sets([tmp_path / "b"]), facts.load_sets([tmp_path / "t"])


def _extended_sets(tmp_path, base_extended=True):
    def sets(model, compiled10):
        return {
            "fresh-s1": _set(100, model, compiled10=compiled10),
            "set2": _set(40, model, compiled10=compiled10),
            "set3": _split_set(model),
        }

    _summary(tmp_path / "b", sets(0.25, 0.5 if base_extended else None))
    _summary(tmp_path / "t", sets(0.5, 0.9))
    return facts.load_sets([tmp_path / "b"]), facts.load_sets([tmp_path / "t"])


def test_the_headline_has_compiles_within_10_rows_when_both_runs_carry_them(tmp_path):
    base, tuned = _extended_sets(tmp_path)
    rows = facts.headline(base, tuned, "T").splitlines()
    titles = [row.split(" | ")[0].removeprefix("| ") for row in rows if row.startswith("| ")][1:]
    assert titles == [
        "Rule-based converter",
        "Base model, first attempt",
        "Base model, within 3 attempts",
        "Base model, within 10 attempts",
        "Base model, compiles within 10 attempts",
        "T, first attempt",
        "T, within 3 attempts",
        "T, within 10 attempts",
        "T, compiles within 10 attempts",
        "Converter, then T on its failures",
    ]
    tuned_row = next(r for r in rows if r.startswith("| T, compiles within 10 attempts"))
    assert tuned_row.startswith("| T, compiles within 10 attempts | 90.0% (")
    assert tuned_row.endswith("| 90.0% (77.0-96.0) | – |")
    assert next(r for r in rows if r.startswith("| T, within 10 attempts")).startswith(
        "| T, within 10 attempts | 50.0% ("
    )


def test_the_headline_has_no_compiles_within_10_row_unless_both_runs_carry_it(tmp_path):
    base, tuned = _extended_sets(tmp_path, base_extended=False)
    headline = facts.headline(base, tuned, "T")
    assert "compiles within" not in headline and "within 10 attempts" not in headline


def test_the_limit_shows_only_for_the_sets_where_both_runs_were_extended(tmp_path):
    def sets(model, fresh_compiled10, set2_compiled10):
        return {
            "fresh-s1": _set(100, model, compiled10=fresh_compiled10),
            "set2": _set(40, model, compiled10=set2_compiled10),
        }

    _summary(tmp_path / "b", sets(0.25, None, 0.5))
    _summary(tmp_path / "t", sets(0.5, None, 0.9))
    rows = facts.headline(facts.load_sets([tmp_path / "b"]), facts.load_sets([tmp_path / "t"]), "T").splitlines()
    row = next(r for r in rows if r.startswith("| T, compiles within 10 attempts"))
    assert row == "| T, compiles within 10 attempts | – | – | 90.0% (77.0-96.0) |"
    assert "| T, first attempt | 50.0% (40.4-59.6) | 100 |" in "\n".join(rows)


def test_a_set_whose_within_budget_result_lacks_the_limit_gets_an_empty_cell_not_a_whole_set_cell(tmp_path):
    _, tuned = _extended_sets(tmp_path)
    cells = facts.headline_cells(tuned, facts.COMPILED_WITHIN_LIMIT, tuned)
    assert [(c.label, c.n) for c in cells] == [("fresh", 100), ("set2", 40), ("set3", 0)]


def test_headline_markdown_is_pinned(tmp_path):
    base, tuned = _pin_sets(tmp_path)
    assert facts.headline(base, tuned, "T") == PINNED_HEADLINE
