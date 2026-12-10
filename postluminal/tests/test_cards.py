import json

import pytest

from postluminal import PROJECT_DIR, cards, trajectories


@pytest.fixture
def facts(tmp_path):
    (tmp_path / "headline.md").write_text(
        "## Headline pass rates\n\n| System | Fresh |\n|---|---|\n| Base | 27.3% |\n"
    )
    (tmp_path / "reproduce.md").write_text("## How to reproduce\n\n```bash\nbash postluminal/eval/run.sh X\n```\n")
    return tmp_path


EXTRA = {
    "gguf": {
        "Q4_K_M": {
            "gguf": "m-Q4_K_M.gguf",
            "n": 100,
            "merged_pass": 70,
            "gguf_pass": 68,
            "mcnemar_p": 0.6,
            "within_tolerance": True,
        }
    },
    "default_quant": "Q4_K_M",
    "rows": {"sft": 5000},
    "generated_with": ["Nebius Token Factory: moonshotai/Kimi-K3.1-Pro"],
    "trajectories": {"sessions": 3, "transcripts": 66, "files": 40, "model_loop_sets": 8},
}


@pytest.mark.parametrize("kind", cards.KINDS)
def test_every_card_names_the_competition_and_halo(kind, facts):
    text = cards.card(kind, facts, EXTRA)
    assert text.startswith("---\n")
    assert cards.COMPETITION in text
    front = text.split("---")[1]
    assert "halo-competition" in front
    assert "white-circle" not in front


def test_the_model_card_points_at_its_base_and_shows_the_results(facts):
    text = cards.card("model", facts, EXTRA)
    front = text.split("---")[1]
    assert "base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16" in front
    assert "base_model_relation: finetune" in front
    assert "27.3%" in text and "bash postluminal/eval/run.sh X" in text


def test_the_model_card_runs_the_port_command_where_the_renderers_are(facts):
    text = cards.card("model", facts, EXTRA)
    assert "sh postluminal/eval/inside.sh postluminal.cli port" in text
    assert "python -m postluminal.cli" not in text
    assert "public.ecr.aws/whitecircle/halo:" in text


def test_the_gguf_card_reports_its_check_and_relation(facts):
    text = cards.card("gguf", facts, EXTRA)
    assert "base_model_relation: quantized" in text
    assert "68 of 100" in text and "ollama create postluminal -f Modelfile.Q4_K_M" in text


def test_the_gguf_card_shows_the_godot_addon_where_the_repository_keeps_it(facts):
    text = cards.card("gguf", facts, EXTRA)
    assert f"]({cards.REPO_URL}/godot_addon/addons/postluminal)" in text and "ollama serve" in text
    assert (PROJECT_DIR / "godot_addon" / "addons" / "postluminal" / "plugin.cfg").exists()


def test_the_ports_card_declares_its_configs(facts):
    front = cards.card("ports", facts, EXTRA).split("---")[1]
    assert "config_name: sft" in front and "data_files: sft/train.jsonl" in front
    assert "config_name: grpo" not in front


def test_every_general_source_is_in_the_card_and_the_dataset_notices(facts):
    sources = json.loads((PROJECT_DIR / "runs" / "general_sources.json").read_text())["dataset_revisions"]
    assert set(cards.SOURCE_LICENCES) == set(sources)
    card_text = cards.card("ports", facts, EXTRA)
    notice_text = cards.dataset_notices()
    for source, revision in sources.items():
        licence = cards.SOURCE_LICENCES[source]
        for text in (card_text, notice_text):
            assert source in text and revision in text and licence in text
    assert "Permission is hereby granted" in notice_text and "Apache License, Version 2.0" in notice_text


def test_dataset_notices_hold_each_copyright_line_and_the_licence_texts():
    text = cards.dataset_notices()
    for line in (
        "Copyright (c) 2021 OpenAI",
        "Copyright (c) 2020 Dan Hendrycks",
        "Copyright (c) 2023 THUNLP",
        "MMLU-Pro authors (TIGER-Lab); the dataset card states MIT and gives no copyright line",
    ):
        assert line in text
    assert "Permission is hereby granted, free of charge" in text and 'THE SOFTWARE IS PROVIDED "AS IS"' in text
    apache = (PROJECT_DIR / "evalsets" / "real" / "LICENSE-paper-shaders.txt").read_text().strip().splitlines()
    assert apache[0].strip() in text and apache[-1].strip() in text and "TERMS AND CONDITIONS" in text


def test_the_trajectories_card_gives_sessions_and_transcripts_and_its_redaction_and_terms(facts):
    extra = {"trajectories": {"sessions": 3, "transcripts": 66, "files": 40, "model_loop_sets": 8}}
    text = cards.card("trajectories", facts, extra)
    assert "3 sessions and 63 subagent transcripts" in text
    assert "THIRD_PARTY_NOTICES.txt" in text and "private-term" in text and "outside the project" in text


def test_the_trajectories_card_claims_no_loops_or_trufflehog_scan_that_did_not_happen(facts):
    extra = {"trajectories": {"sessions": 2, "transcripts": 113, "files": 113, "model_loop_sets": 0, "trufflehog": False}}
    text = cards.card("trajectories", facts, extra)
    assert "2 sessions and 111 subagent transcripts, 113 files)." in text
    assert "trufflehog" not in text and "harness loops" not in text and "THIRD_PARTY_NOTICES" not in text


def test_the_trajectories_card_counts_sessions_from_the_inventory_when_extra_has_no_transcripts(
    facts, tmp_path, monkeypatch
):
    rows = [{"session": f"s{i}", "subagent": i >= 3} for i in range(66)]
    (tmp_path / "inventory.json").write_text(json.dumps(rows))
    monkeypatch.setattr(trajectories, "STAGING", tmp_path)
    extra = {"trajectories": {"sessions": 66, "files": 40, "model_loop_sets": 8}}
    text = cards.card("trajectories", facts, extra)
    assert "3 sessions and 63 subagent transcripts" in text and "66 sessions" not in text


def test_the_trajectories_card_without_transcripts_or_an_inventory_stops_with_a_message(facts, tmp_path, monkeypatch):
    monkeypatch.setattr(trajectories, "STAGING", tmp_path)
    with pytest.raises(SystemExit, match="inventory"):
        cards.card("trajectories", facts, {"trajectories": {"sessions": 66, "files": 40, "model_loop_sets": 8}})


GODOTSHADERS = [
    {"item_id": "g-a", "author": "Ada", "author_url": "https://godotshaders.com/author/ada/", "license": "CC0-1.0",
     "url": "https://godotshaders.com/shader/a/", "license_text": "CC0 text"},
    {"item_id": "g-b", "author": "Bo", "author_url": "https://godotshaders.com/author/bo/", "license": "MIT",
     "url": "https://godotshaders.com/shader/b/", "license_text": "MIT text"},
]  # fmt: skip


def _attribution_file(tmp_path, records):
    path = tmp_path / "attribution.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


def test_godotshaders_attribution_lists_each_row_with_author_url_and_licence_and_the_mit_notice(tmp_path):
    text = cards.godotshaders_attribution(_attribution_file(tmp_path, GODOTSHADERS))
    for record in GODOTSHADERS:
        for field in ("item_id", "author", "author_url", "url", "license"):
            assert record[field] in text
    assert "Copyright (c) Bo" in text and "Copyright (c) Ada" not in text
    assert "Permission is hereby granted, free of charge" in text
    cc0_only = cards.godotshaders_attribution(_attribution_file(tmp_path, GODOTSHADERS[:1]))
    assert "Ada" in cc0_only and "Permission is hereby granted" not in cc0_only


def test_the_ports_card_holds_the_godotshaders_section_only_when_given_its_file(tmp_path, facts):
    path = _attribution_file(tmp_path, GODOTSHADERS)
    with_file = cards.card("ports", facts, EXTRA | {"godotshaders": str(path)})
    assert "https://godotshaders.com/shader/b/" in with_file
    assert "godotshaders.com" not in cards.card("ports", facts, EXTRA)


def test_notices_dataset_command_writes_the_file(tmp_path):
    out = tmp_path / "NOTICES.txt"
    assert cards.main(["notices-dataset", "--out", str(out)]) == 0
    assert out.read_text() == cards.dataset_notices()


def test_notices_credit_every_set_3_shader():
    text = cards.notices()
    for line in (PROJECT_DIR / "evalsets" / "set3.jsonl").read_text().splitlines():
        item = json.loads(line)
        assert item["source_url"] in text and item["license"] in text
    for path in sorted((PROJECT_DIR / "evalsets" / "real").glob("LICENSE-*")):
        assert path.read_text().strip()[:200] in text


def test_evalsets_card_licence_link_is_an_https_url_the_hub_accepts(facts):
    text = cards.card("evalsets", facts, EXTRA)
    assert "license_link: https://huggingface.co/datasets/" in text


def test_evalsets_card_lists_every_stored_set_including_set4(facts):
    text = cards.card("evalsets", facts, EXTRA)
    assert "config_name: set4\n  data_files: set4.jsonl" in text and "| `set4` |" in text


def test_notices_name_the_nemotron_hub_model_and_its_licence():
    text = cards.notices()
    assert "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16" in text and "OpenMDW-1.1" in text
    assert "open model licence" not in text
