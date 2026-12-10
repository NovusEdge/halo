import json
import re

import pytest

from postluminal import trajectories as tj

HOME = "/home/u"
REPO = f"{HOME}/Projects/postluminal"
SECRET = "hf_" + "A" * 30
PRIVATE_TOOL = "mcp__private_service__read_index"


def _cleaner(terms=None):
    return tj.Cleaner(REPO, {SECRET}, terms, HOME)


def _clean(record, terms=None):
    counts = tj.Counts()
    return tj.clean_value(record, _cleaner(terms), counts), counts


def _session(record):
    counts = tj.Counts()
    return tj.clean_record(record, _cleaner(), counts), counts


def _read_result(path, content="private body"):
    return {
        "type": "user",
        "toolUseResult": {"type": "text", "file": {"filePath": path, "content": content, "numLines": 1}},
        "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": content}]},
    }


def _edit_result(path):
    return {
        "type": "user",
        "toolUseResult": {"filePath": path, "oldString": "before", "newString": "after", "originalFile": "whole file"},
        "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "edited"}]},
    }


def _attachment(kind, **fields):
    return {"type": "attachment", "attachment": {"type": kind, **fields}, "rendered": "copy", "renderedRole": "user"}


DROPPED_RECORDS = [
    {"type": "attachment", "attachment": {"type": "deferred_tools_delta", "addedNames": [PRIVATE_TOOL]}},
    {"type": "session-owner", "owner": "someone"},
    {"type": "bridge-session", "id": "x"},
    {"type": "api-request-blob", "blob": "x"},
    {"type": "api-request-shape", "shape": "x"},
    {"type": "api-request", "request": "x"},
    {"type": "data-flow-records", "records": []},
    {"type": "attachment", "attachment": {"type": "prompt_snapshot", "systemPrompt": "x"}},
    {"type": "attachment", "attachment": {"type": "mcp_instructions_delta", "addedBlocks": ["x"]}},
    {"type": "attachment", "attachment": {"type": "session_context", "context": "x"}},
    {"type": "attachment", "attachment": {"type": "remote_session_change", "url": "x"}},
    {"type": "attachment", "attachment": {"type": "credential_org", "organizationUuid": "x"}},
    {"type": "attachment", "attachment": {"type": "instructions", "files": []}},
]


def test_the_allowlists_are_pinned():
    assert {"user", "assistant", "system"} == tj.ALLOWED_RECORD_TYPES
    assert {"file", "edited_text_file", "queued_command"} == tj.ALLOWED_ATTACHMENT_TYPES


@pytest.mark.parametrize("record", DROPPED_RECORDS)
def test_records_outside_the_allowlist_are_dropped(record):
    out, counts = _session(record)
    assert out is None
    assert counts.dropped_records + counts.dropped_attachments == 1


def test_a_deferred_tools_delta_with_a_private_tool_name_does_not_survive_clean_or_verify(tmp_path):
    raw, clean = tmp_path / "raw", tmp_path / "clean"
    (raw / "sessions" / "p").mkdir(parents=True)
    lines = [json.dumps(DROPPED_RECORDS[0]), json.dumps({"type": "user", "message": {"content": "hello"}})]
    (raw / "sessions" / "p" / "a.jsonl").write_text("\n".join(lines) + "\n")
    report = tj.clean_tree(raw, clean, _cleaner())
    text = (clean / "sessions" / "p" / "a.jsonl").read_text()
    assert PRIVATE_TOOL not in text and "hello" in text
    assert report["dropped_attachments"] == 1
    assert not any(tj.verify_tree(clean, _cleaner()).values())
    (clean / "sessions" / "p" / "a.jsonl").write_text(lines[0] + "\n")
    assert tj.verify_tree(clean, _cleaner())["dropped_attachments"] == 1


@pytest.mark.parametrize("record", DROPPED_RECORDS[:4])
def test_verify_fails_on_a_left_in_record_class(tmp_path, record):
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "a.jsonl").write_text(json.dumps(record) + "\n")
    problems = tj.verify_tree(tmp_path, _cleaner())
    assert problems["dropped_records"] + problems["dropped_attachments"] == 1


def test_kept_attachments_lose_their_rendered_copies():
    out, counts = _session(_attachment("queued_command", prompt="do it"))
    assert out["attachment"]["prompt"] == "do it" and "rendered" not in out and "renderedRole" not in out
    assert counts.rendered == 2


def test_image_blocks_are_dropped_everywhere():
    record = {
        "type": "user",
        "message": {"content": [{"type": "tool_result", "content": [
            {"type": "text", "text": "shot"}, {"type": "image", "source": {"type": "base64", "data": "AAAA"}}]}]},
        "toolUseResult": {"type": "image", "file": {"base64": "AAAA", "type": "image/png"}},
    }  # fmt: skip
    out, counts = _session(record)
    assert "AAAA" not in json.dumps(out) and "shot" in json.dumps(out)
    assert counts.images == 2


def test_a_read_of_a_file_outside_the_project_is_replaced_in_result_and_block():
    out, counts = _session(_read_result("/home/u/Documents/private/notes.txt"))
    assert "private body" not in json.dumps(out)
    assert out["toolUseResult"]["file"]["content"] == tj.OUTSIDE_REMOVED
    assert out["message"]["content"][0]["content"] == tj.OUTSIDE_REMOVED
    assert counts.outside_files == 2


def test_an_edit_result_outside_the_project_is_replaced():
    out, counts = _session(_edit_result("/home/u/other/file.py"))
    result = out["toolUseResult"]
    assert (result["oldString"], result["newString"], result["originalFile"]) == (tj.OUTSIDE_REMOVED,) * 3
    assert counts.outside_files == 2


@pytest.mark.parametrize("path", [f"{REPO}/src/a.py", f"{HOME}/research_notes/halo-competition/plans/p.md"])
def test_reads_inside_the_project_and_the_notes_stay(path):
    out, counts = _session(_read_result(path))
    assert out["toolUseResult"]["file"]["content"] == "private body" and counts.outside_files == 0


def test_a_path_that_escapes_the_project_by_dots_counts_as_outside():
    out, _ = _session(_read_result(f"{REPO}/../../.ssh/config"))
    assert out["toolUseResult"]["file"]["content"] == tj.OUTSIDE_REMOVED


def test_a_file_attachment_outside_the_project_is_replaced():
    record = _attachment(
        "file",
        filename="/home/u/other/x.txt",
        content={"file": {"filePath": "/home/u/other/x.txt", "content": "secret body"}},
    )
    out, counts = _session(record)
    assert "secret body" not in json.dumps(out) and counts.outside_files == 1


def test_verify_fails_on_a_read_left_in_and_passes_once_replaced(tmp_path):
    (tmp_path / "sessions").mkdir()
    path = tmp_path / "sessions" / "a.jsonl"
    path.write_text(json.dumps(_read_result("/home/u/other/n.txt")) + "\n")
    assert tj.verify_tree(tmp_path, _cleaner())["outside_files"] == 2
    out, _ = _session(_read_result("/home/u/other/n.txt"))
    path.write_text(json.dumps(out) + "\n")
    assert not any(tj.verify_tree(tmp_path, _cleaner()).values())


def test_verify_fails_on_an_image_and_a_rendered_copy_left_in(tmp_path):
    (tmp_path / "sessions").mkdir()
    image = {"type": "user", "message": {"content": [{"type": "image", "source": {}}]}}
    (tmp_path / "sessions" / "a.jsonl").write_text(json.dumps(image) + "\n")
    assert tj.verify_tree(tmp_path, _cleaner())["images"] == 1
    (tmp_path / "sessions" / "a.jsonl").write_text(json.dumps(_attachment("queued_command", prompt="p")) + "\n")
    assert tj.verify_tree(tmp_path, _cleaner())["rendered"] == 2


def test_torn_lines_are_skipped_dropped_and_counted(tmp_path):
    raw, clean = tmp_path / "raw", tmp_path / "clean"
    (raw / "sessions").mkdir(parents=True)
    whole = json.dumps({"type": "user", "message": {"content": "kept"}})
    (raw / "sessions" / "a.jsonl").write_text(whole + '\n{"type": "user", "mess')
    report = tj.clean_tree(raw, clean, _cleaner())
    assert report["torn_lines"] == 1
    assert (clean / "sessions" / "a.jsonl").read_text() == whole + "\n"
    (clean / "sessions" / "a.jsonl").write_text(whole + '\n{"type": "us')
    assert tj.verify_tree(clean, _cleaner())["torn_lines"] == 1


def test_model_loop_records_are_cleaned_without_the_session_allowlist(tmp_path):
    raw, clean = tmp_path / "raw", tmp_path / "clean"
    (raw / "model_loops" / "l").mkdir(parents=True)
    (raw / "model_loops" / "l" / "items.jsonl").write_text(json.dumps({"id": 1, "text": f"t {SECRET}"}) + "\n")
    report = tj.clean_tree(raw, clean, _cleaner())
    assert report["dropped_records"] == 0 and report["secret_values"] == 1
    assert SECRET not in (clean / "model_loops" / "l" / "items.jsonl").read_text()


def test_session_roots_are_deduplicated_by_resolved_path(tmp_path):
    real = tmp_path / "real" / "projects" / "p"
    real.mkdir(parents=True)
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    roots = tj.session_roots([tmp_path / "alias" / "projects" / "p", real, tmp_path / "missing"])
    assert roots == [real.resolve()]


def test_instruction_files_from_outside_the_repo_are_replaced():
    record = {"type": "attachment", "attachment": {"type": "instructions", "files": [
        {"path": "/home/u/.claude-other/CLAUDE.md", "content": "private global rules"},
        {"path": f"{REPO}/CLAUDE.md", "content": "repo rules"},
        {"path": "/home/u/.claude-other/projects/x/memory/MEMORY.md", "content": "memory index"},
    ]}}  # fmt: skip
    out, counts = _clean(record)
    files = out["attachment"]["files"]
    assert files[0]["content"] == tj.INSTRUCTIONS_REMOVED and files[2]["content"] == tj.INSTRUCTIONS_REMOVED
    assert files[1]["content"] == "repo rules"
    assert counts.instruction_files == 2


def test_every_system_reminder_is_removed_whole_even_an_unterminated_one():
    text = (
        "before <system-reminder>The task tools have not been used recently.</system-reminder> middle "
        "<system-reminder>cut off by a grep excerpt"
    )
    out, counts = _clean({"message": {"content": text}, "toolUseResult": {"stdout": text}})
    assert out["message"]["content"] == "before  middle " == out["toolUseResult"]["stdout"]
    assert counts.reminders == 4


def test_hook_additional_context_payloads_are_removed():
    text = "ok\nPostToolUse:Bash hook additional context: remember the owner's thing\nmore of it\n\nnext paragraph"
    out, counts = _clean({"text": text})
    assert out["text"] == "ok\nnext paragraph" and counts.reminders == 1


def test_memory_markers_are_redacted_and_verify_counts_them_and_reminders(tmp_path):
    text = "see MEMORY.md and auto-memory; Contents of /home/u/x"
    out, counts = _clean({"text": text})
    assert out["text"] == f"see {tj.REDACTED} and {tj.REDACTED}; {tj.REDACTED}home/u/x" and counts.memory_markers == 3
    left_in = {"type": "user", "message": {"content": "a <system-reminder>x</system-reminder> MEMORY.md"}}
    problems = _verify_one(tmp_path, left_in)
    assert problems["reminders"] == 1 and problems["memory_markers"] == 1
    assert not any(_verify_one(tmp_path, _session(left_in)[0]).values())


def test_known_secret_values_are_redacted_inside_json_strings():
    out, counts = _clean({"toolUseResult": {"stdout": f'export HF_TOKEN="{SECRET}"\n'}})
    assert SECRET not in json.dumps(out) and tj.REDACTED in out["toolUseResult"]["stdout"]
    assert counts.secret_values == 1


def test_emails_are_redacted_except_public_ones():
    out, counts = _clean({"text": "write to someone.private@gmail.com or halo@whitecircle.ai"})
    assert "someone.private" not in out["text"] and "halo@whitecircle.ai" in out["text"]
    assert counts.emails == 1


def test_private_terms_are_redacted_case_blind():
    out, counts = _clean({"text": "Ask Acme Corp about it, acme corp said"}, tj.term_pattern(["Acme Corp"]))
    assert "acme" not in out["text"].lower() and counts.private_terms == 2


def test_the_report_holds_counts_and_no_secret_value(tmp_path):
    raw, clean = tmp_path / "raw", tmp_path / "clean"
    (raw / "sessions").mkdir(parents=True)
    (raw / "sessions" / "a.jsonl").write_text(
        json.dumps({"type": "user", "message": {"content": f"token {SECRET}"}}) + "\n"
    )
    (raw / "sessions" / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    report = tj.clean_tree(raw, clean, _cleaner())
    assert SECRET not in json.dumps(report)
    assert report["secret_values"] == 1 and report["binary_dropped"] == 1
    assert not (clean / "sessions" / "shot.png").exists()


def test_verify_finds_a_secret_left_behind(tmp_path):
    (tmp_path / "sessions").mkdir()
    path = tmp_path / "sessions" / "a.jsonl"
    path.write_text(json.dumps({"type": "user", "message": {"content": f"x {SECRET}"}}) + "\n")
    assert tj.verify_tree(tmp_path, _cleaner())["secret_values"] == 1
    path.write_text(json.dumps({"type": "user", "message": {"content": "x"}}) + "\n")
    assert not any(tj.verify_tree(tmp_path, _cleaner()).values())


def test_a_listed_term_inside_a_directory_name_is_redacted(monkeypatch, tmp_path):
    terms = tmp_path / "terms.txt"
    terms.write_text("acmecorp\n")
    monkeypatch.setattr(tj, "PRIVATE_TERMS", terms)
    cleaner = tj.build_cleaner(None)
    text = tj.clean_text("/home/u/.claude-acmecorp2/CLAUDE.md", cleaner, tj.Counts())
    assert "acmecorp" not in text.lower()


def test_verify_exits_nonzero_without_the_private_term_list(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(tj, "PRIVATE_TERMS", tmp_path / "absent.txt")
    monkeypatch.setattr(tj, "STAGING", tmp_path)
    assert tj.main(["verify"]) == 1
    assert "owner must write it" in capsys.readouterr().out


def _isolate(monkeypatch, tmp_path, terms=None):
    monkeypatch.setattr(tj, "PRIVATE_TERMS", tmp_path / "terms.txt")
    if terms is not None:
        (tmp_path / "terms.txt").write_text(terms)
    monkeypatch.setattr(tj, "STAGING", tmp_path)
    monkeypatch.setattr(tj, "SECRET_FILES", (tmp_path / "e", tmp_path / "h", tmp_path / "m"))
    monkeypatch.setattr(tj, "SERVER_KEYS", tmp_path / "keys")
    monkeypatch.setattr(tj, "REPO", tmp_path / "repo")


@pytest.mark.parametrize("command", ["clean", "verify", "pack"])
@pytest.mark.parametrize("terms", [None, "\n  \n"])
def test_clean_verify_and_pack_refuse_without_the_private_term_list(monkeypatch, tmp_path, capsys, command, terms):
    _isolate(monkeypatch, tmp_path, terms)
    (tmp_path / "raw").mkdir()
    (tmp_path / "clean").mkdir()
    assert tj.main([command]) == 1
    assert "owner must write it" in capsys.readouterr().out
    assert not (tmp_path / "clean" / "a.jsonl").exists() and not (tmp_path / tj.ARCHIVE).exists()


def test_pack_refuses_a_tree_that_fails_verify_and_packs_a_clean_one(monkeypatch, tmp_path, capsys):
    _isolate(monkeypatch, tmp_path, "zzz-term\n")
    sessions = tmp_path / "clean" / "sessions"
    sessions.mkdir(parents=True)
    (sessions / "a.jsonl").write_text(json.dumps({"type": "user", "message": {"content": "mentions ZZZ-TERM"}}) + "\n")
    assert tj.main(["pack"]) == 1
    assert not (tmp_path / tj.ARCHIVE).exists()
    (sessions / "a.jsonl").write_text(json.dumps({"type": "user", "message": {"content": "fine"}}) + "\n")
    capsys.readouterr()
    assert tj.main(["pack"]) == 0
    assert (tmp_path / tj.ARCHIVE).exists()


def test_env_values_are_read_without_comments_or_short_flags(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f'# comment=ignored_value_here\nHF_TOKEN="{SECRET}"\nDEBUG=1\nEMPTY=\n')
    assert tj.env_values(env) == {SECRET}
    assert not re.search("ignored", " ".join(tj.env_values(env)))


def _verify_one(tmp_path, record):
    (tmp_path / "sessions").mkdir(exist_ok=True)
    (tmp_path / "sessions" / "a.jsonl").write_text(json.dumps(record) + "\n")
    return tj.verify_tree(tmp_path, _cleaner())


def test_stop_hook_summaries_are_dropped_and_verify_fails_on_one_left_in(tmp_path):
    hook = {
        "type": "system",
        "subtype": "stop_hook_summary",
        "hookInfos": [{"command": "run-private-hook"}],
        "hookCount": 1,
    }
    out, counts = _session(hook)
    assert out is None and counts.dropped_records == 1
    assert _verify_one(tmp_path, hook)["dropped_records"] == 1
    kept, _ = _session({"type": "system", "subtype": "turn_duration", "durationMs": 5})
    assert kept is not None


def test_queued_command_origin_is_removed_and_the_prompt_kept(tmp_path):
    origin = {
        "kind": "peer",
        "from": "other-session",
        "body": "relayed text",
        "name": "peer-name",
        "verifiedPeerPid": 7,
    }
    record = _attachment("queued_command", prompt="do the task", origin=origin, commandMode="prompt")
    out, counts = _session(record)
    assert out["attachment"]["prompt"] == "do the task" and "origin" not in out["attachment"]
    assert "other-session" not in json.dumps(out) and counts.stripped_keys == 1
    assert _verify_one(tmp_path, record)["stripped_keys"] == 1


def test_user_records_lose_mcp_and_classifier_metadata(tmp_path):
    record = {
        "type": "user",
        "message": {"role": "user", "content": "hi"},
        "mcpMeta": {"server": "private-server"},
        "serverClassifierContext": {"context": "private"},
        "origin": {"from": "peer-session", "fullHopChain": ["machine-a", "machine-b"]},
    }
    out, counts = _session(record)
    assert not {"mcpMeta", "serverClassifierContext", "origin"} & out.keys() and out["message"]["content"] == "hi"
    assert counts.stripped_keys == 3
    assert _verify_one(tmp_path, record)["stripped_keys"] == 3


ORG_UUID = "0b8f6c1e-3d2a-4e57-9a41-7c5d2e8f1a60"
COMPACT = {
    "type": "system",
    "subtype": "compact_boundary",
    "compactMetadata": {"preCompactOrganizations": [ORG_UUID], "preCompactDiscoveredTools": [PRIVATE_TOOL]},
}


def test_compact_metadata_is_stripped_from_a_kept_system_record(tmp_path):
    out, counts = _session(COMPACT)
    assert out["subtype"] == "compact_boundary" and "compactMetadata" not in out
    assert ORG_UUID not in json.dumps(out) and counts.stripped_keys == 1
    assert _verify_one(tmp_path, COMPACT)["stripped_keys"] == 1


def test_an_unknown_or_missing_system_subtype_is_dropped_and_verify_fails_on_it(tmp_path):
    for record in ({"type": "system", "subtype": "local_command", "content": "stdout"}, {"type": "system"}):
        out, counts = _session(record)
        assert out is None and counts.dropped_records == 1
        assert _verify_one(tmp_path, record)["dropped_records"] == 1


def test_a_string_dict_key_is_cleaned_like_a_value():
    out, counts = _clean(
        {"answers": {"mail someone.private@gmail.com?": "yes", "Acme Corp?": "no"}}, tj.term_pattern(["Acme Corp"])
    )
    assert list(out["answers"]) == ["mail [email]?", f"{tj.REDACTED}?"]
    assert counts.emails == 1 and counts.private_terms == 1


def test_a_bash_edit_diff_of_an_outside_file_is_replaced():
    result = {"bashEditDiff": {"files": [{"filePath": "/etc/other.conf", "hunks": [{"lines": ["+secret line"]}]}]}}
    out, counts = _clean(result)
    assert "secret line" not in json.dumps(out) and counts.outside_files == 1
    inside = {"filePath": f"{REPO}/a.py", "file_text": "kept"}
    assert _clean(inside)[0] == inside


def test_collect_counts_the_files_it_skips(monkeypatch, tmp_path, capsys):
    project = tmp_path / "proj"
    (project / "sess" / "subagents").mkdir(parents=True)
    (project / "memory").mkdir()
    (project / "s.jsonl").write_text(json.dumps({"type": "user", "timestamp": "2026-01-01"}) + "\n")
    (project / "sess" / "subagents" / "a.meta.json").write_text("{}")
    (project / "sess" / "tool.txt").write_text("x")
    (project / "memory" / "m.md").write_text("x")
    monkeypatch.setattr(tj, "SESSION_ROOTS", (project,))
    monkeypatch.setattr(tj, "STAGING", tmp_path / "stage")
    assert tj.main(["collect"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sessions"] == 1 and out["non_jsonl_skipped"] == 2
    assert out["transcripts"] == 1


def test_collect_separates_sessions_from_subagent_transcripts(monkeypatch, tmp_path, capsys):
    project = tmp_path / "proj"
    (project / "sess" / "subagents").mkdir(parents=True)
    for name in ("s.jsonl", "sess/subagents/a.jsonl", "sess/subagents/b.jsonl"):
        (project / name).write_text(json.dumps({"type": "user"}) + "\n")
    monkeypatch.setattr(tj, "SESSION_ROOTS", (project,))
    monkeypatch.setattr(tj, "STAGING", tmp_path / "stage")
    assert tj.main(["collect"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["sessions"], out["transcripts"]) == (1, 3)


def _bash_pair(command, stdout="listing", tool_id="b1", cwd=None):
    call = {
        "type": "assistant",
        "message": {"content": [{"type": "tool_use", "id": tool_id, "name": "Bash", "input": {"command": command}}]},
    }
    result = {
        "type": "user",
        "toolUseResult": {"stdout": stdout, "stderr": "", "interrupted": False},
        "message": {"content": [{"type": "tool_result", "tool_use_id": tool_id, "content": stdout}]},
    }
    if cwd:
        call["cwd"] = cwd
    return call, result


def _clean_pair(call, result):
    counts, withheld = tj.Counts(), set()
    cleaner = _cleaner()
    tj.clean_record(call, cleaner, counts, withheld)
    return tj.clean_record(result, cleaner, counts, withheld), counts


@pytest.mark.parametrize(
    "command",
    [
        "cat ~/elsewhere/x.txt",
        "cat $HOME/elsewhere/x.txt",
        f"head -c 500 {HOME}/.claude/projects/-other/session.jsonl",
        "grep -rn needle /etc/hosts",
        f"cat {REPO}/../other/notes.txt",
        "cat ../other/notes.txt",
        f"ls {REPO} && cat ~/elsewhere/x.txt",
    ],
)
def test_a_bash_result_from_a_command_that_reaches_outside_the_project_is_withheld(command):
    out, counts = _clean_pair(*_bash_pair(command, stdout="body <system-reminder>half of a reminder"))
    assert "half of a reminder" not in json.dumps(out)
    assert out["message"]["content"][0]["content"] == tj.RESULT_WITHHELD
    assert out["toolUseResult"]["stdout"] == tj.RESULT_WITHHELD and out["toolUseResult"]["interrupted"] is False
    assert counts.outside_files == 2


@pytest.mark.parametrize(
    "command",
    [
        f"ls {REPO}/src",
        "uv run pytest tests/test_x.py -q 2>/dev/null",
        f"{HOME}/.local/bin/uv run pytest",
        "sed -n 's/a/b/p' notes.txt",
        "curl -s https://example.com/a/b",
        "cat ~/research_notes/halo-competition/plans/p.md",
        f"git -C {REPO} log -1",
    ],
)
def test_a_bash_result_from_a_project_command_stays(command):
    out, counts = _clean_pair(*_bash_pair(command, stdout="project listing"))
    assert out["toolUseResult"]["stdout"] == "project listing" and counts.outside_files == 0


def test_a_bash_result_is_withheld_when_the_session_ran_outside_the_project():
    out, _ = _clean_pair(*_bash_pair("ls", stdout="project listing", cwd=f"{HOME}/Projects/other"))
    assert out["message"]["content"][0]["content"] == tj.RESULT_WITHHELD
    out, _ = _clean_pair(*_bash_pair("ls", stdout="project listing", cwd=REPO))
    assert out["toolUseResult"]["stdout"] == "project listing"


def test_only_the_result_of_the_outside_call_is_withheld_when_calls_are_batched():
    outside_call, outside_result = _bash_pair("cat ~/elsewhere/x", "outside body", "b1")
    inside_call, inside_result = _bash_pair("ls", "inside body", "b2")
    blocks = [*outside_result["message"]["content"], *inside_result["message"]["content"]]
    counts, withheld = tj.Counts(), set()
    for call in (outside_call, inside_call):
        tj.clean_record(call, _cleaner(), counts, withheld)
    out = tj.clean_record({"type": "user", "message": {"content": blocks}}, _cleaner(), counts, withheld)
    assert [b["content"] for b in out["message"]["content"]] == [tj.RESULT_WITHHELD, "inside body"]


def test_the_outside_call_and_its_result_pair_across_lines_in_a_file(tmp_path):
    raw, clean = tmp_path / "raw", tmp_path / "clean"
    (raw / "sessions").mkdir(parents=True)
    call, result = _bash_pair("cat ~/elsewhere/x", "outside body")
    (raw / "sessions" / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (call, result)))
    report = tj.clean_tree(raw, clean, _cleaner())
    assert "outside body" not in (clean / "sessions" / "a.jsonl").read_text()
    assert report["outside_files"] == 2 and not any(tj.verify_tree(clean, _cleaner()).values())
    (clean / "sessions" / "a.jsonl").write_text(
        json.dumps(call).replace("~/elsewhere/x", "~/[outside]/x") + "\n" + json.dumps(result) + "\n"
    )
    assert tj.verify_tree(clean, _cleaner())["outside_files"] == 2


def test_home_paths_outside_the_project_are_rewritten_and_verify_counts_them(tmp_path):
    prompt = f"read {HOME}/other/a.txt, ~/b/c and $HOME/d"
    record = {
        "type": "assistant",
        "message": {"content": [{"type": "tool_use", "name": "Agent", "input": {"prompt": prompt}}]},
    }
    out, counts = _session(record)
    rewritten = out["message"]["content"][0]["input"]["prompt"]
    assert rewritten == f"read {tj.OUTSIDE_PATH}, {tj.OUTSIDE_PATH} and {tj.OUTSIDE_PATH}"
    assert counts.outside_paths == 3
    assert _verify_one(tmp_path, record)["outside_paths"] == 3
    assert not any(_verify_one(tmp_path, out).values())


def test_a_tool_path_command_keeps_its_result_and_survives_a_second_pass(tmp_path):
    raw, clean = tmp_path / "raw", tmp_path / "clean"
    (raw / "sessions").mkdir(parents=True)
    pair = _bash_pair(f"cd {HOME}/.cache/uv/archive-v0/x/pkg && grep -n a b.py", "library source")
    (raw / "sessions" / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pair))
    report = tj.clean_tree(raw, clean, _cleaner())
    text = (clean / "sessions" / "a.jsonl").read_text()
    assert "library source" in text and HOME not in text and "~/.cache/uv/archive-v0/x/pkg" in text
    assert report["outside_files"] == 0 and not any(tj.verify_tree(clean, _cleaner()).values())


def test_a_removed_instruction_file_is_not_recounted_by_verify(tmp_path):
    record = {"type": "attachment", "attachment": {
        "type": "file", "filename": f"{HOME}/.claude/projects/x/memory/m.md", "content": "private body"}}
    out, counts = _session(record)
    assert counts.instruction_files == 1
    assert not any(_verify_one(tmp_path, out).values())


def test_paths_inside_the_project_and_the_notes_are_not_rewritten():
    text = f"{REPO}/src/a.py ~/research_notes/halo-competition/p.md {HOME}/research_notes/halo-competition/q.md"
    out, counts = _clean({"text": text})
    assert out["text"] == text and counts.outside_paths == 0


def test_mcp_names_are_neutral_in_tool_names_keys_and_text():
    record = {
        "type": "assistant",
        "attributionMcpServer": "private_service",
        "attributionMcpTool": "read_index",
        "message": {"content": [
            {"type": "tool_use", "id": "t", "name": PRIVATE_TOOL, "input": {}},
            {"type": "text", "text": "use mcp__plugin_x-y__tool_a and mcp__other__*"},
        ]},
    }  # fmt: skip
    out, counts = _session(record)
    dumped = json.dumps(out)
    assert "private_service" not in dumped and "read_index" not in dumped and "plugin_x" not in dumped
    assert out["message"]["content"][0]["name"] == tj.MCP_NEUTRAL and counts.mcp_names == 3


def test_verify_counts_an_mcp_name_left_in(tmp_path):
    record = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": PRIVATE_TOOL}]}}
    assert _verify_one(tmp_path, record)["mcp_names"] == 1


def test_a_record_keeps_only_the_conversation_keys():
    record = {
        "type": "assistant",
        "uuid": "u1",
        "message": {"content": "hi"},
        "quotaLimits": {"plan": "x"},
        "cwd": "/home/u/Projects/other",
        "gitBranch": "b",
        "slug": "s",
        "attributionMcpServer": "srv",
        "apiErrorParams": {"k": "v"},
        "newMetadataNobodyListed": 1,
    }
    out, counts = _session(record)
    assert set(out) == {"type", "uuid", "message"} and counts.stripped_keys == 7


def test_image_data_inside_text_is_removed_and_counted():
    png = "iVBORw0KGgo" + "A" * 300
    text = f"shot data:image/png;base64,{'Q' * 50} and {png} and /9j/4{'B' * 250} end"
    out, counts = _clean({"content": text})
    assert out["content"] == f"shot {tj.IMAGE_REMOVED} and {tj.IMAGE_REMOVED} and {tj.IMAGE_REMOVED} end"
    assert counts.images == 3


def test_a_short_base64_looking_word_is_kept():
    out, counts = _clean({"content": "see iVBORw0KGgoShort and R0lGODlh"})
    assert out["content"] == "see iVBORw0KGgoShort and R0lGODlh" and counts.images == 0


def test_document_blocks_are_dropped_like_images():
    blocks = [{"type": "document", "source": {"data": "JVBERi0x"}}, {"type": "text", "text": "ok"}]
    out, counts = _session({"type": "user", "message": {"content": blocks}})
    assert out["message"]["content"] == [{"type": "text", "text": "ok"}] and counts.images == 1
