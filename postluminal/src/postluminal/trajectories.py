"""Agent trajectories for the submission: the competition project's Claude Code sessions and the model's harness
loops, copied to a private staging directory, reduced to an allowlist of record types, cleaned of material from
outside the project and of secrets, checked again and packed. Every report holds counts and file names only.
Module CLI: `python -m postluminal.trajectories {collect,clean,verify,pack}`.
"""

import argparse
import dataclasses
import hashlib
import json
import re
import shutil
import sys
import tarfile
from collections.abc import Iterable
from pathlib import Path

from postluminal import PROJECT_DIR

HOME = Path.home()
REPO = PROJECT_DIR.parent
STAGING = HOME / ".cache" / "postluminal" / "trajectories"
SESSION_PROJECT = "-home-novusedge-Projects-postluminal"
SESSION_ROOTS = (HOME / ".claude" / "projects" / SESSION_PROJECT,)
SECRET_FILES = (REPO / ".env", HOME / ".cache" / "huggingface" / "token", HOME / ".modal.toml")
SERVER_KEYS = HOME / ".cache" / "postluminal" / "servers"
# Written by the owner or the orchestrator, never by these tools; they report counts of matches only.
PRIVATE_TERMS = HOME / ".config" / "postluminal" / "private_terms.txt"
ARCHIVE = "postluminal-trajectories.tar.gz"
SESSIONS_DIR = "sessions"
# Shorter .env values (flags, ports, booleans) would redact ordinary words.
MIN_SECRET = 8
PUBLIC_EMAILS = frozenset({"halo@whitecircle.ai", "noreply@anthropic.com", "noreply@github.com"})
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# A reminder carries instruction and memory files Claude Code loads from outside the repository, so every one goes,
# an unterminated one to the end of its string. Hook payloads reach the model the same way.
REMINDER = re.compile(r"<system-reminder>.*?(?:</system-reminder>|\Z)", re.S)
HOOK_CONTEXT = re.compile(r"[^\n]*hook additional context:.*?(?:\n[ \t]*\n|\Z)", re.S)
MEMORY_MARKERS = re.compile(r"MEMORY\.md|auto-memory|Contents of /")
MODAL_TOKEN = re.compile(r"token_(?:id|secret)\s*=\s*\"([^\"]+)\"")
INSTRUCTION_NAMES = frozenset({"CLAUDE.md", "MEMORY.md", "AGENTS.md", "CLAUDE.local.md"})
INSTRUCTIONS_REMOVED = "[instruction file from outside the repository removed]"
OUTSIDE_REMOVED = "[file content from outside the project removed]"
REDACTED = "[redacted]"
TEXT_SUFFIXES = frozenset(
    {".jsonl", ".json", ".txt", ".md", ".log", ".yaml", ".yml", ".py", ".sh", ".glsl", ".gdshader", ""}
)

# Claude Code writes dozens of record classes (request blobs, prompt snapshots, tool-list deltas, session owner and
# credential records among them); only these carry the conversation itself. Everything else is dropped unseen.
ALLOWED_RECORD_TYPES = frozenset({"user", "assistant", "system"})
# Only these system subtypes are summaries and timings; any other (hook output, local command stdout, a subtype added
# later) is dropped. A queued prompt's `origin` names its sender and sockets, as does a user record's; the user keys
# carry MCP and classifier metadata; `compactMetadata` holds organisation ids and discovered tool names.
KEPT_SYSTEM_SUBTYPES = frozenset({"away_summary", "compact_boundary", "informational", "turn_duration"})
# Claude Code adds record metadata release by release (quota and plan state, working directories, MCP attribution,
# request ids), so a record keeps only these keys and loses every other one.
CONVERSATION_KEYS = frozenset(
    {"type", "uuid", "parentUuid", "timestamp", "sessionId", "isSidechain", "message", "toolUseResult"}
    | {"sourceToolAssistantUUID", "subtype", "content", "attachment", "isMeta", "isCompactSummary", "durationMs"}
)
ATTACHMENT_RECORD = "attachment"
ALLOWED_ATTACHMENT_TYPES = frozenset({"file", "edited_text_file", "queued_command"})
# Rendered copies of an attachment sit beside it and would bypass the replacement of its content.
RENDERED_KEYS = frozenset({"rendered", "renderedRole", "renderedBesideToolResult", "renderedInHumanTurn"})
IMAGE_BLOCKS = frozenset({"image", "document"})
IMAGE_REMOVED = "[image removed]"
# `data:` URLs, and base64 runs that start like a PNG, JPEG, WebP or GIF header.
IMAGE_TEXT = re.compile(
    r"data:(?:image|application)/[a-z+.-]+;base64,[A-Za-z0-9+/=]+|(?:iVBORw0KGgo|/9j/4|UklGR|R0lGOD)[A-Za-z0-9+/=]{190,}"
)
MCP_NAME = re.compile(r"mcp__[\w-]+")
MCP_NEUTRAL = "mcp__[server]__[tool]"
OUTSIDE_PATH = "~/[outside]"
HOME_PATH_BODY = r"/(?!\[outside\])[^\s\"'`)<>\\;|&,]*"
# Any absolute path in a command; `s/a/b/`, URLs and fractions have a word character or colon before the slash.
COMMAND_PATH = re.compile(r"(?<![\w./~$:-])(?:~|\$HOME|\$\{HOME\})?/[^\s\"'`;|&<>()\\]*")
PARENT_STEP = re.compile(r"(?:^|[\s/\"'=])\.\.(?:/|$|\s)")
# Tools whose results come from a path or command the tool input names.
SEARCH_TOOLS = frozenset({"Bash", "Grep", "Glob"})
# Paths a command may name without its result counting as outside material.
SYSTEM_PATHS = ("/usr/", "/bin/", "/sbin/", "/dev/null", "/dev/stdout", "/dev/stderr")
HOME_TOOL_PATHS = (".local/bin/", ".cache/uv/")
RESULT_WITHHELD = "[result of a command that may reach outside the project removed]"
IMAGE_DATA_KEY = "base64"
# A dict naming one of these paths and holding one of these keys is a file's content (Read and Edit results, Edit
# and Write inputs, file attachments).
PATH_KEYS = ("path", "filePath", "file_path", "filename")
CONTENT_KEYS = (
    "content",
    "snippet",
    "originalFile",
    "oldString",
    "newString",
    "old_string",
    "new_string",
    "structuredPatch",
    "hunks",
    "file_text",
)
# Paths below these roots are the submission's own work; any other file's content never ships.
NOTES_ROOT = Path("research_notes") / "halo-competition"


# jscpd:ignore-start  # noqa: ERA001
@dataclasses.dataclass
class Counts:
    instruction_files: int = 0
    outside_files: int = 0
    reminders: int = 0
    memory_markers: int = 0
    secret_values: int = 0
    emails: int = 0
    private_terms: int = 0
    dropped_records: int = 0
    dropped_attachments: int = 0
    images: int = 0
    rendered: int = 0
    stripped_keys: int = 0
    outside_paths: int = 0
    mcp_names: int = 0
    torn_lines: int = 0
    # jscpd:ignore-end  # noqa: ERA001


@dataclasses.dataclass
class Cleaner:
    repo: str
    secrets: set[str]
    terms: re.Pattern | None
    home: str
    roots: tuple[Path, ...] = dataclasses.field(init=False)
    home_path: re.Pattern = dataclasses.field(init=False)
    tool_paths: tuple[str, ...] = dataclasses.field(init=False)

    def __post_init__(self):
        self.roots = (Path(self.repo).resolve(), (Path(self.home) / NOTES_ROOT).resolve())
        # Written out or with ~ or $HOME; the lookahead in the body skips a path already rewritten.
        self.home_path = re.compile(
            r"(?<![\w.~$-])(?:~|\$HOME|\$\{HOME\}|" + re.escape(self.home) + ")" + HOME_PATH_BODY
        )
        self.tool_paths = (*SYSTEM_PATHS, *(f"{self.home}/{p}" for p in HOME_TOOL_PATHS))

    def outside_repo(self, path: str) -> bool:
        return not path.startswith(self.repo.rstrip("/") + "/")

    def outside_roots(self, path: str) -> bool:
        if path.startswith(OUTSIDE_PATH):
            return True
        if not Path(path).is_absolute():
            return False
        resolved = Path(path).resolve()
        return not any(resolved.is_relative_to(root) for root in self.roots)

    def expand_home(self, path: str) -> str:
        for marker in ("${HOME}", "$HOME", "~"):
            if path.startswith(marker + "/") or path == marker:
                return self.home + path[len(marker) :]
        return path

    def reaches_outside(self, command: str) -> bool:
        """Whether a command text names a path outside the project, other than a tool's own, or steps up with `..`."""
        if PARENT_STEP.search(command):
            return True
        for token in COMMAND_PATH.findall(command):
            path = self.expand_home(token)
            if not path.startswith(self.tool_paths) and self.outside_roots(path):
                return True
        return False


def term_pattern(terms: list[str]) -> re.Pattern | None:
    terms = [t.strip() for t in terms if t.strip()]
    return re.compile("|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)), re.I) if terms else None


def env_values(path: Path) -> set[str]:
    values = set()
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.strip().startswith("#"):
            values.add(value.strip().strip("'\""))
    return {v for v in values if len(v) >= MIN_SECRET}


def known_secrets(findings: Path | None) -> set[str]:
    values = env_values(SECRET_FILES[0]) if SECRET_FILES[0].exists() else set()
    if SECRET_FILES[1].exists():
        values.add(SECRET_FILES[1].read_text().strip())
    if SECRET_FILES[2].exists():
        values |= set(MODAL_TOKEN.findall(SECRET_FILES[2].read_text()))
    for path in SERVER_KEYS.glob("*.json"):
        values.add(json.loads(path.read_text()).get("key", ""))
    if findings and findings.exists():
        for line in findings.read_text().splitlines():
            if line.strip():
                finding = json.loads(line)
                values |= {finding.get("Raw", ""), finding.get("RawV2", "")}
    return {v for v in values if len(v) >= MIN_SECRET}


def clean_text(text: str, cleaner: Cleaner, counts: Counts) -> str:
    def reminder(match: re.Match) -> str:
        counts.reminders += 1
        return ""

    def memory_marker(match: re.Match) -> str:
        counts.memory_markers += 1
        return REDACTED

    def email(match: re.Match) -> str:
        address = match.group(0).lower()
        if address in PUBLIC_EMAILS or address.endswith("@users.noreply.github.com"):
            return match.group(0)
        counts.emails += 1
        return "[email]"

    def home_path(match: re.Match) -> str:
        expanded = cleaner.expand_home(match.group(0))
        if expanded.startswith(cleaner.tool_paths):
            # Kept as `~/...` so a verify pass still sees the tool-path exemption that `reaches_outside` gave the
            # command; rewriting it to OUTSIDE_PATH would make the second pass withhold results the first kept.
            return "~" + expanded[len(cleaner.home) :]
        if not cleaner.outside_roots(expanded):
            return match.group(0)
        counts.outside_paths += 1
        return OUTSIDE_PATH

    def mcp_name(match: re.Match) -> str:
        counts.mcp_names += 1
        return MCP_NEUTRAL

    text = REMINDER.sub(reminder, text)
    text = HOOK_CONTEXT.sub(reminder, text)
    text = MEMORY_MARKERS.sub(memory_marker, text)
    text, found = IMAGE_TEXT.subn(IMAGE_REMOVED, text)
    counts.images += found
    text = cleaner.home_path.sub(home_path, text)
    text = MCP_NAME.sub(mcp_name, text)
    for value in sorted(cleaner.secrets, key=len, reverse=True):
        if value in text:
            counts.secret_values += text.count(value)
            text = text.replace(value, REDACTED)
    text = EMAIL.sub(email, text)
    if cleaner.terms:
        text, found = cleaner.terms.subn(REDACTED, text)
        counts.private_terms += found
    return text


def _path_of(node) -> str | None:
    if not isinstance(node, dict):
        return None
    return next((node[key] for key in PATH_KEYS if isinstance(node.get(key), str)), None)


def _withhold(node: dict, cleaner: Cleaner, counts: Counts, in_instructions: bool) -> dict:
    """Replaces the content keys of a file dict that lies outside the project; an already replaced one is left alone."""
    path = _path_of(node)
    if path is None or not any(key in node for key in CONTENT_KEYS):
        return node
    if cleaner.outside_repo(path) and (in_instructions or Path(path).name in INSTRUCTION_NAMES or "/memory/" in path):
        placeholder = INSTRUCTIONS_REMOVED
    elif cleaner.outside_roots(path):
        placeholder = OUTSIDE_REMOVED
    else:
        return node
    # Either placeholder counts as done: the path of an instruction file is rewritten to OUTSIDE_PATH, which sends a
    # second pass down the outside-file branch.
    live = [key for key in CONTENT_KEYS if key in node and node[key] not in (INSTRUCTIONS_REMOVED, OUTSIDE_REMOVED)]
    if not live:
        return node
    if placeholder == INSTRUCTIONS_REMOVED:
        counts.instruction_files += 1
    else:
        counts.outside_files += 1
    return {**node, **dict.fromkeys(live, placeholder)}


def clean_value(node, cleaner: Cleaner, counts: Counts, in_instructions: bool = False):
    """A cleaned copy of one parsed transcript record."""
    if isinstance(node, str):
        return clean_text(node, cleaner, counts)
    if isinstance(node, list):
        kept = [item for item in node if not (isinstance(item, dict) and item.get("type") in IMAGE_BLOCKS)]
        counts.images += len(node) - len(kept)
        return [clean_value(item, cleaner, counts, in_instructions) for item in kept]
    if not isinstance(node, dict):
        return node
    node = _withhold(node, cleaner, counts, in_instructions)
    counts.images += IMAGE_DATA_KEY in node
    inside = in_instructions or node.get("type") == "instructions"
    return {
        clean_text(key, cleaner, counts): clean_value(value, cleaner, counts, inside)
        for key, value in node.items()
        if key != IMAGE_DATA_KEY
    }


def _result_withheld(record: dict, cleaner: Cleaner) -> bool:
    """Whether a user record carries the result of a Read or Edit of a file outside the project."""
    result = record.get("toolUseResult")
    if not isinstance(result, dict):
        return False
    path = _path_of(result) or _path_of(result.get("file"))
    return path is not None and cleaner.outside_roots(path)


def _blank(node, placeholder: str):
    """The node with every string replaced, so a result's shape stays and none of its text does."""
    if isinstance(node, str):
        return placeholder
    if isinstance(node, list):
        return [_blank(item, placeholder) for item in node]
    if isinstance(node, dict):
        return {key: _blank(value, placeholder) for key, value in node.items()}
    return node


def _withhold_tool_results(
    record: dict, counts: Counts, placeholder: str = OUTSIDE_REMOVED, tool_use_ids: set[str] | None = None
) -> None:
    """Replaces the result blocks of a record: all of them, or only those answering the given tool calls."""
    message = record.get("message")
    blocks = message.get("content") if isinstance(message, dict) else None
    for block in blocks if isinstance(blocks, list) else ():
        if not (
            isinstance(block, dict) and block.get("type") == "tool_result" and block.get("content") != placeholder
        ):
            continue
        if tool_use_ids is None or block.get("tool_use_id") in tool_use_ids:
            block["content"] = placeholder
            counts.outside_files += 1


def _risky_tool_uses(record: dict, cleaner: Cleaner) -> set[str]:
    """Ids of the Bash, Grep and Glob calls of an assistant record that may have read outside the project: the call
    names a path outside it, steps up with `..`, or ran in a working directory outside it."""
    message = record.get("message")
    blocks = message.get("content") if isinstance(message, dict) else None
    ran_outside = isinstance(record.get("cwd"), str) and cleaner.outside_roots(record["cwd"])
    risky = set()
    for block in blocks if isinstance(blocks, list) else ():
        if not (isinstance(block, dict) and block.get("type") == "tool_use" and block.get("name") in SEARCH_TOOLS):
            continue
        strings = " ".join(v for v in (block.get("input") or {}).values() if isinstance(v, str))
        if block.get("id") and (ran_outside or cleaner.reaches_outside(strings)):
            risky.add(block["id"])
    return risky


def _withhold_search_results(record: dict, counts: Counts, withheld: set[str]) -> None:
    """Replaces the results of withheld calls: the result blocks and the record's `toolUseResult`."""
    message = record.get("message")
    blocks = message.get("content") if isinstance(message, dict) else None
    answered = {b.get("tool_use_id") for b in blocks if isinstance(b, dict)} if isinstance(blocks, list) else set()
    ids = answered & withheld
    if not ids:
        return
    _withhold_tool_results(record, counts, RESULT_WITHHELD, ids)
    blank = _blank(record.get("toolUseResult"), RESULT_WITHHELD)
    if blank != record.get("toolUseResult"):
        record["toolUseResult"] = blank
        counts.outside_files += 1


def keeps_record(record, counts: Counts) -> bool:
    """Whether the allowlist admits a session record; counts what it refuses."""
    if not isinstance(record, dict):
        counts.dropped_records += 1
        return False
    kind = record.get("type")
    if kind == "system" and record.get("subtype") not in KEPT_SYSTEM_SUBTYPES:
        counts.dropped_records += 1
        return False
    if kind in ALLOWED_RECORD_TYPES:
        return True
    if kind != ATTACHMENT_RECORD:
        counts.dropped_records += 1
        return False
    attachment = record.get("attachment")
    if isinstance(attachment, dict) and attachment.get("type") in ALLOWED_ATTACHMENT_TYPES:
        return True
    counts.dropped_attachments += 1
    return False


def clean_record(record, cleaner: Cleaner, counts: Counts, withheld: set[str] | None = None) -> dict | None:
    """A cleaned session record, or None when the allowlist refuses it. `withheld` collects the ids of the file's
    search-tool calls whose results are removed; assistant and user records are separate lines, so the caller keeps it
    across one file."""
    if not keeps_record(record, counts):
        return None
    counts.rendered += len(RENDERED_KEYS & record.keys())
    record = {k: v for k, v in record.items() if k not in RENDERED_KEYS}
    withheld = set() if withheld is None else withheld
    withheld |= _risky_tool_uses(record, cleaner)
    counts.stripped_keys += len(record.keys() - CONVERSATION_KEYS)
    record = {k: v for k, v in record.items() if k in CONVERSATION_KEYS}
    attachment = record.get("attachment")
    if isinstance(attachment, dict) and attachment.get("type") == "queued_command" and "origin" in attachment:
        counts.stripped_keys += 1
        record = {**record, "attachment": {k: v for k, v in attachment.items() if k != "origin"}}
    cleaned = clean_value(record, cleaner, counts)
    if _result_withheld(record, cleaner):
        _withhold_tool_results(cleaned, counts)
    _withhold_search_results(cleaned, counts, withheld)
    return cleaned


def _parse(line: str):
    try:
        return json.loads(line)
    except ValueError:
        return None


def _jsonl_records(path: Path, counts: Counts) -> Iterable:
    """The parsed lines of a JSONL file; a line that is not valid JSON (a torn write) is counted and skipped."""
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = _parse(line)
            if record is None:
                counts.torn_lines += 1
                continue
            yield record


def _is_session(path: Path, root: Path) -> bool:
    return path.relative_to(root).parts[0] == SESSIONS_DIR


def _is_text(path: Path) -> bool:
    if path.suffix not in TEXT_SUFFIXES:
        return False
    try:
        path.read_text()
    except UnicodeDecodeError:
        return False
    return True


def clean_tree(raw: Path, clean: Path, cleaner: Cleaner) -> dict:
    """Cleans every text file under raw into clean; files that are not text (screenshots, images) are dropped, since
    nothing here can check them."""
    counts, files, dropped = Counts(), 0, 0
    for path in sorted(p for p in raw.rglob("*") if p.is_file()):
        target = clean / path.relative_to(raw)
        if not _is_text(path):
            dropped += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".jsonl":
            session, withheld = _is_session(path, raw), set()
            cleaned = (
                clean_record(r, cleaner, counts, withheld) if session else clean_value(r, cleaner, counts)
                for r in _jsonl_records(path, counts)
            )  # fmt: skip
            target.write_text("".join(json.dumps(r) + "\n" for r in cleaned if r is not None))
        else:
            target.write_text(clean_text(path.read_text(), cleaner, counts))
        files += 1
    return {"files": files, "binary_dropped": dropped, **dataclasses.asdict(counts)}


def verify_tree(clean: Path, cleaner: Cleaner) -> dict:
    """What cleaning would still find in an already-cleaned tree: every count must be zero. A record or attachment type
    outside the allowlist, and a torn line, count as findings."""
    counts = Counts()
    for path in sorted(p for p in clean.rglob("*") if p.is_file()):
        if path.suffix != ".jsonl":
            clean_text(path.read_text(), cleaner, counts)
        elif _is_session(path, clean):
            withheld = set()
            for record in _jsonl_records(path, counts):
                clean_record(record, cleaner, counts, withheld)
        else:
            for record in _jsonl_records(path, counts):
                clean_value(record, cleaner, counts)
    return dataclasses.asdict(counts)


def private_terms_present() -> bool:
    return PRIVATE_TERMS.exists()


def build_cleaner(findings: Path | None) -> Cleaner:
    owner_terms = [t for t in PRIVATE_TERMS.read_text().splitlines() if t.strip()] if private_terms_present() else []
    # An empty owner list stays empty so the commands still refuse to run.
    terms = term_pattern(owner_terms) if owner_terms else None
    return Cleaner(str(REPO), known_secrets(findings), terms, str(HOME))


def session_roots(candidates: Iterable[Path]) -> list[Path]:
    """The existing directories among candidates, each real directory once however many symlinks reach it."""
    roots: dict[Path, None] = {}
    for candidate in candidates:
        if candidate.exists():
            roots[candidate.resolve()] = None
    return list(roots)


def _collect(args: argparse.Namespace) -> int:
    STAGING.mkdir(parents=True, exist_ok=True)
    STAGING.chmod(0o700)
    raw = STAGING / "raw"
    if raw.exists():
        shutil.rmtree(raw)
    inventory, counts, skipped = [], Counts(), 0
    for root in session_roots(SESSION_ROOTS):
        # Only transcripts: tool-results and metadata files beside them hold unchecked file contents.
        outside_memory = [p for p in root.rglob("*") if p.is_file() and "memory" not in p.relative_to(root).parts]
        skipped += sum(p.suffix != ".jsonl" for p in outside_memory)
        for source in sorted(p for p in outside_memory if p.suffix == ".jsonl"):
            target = raw / SESSIONS_DIR / root.name / source.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            stamps = sorted(
                s for s in (r.get("timestamp") for r in _jsonl_records(target, counts) if isinstance(r, dict)) if s
            )
            inventory.append({"session": source.stem, "subagent": "subagents" in source.parts, "bytes": source.stat().st_size,
                              "first": stamps[0] if stamps else None, "last": stamps[-1] if stamps else None})  # fmt: skip
    for out in args.eval or []:
        for set_dir in sorted(p for p in out.iterdir() if (p / "items.jsonl").exists()):
            label = f"{out.parents[0].name}-{out.parents[1].name}"
            shutil.copytree(set_dir, raw / "model_loops" / label / set_dir.name)
    (STAGING / "inventory.json").write_text(json.dumps(inventory, indent=1) + "\n")
    report = {
        "sessions": sum(not row["subagent"] for row in inventory),
        "transcripts": len(inventory),
        "non_jsonl_skipped": skipped,
        "torn_lines": counts.torn_lines,
    }
    print(json.dumps({**report, "staging": str(STAGING)}))
    return 0


def _cleaner_with_terms(args: argparse.Namespace) -> Cleaner | None:
    """The cleaner, or None after printing why the private-term list is missing or empty: no step that decides what
    ships runs without it."""
    cleaner = build_cleaner(args.findings)
    if cleaner.terms is None:
        print(
            json.dumps(
                {
                    "error": "the private-term list is absent or empty; the owner must write it",
                    "path": str(PRIVATE_TERMS),
                }
            )
        )
    return cleaner if cleaner.terms else None


def _clean(args: argparse.Namespace) -> int:
    cleaner = _cleaner_with_terms(args)
    if cleaner is None:
        return 1
    clean = STAGING / "clean"
    if clean.exists():
        shutil.rmtree(clean)
    report = clean_tree(STAGING / "raw", clean, cleaner)
    (STAGING / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))
    return 0


def _verify(args: argparse.Namespace) -> int:
    cleaner = _cleaner_with_terms(args)
    if cleaner is None:
        return 1
    problems = verify_tree(STAGING / "clean", cleaner)
    print(json.dumps(problems))
    return 1 if any(problems.values()) else 0


def _pack(args: argparse.Namespace) -> int:
    """Packs clean/ only after verify passes on it with the term list."""
    if _verify(args):
        return 1
    archive = STAGING / ARCHIVE
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(STAGING / "clean", arcname="trajectories")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    print(json.dumps({"archive": str(archive), "bytes": archive.stat().st_size, "sha256": digest}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postluminal.trajectories")
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("collect", help="copy the competition sessions and eval loops to the staging directory")
    collect.add_argument("--eval", type=Path, nargs="*", help="eval-command output directories")
    collect.set_defaults(handler=_collect)
    for name, handler, help_text in (
        ("clean", _clean, "clean raw/ into clean/"),
        ("verify", _verify, "rescan clean/"),
        ("pack", _pack, "verify clean/, then tar and gzip it"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--findings", type=Path, help="trufflehog's JSON findings, whose values are redacted")
        command.set_defaults(handler=handler)
    # The package's common argparse ending; a helper for it would only forward.
    # jscpd:ignore-start  # noqa: ERA001
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
# jscpd:ignore-end  # noqa: ERA001
