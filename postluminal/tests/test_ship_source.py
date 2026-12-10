import re

from postluminal import PROJECT_DIR

UPLOAD = PROJECT_DIR / "modal" / "upload.py"


def test_upload_creates_the_repo_private():
    source = UPLOAD.read_text()
    creates = re.findall(r'\["hf", "repos", "create"[^\]]*\]', source)
    assert creates, "upload.py creates its repos"
    assert all('"--private"' in create for create in creates)
    assert 'raise RuntimeError(f"{repo_id} exists and is public' in source


def test_every_upload_creates_a_missing_repo_private():
    roots = [PROJECT_DIR / name for name in ("src", "modal", "scripts", "eval", "space")]
    uploads = []
    for path in (p for root in roots for p in root.rglob("*.py")):
        uploads += [(path, call) for call in re.findall(r'\[\s*"hf",\s*"upload"[^\]]*\]', path.read_text())]
    for path in (p for root in roots for p in root.rglob("*.sh")):
        uploads += [(path, line) for line in path.read_text().splitlines() if re.search(r"\bhf upload\b", line)]
    assert len([path for path, _ in uploads if path.name == "upload.py"]) == 2, "upload.py's two uploads are found"
    for path, call in uploads:
        assert "--private" in call, f"{path}: {call}"


def test_no_code_makes_a_repo_public():
    roots = [PROJECT_DIR / name for name in ("src", "modal", "scripts", "eval", "space", "tests")]
    for path in (p for root in roots for pattern in ("*.py", "*.sh", "*.js") for p in root.rglob(pattern)):
        if path.name == "test_ship_source.py":
            continue
        text = path.read_text(errors="ignore")
        assert "--no-private" not in text and "--public" not in text, f"{path} changes a repo's visibility"
