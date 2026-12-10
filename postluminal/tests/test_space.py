import json
import re
from pathlib import Path

import numpy as np
import pytest
from test_gallery import _own_frame, _write_fixture

from postluminal import gallery, space

# The page is built from this source into space.SHELL, and the built files are committed.
APP_SOURCE = space.SHELL.parent / "space-app" / "src"


def _page_source() -> dict[str, str]:
    return {str(p.relative_to(APP_SOURCE)): p.read_text() for p in sorted(APP_SOURCE.rglob("*.ts*"))}


WRITEUP = "# Postluminal\n\nTeam lead: @NovusEdge\n\nText.\n\n## Platforms used\n\nModal.\n\n## Third-party materials\n\nGodot.\n"


def _inputs(tmp_path, writeup=WRITEUP):
    (tmp_path / "w.md").write_text(writeup)
    gallery = tmp_path / "g"
    (gallery / "media").mkdir(parents=True)
    (gallery / "gallery.json").write_text(json.dumps({"entries": []}))
    (gallery / "media" / "a.webm").write_bytes(b"x")
    figures = tmp_path / "f"
    figures.mkdir()
    (figures / "pass_rates.svg").write_text("<svg/>")
    return tmp_path / "w.md", gallery, figures


def test_the_team_lead_line_must_open_the_writeup():
    assert space.writeup_problems(WRITEUP, final=True) == []
    late = "# T\n" + "line\n" * 20 + "Team lead: @NovusEdge\n"
    assert any("Team lead" in p for p in space.writeup_problems(late, final=False))


def test_the_final_writeup_needs_its_sections_and_no_open_markers():
    problems = space.writeup_problems("# T\nTeam lead: @NovusEdge\nTODO numbers\n", final=True)
    assert any("Platforms used" in p for p in problems)
    assert any("Third-party" in p for p in problems)
    assert any("unfinished" in p for p in problems)
    assert space.writeup_problems("# T\nTeam lead: @NovusEdge\nTODO numbers\n", final=False) == []


def test_build_lays_out_the_static_space(tmp_path):
    writeup, gallery, figures = _inputs(tmp_path)
    out = tmp_path / "out"
    space.build(writeup, gallery, figures, None, out, final=True)
    for name in (
        "index.html",
        "writeup.md",
        "README.md",
        "gallery/gallery.json",
        "gallery/media/a.webm",
        "figures/pass_rates.svg",
    ):
        assert (out / name).exists(), name
    index = (out / "index.html").read_text()
    assets = re.findall(r'(?:src|href)="\./(assets/[^"]+)"', index)
    assert any(a.endswith(".js") for a in assets) and any(a.endswith(".css") for a in assets), assets
    for asset in assets:
        assert (out / asset).exists(), f"index.html links {asset}, which the build did not lay out"
    readme = (out / "README.md").read_text()
    assert readme.startswith("---\n") and "sdk: static\n" in readme and "app_file: index.html\n" in readme


def test_build_ships_the_notices_for_the_bundled_javascript(tmp_path):
    writeup, gallery, figures = _inputs(tmp_path)
    out = tmp_path / "out"
    space.build(writeup, gallery, figures, None, out, final=True)
    assert (out / "THIRD_PARTY_COMPONENTS.txt").read_text() == space.COMPONENTS.read_text()


def test_build_refuses_a_writeup_with_problems(tmp_path):
    writeup, gallery, figures = _inputs(tmp_path, "# T\nno lead line\n")
    with pytest.raises(SystemExit):
        space.build(writeup, gallery, figures, None, tmp_path / "out", final=False)


def test_the_page_bundles_its_scripts_and_builds_the_gallery_with_text_only():
    source = _page_source()
    remote_imports = [name for name, text in source.items() if re.search(r"""from\s+["']https?://""", text)]
    assert not remote_imports, f"{remote_imports} import from a URL; the page must make no third-party request"
    assert not re.search(r'<(?:script|link)[^>]+(?:src|href)="https?://', (space.SHELL / "index.html").read_text())
    # Only the owner's writeup is rendered from an HTML string; a gallery field never is.
    html_sinks = {name for name, text in source.items() if re.search(r"(?i)innerHTML|insertAdjacentHTML", text)}
    assert html_sinks == {"views/Writeup.tsx"}, html_sinks
    assert source["views/Writeup.tsx"].count("dangerouslySetInnerHTML") == 1
    assert 'from "marked"' in source["views/Writeup.tsx"]


def test_the_page_reads_only_fields_the_gallery_writes(tmp_path):
    _write_fixture(tmp_path)
    selected = gallery.select(
        [tmp_path / "base"], [tmp_path / "tuned"], {"base": "Base", "tuned": "Tuned"}, frame_of=_own_frame
    )
    entry = selected["entries"][0]
    entry["media"] = dict.fromkeys(gallery.MEDIA, "media/x")
    page = "\n".join(_page_source().values())
    reads = {  # the entry fields the page's source reads, as (object path, field)
        (): ("id", "set", "kind", "source", "construct", "credit", "media", "base", "tuned"),
        ("base",): (
            "pass_at_1", "passed_at", "compiled", "compile_error", "failure", "port", "message",
            "attempts", "final_attempt", "final_port",
        ),
        ("media",): ("webm", "mp4", "webp"),
    }
    for path, fields in reads.items():
        node = entry
        for key in path:
            node = node[key]
        for field in fields:
            assert re.search(rf"\b{field}\b", page), f"the page no longer reads {field}"
            if field not in ("construct", "credit"):  # written only on exemplar and real entries
                assert field in node, f"{'.'.join(path)}.{field}: the page reads a field the gallery does not write"

    # The gallery-level fields, from a selection whose set 3 shaders all look alike so the pairs are written.
    lookalike = gallery.select(
        [tmp_path / "base"], [tmp_path / "tuned"], {"base": "Base", "tuned": "Tuned"},
        frame_of=lambda item: _own_frame({"id": "r"}) if item["id"].startswith("r") else _own_frame(item),
    )
    assert lookalike["set3_lookalike_pairs"], "the fixture no longer yields look-alike pairs"
    gallery_level = [  # (where, the object the gallery wrote there, the fields the page reads from it)
        ("gallery", lookalike, ("labels", "counts", "headline", "still_fails", "selection_note", "set3_lookalike_pairs")),
        ("set3_lookalike_pairs[]", lookalike["set3_lookalike_pairs"][0], ("a", "b", "correlation")),
        ("headline[]", lookalike["headline"][0], ("label", "base_pass", "base_n", "tuned_pass", "tuned_n")),
        ("still_fails[]", gallery._still_fails(entry, "base"), ("id", "set", "side", "attempts", "error_line")),
    ]
    for where, node, fields in gallery_level:
        for field in fields:
            assert re.search(rf"\b{field}\b", page), f"the page no longer reads {field}"
            assert field in node, f"{where}.{field}: the page reads a field the gallery does not write"
    attempt = entry["base"]["attempts"][0]
    for field in ("attempt", "passed", "failure", "error_line"):
        assert field in attempt, f"attempts[].{field}: the page reads a field the gallery does not write"

    # Written only when a render, a mismatch or the compile fixer adds them: checked against gallery.py's source.
    written = (Path(gallery.__file__)).read_text()
    for field in ("fixed_by", "share_within", "panel", "diff_order", "width", "height", "gap",
                  "tile", "diff", "final", "final_diff"):
        assert re.search(rf"\b{field}\b", page), f"the page no longer reads {field}"
        assert re.search(rf"""["']{field}["']""", written), f"{field}: the page reads a field gallery.py does not write"


def test_the_page_reads_the_retry_fields_and_words_their_statuses():
    page = "\n".join(_page_source().values())
    for field in ("attempts", "final_port", "error_line", "final_diff"):
        assert re.search(rf"\b{field}\b", page), f"the page no longer reads {field}"
    assert re.search(r"\bmedia\.final\b", page), "the page no longer plays the final clip"
    shipped = "\n".join(p.read_text() for p in (space.SHELL / "assets").glob("*.js"))
    for text in ("Pass on attempt ", "Fail after ", "Final result", "No difference clip for the final ports."):
        assert text in shipped, f"the built page lost {text!r}; rebuild it with pnpm build"


def test_build_refuses_a_gallery_that_was_selected_but_not_rendered(tmp_path):
    writeup, gallery_dir, figures = _inputs(tmp_path)
    (gallery_dir / "gallery.json").write_text(json.dumps({"entries": [{"id": "a"}]}))
    with pytest.raises(SystemExit, match="gallery render"):
        space.build(writeup, gallery_dir, figures, None, tmp_path / "out", final=True)


def test_an_empty_gallery_shows_a_note_not_an_empty_grid(tmp_path):
    writeup, gallery, figures = _inputs(tmp_path)
    out = tmp_path / "out"
    space.build(writeup, gallery, figures, None, out, final=True)
    shipped = "\n".join(p.read_text() for p in (out / "assets").glob("*.js"))
    assert "None in this run." in shipped
    assert json.loads((out / "gallery" / "gallery.json").read_text()) == {"entries": []}
    assert "data.counts ?? {}" in _page_source()["views/Results.tsx"], "a gallery without counts must not throw"
