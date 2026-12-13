"""Tests for Sphinx i18n: ``diagram`` directive and translation checks."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import pytest
from babel.messages.catalog import Catalog
from babel.messages.pofile import read_po, write_po
from sphinx.application import Sphinx

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _write_po(path: Path, catalog: Catalog) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        write_po(stream, catalog, no_location=True)


def _touch_later(path: Path) -> None:
    """Move ``path``'s mtime clearly past the previous build's read time."""
    later = time.time() + 5
    os.utime(path, (later, later))


def _build_html(src: Path, out: Path, doctrees: Path, language: str) -> str:
    app = Sphinx(
        srcdir=str(src),
        confdir=str(src),
        outdir=str(out),
        doctreedir=str(doctrees),
        buildername="html",
        confoverrides={"language": language},
        warningiserror=True,
        status=None,
    )
    app.build()
    return (out / "index.html").read_text(encoding="utf-8")


def test_diagram_override_changes_trigger_incremental_rebuilds(
    tmp_path: Path,
) -> None:
    ext_dir = PROJECT_ROOT / "docs" / "_ext"
    src = tmp_path / "src"
    diagrams = src / "_diagrams"
    diagrams.mkdir(parents=True)
    (diagrams / "sample.html").write_text("<div>EN_DIAGRAM</div>", encoding="utf-8")
    (src / "conf.py").write_text(
        f"import sys\nsys.path.insert(0, {str(ext_dir)!r})\nextensions = ['diagram']\n",
        encoding="utf-8",
    )
    (src / "index.rst").write_text(
        "Title\n=====\n\n.. diagram:: sample\n", encoding="utf-8"
    )
    out = tmp_path / "out"
    doctrees = tmp_path / "doctrees"

    # 1. No override yet: the English fallback is used.
    html = _build_html(src, out, doctrees, "ja")
    assert "<div>EN_DIAGRAM</div>" in html

    # 2. Adding an override invalidates the page in an incremental build.
    override = diagrams / "ja" / "sample.html"
    override.parent.mkdir()
    override.write_text("<div>JA_DIAGRAM_V1</div>", encoding="utf-8")
    html = _build_html(src, out, doctrees, "ja")
    assert "<div>JA_DIAGRAM_V1</div>" in html
    assert "EN_DIAGRAM" not in html

    # 3. Modifying the override is picked up.
    override.write_text("<div>JA_DIAGRAM_V2</div>", encoding="utf-8")
    _touch_later(override)
    html = _build_html(src, out, doctrees, "ja")
    assert "<div>JA_DIAGRAM_V2</div>" in html

    # 4. Deleting the override falls back to English again.
    override.unlink()
    html = _build_html(src, out, doctrees, "ja")
    assert "<div>EN_DIAGRAM</div>" in html
    assert "JA_DIAGRAM" not in html

    # 5. An unchanged tree is not reported outdated by the extension.
    diagram = _load_module("diagram", ext_dir / "diagram.py")
    app = Sphinx(
        srcdir=str(src),
        confdir=str(src),
        outdir=str(out),
        doctreedir=str(doctrees),
        buildername="html",
        confoverrides={"language": "ja"},
        warningiserror=True,
        status=None,
    )
    assert diagram.get_outdated(app, app.env, set(), set(), set()) == []
    assert diagram.get_outdated(app, app.env, set(), {"index"}, set()) == []


@pytest.mark.skipif(
    os.name == "nt", reason="scripts/build-docs.sh is a POSIX shell script"
)
def test_build_docs_removes_orphaned_compiled_catalogs(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / "scripts").mkdir(parents=True)
    shutil.copy2(PROJECT_ROOT / "scripts" / "build-docs.sh", project / "scripts")
    docs = project / "docs"
    lc_dir = docs / "locale" / "ja" / "LC_MESSAGES"
    lc_dir.mkdir(parents=True)
    (docs / "conf.py").write_text(
        "locale_dirs = ['locale/']\n"
        "gettext_compact = False\n"
        "exclude_patterns = ['_build']\n",
        encoding="utf-8",
    )
    (docs / "index.rst").write_text("Title\n=====\n\nHello world.\n", encoding="utf-8")
    po = Catalog(locale="ja")
    po.add("Title", "タイトル")
    po.add("Hello world.", "こんにちは世界。")
    _write_po(lc_dir / "index.po", po)

    # Stand-in for ``uv run --group docs sphinx-build ...``.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(
        f'#!/bin/sh\nshift 4\nexec "{sys.executable}" -m sphinx -q "$@"\n',
        encoding="utf-8",
    )
    uv.chmod(0o755)
    environment = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}

    def build() -> str:
        subprocess.run(
            ["bash", str(project / "scripts" / "build-docs.sh")],
            check=True,
            env=environment,
            capture_output=True,
        )
        return (docs / "_build" / "html" / "ja" / "index.html").read_text(
            encoding="utf-8"
        )

    html = build()
    assert "こんにちは世界。" in html
    assert (lc_dir / "index.mo").is_file()

    # Deleting the catalog removes its compiled .mo and the translation, even
    # in an incremental build.
    (lc_dir / "index.po").unlink()
    html = build()
    assert not (lc_dir / "index.mo").exists()
    assert "こんにちは世界。" not in html
    assert "Hello world." in html


def test_diagram_extension_fallback_override_and_dependency(tmp_path: Path) -> None:
    ext_dir = PROJECT_ROOT / "docs" / "_ext"
    diagram = _load_module("diagram", ext_dir / "diagram.py")

    src = tmp_path / "src"
    diagrams = src / "_diagrams"
    diagrams.mkdir(parents=True)
    en_svg = diagrams / "sample.html"
    en_svg.write_text("<div>EN_DIAGRAM_V1</div>", encoding="utf-8")

    # Fallback when localized diagram does not exist.
    chosen, fallback = diagram.resolve_diagram_path(src, "sample", "ja")
    assert chosen == en_svg
    assert fallback == en_svg

    # Override when localized diagram exists.
    ja_dir = diagrams / "ja"
    ja_dir.mkdir()
    ja_svg = ja_dir / "sample.html"
    ja_svg.write_text("<div>JA_DIAGRAM_V1</div>", encoding="utf-8")
    chosen_ja, fallback_ja = diagram.resolve_diagram_path(src, "sample", "ja")
    assert chosen_ja == ja_svg
    assert fallback_ja == en_svg

    # End-to-end Sphinx build using the directive (both fallback and override).
    (src / "conf.py").write_text(
        f"import sys\nsys.path.insert(0, {str(ext_dir)!r})\nextensions = ['diagram']\n",
        encoding="utf-8",
    )
    (src / "index.rst").write_text(
        "Title\n=====\n\n.. diagram:: sample\n",
        encoding="utf-8",
    )

    out_en = tmp_path / "out_en"
    doctrees_en = tmp_path / "doctrees_en"
    app_en = Sphinx(
        srcdir=str(src),
        confdir=str(src),
        outdir=str(out_en),
        doctreedir=str(doctrees_en),
        buildername="html",
        confoverrides={"language": "en"},
        warningiserror=True,
    )
    app_en.build()
    assert "<div>EN_DIAGRAM_V1</div>" in (out_en / "index.html").read_text(
        encoding="utf-8"
    )
    assert any(
        Path(dep).resolve() == en_svg.resolve()
        for dep in app_en.env.dependencies["index"]
    )

    out_ja = tmp_path / "out_ja"
    doctrees_ja = tmp_path / "doctrees_ja"
    app_ja = Sphinx(
        srcdir=str(src),
        confdir=str(src),
        outdir=str(out_ja),
        doctreedir=str(doctrees_ja),
        buildername="html",
        confoverrides={"language": "ja"},
        warningiserror=True,
    )
    app_ja.build()
    assert "<div>JA_DIAGRAM_V1</div>" in (out_ja / "index.html").read_text(
        encoding="utf-8"
    )
    assert any(
        Path(dep).resolve() == ja_svg.resolve()
        for dep in app_ja.env.dependencies["index"]
    )


def test_check_translations_detects_issues_and_updates(tmp_path: Path) -> None:
    checker = _load_module(
        "check_translations", PROJECT_ROOT / "scripts" / "check-translations.py"
    )

    pot_dir = tmp_path / "pot"
    lc_dir = tmp_path / "locale" / "ja" / "LC_MESSAGES"

    pot = Catalog()
    pot.add("Hello")
    pot.add("World")
    _write_po(pot_dir / "index.pot", pot)

    # Missing required catalog is reported.
    errors = checker.check_catalogs(pot_dir, lc_dir, required_pages=("index",))
    assert any("missing required catalog" in err for err in errors)

    # Update creates the catalog; untranslated entries fail for required pages.
    written = checker.update_catalogs(pot_dir, lc_dir, pages=("index",))
    assert written == [lc_dir / "index.po"]
    errors = checker.check_catalogs(pot_dir, lc_dir, required_pages=("index",))
    assert any("untranslated" in err for err in errors)

    # Fully translated catalog passes.
    po = Catalog(locale="ja")
    po.add("Hello", "こんにちは")
    po.add("World", "世界")
    _write_po(lc_dir / "index.po", po)
    assert checker.check_catalogs(pot_dir, lc_dir, required_pages=("index",)) == []

    # Fuzzy entry is rejected for required pages.
    fuzzy_po = Catalog(locale="ja")
    fuzzy_po.add("Hello", "こんにちは", flags=("fuzzy",))
    fuzzy_po.add("World", "世界")
    _write_po(lc_dir / "index.po", fuzzy_po)
    errors = checker.check_catalogs(pot_dir, lc_dir, required_pages=("index",))
    assert any("fuzzy" in err for err in errors)

    # Missing, extra, and obsolete entries are rejected.
    bad_po = Catalog(locale="ja")
    bad_po.add("Hello", "こんにちは")
    bad_po.add("Extra", "余分")
    bad_po.obsolete["Old"] = bad_po.add("Old", "古い")
    del bad_po["Old"]
    _write_po(lc_dir / "index.po", bad_po)
    errors = checker.check_catalogs(pot_dir, lc_dir, required_pages=("index",))
    assert any("missing msgid" in err for err in errors)
    assert any("extra msgid" in err for err in errors)
    assert any("obsolete" in err for err in errors)

    # Stale .po without matching .pot is rejected.
    stale_po = Catalog(locale="ja")
    stale_po.add("Orphan", "孤立")
    _write_po(lc_dir / "removed.po", stale_po)
    errors = checker.check_catalogs(pot_dir, lc_dir, required_pages=("index",))
    assert any("stale catalog" in err for err in errors)


def _load_checker() -> ModuleType:
    return _load_module(
        "check_translations", PROJECT_ROOT / "scripts" / "check-translations.py"
    )


def _hello_world_pot(pot_dir: Path) -> None:
    pot = Catalog()
    pot.add("Hello")
    pot.add("World")
    _write_po(pot_dir / "index.pot", pot)


def test_check_translations_rejects_context(tmp_path: Path) -> None:
    checker = _load_checker()
    pot_dir = tmp_path / "pot"
    lc_dir = tmp_path / "LC_MESSAGES"
    _hello_world_pot(pot_dir)
    po = Catalog(locale="ja")
    po.add("Hello", "こんにちは", context="menu")
    po.add("World", "世界")
    _write_po(lc_dir / "index.po", po)
    errors = checker.check_catalogs(pot_dir, lc_dir, required_pages=("index",))
    assert any("missing msgid" in err and "'Hello'" in err for err in errors)
    assert any("extra msgid" in err and "msgctxt 'menu'" in err for err in errors)
    assert any("unsupported msgctxt" in err for err in errors)


def test_check_translations_rejects_plurals(tmp_path: Path) -> None:
    checker = _load_checker()
    pot_dir = tmp_path / "pot"
    lc_dir = tmp_path / "LC_MESSAGES"
    _hello_world_pot(pot_dir)

    # An extra plural entry next to a complete catalog.
    po = Catalog(locale="ja")
    po.add("Hello", "こんにちは")
    po.add("World", "世界")
    po.add(("apple", "apples"), ("りんご",))
    _write_po(lc_dir / "index.po", po)
    errors = checker.check_catalogs(pot_dir, lc_dir, required_pages=("index",))
    assert any("extra msgid" in err and "'apple'" in err for err in errors)
    assert any("unsupported plural" in err for err in errors)

    # A plural entry replacing a singular msgid.
    po = Catalog(locale="ja")
    po.add(("Hello", "Hellos"), ("こんにちは",))
    po.add("World", "世界")
    _write_po(lc_dir / "index.po", po)
    errors = checker.check_catalogs(pot_dir, lc_dir, required_pages=("index",))
    assert any("missing msgid" in err and "'Hello'" in err for err in errors)
    assert any("unsupported plural" in err for err in errors)


@pytest.mark.parametrize("translation", [" ", "\t\n", "\u3000"])
def test_check_translations_rejects_whitespace_only(
    tmp_path: Path, translation: str
) -> None:
    checker = _load_checker()
    pot_dir = tmp_path / "pot"
    lc_dir = tmp_path / "LC_MESSAGES"
    _hello_world_pot(pot_dir)
    po = Catalog(locale="ja")
    po.add("Hello", translation)
    po.add("World", "世界")
    _write_po(lc_dir / "index.po", po)
    errors = checker.check_catalogs(pot_dir, lc_dir, required_pages=("index",))
    assert any("1 untranslated" in err and "'Hello'" in err for err in errors)


@pytest.mark.parametrize("context", [None, "menu"])
def test_check_translations_rejects_duplicate_entries(
    tmp_path: Path, context: str | None
) -> None:
    # Babel keeps the first entry's translation and merges only the later
    # entry's locations, comments, and flags into it; GNU msgfmt rejects the
    # catalog. The duplicate must be reported even though the first entry
    # alone looks translated.
    checker = _load_checker()
    pot_dir = tmp_path / "pot"
    lc_dir = tmp_path / "LC_MESSAGES"
    _hello_world_pot(pot_dir)
    ctxt = "" if context is None else f'msgctxt "{context}"\n'
    lc_dir.mkdir(parents=True)
    (lc_dir / "index.po").write_text(
        checker.catalog_header("ja")
        + f'\n{ctxt}msgid "Hello"\nmsgstr "こんにちは"\n'
        + '\nmsgid "World"\nmsgstr "世界"\n'
        + f'\n{ctxt}msgid "Hello"\nmsgstr " "\n',
        encoding="utf-8",
    )
    errors = checker.check_catalogs(pot_dir, lc_dir, required_pages=("index",))
    described = "'Hello'" if context is None else "'Hello' (msgctxt 'menu')"
    assert any(
        "1 duplicate message definition" in err and described in err for err in errors
    ), errors


def test_check_translations_rejects_duplicate_header(tmp_path: Path) -> None:
    # Babel applies a second header's metadata (here switching the catalog
    # to English) instead of storing it as a message; GNU msgfmt rejects it.
    checker = _load_checker()
    pot_dir = tmp_path / "pot"
    lc_dir = tmp_path / "LC_MESSAGES"
    _hello_world_pot(pot_dir)
    lc_dir.mkdir(parents=True)
    (lc_dir / "index.po").write_text(
        checker.catalog_header("ja")
        + '\nmsgid "Hello"\nmsgstr "こんにちは"\n'
        + '\nmsgid "World"\nmsgstr "世界"\n'
        + "\n"
        + checker.catalog_header("en"),
        encoding="utf-8",
    )
    errors = checker.check_catalogs(pot_dir, lc_dir, required_pages=("index",))
    assert any(
        "1 duplicate message definition" in err and "catalog header" in err
        for err in errors
    ), errors


def test_check_translations_accepts_same_msgid_in_other_context(
    tmp_path: Path,
) -> None:
    checker = _load_checker()
    po = tmp_path / "index.po"
    po.write_text(
        checker.catalog_header("ja")
        + '\nmsgid "Hello"\nmsgstr "こんにちは"\n'
        + '\nmsgctxt "menu"\nmsgid "Hello"\nmsgstr "やあ"\n',
        encoding="utf-8",
    )
    _, duplicates = checker._read_tracked_catalog(po, locale="ja")
    assert duplicates == []


def test_update_catalogs_is_idempotent(tmp_path: Path) -> None:
    checker = _load_checker()
    pot_dir = tmp_path / "pot"
    lc_dir = tmp_path / "LC_MESSAGES"
    long_id = "A long sentence that " * 8

    def write_pot(created: datetime) -> None:
        pot = Catalog(project="optiseed", creation_date=created)
        pot.add("Hello")
        pot.add(long_id)
        pot.add("Line one\nline two")
        _write_po(pot_dir / "index.pot", pot)

    write_pot(datetime(2026, 1, 1, tzinfo=UTC))
    checker.update_catalogs(pot_dir, lc_dir, pages=("index",))
    po_path = lc_dir / "index.po"
    with po_path.open("rb") as stream:
        po = read_po(stream, locale="ja")
    po["Hello"].string = "こんにちは"
    po[long_id].string = "とても長い日本語の文章です。" * 10
    checker.write_catalog(po_path, po, "ja")
    first = po_path.read_bytes()

    write_pot(datetime(2027, 6, 15, 12, 30, tzinfo=UTC))
    checker.update_catalogs(pot_dir, lc_dir, pages=("index",))
    assert po_path.read_bytes() == first
    checker.update_catalogs(pot_dir, lc_dir, pages=("index",))
    assert po_path.read_bytes() == first

    text = first.decode("utf-8")
    assert "POT-Creation-Date" not in text
    assert "PO-Revision-Date" not in text
    assert "Generated-By" not in text
    assert text.startswith("# Japanese translations for optiseed.\n")
    assert text.endswith("\n") and not text.endswith("\n\n")
    with po_path.open("rb") as stream:
        reread = read_po(stream, locale="ja")
    assert reread["Hello"].string == "こんにちは"
    assert reread[long_id].string == "とても長い日本語の文章です。" * 10


def test_committed_catalogs_are_normalized(tmp_path: Path) -> None:
    checker = _load_checker()
    for path in sorted(
        (PROJECT_ROOT / "docs" / "locale" / "ja" / "LC_MESSAGES").rglob("*.po")
    ):
        with path.open("rb") as stream:
            catalog = read_po(stream, locale="ja")
        target = tmp_path / path.name
        checker.write_catalog(target, catalog, "ja")
        assert target.read_bytes() == path.read_bytes(), path.name
