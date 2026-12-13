"""Tests for Sphinx i18n: ``diagram`` directive and translation checks."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from babel.messages.catalog import Catalog
from babel.messages.pofile import write_po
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
