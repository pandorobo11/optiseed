#!/usr/bin/env python3
"""Verify (or update) Sphinx gettext translation catalogs for optiseed.

Generates fresh ``.pot`` templates into a temporary directory via Sphinx's
``gettext`` builder, then verifies that:

1. Every ``.po`` file under ``docs/locale/<lang>/LC_MESSAGES/`` corresponds to
   a current ``.pot`` template, contains all msgids from that template, has no
   extra msgids, and has no obsolete (``#~``) entries.
2. Every page listed in :data:`REQUIRED_PAGES` has a ``.po`` file with no
   untranslated or fuzzy entries.

Run with ``--update`` to refresh existing ``.po`` catalogs (and create any
missing catalogs for :data:`REQUIRED_PAGES`) from the freshly built ``.pot``
templates, pruning obsolete entries.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from babel.messages.catalog import Catalog
from babel.messages.pofile import read_po, write_po

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "docs"
DEFAULT_LANGUAGE = "ja"

# Pages that must be completely translated (no untranslated or fuzzy entries).
# Kept in one place so later PRs extend this tuple as more pages are translated.
REQUIRED_PAGES: tuple[str, ...] = (
    "index",
    "getting-started",
    "gui",
    "cli",
    "reproducibility",
)


def build_pot_files(docs_dir: Path, pot_dir: Path) -> None:
    """Run Sphinx's gettext builder to generate ``.pot`` files into ``pot_dir``."""
    doctree_dir = pot_dir / ".doctrees"
    command = [
        sys.executable,
        "-m",
        "sphinx",
        "-q",
        "-b",
        "gettext",
        "-d",
        str(doctree_dir),
        str(docs_dir),
        str(pot_dir),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            "sphinx gettext build failed:\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )


def _read_catalog(path: Path, locale: str | None = None) -> Catalog:
    with path.open("rb") as stream:
        return read_po(stream, locale=locale)


def _message_ids(catalog: Catalog) -> set[str]:
    return {
        message.id
        for message in catalog
        if isinstance(message.id, str) and message.id != ""
    }


def check_catalogs(
    pot_dir: Path,
    lc_messages_dir: Path,
    required_pages: Sequence[str] = REQUIRED_PAGES,
    language: str = DEFAULT_LANGUAGE,
) -> list[str]:
    """Validate ``.po`` catalogs against ``.pot`` templates and return errors."""
    errors: list[str] = []
    pot_files = {
        path.relative_to(pot_dir).with_suffix("").as_posix(): path
        for path in sorted(pot_dir.rglob("*.pot"))
    }
    po_files = (
        {
            path.relative_to(lc_messages_dir).with_suffix("").as_posix(): path
            for path in sorted(lc_messages_dir.rglob("*.po"))
        }
        if lc_messages_dir.is_dir()
        else {}
    )

    required_set = set(required_pages)
    for page in required_pages:
        if page not in pot_files:
            errors.append(f"{page}: listed in REQUIRED_PAGES but no .pot was generated")
        if page not in po_files:
            errors.append(f"{page}: missing required catalog {page}.po")

    for page, po_path in sorted(po_files.items()):
        if page not in pot_files:
            errors.append(f"{page}.po: no matching .pot template (stale catalog)")
            continue

        pot_catalog = _read_catalog(pot_files[page])
        po_catalog = _read_catalog(po_path, locale=language)

        pot_ids = _message_ids(pot_catalog)
        po_ids = _message_ids(po_catalog)

        missing = sorted(pot_ids - po_ids)
        extra = sorted(po_ids - pot_ids)
        if missing:
            errors.append(
                f"{page}.po: {len(missing)} missing msgid(s) (first: {missing[0]!r})"
            )
        if extra:
            errors.append(
                f"{page}.po: {len(extra)} extra msgid(s) not in .pot "
                f"(first: {extra[0]!r})"
            )
        if po_catalog.obsolete:
            errors.append(
                f"{page}.po: {len(po_catalog.obsolete)} obsolete entry/entries"
            )

        if page in required_set:
            untranslated = [
                message.id
                for message in po_catalog
                if isinstance(message.id, str)
                and message.id != ""
                and not message.string
            ]
            fuzzy = [
                message.id
                for message in po_catalog
                if isinstance(message.id, str) and message.id != "" and message.fuzzy
            ]
            if untranslated:
                errors.append(
                    f"{page}.po: {len(untranslated)} untranslated message(s) "
                    f"(first: {untranslated[0]!r})"
                )
            if fuzzy:
                errors.append(
                    f"{page}.po: {len(fuzzy)} fuzzy message(s) (first: {fuzzy[0]!r})"
                )

    return errors


def update_catalogs(
    pot_dir: Path,
    lc_messages_dir: Path,
    pages: Sequence[str] = REQUIRED_PAGES,
    language: str = DEFAULT_LANGUAGE,
) -> list[Path]:
    """Create or update ``.po`` catalogs from ``.pot`` templates."""
    lc_messages_dir.mkdir(parents=True, exist_ok=True)
    target_pages = set(pages)
    for existing in lc_messages_dir.rglob("*.po"):
        target_pages.add(
            existing.relative_to(lc_messages_dir).with_suffix("").as_posix()
        )

    written: list[Path] = []
    for page in sorted(target_pages):
        pot_path = pot_dir / f"{page}.pot"
        if not pot_path.is_file():
            continue
        pot_catalog = _read_catalog(pot_path)
        po_path = lc_messages_dir / f"{page}.po"
        if po_path.is_file():
            po_catalog = _read_catalog(po_path, locale=language)
            po_catalog.update(pot_catalog, no_fuzzy_matching=True)
        else:
            po_catalog = Catalog(
                locale=language,
                project="optiseed",
                copyright_holder="optiseed contributors",
            )
            po_catalog.update(pot_catalog, no_fuzzy_matching=True)
        po_catalog.obsolete.clear()
        po_path.parent.mkdir(parents=True, exist_ok=True)
        with po_path.open("wb") as stream:
            write_po(
                stream,
                po_catalog,
                width=79,
                omit_header=False,
                no_location=True,
            )
        written.append(po_path)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for checking or updating documentation translations."""
    parser = argparse.ArgumentParser(
        description="Check or update Sphinx gettext translation catalogs."
    )
    parser.add_argument(
        "--language",
        default=DEFAULT_LANGUAGE,
        help=f"Locale code to check (default: {DEFAULT_LANGUAGE}).",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Update .po catalogs from freshly generated .pot templates.",
    )
    args = parser.parse_args(argv)

    lc_messages_dir = DOCS_DIR / "locale" / args.language / "LC_MESSAGES"
    with TemporaryDirectory(prefix="optiseed-pot-") as tmp:
        pot_dir = Path(tmp)
        build_pot_files(DOCS_DIR, pot_dir)
        if args.update:
            written = update_catalogs(
                pot_dir,
                lc_messages_dir,
                pages=REQUIRED_PAGES,
                language=args.language,
            )
            for path in written:
                print(f"updated {path.relative_to(PROJECT_ROOT)}")
            return 0

        errors = check_catalogs(
            pot_dir,
            lc_messages_dir,
            required_pages=REQUIRED_PAGES,
            language=args.language,
        )

    if errors:
        for error in errors:
            print(f"translation check error: {error}", file=sys.stderr)
        return 1

    print(
        f"translations OK ({args.language}: {len(REQUIRED_PAGES)} required pages "
        "verified)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
