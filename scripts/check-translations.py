#!/usr/bin/env python3
"""Verify (or update) Sphinx gettext translation catalogs for optiseed.

Generates fresh ``.pot`` templates into a temporary directory via Sphinx's
``gettext`` builder, then verifies that:

1. Every ``.po`` file under ``docs/locale/<lang>/LC_MESSAGES/`` corresponds to
   a current ``.pot`` template, contains all msgids from that template, has no
   extra msgids, has no obsolete (``#~``) entries, and has no duplicate
   entries (the same msgctxt and msgid twice, which GNU ``msgfmt`` rejects).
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
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from babel.core import Locale
from babel.messages.catalog import Catalog, Message
from babel.messages.pofile import PoFileParser, read_po, write_po

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "docs"
DEFAULT_LANGUAGE = "ja"

# Pages that must be completely translated (no untranslated or fuzzy entries).
# Kept in one place so later PRs extend this tuple as more pages are translated.
REQUIRED_PAGES: tuple[str, ...] = (
    "index",
    "overview",
    "getting-started",
    "methods/choosing",
    "parameter-types",
    "augment",
    "select",
    "constraints",
    "gui",
    "optimizers",
    "reproducibility",
    "faq",
    "methods/index",
    "methods/sobol",
    "methods/lhs",
    "methods/gfp",
    "methods/best-candidate",
    "methods/maxpro",
    "methods/metrics",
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


MessageKey = tuple[str | None, str | tuple[str, ...]]
"""Complete gettext key of a message: ``(msgctxt, msgid or (msgid, plural))``."""


class _DuplicateTrackingCatalog(Catalog):
    """Catalog that records messages added a second time under the same key.

    Babel's parser keeps the translation of the first of several entries
    with the same msgctxt and msgid and only merges the later entries'
    locations, comments, and flags into it. A second header entry
    (``msgid ""``) is not stored as a message at all; it replaces the
    catalog's metadata, including its ``Language``. Such duplicates would
    otherwise pass unnoticed, while GNU ``msgfmt`` rejects the catalog.
    """

    def __init__(self, locale: str | None = None) -> None:
        super().__init__(locale=locale)
        self.duplicates: list[MessageKey] = []
        self._header_seen = False

    def __setitem__(
        self, id: str | tuple[str, ...] | list[str], message: Message
    ) -> None:
        if id in ("", ()):
            if self._header_seen:
                self.duplicates.append(_message_key(message))
            self._header_seen = True
        elif self.get(id, message.context) is not None:
            self.duplicates.append(_message_key(message))
        super().__setitem__(id, message)


def _read_tracked_catalog(
    path: Path, locale: str | None = None
) -> tuple[Catalog, list[MessageKey]]:
    """Read a catalog like :func:`read_po` and also return duplicate keys."""
    catalog = _DuplicateTrackingCatalog(locale=locale)
    with path.open("rb") as stream:
        PoFileParser(catalog).parse(stream)
    return catalog, catalog.duplicates


def _real_messages(catalog: Catalog) -> list[Message]:
    """Return the catalog's messages without the header entry."""
    return [message for message in catalog if message.id not in ("", ())]


def _message_key(message: Message) -> MessageKey:
    message_id = message.id
    if isinstance(message_id, str):
        return (message.context, message_id)
    return (message.context, tuple(message_id))


def _message_keys(catalog: Catalog) -> set[MessageKey]:
    return {_message_key(message) for message in _real_messages(catalog)}


def _describe(key: MessageKey) -> str:
    context, message_id = key
    shown = message_id if isinstance(message_id, str) else message_id[0]
    if shown == "":
        return "the catalog header (msgid '')"
    if context is None:
        return repr(shown)
    return f"{shown!r} (msgctxt {context!r})"


def _is_translated(message: Message) -> bool:
    strings = (
        [message.string]
        if isinstance(message.string, str)
        else list(message.string or ())
    )
    return bool(strings) and all(string.strip() for string in strings)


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
        po_catalog, duplicates = _read_tracked_catalog(po_path, locale=language)
        if duplicates:
            errors.append(
                f"{page}.po: {len(duplicates)} duplicate message definition(s) "
                f"(first: {_describe(duplicates[0])})"
            )

        pot_keys = _message_keys(pot_catalog)
        po_keys = _message_keys(po_catalog)

        missing = sorted(pot_keys - po_keys, key=repr)
        extra = sorted(po_keys - pot_keys, key=repr)
        if missing:
            errors.append(
                f"{page}.po: {len(missing)} missing msgid(s) "
                f"(first: {_describe(missing[0])})"
            )
        if extra:
            errors.append(
                f"{page}.po: {len(extra)} extra msgid(s) not in .pot "
                f"(first: {_describe(extra[0])})"
            )
        po_messages = _real_messages(po_catalog)
        with_context = [m for m in po_messages if m.context is not None]
        plural = [m for m in po_messages if m.pluralizable]
        if with_context:
            errors.append(
                f"{page}.po: {len(with_context)} message(s) with unsupported "
                f"msgctxt (first: {_describe(_message_key(with_context[0]))})"
            )
        if plural:
            errors.append(
                f"{page}.po: {len(plural)} message(s) with unsupported plural "
                f"forms (first: {_describe(_message_key(plural[0]))})"
            )
        if po_catalog.obsolete:
            errors.append(
                f"{page}.po: {len(po_catalog.obsolete)} obsolete entry/entries"
            )

        if page in required_set:
            untranslated = [
                _message_key(m) for m in po_messages if not _is_translated(m)
            ]
            fuzzy = [_message_key(m) for m in po_messages if m.fuzzy]
            if untranslated:
                errors.append(
                    f"{page}.po: {len(untranslated)} untranslated message(s) "
                    f"(first: {_describe(untranslated[0])})"
                )
            if fuzzy:
                errors.append(
                    f"{page}.po: {len(fuzzy)} fuzzy message(s) "
                    f"(first: {_describe(fuzzy[0])})"
                )

    return errors


def catalog_header(language: str) -> str:
    """Return the fixed header written at the top of every ``.po`` catalog.

    The header carries no dates, tool versions or placeholders, so updating a
    catalog whose source did not change leaves the file byte-for-byte equal.
    """
    language_name = Locale.parse(language).english_name or language
    plural_forms = Catalog(locale=language).plural_forms
    return (
        f"# {language_name} translations for optiseed.\n"
        "# Copyright (C) 2026 optiseed contributors\n"
        "# This file is distributed under the same license as the optiseed "
        "project.\n"
        "#\n"
        'msgid ""\n'
        'msgstr ""\n'
        '"Project-Id-Version: optiseed\\n"\n'
        f'"Language: {language}\\n"\n'
        '"MIME-Version: 1.0\\n"\n'
        '"Content-Type: text/plain; charset=utf-8\\n"\n'
        '"Content-Transfer-Encoding: 8bit\\n"\n'
        f'"Plural-Forms: {plural_forms}\\n"\n'
    )


def write_catalog(path: Path, catalog: Catalog, language: str) -> None:
    """Write ``catalog`` to ``path`` in the repository's stable format.

    Messages are written unwrapped (one line per source line) without source
    locations, after the fixed :func:`catalog_header`.
    """
    buffer = BytesIO()
    write_po(
        buffer,
        catalog,
        width=0,
        omit_header=True,
        no_location=True,
        include_previous=False,
    )
    body = buffer.getvalue().decode("utf-8").strip("\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"{catalog_header(language)}\n{body}\n".encode())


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
        write_catalog(po_path, po_catalog, language)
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
