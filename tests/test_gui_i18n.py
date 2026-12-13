"""Tests of the GUI message catalogs and the choice of the language."""

import ast
import re
import string
from pathlib import Path

import pytest

from optiseed import api
from optiseed.gui import app, i18n, state
from optiseed.gui.i18n import en, ja

GUI_DIRECTORY = Path(i18n.__file__).resolve().parents[1]

# A string that looks like a message key: dotted lower-case segments.
KEY_PATTERN = re.compile(r"[a-z][a-z_]*(\.[a-z0-9_-]+)+")

NAMESPACES = {key.split(".")[0] for key in en.MESSAGES}

# File names such as "select.html" look like keys but are not.
FILE_SUFFIXES = {"csv", "html", "json", "py", "zip"}


def _placeholders(message: str) -> set[str]:
    return {
        name for _, name, _, _ in string.Formatter().parse(message) if name is not None
    }


def _gui_sources() -> list[Path]:
    return sorted(
        path
        for path in GUI_DIRECTORY.rglob("*.py")
        if GUI_DIRECTORY / "i18n" not in path.parents
    )


def _used_keys() -> tuple[set[str], set[str]]:
    """Return the keys passed to ``t(...)`` and other key-like literals."""
    called: set[str] = set()
    literals: set[str] = set()
    for path in _gui_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "t"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                called.add(node.args[0].value)
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and KEY_PATTERN.fullmatch(node.value)
                and node.value.split(".")[0] in NAMESPACES
                and node.value.rsplit(".", 1)[1] not in FILE_SUFFIXES
            ):
                literals.add(node.value)
    return called, literals


def test_catalogs_have_the_same_keys() -> None:
    assert set(ja.MESSAGES) == set(en.MESSAGES)
    assert set(i18n.CATALOGS) == set(i18n.LANGUAGES)


@pytest.mark.parametrize("key", sorted(en.MESSAGES))
def test_catalogs_have_the_same_placeholders(key: str) -> None:
    assert _placeholders(ja.MESSAGES[key]) == _placeholders(en.MESSAGES[key])


@pytest.mark.parametrize("language", i18n.LANGUAGES)
def test_messages_are_not_blank_and_format(language: i18n.Language) -> None:
    for key, message in i18n.CATALOGS[language].items():
        assert message.strip(), key
        assert KEY_PATTERN.fullmatch(key), key
        # Every message formats with its placeholders (literal braces doubled).
        values = dict.fromkeys(_placeholders(message), "1")
        assert i18n.translate(language, key, **values)


def test_every_key_used_by_the_gui_exists() -> None:
    called, literals = _used_keys()
    # The scan finds the keys of the page (guards against a broken scan).
    assert {"sidebar.seed.help", "generate.button"} <= called
    assert {"tab.generate", "plot.coordinates.unit_cube"} <= literals
    assert sorted((called | literals) - set(en.MESSAGES)) == []


def test_config_help_keys_exist_and_match_state() -> None:
    for method in api.list_methods():
        for field in state.config_fields(method):
            key = app.config_help_key(method, field.name)
            assert key in en.MESSAGES
            assert en.MESSAGES[key] == field.help


def test_translate_fills_placeholders() -> None:
    assert (
        i18n.translate("en", "sidebar.bounds.loaded", n_dim=2, name="a.json")
        == "Loaded 2 dimension(s) from a.json."
    )
    assert i18n.translate("ja", "sidebar.bounds.loaded", n_dim=2, name="a.json") == (
        "a.json から 2 次元を読み込みました。"
    )
    # Doubled braces are literal.
    assert '{"bounds"' in i18n.translate("en", "sidebar.bounds.upload.help")


def test_translate_fails_loudly() -> None:
    with pytest.raises(KeyError, match=r"'no\.such\.key'"):
        i18n.translate("en", "no.such.key")
    with pytest.raises(KeyError, match="'fr'"):
        i18n.translate("fr", "sidebar.header")  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="n_dim"):
        i18n.translate("en", "sidebar.bounds.loaded", name="a.json")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("en", "en"),
        ("ja", "ja"),
        (" JA ", "ja"),
        ("En", "en"),
        ("", None),
        ("fr", None),
        ("ja-JP", None),
        (None, None),
        (1, None),
    ],
)
def test_parse_language(value: object, expected: str | None) -> None:
    assert i18n.parse_language(value) == expected


@pytest.mark.parametrize(
    ("sources", "expected"),
    [
        ({}, "en"),
        ({"selected": "ja", "query": "en", "environment": "en"}, "ja"),
        ({"selected": "en", "query": "ja", "locale": "ja-JP"}, "en"),
        ({"query": "ja", "environment": "en", "locale": "en-US"}, "ja"),
        ({"query": "xx", "environment": "ja", "locale": "en-US"}, "ja"),
        ({"environment": "en", "locale": "ja-JP"}, "en"),
        ({"environment": "", "locale": "ja-JP"}, "ja"),
        ({"locale": "ja"}, "ja"),
        ({"locale": "JA-jp"}, "ja"),
        ({"locale": "en-GB"}, "en"),
        ({"locale": None}, "en"),
        ({"selected": "fr", "query": ["ja"], "environment": "de"}, "en"),
    ],
)
def test_resolve_language_priority(sources: dict[str, object], expected: str) -> None:
    assert i18n.resolve_language(**sources) == expected


def test_language_names() -> None:
    assert i18n.LANGUAGE_NAMES == {"en": "English", "ja": "日本語"}
    assert i18n.LANGUAGES[0] == i18n.DEFAULT_LANGUAGE == "en"
