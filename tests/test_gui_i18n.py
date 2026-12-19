"""Tests of the GUI message catalogs and the choice of the language."""

import ast
import re
import string
from pathlib import Path

import numpy as np
import pytest

from optiseed import api
from optiseed.gui import app, candidates, charts, comparison, i18n, selection, state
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


# The option ids of each widget with translated option labels, written out
# independently of the mappings so that a missing or merged option fails.
EXPECTED_OPTION_IDS: dict[str, tuple[str, ...]] = {
    "plot coordinates": ("real", "unit-cube"),
    "candidate source": ("generate", "upload"),
    "sampling method": ("auto", "rejection", "hit-and-run"),
    "comparison focus": ("All metrics", "Coverage", "Projection", "Uniformity"),
}


def test_option_label_widgets() -> None:
    assert list(app.OPTION_LABELS) == list(EXPECTED_OPTION_IDS)


@pytest.mark.parametrize("widget", sorted(EXPECTED_OPTION_IDS))
def test_option_labels_round_trip(widget: str) -> None:
    labels = app.OPTION_LABELS[widget]
    expected = EXPECTED_OPTION_IDS[widget]
    assert tuple(labels) == expected
    shown = {
        language: [i18n.translate(language, labels[option]) for option in expected]
        for language in i18n.LANGUAGES
    }
    for language in i18n.LANGUAGES:
        # Two options never share a label within a language.
        assert len(set(shown[language])) == len(expected), (language, shown)
    # A label of one language never stands for another option in another
    # language (a stale label of the other language maps back to its id).
    owners: dict[str, set[str]] = {}
    for language in i18n.LANGUAGES:
        for option, label in zip(expected, shown[language], strict=True):
            owners.setdefault(label, set()).add(option)
    assert all(len(options) == 1 for options in owners.values()), owners
    for index, option in enumerate(expected):
        assert app.option_id(option, labels) == option
        for language in i18n.LANGUAGES:
            label = shown[language][index]
            assert app.option_id(label, labels) == option
            # A label is never another option's id.
            assert label not in set(expected) - {option}
            # en <-> ja round trip: the label maps back to the id, whose
            # label in the other language maps back to the same id.
            for other in i18n.LANGUAGES:
                assert app.option_id(shown[other][index], labels) == option


def test_option_label_mappings_cover_their_widgets() -> None:
    assert list(app.OPTION_LABELS.values()) == [
        app.COORDINATE_LABELS,
        app.SOURCE_LABELS,
        app.SAMPLER_LABELS,
        app.FOCUS_LABELS,
    ]
    assert tuple(app.SOURCE_LABELS) == candidates.SOURCES
    assert tuple(app.SAMPLER_LABELS) == candidates.SAMPLERS
    # Every sampler that FeasibleCandidates records has a pool caption.
    assert set(app.POOL_CAPTION_KEYS) == {"rejection", "hit-and-run", "both"}
    assert tuple(app.FOCUS_LABELS) == tuple(comparison.FOCUS_METRICS)


def test_english_catalog_matches_library_text() -> None:
    # The English page shows the text the modules define for other callers.
    for criterion in selection.CRITERIA:
        key = app.CRITERION_HELP_KEYS[criterion]
        assert en.MESSAGES[key] == selection.CRITERION_HELP[criterion]
    assert set(app.CRITERION_HELP_KEYS) == set(selection.CRITERIA)
    assert en.MESSAGES["select.constraints.help"] == candidates.SYNTAX_HELP
    assert (
        en.MESSAGES["select.constraints.placeholder"] == candidates.PLACEHOLDER_COMMENT
    )


def test_role_and_column_labels() -> None:
    assert set(app.ROLE_LABELS) == {
        charts.DESIGN_ROLE,
        charts.EXISTING_ROLE,
        charts.NEW_ROLE,
        charts.SELECTED_ROLE,
        charts.CANDIDATE_ROLE,
    }
    expected_roles = {
        charts.DESIGN_ROLE: "generated",
        charts.EXISTING_ROLE: "existing",
        charts.NEW_ROLE: "new",
        charts.SELECTED_ROLE: "selected",
        charts.CANDIDATE_ROLE: "candidate",
    }
    for role, key in app.ROLE_LABELS.items():
        assert en.MESSAGES[key] == expected_roles[role]
    expected_columns = {
        "metric": "metric",
        "value": "value",
        "method": "method",
        comparison.MEAN_RANK_COLUMN: "average rank",
        comparison.PARETO_COLUMN: "Pareto",
        comparison.TIME_COLUMN: "time [s]",
        "dimension": "dimension",
        "strata": "intervals",
        "one point": "one point",
        "empty": "empty",
        "several points": "several points",
    }
    for columns in (app.REPORT_COLUMNS, app.METRICS_COLUMNS, app.STRATA_COLUMNS):
        for column, key in columns.items():
            assert en.MESSAGES[key] == expected_columns[column]
            assert ja.MESSAGES[key] != expected_columns[column]
    space = api.Space(np.array([[0.0, 1.0]]), ("a",))
    design = api.augment([[0.5]], 2, space, "gfp", seed=0)
    strata = charts.strata_table(design, [0], roles=charts.design_roles(design))
    assert set(strata) == set(app.STRATA_COLUMNS) | {
        "with existing",
        "with new",
    }
    report = state.report_table(api.evaluate(design))
    assert set(report) == set(app.REPORT_COLUMNS)
