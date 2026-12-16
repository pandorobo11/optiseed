"""English and Japanese text of the GUI, and the choice of the language.

The text lives in two plain catalogs, :data:`optiseed.gui.i18n.en.MESSAGES`
and :data:`optiseed.gui.i18n.ja.MESSAGES`, which map the same stable dotted
keys (such as ``"sidebar.seed.help"``) to text with :meth:`str.format`
placeholders (literal braces are doubled). :func:`translate` looks a key up
and fills the placeholders;
a key missing from a catalog raises :class:`KeyError` rather than showing
the key. :func:`resolve_language` decides which language the page shows.

This module does not import Streamlit.

Examples
--------
>>> translate("en", "sidebar.header")
'Shared settings'
>>> translate("ja", "sidebar.header")
'共通設定'
>>> resolve_language(query="ja", environment="en")
'ja'
>>> resolve_language(query="fr", locale="ja-JP")
'ja'
"""

from __future__ import annotations

import typing
from collections.abc import Mapping
from typing import Final, Literal

from optiseed.gui.i18n import en, ja

__all__ = [
    "CATALOGS",
    "DEFAULT_LANGUAGE",
    "LANGUAGES",
    "LANGUAGE_ENV",
    "LANGUAGE_NAMES",
    "LANGUAGE_QUERY_PARAMETER",
    "Language",
    "parse_language",
    "resolve_language",
    "translate",
]

Language = Literal["en", "ja"]
"""Language of the GUI text: English or Japanese."""

LANGUAGES: Final[tuple[Language, ...]] = typing.get_args(Language)
"""Supported languages, default first."""

DEFAULT_LANGUAGE: Final[Language] = "en"
"""Language used when nothing selects another one."""

LANGUAGE_NAMES: Final[Mapping[Language, str]] = {"en": "English", "ja": "日本語"}
"""Name of each language in that language, as shown by the language selector."""

LANGUAGE_ENV: Final[str] = "OPTISEED_GUI_LANGUAGE"
"""Environment variable selecting the language (set by ``optiseed-gui --lang``)."""

LANGUAGE_QUERY_PARAMETER: Final[str] = "lang"
"""URL query parameter selecting the language, such as ``?lang=ja``."""

CATALOGS: Final[Mapping[Language, Mapping[str, str]]] = {
    "en": en.MESSAGES,
    "ja": ja.MESSAGES,
}
"""Message catalog of each language: stable dotted key -> text."""


def translate(language: Language, key: str, /, **values: object) -> str:
    """Return the text of ``key`` in ``language`` with its placeholders filled.

    Parameters
    ----------
    language : {"en", "ja"}
        Language of the text.
    key : str
        Stable dotted key of the message, such as ``"sidebar.seed.help"``.
    **values : object
        Values of the message's :meth:`str.format` placeholders.

    Returns
    -------
    str
        The formatted message.

    Raises
    ------
    KeyError
        If ``language`` is not supported, the catalog has no ``key``, or a
        placeholder has no value.

    Examples
    --------
    >>> translate("en", "generate.subheader", n_samples=8, method="lhs")
    '8 points (lhs)'
    >>> translate("ja", "common.effective_seed", seed=7)
    '使用したシード: `7`'
    """
    try:
        catalog = CATALOGS[language]
    except KeyError:
        raise KeyError(
            f"expected a language of {list(LANGUAGES)}, got {language!r}"
        ) from None
    try:
        message = catalog[key]
    except KeyError:
        raise KeyError(
            f"expected a message key of the {language!r} catalog, got {key!r}"
        ) from None
    return message.format(**values)


def parse_language(value: object) -> Language | None:
    """Return ``value`` as a supported language, or None if it is not one.

    Surrounding white space and letter case are ignored.

    Parameters
    ----------
    value : object
        Candidate value, such as a query parameter or an environment variable.

    Returns
    -------
    {"en", "ja"} or None
        The language, or None for any other value (including None).

    Examples
    --------
    >>> parse_language(" JA "), parse_language("fr"), parse_language(None)
    ('ja', None, None)
    """
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    for language in LANGUAGES:
        if text == language:
            return language
    return None


def _locale_language(locale: object) -> Language | None:
    if isinstance(locale, str) and locale.strip().lower().startswith("ja"):
        return "ja"
    return None


def resolve_language(
    *,
    selected: object = None,
    query: object = None,
    environment: object = None,
    locale: object = None,
) -> Language:
    """Return the language of the page from the sources that can choose it.

    The first source with a valid value wins, in this order: the sidebar
    selector, the ``?lang=`` query parameter, the :data:`LANGUAGE_ENV`
    environment variable (set by ``optiseed-gui --lang``), and the browser
    locale (Japanese when it starts with ``ja``). Invalid values are ignored.
    Without any valid value the page is in :data:`DEFAULT_LANGUAGE`.

    Parameters
    ----------
    selected : object, optional
        Value of the sidebar language selector, if it has one yet.
    query : object, optional
        Value of the ``lang`` query parameter.
    environment : object, optional
        Value of the :data:`LANGUAGE_ENV` environment variable.
    locale : object, optional
        Browser locale, such as ``"ja-JP"`` (``st.context.locale``).

    Returns
    -------
    {"en", "ja"}
        The language to show.

    Examples
    --------
    >>> resolve_language()
    'en'
    >>> resolve_language(selected="en", query="ja")
    'en'
    >>> resolve_language(query="", environment="ja")
    'ja'
    >>> resolve_language(locale="en-US")
    'en'
    """
    for value in (selected, query, environment):
        language = parse_language(value)
        if language is not None:
            return language
    return _locale_language(locale) or DEFAULT_LANGUAGE
