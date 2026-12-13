"""Links to the rendered manual in the GUI.

``optiseed-gui`` serves the HTML manual locally and passes its base URL in
the ``OPTISEED_DOCS_URL`` environment variable (see
:mod:`optiseed.gui.launcher`). The functions here validate that URL and build
page URLs only from :data:`DOCUMENTATION_TOPICS`; the links open the manual
in a new browser tab. The Japanese manual lives under ``ja/`` of the same
base URL, with the same page paths; with Japanese selected, the links open
it, except for the untranslated API reference
(:data:`ENGLISH_ONLY_PAGES`). Streamlit is imported inside the rendering
functions.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from urllib.parse import urljoin, urlsplit

from optiseed import api
from optiseed.gui import i18n
from optiseed.gui.launcher import DOCS_URL_ENV

DOCUMENTATION_TOPICS: dict[str, str] = {
    "index.html": "docs.topic.home",
    "getting-started.html": "docs.topic.getting_started",
    "gui.html": "docs.topic.gui",
    "methods/index.html": "docs.topic.methods",
    "methods/choosing.html": "docs.topic.choosing",
    **{f"methods/{name}.html": "docs.topic.method" for name in api.list_methods()},
    "methods/metrics.html": "docs.topic.metrics",
    "augment.html": "docs.topic.augment",
    "constraints.html": "docs.topic.constraints",
    "select.html": "docs.topic.select",
    "reproducibility.html": "docs.topic.reproducibility",
    "cli.html": "docs.topic.cli",
    "api.html": "docs.topic.api",
}
"""Page path relative to the manual's root -> message key of the topic label.

The method pages share one key with a ``{method}`` placeholder; see
:func:`topic_label`.
"""

ENGLISH_ONLY_PAGES: frozenset[str] = frozenset({"api.html"})
"""Pages that are not translated, linked in English for every language."""

LANGUAGE_DIRECTORIES: Mapping[i18n.Language, str] = {"en": "", "ja": "ja/"}
"""Directory of each language's manual relative to the base URL."""

BUILD_COMMAND = "scripts/build-docs.sh"
"""Command that renders the English and Japanese manuals in a source checkout."""

MAX_PORT = 65535
"""Largest TCP port number."""


def documentation_base_url(environ: Mapping[str, str] | None = None) -> str | None:
    """Return the manual's base URL from ``OPTISEED_DOCS_URL``, or None.

    Parameters
    ----------
    environ : Mapping of str to str or None, optional
        Environment variables; ``os.environ`` when None.

    Returns
    -------
    str or None
        The URL with a trailing ``/``, or None when the variable is unset or
        is not a well-formed ``http`` or ``https`` URL with a host name and,
        if it has a port, a port from 1 to 65535.

    Examples
    --------
    >>> documentation_base_url({"OPTISEED_DOCS_URL": "http://127.0.0.1:8000"})
    'http://127.0.0.1:8000/'
    >>> documentation_base_url({"OPTISEED_DOCS_URL": "file:///tmp/docs"}) is None
    True
    >>> documentation_base_url({"OPTISEED_DOCS_URL": "http://:8000"}) is None
    True
    """
    environ = os.environ if environ is None else environ
    value = environ.get(DOCS_URL_ENV, "").strip()
    try:
        parsed = urlsplit(value)
        port = parsed.port  # Raises ValueError for a non-numeric port.
    except ValueError:  # Malformed, for example an unclosed IPv6 bracket.
        return None
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    if port is not None and not 1 <= port <= MAX_PORT:
        return None
    return value.rstrip("/") + "/"


def documentation_topic_url(
    relative_path: str, base_url: str, language: i18n.Language = "en"
) -> str:
    """Return the URL of one page of :data:`DOCUMENTATION_TOPICS`.

    Parameters
    ----------
    relative_path : str
        A page path that is one of the keys of :data:`DOCUMENTATION_TOPICS`.
    base_url : str
        Base URL of the manual, as returned by :func:`documentation_base_url`.
    language : {"en", "ja"}, default "en"
        Language of the page. The Japanese manual is under ``ja/`` of the
        base URL; pages of :data:`ENGLISH_ONLY_PAGES` are always English.

    Returns
    -------
    str
        The page URL.

    Raises
    ------
    ValueError
        If ``relative_path`` is not a documentation topic or ``language`` is
        not supported.

    Examples
    --------
    >>> documentation_topic_url("methods/lhs.html", "http://127.0.0.1:8000/")
    'http://127.0.0.1:8000/methods/lhs.html'
    >>> documentation_topic_url("select.html", "http://127.0.0.1:8000/", "ja")
    'http://127.0.0.1:8000/ja/select.html'
    >>> documentation_topic_url("api.html", "http://127.0.0.1:8000/", "ja")
    'http://127.0.0.1:8000/api.html'
    """
    if relative_path not in DOCUMENTATION_TOPICS:
        raise ValueError(
            "expected a page path of a documentation topic "
            f"({', '.join(DOCUMENTATION_TOPICS)}), got {relative_path!r}"
        )
    if language not in LANGUAGE_DIRECTORIES:
        raise ValueError(
            f"expected a language of {list(LANGUAGE_DIRECTORIES)}, got {language!r}"
        )
    directory = (
        "" if relative_path in ENGLISH_ONLY_PAGES else LANGUAGE_DIRECTORIES[language]
    )
    return urljoin(base_url, directory + relative_path)


def topic_label(relative_path: str, language: i18n.Language = "en") -> str:
    """Return the label of a page of :data:`DOCUMENTATION_TOPICS`.

    Parameters
    ----------
    relative_path : str
        A page path that is one of the keys of :data:`DOCUMENTATION_TOPICS`.
    language : {"en", "ja"}, default "en"
        Language of the label.

    Returns
    -------
    str
        The topic label, naming the method for a method page.

    Raises
    ------
    ValueError
        If ``relative_path`` is not a documentation topic.

    Examples
    --------
    >>> topic_label("select.html"), topic_label("select.html", "ja")
    ('Selecting from candidates', '候補点からの選択')
    >>> topic_label("methods/lhs.html")
    'Method: lhs'
    """
    key = DOCUMENTATION_TOPICS.get(relative_path)
    if key is None:
        raise ValueError(
            "expected a page path of a documentation topic "
            f"({', '.join(DOCUMENTATION_TOPICS)}), got {relative_path!r}"
        )
    method = relative_path.removeprefix("methods/").removesuffix(".html")
    return i18n.translate(language, key, method=method)


def method_page(method: str) -> str:
    """Return the manual page path of a sampling method.

    Parameters
    ----------
    method : str
        A method name from :func:`optiseed.api.list_methods`.

    Returns
    -------
    str
        The page path relative to the manual's root.

    Raises
    ------
    ValueError
        If ``method`` is not a known method.

    Examples
    --------
    >>> method_page("best-candidate")
    'methods/best-candidate.html'
    """
    if method not in api.list_methods():
        raise ValueError(
            f"expected one of {', '.join(api.list_methods())}, got {method!r}"
        )
    return f"methods/{method}.html"


def render_home_link(language: i18n.Language = "en") -> None:
    """Link the manual's home page, or say how to build the manual.

    Without a served manual, a short caption and :data:`BUILD_COMMAND` are
    shown instead, so a source checkout learns how to get the links.

    Parameters
    ----------
    language : {"en", "ja"}, default "en"
        Language of the text and of the linked manual.
    """
    import streamlit as st

    base_url = documentation_base_url()
    if base_url is None:
        st.caption(i18n.translate(language, "docs.not_built"))
        st.code(BUILD_COMMAND, language="console")
        return
    st.link_button(
        i18n.translate(language, "docs.manual"),
        documentation_topic_url("index.html", base_url, language),
        icon=":material/menu_book:",
        key="docs:home",
    )


def render_method_link(
    method: str, language: i18n.Language = "en", *, key: str = "docs:method"
) -> None:
    """Link the selected method's manual page, if the manual is served.

    Parameters
    ----------
    method : str
        The selected method name.
    language : {"en", "ja"}, default "en"
        Language of the text and of the linked manual.
    key : str, default "docs:method"
        Widget key of the link, distinct for each tab that shows one.
    """
    import streamlit as st

    base_url = documentation_base_url()
    if base_url is None:
        return
    st.link_button(
        i18n.translate(language, "docs.about_method", method=method),
        documentation_topic_url(method_page(method), base_url, language),
        icon=":material/menu_book:",
        type="tertiary",
        key=key,
    )


def render_topic_link(
    label: str, page: str, language: i18n.Language = "en", *, key: str
) -> None:
    """Link a page of the manual, if the manual is served.

    Parameters
    ----------
    label : str
        Text of the link button.
    page : str
        Page path relative to the manual's root; one of the keys of
        :data:`DOCUMENTATION_TOPICS`.
    language : {"en", "ja"}, default "en"
        Language of the linked manual.
    key : str
        Widget key of the link, distinct for each link on the page.

    Raises
    ------
    ValueError
        If ``page`` is not a documentation topic.
    """
    import streamlit as st

    base_url = documentation_base_url()
    if base_url is None:
        return
    st.link_button(
        label,
        documentation_topic_url(page, base_url, language),
        icon=":material/menu_book:",
        type="tertiary",
        key=key,
    )
