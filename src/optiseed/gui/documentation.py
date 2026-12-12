"""Links to, and an embedded view of, the rendered manual in the GUI.

``optiseed-gui`` serves the HTML manual locally and passes its base URL in
the ``OPTISEED_DOCS_URL`` environment variable (see
:mod:`optiseed.gui.launcher`). The functions here validate that URL and build
page URLs only from :data:`DOCUMENTATION_TOPICS`. Streamlit is imported
inside the rendering functions.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from urllib.parse import urljoin, urlsplit

from optiseed import api
from optiseed.gui.launcher import DOCS_URL_ENV

DOCUMENTATION_TOPICS: dict[str, str] = {
    "Home": "index.html",
    "Getting started": "getting-started.html",
    "Graphical interface": "gui.html",
    "Methods and metrics": "methods/index.html",
    **{f"Method: {name}": f"methods/{name}.html" for name in api.list_methods()},
    "Quality metrics": "methods/metrics.html",
    "Augmenting existing points": "augment.html",
    "Selecting from candidates": "select.html",
    "Reproducibility": "reproducibility.html",
    "Command line": "cli.html",
    "Python API": "api.html",
}
"""Topic label -> page path relative to the manual's root."""

BUILD_COMMAND = "uv run --group docs sphinx-build -W -b html docs docs/_build/html"
"""Command that renders the manual in a source checkout."""

MAX_PORT = 65535
"""Largest TCP port number."""

IFRAME_HEIGHT = 900
"""Height in pixels of the embedded manual."""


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


def documentation_topic_url(relative_path: str, base_url: str) -> str:
    """Return the URL of one page of :data:`DOCUMENTATION_TOPICS`.

    Parameters
    ----------
    relative_path : str
        A page path that is one of the values of :data:`DOCUMENTATION_TOPICS`.
    base_url : str
        Base URL of the manual, as returned by :func:`documentation_base_url`.

    Returns
    -------
    str
        The page URL.

    Raises
    ------
    ValueError
        If ``relative_path`` is not a documentation topic.

    Examples
    --------
    >>> documentation_topic_url("methods/lhs.html", "http://127.0.0.1:8000/")
    'http://127.0.0.1:8000/methods/lhs.html'
    """
    if relative_path not in DOCUMENTATION_TOPICS.values():
        raise ValueError(
            "expected a page path of a documentation topic "
            f"({', '.join(DOCUMENTATION_TOPICS.values())}), got {relative_path!r}"
        )
    return urljoin(base_url, relative_path)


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


def render_home_link() -> None:
    """Show a link button to the manual's home page, if the manual is served."""
    import streamlit as st

    base_url = documentation_base_url()
    if base_url is None:
        return
    st.link_button(
        "Manual",
        documentation_topic_url("index.html", base_url),
        icon=":material/menu_book:",
        key="docs:home",
    )


def render_method_link(method: str, *, key: str = "docs:method") -> None:
    """Link the selected method's manual page, if the manual is served.

    Parameters
    ----------
    method : str
        The selected method name.
    key : str, default "docs:method"
        Widget key of the link, distinct for each tab that shows one.
    """
    import streamlit as st

    base_url = documentation_base_url()
    if base_url is None:
        return
    st.link_button(
        f"About {method}",
        documentation_topic_url(method_page(method), base_url),
        icon=":material/menu_book:",
        type="tertiary",
        key=key,
    )


def render_topic_link(label: str, page: str, *, key: str) -> None:
    """Link a page of the manual, if the manual is served.

    Parameters
    ----------
    label : str
        Text of the link button.
    page : str
        Page path relative to the manual's root; one of the values of
        :data:`DOCUMENTATION_TOPICS`.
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
        documentation_topic_url(page, base_url),
        icon=":material/menu_book:",
        type="tertiary",
        key=key,
    )


def render_documentation() -> None:
    """Render the manual browser, or instructions to build the manual."""
    import streamlit as st

    st.header("Documentation")
    base_url = documentation_base_url()
    if base_url is None:
        st.warning(
            "No rendered manual is available. Installed wheels include it; "
            "in a source checkout, build it from the repository root and "
            "restart optiseed-gui:"
        )
        st.code(BUILD_COMMAND, language="console")
        return

    topic = st.selectbox("Topic", tuple(DOCUMENTATION_TOPICS), key="docs:topic")
    target = documentation_topic_url(DOCUMENTATION_TOPICS[str(topic)], base_url)
    st.link_button(
        "Open in new tab", target, icon=":material/open_in_new:", key="docs:open"
    )
    st.iframe(target, height=IFRAME_HEIGHT)
