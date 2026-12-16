"""Optional Streamlit GUI: the ``optiseed-gui`` console script.

The GUI needs the ``gui`` extra (see the README for installation). Streamlit
is imported only inside :func:`main`, so importing this package, or
:mod:`optiseed` itself, never requires it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from optiseed.gui import i18n, launcher

__all__ = ["main"]

APP_PATH = Path(__file__).with_name("app.py")
"""Path of the Streamlit page run by :func:`main`."""


def main() -> None:
    """Launch the optiseed Streamlit app (``optiseed-gui``).

    Runs ``streamlit run`` on the bundled page in this process. Command-line
    arguments after ``optiseed-gui`` are passed on to ``streamlit run``, for
    example ``optiseed-gui --server.port 8502``, except ``--lang en`` or
    ``--lang ja``, which chooses the page's language and is passed to the
    page in ``OPTISEED_GUI_LANGUAGE`` (the variable's previous value is
    restored when Streamlit exits). ``--help`` prints these options before
    the help of ``streamlit run``.

    When a rendered HTML manual is available (``OPTISEED_DOCS_DIR``, the
    source checkout's ``docs/_build/html``, or the manual bundled in the
    wheel), it is served on ``127.0.0.1`` on a free port while the app runs,
    and its URL is passed to the page in ``OPTISEED_DOCS_URL``. The server is
    stopped and the variable's previous value restored when Streamlit exits.

    Raises
    ------
    RuntimeError
        If Streamlit is not installed (the ``gui`` extra is missing).
    SystemExit
        With Streamlit's exit status when the server stops, or with an error
        message when ``--lang`` is invalid.
    """
    try:
        import streamlit  # noqa: F401
        from streamlit.web import cli
    except ImportError as error:
        raise RuntimeError(
            "the optiseed GUI requires Streamlit, which is not installed; "
            "install the gui extra, for example "
            '`pip install "optiseed[gui] @ '
            'git+https://github.com/pandorobo11/optiseed"` '
            '(or `pip install "<optiseed wheel>[gui]"`)'
        ) from error
    try:
        language, arguments = launcher.parse_language_option(sys.argv[1:])
    except ValueError as error:
        raise SystemExit(f"optiseed-gui: error: {error}") from None
    if launcher.wants_help(arguments):
        print(launcher.help_text(launcher.help_language(language, os.environ)))
        arguments = launcher.normalize_help(arguments)
    directory = launcher.find_documentation_directory()
    server = (
        None if directory is None else launcher.start_documentation_server(directory)
    )
    previous_url = os.environ.get(launcher.DOCS_URL_ENV)
    previous_language = os.environ.get(i18n.LANGUAGE_ENV)
    if server is not None:
        os.environ[launcher.DOCS_URL_ENV] = server.url
    if language is not None:
        os.environ[i18n.LANGUAGE_ENV] = language
    sys.argv = ["streamlit", "run", str(APP_PATH), *arguments]
    try:
        sys.exit(cli.main())
    finally:
        if language is not None:
            _restore_environment(i18n.LANGUAGE_ENV, previous_language)
        if server is not None:
            server.stop()
            # Do not leave the stopped server's URL behind.
            _restore_environment(launcher.DOCS_URL_ENV, previous_url)


def _restore_environment(name: str, previous: str | None) -> None:
    if previous is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = previous
