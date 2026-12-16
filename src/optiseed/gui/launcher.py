"""Command-line options and the manual server of ``optiseed-gui``.

:func:`parse_language_option` takes the ``--lang`` option out of the
command line. The Sphinx HTML manual is looked up by
:func:`find_documentation_directory` and served by
:func:`start_documentation_server` on the loopback interface, on a free port,
so the Streamlit page can embed and link it. Only the standard library is
used; nothing here imports Streamlit.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import BinaryIO

from optiseed.gui import i18n

DOCS_DIR_ENV = "OPTISEED_DOCS_DIR"
"""Environment variable naming a rendered HTML manual directory to serve."""

DOCS_URL_ENV = "OPTISEED_DOCS_URL"
"""Environment variable passing the manual's base URL to the Streamlit page."""

LOOPBACK_ADDRESS = "127.0.0.1"
"""Address the documentation server listens on."""

CHECKOUT_DOCS_DIR = Path(__file__).resolve().parents[3] / "docs" / "_build" / "html"
"""``docs/_build/html`` of the source checkout (used by editable installs)."""


LANGUAGE_OPTION = "--lang"
"""Command-line option of ``optiseed-gui`` choosing the page's language."""

LOCALE_ENVS = ("LC_ALL", "LC_MESSAGES", "LANG")
"""Locale environment variables, by precedence, that choose the help's language."""


def help_language(
    language: i18n.Language | None, environ: Mapping[str, str]
) -> i18n.Language:
    """Return the language of ``optiseed-gui --help``.

    The first source with a valid value wins, in this order: the ``--lang``
    option, the :data:`~optiseed.gui.i18n.LANGUAGE_ENV` environment variable,
    and the terminal's locale (the first set variable of :data:`LOCALE_ENVS`;
    Japanese when it starts with ``ja``). Otherwise the help is in English.

    Parameters
    ----------
    language : {"en", "ja"} or None
        Value of the ``--lang`` option, if given.
    environ : mapping of str to str
        Environment variables, such as :data:`os.environ`.

    Returns
    -------
    {"en", "ja"}
        The language of the help text.

    Examples
    --------
    >>> help_language(None, {"LANG": "ja_JP.UTF-8"})
    'ja'
    >>> help_language("en", {"LANG": "ja_JP.UTF-8"})
    'en'
    >>> help_language(None, {"LC_ALL": "C", "LANG": "ja_JP.UTF-8"})
    'en'
    """
    locale = next((environ[name] for name in LOCALE_ENVS if environ.get(name)), None)
    return i18n.resolve_language(
        selected=language, environment=environ.get(i18n.LANGUAGE_ENV), locale=locale
    )


def help_text(language: i18n.Language) -> str:
    """Return the text printed before ``streamlit run``'s help by ``--help``.

    Parameters
    ----------
    language : {"en", "ja"}
        Language of the text (see :func:`help_language`).

    Returns
    -------
    str
        The usage and options of ``optiseed-gui``.

    Examples
    --------
    >>> "--lang {en,ja}" in help_text("en")
    True
    >>> help_text("ja").startswith("使い方: optiseed-gui")
    True
    """
    return i18n.translate(
        language,
        "cli.help",
        languages=",".join(i18n.LANGUAGES),
        env=i18n.LANGUAGE_ENV,
    )


def parse_language_option(args: list[str]) -> tuple[i18n.Language | None, list[str]]:
    """Take the ``--lang`` option out of ``optiseed-gui``'s arguments.

    Both ``--lang ja`` and ``--lang=ja`` are accepted; the last occurrence
    wins. Arguments after ``--`` belong to the page and are not options. The
    other arguments are returned in order, for ``streamlit run``.

    Parameters
    ----------
    args : list of str
        Command-line arguments after ``optiseed-gui``.

    Returns
    -------
    tuple of ({"en", "ja"} or None, list of str)
        The language (None when the option is absent) and the other
        arguments.

    Raises
    ------
    ValueError
        If ``--lang`` has no value or a value other than ``en`` or ``ja``.

    Examples
    --------
    >>> parse_language_option(["--lang", "ja", "--server.port", "8502"])
    ('ja', ['--server.port', '8502'])
    >>> parse_language_option(["--lang=en"])
    ('en', [])
    >>> parse_language_option(["--server.headless", "true"])
    (None, ['--server.headless', 'true'])
    >>> parse_language_option(["--", "--lang", "ja"])
    (None, ['--', '--lang', 'ja'])
    """
    language: i18n.Language | None = None
    rest: list[str] = []
    position = 0
    while position < len(args):
        argument = args[position]
        position += 1
        if argument == "--":
            rest.extend(args[position - 1 :])
            break
        if argument == LANGUAGE_OPTION:
            if position >= len(args):
                raise ValueError(
                    f"expected a language ({', '.join(i18n.LANGUAGES)}) after "
                    f"{LANGUAGE_OPTION}, got nothing"
                )
            value = args[position]
            position += 1
        elif argument.startswith(f"{LANGUAGE_OPTION}="):
            value = argument.partition("=")[2]
        else:
            rest.append(argument)
            continue
        language = i18n.parse_language(value)
        if language is None:
            raise ValueError(
                f"expected {LANGUAGE_OPTION} to be one of "
                f"{', '.join(i18n.LANGUAGES)}, got {value!r}"
            )
    return language, rest


def wants_help(args: list[str]) -> bool:
    """Return whether ``args`` ask for help (``-h`` or ``--help``).

    Arguments after ``--`` belong to the page and are not options.

    Parameters
    ----------
    args : list of str
        Command-line arguments after ``optiseed-gui``.

    Returns
    -------
    bool
        True if ``-h`` or ``--help`` is among them, before any ``--``.

    Examples
    --------
    >>> wants_help(["--lang", "ja", "--help"]), wants_help([])
    (True, False)
    >>> wants_help(["--", "-h"])
    False
    """
    options = args[: _options_end(args)]
    return "-h" in options or "--help" in options


def normalize_help(args: list[str]) -> list[str]:
    """Return ``args`` with ``-h`` spelled ``--help``, as ``streamlit run`` needs.

    ``streamlit run`` only knows ``--help`` and exits with an error for
    ``-h``. Arguments after ``--`` belong to the page and are left as they are.

    Parameters
    ----------
    args : list of str
        Command-line arguments passed on to ``streamlit run``.

    Returns
    -------
    list of str
        The arguments, with every ``-h`` before ``--`` replaced by ``--help``.

    Examples
    --------
    >>> normalize_help(["-h", "--", "-h"])
    ['--help', '--', '-h']
    """
    end = _options_end(args)
    return [
        "--help" if argument == "-h" and position < end else argument
        for position, argument in enumerate(args)
    ]


def _options_end(args: list[str]) -> int:
    """Return the position of the first ``--`` in ``args``, or their length."""
    return args.index("--") if "--" in args else len(args)


class _DocumentationHandler(SimpleHTTPRequestHandler):
    """Serve the manual's files, and nothing else.

    Unlike :class:`http.server.SimpleHTTPRequestHandler`, directories without
    an ``index.html`` are not listed, and a path whose real path (after
    following symbolic links) is outside the served directory is not served:
    both are answered with 404. No log line is written per request.
    """

    def send_head(self) -> BinaryIO | None:
        root = os.path.realpath(self.directory)
        target = os.path.realpath(self.translate_path(self.path))
        if os.path.isdir(target):
            # Serve only the index page; never generate a directory listing.
            target = os.path.realpath(os.path.join(target, "index.html"))
            allowed = os.path.isfile(target)
        else:
            allowed = True
        if not (allowed and _is_within(target, root)):
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None
        return super().send_head()

    def log_message(self, format: str, *args: object) -> None:
        pass


def _is_within(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:  # On Windows, paths on different drives.
        return False


@dataclass
class DocumentationServer:
    """A running documentation server.

    Attributes
    ----------
    server : http.server.ThreadingHTTPServer
        The server, listening on :data:`LOOPBACK_ADDRESS`.
    thread : threading.Thread
        The daemon thread running ``server.serve_forever``.
    """

    server: ThreadingHTTPServer
    thread: threading.Thread

    @property
    def url(self) -> str:
        """Base URL of the served manual, ending in ``/``."""
        port = self.server.server_address[1]
        return f"http://{LOOPBACK_ADDRESS}:{port}/"

    def stop(self) -> None:
        """Stop serving, close the socket, and join the thread."""
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)


def _has_index(directory: Path | Traversable) -> bool:
    return directory.is_dir() and directory.joinpath("index.html").is_file()


def find_documentation_directory(
    *,
    environ: Mapping[str, str] | None = None,
    checkout: Path = CHECKOUT_DOCS_DIR,
    bundled: Traversable | None = None,
) -> Path | None:
    """Return the rendered HTML manual to serve, or None if there is none.

    The first directory that contains an ``index.html`` is returned, in this
    order: the directory named by :data:`DOCS_DIR_ENV`, the source checkout's
    ``docs/_build/html``, and the manual bundled in the wheel
    (``optiseed/_docs``).

    Parameters
    ----------
    environ : Mapping of str to str or None, optional
        Environment variables; ``os.environ`` when None.
    checkout : pathlib.Path, optional
        The source checkout's HTML output directory.
    bundled : importlib.resources.abc.Traversable or None, optional
        The bundled manual; ``optiseed/_docs`` of the installed package when
        None.

    Returns
    -------
    pathlib.Path or None
        The resolved directory, or None when no manual is available. A
        bundled manual that is not on the file system (optiseed imported
        from a zip archive) counts as unavailable.
    """
    environ = os.environ if environ is None else environ
    candidates: list[Path] = []
    configured = environ.get(DOCS_DIR_ENV)
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.append(checkout)
    for candidate in candidates:
        if _has_index(candidate):
            return candidate.resolve()

    if bundled is None:
        bundled = resources.files("optiseed").joinpath("_docs")
    if _has_index(bundled):
        # A wheel installs into a directory, so the resource is normally a
        # real path. When optiseed is imported from a zip archive, it is not
        # on the file system and cannot be served: treat it as unavailable.
        directory = Path(str(bundled))
        if _has_index(directory):
            return directory.resolve()
    return None


def start_documentation_server(directory: Path) -> DocumentationServer:
    """Serve ``directory`` over HTTP on the loopback interface.

    The server listens on :data:`LOOPBACK_ADDRESS` on a free port and runs in
    a daemon thread until :meth:`DocumentationServer.stop` is called.

    Parameters
    ----------
    directory : pathlib.Path
        Directory to serve.

    Returns
    -------
    DocumentationServer
        The running server; its ``url`` is the base URL of ``directory``.
    """
    handler = partial(_DocumentationHandler, directory=str(directory))
    server = ThreadingHTTPServer((LOOPBACK_ADDRESS, 0), handler)
    thread = threading.Thread(
        target=server.serve_forever, name="optiseed-docs", daemon=True
    )
    thread.start()
    return DocumentationServer(server, thread)
