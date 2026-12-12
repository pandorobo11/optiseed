"""Optional Streamlit GUI: the ``optiseed-gui`` console script.

The GUI needs the ``gui`` extra (see the README for installation). Streamlit
is imported only inside :func:`main`, so importing this package, or
:mod:`optiseed` itself, never requires it.
"""

from __future__ import annotations

import sys
from pathlib import Path

__all__ = ["main"]

APP_PATH = Path(__file__).with_name("app.py")
"""Path of the Streamlit page run by :func:`main`."""


def main() -> None:
    """Launch the optiseed Streamlit app (``optiseed-gui``).

    Runs ``streamlit run`` on the bundled page. Command-line arguments after
    ``optiseed-gui`` are passed on to ``streamlit run``, for example
    ``optiseed-gui --server.port 8502``.

    Raises
    ------
    RuntimeError
        If Streamlit is not installed (the ``gui`` extra is missing).
    SystemExit
        With Streamlit's exit status when the server stops.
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
    sys.argv = ["streamlit", "run", str(APP_PATH), *sys.argv[1:]]
    sys.exit(cli.main())
