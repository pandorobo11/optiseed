"""Tests of the ``optiseed-gui`` entry point (``optiseed.gui.main``)."""

import subprocess
import sys

import pytest

import optiseed.gui
from optiseed.gui import APP_PATH, main


def test_main_without_streamlit_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # ``None`` in sys.modules makes ``import streamlit`` raise ImportError.
    monkeypatch.setitem(sys.modules, "streamlit", None)
    with pytest.raises(RuntimeError, match=r'pip install "optiseed\[gui\]"') as info:
        main()
    assert isinstance(info.value.__cause__, ImportError)


def test_main_runs_streamlit_on_bundled_app(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("streamlit")
    from streamlit.web import cli

    seen: list[list[str]] = []

    def fake_main() -> int:
        seen.append(list(sys.argv))
        return 3

    monkeypatch.setattr(cli, "main", fake_main)
    monkeypatch.setattr(sys, "argv", ["optiseed-gui", "--server.port", "8502"])
    with pytest.raises(SystemExit) as info:
        main()
    assert info.value.code == 3
    assert seen == [["streamlit", "run", str(APP_PATH), "--server.port", "8502"]]


def test_importing_optiseed_does_not_import_streamlit() -> None:
    code = (
        "import sys, optiseed, optiseed.gui, optiseed.gui.state; "
        "assert 'streamlit' not in sys.modules, 'streamlit was imported'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_gui_package_exports_only_main() -> None:
    assert optiseed.gui.__all__ == ["main"]
