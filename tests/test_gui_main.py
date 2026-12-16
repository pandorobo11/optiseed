"""Tests of the ``optiseed-gui`` entry point (``optiseed.gui.main``)."""

import importlib
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

import optiseed.gui
from optiseed.gui import APP_PATH, i18n, launcher, main


def test_main_without_streamlit_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # ``None`` in sys.modules makes ``import streamlit`` raise ImportError.
    monkeypatch.setitem(sys.modules, "streamlit", None)
    with pytest.raises(
        RuntimeError, match=r'pip install "optiseed\[gui\] @ git\+'
    ) as info:
        main()
    assert isinstance(info.value.__cause__, ImportError)


def test_main_runs_streamlit_on_bundled_app(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("streamlit")
    monkeypatch.setattr(launcher, "find_documentation_directory", lambda: None)
    monkeypatch.delenv(launcher.DOCS_URL_ENV, raising=False)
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
    assert launcher.DOCS_URL_ENV not in os.environ


def test_main_serves_documentation_while_streamlit_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("streamlit")
    from streamlit.web import cli

    (tmp_path / "index.html").write_text("manual", encoding="utf-8")
    monkeypatch.setattr(launcher, "find_documentation_directory", lambda: tmp_path)
    monkeypatch.delenv(launcher.DOCS_URL_ENV, raising=False)
    servers: list[launcher.DocumentationServer] = []
    start = launcher.start_documentation_server

    def tracked_start(directory: Path) -> launcher.DocumentationServer:
        servers.append(start(directory))
        return servers[-1]

    monkeypatch.setattr(launcher, "start_documentation_server", tracked_start)
    pages: list[bytes] = []

    def fake_main() -> int:
        # The URL is set before Streamlit starts, and the manual is served.
        url = os.environ[launcher.DOCS_URL_ENV]
        with urllib.request.urlopen(url + "index.html") as response:
            pages.append(response.read())
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "main", fake_main)
    monkeypatch.setattr(sys, "argv", ["optiseed-gui"])
    with pytest.raises(KeyboardInterrupt):
        main()
    assert pages == [b"manual"]
    assert len(servers) == 1
    # The server is stopped, and its URL removed, even when Streamlit exits
    # with an exception.
    assert not servers[0].thread.is_alive()
    assert launcher.DOCS_URL_ENV not in os.environ


def test_main_restores_previous_documentation_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("streamlit")
    from streamlit.web import cli

    (tmp_path / "index.html").write_text("manual", encoding="utf-8")
    monkeypatch.setattr(launcher, "find_documentation_directory", lambda: tmp_path)
    monkeypatch.setenv(launcher.DOCS_URL_ENV, "https://docs.example.org/")
    seen: list[str] = []

    def fake_main() -> int:
        seen.append(os.environ[launcher.DOCS_URL_ENV])
        return 0

    monkeypatch.setattr(cli, "main", fake_main)
    monkeypatch.setattr(sys, "argv", ["optiseed-gui"])
    with pytest.raises(SystemExit):
        main()
    # The local manual takes precedence while it is served.
    assert seen[0].startswith(f"http://{launcher.LOOPBACK_ADDRESS}:")
    assert os.environ[launcher.DOCS_URL_ENV] == "https://docs.example.org/"


def test_importing_optiseed_does_not_import_streamlit() -> None:
    code = (
        "import sys, optiseed, optiseed.gui, optiseed.gui.state; "
        "assert 'streamlit' not in sys.modules, 'streamlit was imported'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_gui_package_exports_only_main() -> None:
    assert optiseed.gui.__all__ == ["main"]


def test_app_module_imports_without_streamlit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "streamlit", None)
    monkeypatch.delitem(sys.modules, "optiseed.gui.app", raising=False)
    module = importlib.import_module("optiseed.gui.app")
    assert callable(module.render)


def _fake_streamlit(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> list[tuple[list[str], str | None]]:
    pytest.importorskip("streamlit")
    from streamlit.web import cli

    monkeypatch.setattr(launcher, "find_documentation_directory", lambda: None)
    seen: list[tuple[list[str], str | None]] = []

    def fake_main() -> int:
        seen.append((list(sys.argv), os.environ.get(i18n.LANGUAGE_ENV)))
        return 0

    monkeypatch.setattr(cli, "main", fake_main)
    monkeypatch.setattr(sys, "argv", ["optiseed-gui", *argv])
    return seen


def test_main_passes_language_to_page(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _fake_streamlit(monkeypatch, ["--lang", "ja", "--server.port", "8502"])
    with pytest.raises(SystemExit):
        main()
    assert seen == [
        (["streamlit", "run", str(APP_PATH), "--server.port", "8502"], "ja")
    ]
    assert i18n.LANGUAGE_ENV not in os.environ


def test_main_restores_previous_language(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(i18n.LANGUAGE_ENV, "en")
    seen = _fake_streamlit(monkeypatch, ["--lang=ja"])
    with pytest.raises(SystemExit):
        main()
    assert seen[0][1] == "ja"
    assert os.environ[i18n.LANGUAGE_ENV] == "en"


def test_main_keeps_language_environment_without_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(i18n.LANGUAGE_ENV, "ja")
    seen = _fake_streamlit(monkeypatch, [])
    with pytest.raises(SystemExit):
        main()
    assert seen == [(["streamlit", "run", str(APP_PATH)], "ja")]
    assert os.environ[i18n.LANGUAGE_ENV] == "ja"


def test_main_rejects_invalid_language(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _fake_streamlit(monkeypatch, ["--lang", "fr"])
    with pytest.raises(SystemExit, match=r"optiseed-gui: error: .*got 'fr'"):
        main()
    assert seen == []


@pytest.mark.parametrize("option", ["--help", "-h"])
def test_main_help_describes_language_option(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], option: str
) -> None:
    for name in ("LC_ALL", "LC_MESSAGES", "LANG", i18n.LANGUAGE_ENV):
        monkeypatch.delenv(name, raising=False)
    seen = _fake_streamlit(monkeypatch, [option])
    with pytest.raises(SystemExit):
        main()
    out = capsys.readouterr().out
    assert out.startswith("usage: optiseed-gui")
    assert "--lang {en,ja}" in out
    # Streamlit's own help follows; `streamlit run` only knows --help.
    assert seen == [(["streamlit", "run", str(APP_PATH), "--help"], None)]


def test_main_help_follows_the_language(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LANG", "en_US.UTF-8")
    monkeypatch.delenv("LC_ALL", raising=False)
    monkeypatch.delenv("LC_MESSAGES", raising=False)
    _fake_streamlit(monkeypatch, ["--lang", "ja", "--help"])
    with pytest.raises(SystemExit):
        main()
    assert capsys.readouterr().out.startswith("使い方: optiseed-gui")
