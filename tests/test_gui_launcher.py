"""Tests of the documentation server of ``optiseed-gui``."""

import urllib.error
import urllib.request
from pathlib import Path

import pytest

from optiseed.gui import launcher
from optiseed.gui.launcher import (
    DOCS_DIR_ENV,
    LOOPBACK_ADDRESS,
    find_documentation_directory,
    start_documentation_server,
)


def _manual(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "index.html").write_text("<html>home</html>", encoding="utf-8")
    return path


def test_checkout_directory_is_the_repository_build_output() -> None:
    root = Path(__file__).resolve().parents[1]
    assert launcher.CHECKOUT_DOCS_DIR == root / "docs" / "_build" / "html"


def test_lookup_prefers_environment_variable(tmp_path: Path) -> None:
    configured = _manual(tmp_path / "configured")
    checkout = _manual(tmp_path / "checkout")
    bundled = _manual(tmp_path / "bundled")
    found = find_documentation_directory(
        environ={DOCS_DIR_ENV: str(configured)}, checkout=checkout, bundled=bundled
    )
    assert found == configured.resolve()


def test_lookup_falls_back_to_checkout(tmp_path: Path) -> None:
    checkout = _manual(tmp_path / "checkout")
    bundled = _manual(tmp_path / "bundled")
    # A configured directory without index.html is skipped.
    (tmp_path / "empty").mkdir()
    for environ in ({}, {DOCS_DIR_ENV: ""}, {DOCS_DIR_ENV: str(tmp_path / "empty")}):
        found = find_documentation_directory(
            environ=environ, checkout=checkout, bundled=bundled
        )
        assert found == checkout.resolve()


def test_lookup_falls_back_to_bundled(tmp_path: Path) -> None:
    bundled = _manual(tmp_path / "bundled")
    found = find_documentation_directory(
        environ={DOCS_DIR_ENV: str(tmp_path / "missing")},
        checkout=tmp_path / "checkout",
        bundled=bundled,
    )
    assert found == bundled.resolve()


def test_lookup_returns_none_without_manual(tmp_path: Path) -> None:
    found = find_documentation_directory(
        environ={},
        checkout=tmp_path / "checkout",
        bundled=tmp_path / "bundled",
    )
    assert found is None


def test_lookup_defaults_to_os_environ_and_package_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configured = _manual(tmp_path / "configured")
    monkeypatch.setenv(DOCS_DIR_ENV, str(configured))
    assert find_documentation_directory() == configured.resolve()
    monkeypatch.delenv(DOCS_DIR_ENV)
    # The source tree has no optiseed/_docs, so only the checkout can match.
    found = find_documentation_directory(checkout=tmp_path / "missing")
    assert found is None


def test_server_serves_directory_and_stops(tmp_path: Path) -> None:
    directory = _manual(tmp_path / "html")
    (directory / "methods").mkdir()
    (directory / "methods" / "lhs.html").write_text("lhs page", encoding="utf-8")
    server = start_documentation_server(directory)
    try:
        assert server.url.startswith(f"http://{LOOPBACK_ADDRESS}:")
        assert server.url.endswith("/")
        assert server.thread.daemon
        with urllib.request.urlopen(server.url + "methods/lhs.html") as response:
            assert response.read() == b"lhs page"
        with pytest.raises(urllib.error.HTTPError) as info:
            urllib.request.urlopen(server.url + "missing.html")
        assert info.value.code == 404
        info.value.close()
    finally:
        server.stop()
    assert not server.thread.is_alive()
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(server.url, timeout=2)
