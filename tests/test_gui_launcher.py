"""Tests of the documentation server of ``optiseed-gui``."""

import os
import urllib.error
import urllib.request
import zipfile
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import cast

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


def _status(url: str) -> int:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return int(response.status)
    except urllib.error.HTTPError as error:
        error.close()
        return error.code


def test_lookup_treats_zipped_bundled_manual_as_unavailable(tmp_path: Path) -> None:
    archive = tmp_path / "optiseed.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("optiseed/_docs/index.html", "<html>home</html>")
    # What importlib.resources returns when optiseed is imported from a zip.
    bundled = cast(Traversable, zipfile.Path(archive, "optiseed/_docs/"))
    assert bundled.joinpath("index.html").is_file()
    assert not Path(str(bundled)).exists()
    found = find_documentation_directory(
        environ={}, checkout=tmp_path / "checkout", bundled=bundled
    )
    assert found is None


def test_server_does_not_list_directories(tmp_path: Path) -> None:
    directory = _manual(tmp_path / "html")
    (directory / "_static").mkdir()
    (directory / "_static" / "style.css").write_text("css", encoding="utf-8")
    (directory / "methods").mkdir()
    (directory / "methods" / "index.html").write_text("methods", encoding="utf-8")
    server = start_documentation_server(directory)
    try:
        assert _status(server.url) == 200
        assert _status(server.url + "_static/style.css") == 200
        assert _status(server.url + "_static/") == 404
        assert _status(server.url + "_static") == 404
        with urllib.request.urlopen(server.url + "methods/") as response:
            assert response.read() == b"methods"
        # Without the trailing slash, the directory redirects to its index.
        with urllib.request.urlopen(server.url + "methods") as response:
            assert response.read() == b"methods"
    finally:
        server.stop()


@pytest.mark.skipif(
    not hasattr(os, "symlink") or os.name == "nt",
    reason="creating symbolic links needs privileges on Windows",
)
def test_server_refuses_symlinks_outside_directory(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    (outside / "index.html").write_text("outside index", encoding="utf-8")
    directory = _manual(tmp_path / "html")
    (directory / "page.html").write_text("page", encoding="utf-8")
    (directory / "secret.txt").symlink_to(outside / "secret.txt")
    (directory / "linked").symlink_to(outside, target_is_directory=True)
    (directory / "alias.html").symlink_to(directory / "page.html")
    (directory / "sub").mkdir()
    (directory / "sub" / "index.html").symlink_to(outside / "index.html")
    server = start_documentation_server(directory)
    try:
        assert _status(server.url + "secret.txt") == 404
        assert _status(server.url + "linked/secret.txt") == 404
        assert _status(server.url + "linked/") == 404
        assert _status(server.url + "sub/") == 404
        assert _status(server.url + "../outside/secret.txt") == 404
        # A link that stays inside the served directory is followed.
        with urllib.request.urlopen(server.url + "alias.html") as response:
            assert response.read() == b"page"
    finally:
        server.stop()


def test_is_within() -> None:
    root = os.path.realpath(os.getcwd())
    assert launcher._is_within(os.path.join(root, "a"), root)
    assert launcher._is_within(root, root)
    assert not launcher._is_within(os.path.dirname(root) + os.sep + "other", root)


def test_is_within_rejects_paths_on_other_drives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_value_error(paths: object) -> str:
        # What os.path.commonpath does on Windows for paths on drives C: and D:.
        raise ValueError("Paths don't have the same drive")

    monkeypatch.setattr(os.path, "commonpath", raise_value_error)
    assert not launcher._is_within("D:/docs/index.html", "C:/docs")


@pytest.mark.parametrize(
    ("args", "language", "rest"),
    [
        ([], None, []),
        (["--server.port", "8502"], None, ["--server.port", "8502"]),
        (["--lang", "ja"], "ja", []),
        (
            ["--lang=en", "--server.headless", "true"],
            "en",
            ["--server.headless", "true"],
        ),
        (["--server.port", "1", "--lang", " JA "], "ja", ["--server.port", "1"]),
        (["--lang", "ja", "--lang=en"], "en", []),
        (["--language", "ja"], None, ["--language", "ja"]),
        # Arguments after -- belong to the page.
        (["--", "--lang", "ja"], None, ["--", "--lang", "ja"]),
        (["--lang=ja", "--", "--lang=en"], "ja", ["--", "--lang=en"]),
        (["--lang", "ja", "--", "--lang"], "ja", ["--", "--lang"]),
    ],
)
def test_parse_language_option(
    args: list[str], language: str | None, rest: list[str]
) -> None:
    assert launcher.parse_language_option(args) == (language, rest)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--lang"], "after --lang, got nothing"),
        (["--lang", "fr"], "one of en, ja, got 'fr'"),
        (["--lang="], "one of en, ja, got ''"),
    ],
)
def test_parse_language_option_rejects_invalid_values(
    args: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        launcher.parse_language_option(args)


def test_normalize_help_spells_out_help_before_the_page_arguments() -> None:
    assert launcher.normalize_help(["--lang", "ja", "-h"]) == [
        "--lang",
        "ja",
        "--help",
    ]
    assert launcher.normalize_help(["--help", "--", "-h"]) == ["--help", "--", "-h"]
    assert launcher.normalize_help(["--server.port", "8502"]) == [
        "--server.port",
        "8502",
    ]


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["-h"], True),
        (["--lang", "ja", "--help"], True),
        (["--help", "--", "x"], True),
        ([], False),
        (["--", "-h"], False),
        (["--", "--help"], False),
    ],
)
def test_wants_help_ignores_the_page_arguments(args: list[str], expected: bool) -> None:
    assert launcher.wants_help(args) is expected


def test_help_text_describes_language_option() -> None:
    assert launcher.wants_help(["-h"]) and launcher.wants_help(["x", "--help"])
    assert not launcher.wants_help(["--server.port", "8502"])
    for language in ("en", "ja"):
        text = launcher.help_text(language)
        assert "--lang {en,ja}" in text
        assert text.count("OPTISEED_GUI_LANGUAGE") == 2
        assert "Language / 言語" in text
    assert launcher.help_text("en").startswith("usage: optiseed-gui")
    assert launcher.help_text("ja").startswith("使い方: optiseed-gui")


@pytest.mark.parametrize(
    ("language", "environ", "expected"),
    [
        (None, {}, "en"),
        (None, {"LANG": "ja_JP.UTF-8"}, "ja"),
        (None, {"LANG": "en_US.UTF-8"}, "en"),
        # LC_ALL, then LC_MESSAGES, override LANG; empty values are unset.
        (None, {"LC_ALL": "C", "LANG": "ja_JP.UTF-8"}, "en"),
        (None, {"LC_MESSAGES": "ja_JP.UTF-8", "LANG": "C"}, "ja"),
        (None, {"LC_ALL": "C", "LC_MESSAGES": "ja_JP.UTF-8"}, "en"),
        (None, {"LC_ALL": "", "LANG": "ja_JP.UTF-8"}, "ja"),
        # The page's language variable, then --lang, override the locale.
        (None, {"OPTISEED_GUI_LANGUAGE": "en", "LANG": "ja_JP.UTF-8"}, "en"),
        (None, {"OPTISEED_GUI_LANGUAGE": "fr", "LANG": "ja_JP.UTF-8"}, "ja"),
        ("ja", {"OPTISEED_GUI_LANGUAGE": "en"}, "ja"),
        ("en", {"LANG": "ja_JP.UTF-8"}, "en"),
    ],
)
def test_help_language(
    language: str | None, environ: dict[str, str], expected: str
) -> None:
    assert launcher.help_language(language, environ) == expected  # type: ignore[arg-type]
