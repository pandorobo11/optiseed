"""Tests of the manual links of the GUI (``optiseed.gui.documentation``)."""

from pathlib import Path

import pytest

from optiseed import api
from optiseed.gui import documentation
from optiseed.gui.documentation import (
    DOCUMENTATION_TOPICS,
    documentation_base_url,
    documentation_topic_url,
    method_page,
)
from optiseed.gui.launcher import DOCS_URL_ENV

DOCS_SOURCE = Path(__file__).resolve().parents[1] / "docs"


@pytest.mark.parametrize("path", sorted(DOCUMENTATION_TOPICS.values()))
def test_every_topic_has_a_sphinx_source(path: str) -> None:
    assert path.endswith(".html")
    assert (DOCS_SOURCE / path).with_suffix(".rst").is_file()


def test_topics_are_unique_and_include_every_method() -> None:
    paths = list(DOCUMENTATION_TOPICS.values())
    assert len(set(paths)) == len(paths)
    assert DOCUMENTATION_TOPICS["Home"] == "index.html"
    for method in api.list_methods():
        assert method_page(method) in paths


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("http://127.0.0.1:8000", "http://127.0.0.1:8000/"),
        ("http://127.0.0.1:8000/", "http://127.0.0.1:8000/"),
        (
            "  https://docs.example.org/optiseed//  ",
            "https://docs.example.org/optiseed/",
        ),
        ("", None),
        ("   ", None),
        ("file:///tmp/docs", None),
        ("javascript:alert(1)", None),
        ("http://", None),
        ("http:/relative", None),
        ("127.0.0.1:8000", None),
        ("http://[::1]:8000", "http://[::1]:8000/"),
        ("http://localhost:65535", "http://localhost:65535/"),
        ("https://[", None),
        ("http://[::1", None),
        ("http://:8000", None),
        ("http://:8000/docs", None),
        ("http://127.0.0.1:0", None),
        ("http://127.0.0.1:65536", None),
        ("http://127.0.0.1:99999999", None),
        ("http://127.0.0.1:port", None),
        ("http://127.0.0.1:-1", None),
    ],
)
def test_documentation_base_url_validates(value: str, expected: str | None) -> None:
    assert documentation_base_url({DOCS_URL_ENV: value}) == expected


def test_documentation_base_url_unset_and_from_os_environ(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert documentation_base_url({}) is None
    monkeypatch.setenv(DOCS_URL_ENV, "http://localhost:1234")
    assert documentation_base_url() == "http://localhost:1234/"
    monkeypatch.delenv(DOCS_URL_ENV)
    assert documentation_base_url() is None


@pytest.mark.parametrize("path", sorted(DOCUMENTATION_TOPICS.values()))
def test_documentation_topic_url_joins_base(path: str) -> None:
    base = "http://127.0.0.1:8000/sub/"
    assert documentation_topic_url(path, base) == base + path


@pytest.mark.parametrize(
    "path",
    [
        "../etc/passwd",
        "http://evil.example/index.html",
        "//evil.example/index.html",
        "methods/unknown.html",
        "index.rst",
        "",
    ],
)
def test_documentation_topic_url_rejects_unknown_paths(path: str) -> None:
    with pytest.raises(ValueError, match="expected a page path"):
        documentation_topic_url(path, "http://127.0.0.1:8000/")


def test_method_page() -> None:
    assert method_page("lhs") == "methods/lhs.html"
    with pytest.raises(ValueError, match="got 'halton'"):
        method_page("halton")


def test_build_command_renders_into_checkout_directory() -> None:
    script = Path(__file__).resolve().parents[1] / documentation.BUILD_COMMAND
    assert script.is_file()
    content = script.read_text(encoding="utf-8")
    assert "docs/_build/html" in content
    assert "docs/_build/html/ja" in content
