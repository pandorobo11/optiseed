"""Tests of the manual links of the GUI (``optiseed.gui.documentation``)."""

from pathlib import Path

import pytest

from optiseed import api
from optiseed.gui import documentation, i18n
from optiseed.gui.documentation import (
    DOCUMENTATION_TOPICS,
    ENGLISH_ONLY_PAGES,
    documentation_base_url,
    documentation_topic_url,
    method_page,
    topic_label,
)
from optiseed.gui.launcher import DOCS_URL_ENV

DOCS_SOURCE = Path(__file__).resolve().parents[1] / "docs"
JA_CATALOGS = DOCS_SOURCE / "locale" / "ja" / "LC_MESSAGES"


@pytest.mark.parametrize("path", sorted(DOCUMENTATION_TOPICS))
def test_every_topic_has_a_sphinx_source(path: str) -> None:
    assert path.endswith(".html")
    assert (DOCS_SOURCE / path).with_suffix(".rst").is_file()


@pytest.mark.parametrize("path", sorted(DOCUMENTATION_TOPICS))
def test_translated_topics_have_a_japanese_catalog(path: str) -> None:
    # The Japanese manual translates every page except the API reference,
    # which is linked in English for both languages.
    catalog = (JA_CATALOGS / path).with_suffix(".po")
    assert catalog.is_file() == (path not in ENGLISH_ONLY_PAGES)


def test_topics_include_every_method() -> None:
    assert next(iter(DOCUMENTATION_TOPICS)) == "index.html"
    assert ENGLISH_ONLY_PAGES <= set(DOCUMENTATION_TOPICS)
    for method in api.list_methods():
        assert method_page(method) in DOCUMENTATION_TOPICS


@pytest.mark.parametrize("language", i18n.LANGUAGES)
def test_topic_labels_are_translated_and_distinct(language: i18n.Language) -> None:
    labels = [topic_label(path, language) for path in DOCUMENTATION_TOPICS]
    assert len(set(labels)) == len(labels)
    assert topic_label("methods/maxpro.html", language).endswith("maxpro")


def test_topic_labels() -> None:
    assert topic_label("index.html") == "Home"
    assert topic_label("index.html", "ja") == "ホーム"
    assert topic_label("methods/best-candidate.html") == "Method: best-candidate"
    assert topic_label("methods/best-candidate.html", "ja") == "手法: best-candidate"
    with pytest.raises(ValueError, match="expected a page path"):
        topic_label("methods/unknown.html")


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


@pytest.mark.parametrize("path", sorted(DOCUMENTATION_TOPICS))
def test_documentation_topic_url_joins_base(path: str) -> None:
    base = "http://127.0.0.1:8000/sub/"
    assert documentation_topic_url(path, base) == base + path
    assert documentation_topic_url(path, base, "en") == base + path
    japanese = base + path if path in ENGLISH_ONLY_PAGES else base + "ja/" + path
    assert documentation_topic_url(path, base, "ja") == japanese


def test_documentation_topic_url_in_japanese() -> None:
    base = "http://127.0.0.1:8000/"
    assert documentation_topic_url("index.html", base, "ja") == base + "ja/index.html"
    assert (
        documentation_topic_url("methods/lhs.html", base, "ja")
        == base + "ja/methods/lhs.html"
    )
    # The API reference is not translated.
    assert documentation_topic_url("api.html", base, "ja") == base + "api.html"


def test_documentation_topic_url_rejects_unknown_languages() -> None:
    with pytest.raises(ValueError, match="expected a language"):
        documentation_topic_url("index.html", "http://127.0.0.1:8000/", "fr")  # type: ignore[arg-type]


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
    with pytest.raises(ValueError, match="expected a page path"):
        documentation_topic_url(path, "http://127.0.0.1:8000/", "ja")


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
