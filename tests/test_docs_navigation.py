"""Tests for the manual's primary-sidebar navigation."""

from __future__ import annotations

import re
import runpy
from pathlib import Path

from sphinx.application import Sphinx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS = PROJECT_ROOT / "docs"


def _sidebar(html: str) -> str:
    match = re.search(
        r'<div[^>]*class="bd-sidebar-primary[^"]*".*?</nav>', html, re.DOTALL
    )
    assert match is not None, "no primary sidebar navigation in the page"
    return match.group(0)


def test_sidebar_lists_the_whole_manual_on_flat_top_level_pages(
    tmp_path: Path,
) -> None:
    # A flat top level like docs/index.rst, built with the manual's theme,
    # templates and sidebar settings.
    conf = runpy.run_path(str(DOCS / "conf.py"))
    src = tmp_path / "src"
    (src / "group").mkdir(parents=True)
    (src / "conf.py").write_text(
        "\n".join(
            f"{name} = {conf[name]!r}"
            for name in ("html_theme", "html_theme_options", "html_sidebars")
            # Absent settings fall back to the theme's defaults, so the test
            # fails on the rendered navigation rather than on a missing key.
            if name in conf
        )
        + f"\ntemplates_path = [{str(DOCS / '_templates')!r}]\n",
        encoding="utf-8",
    )
    (src / "index.rst").write_text(
        "Home\n====\n\n"
        ".. toctree::\n   :caption: First caption\n\n   alpha\n   beta\n\n"
        ".. toctree::\n   :caption: Second caption\n\n   group/index\n",
        encoding="utf-8",
    )
    for name, title in (("alpha", "Alpha page"), ("beta", "Beta page")):
        (src / f"{name}.rst").write_text(
            f"{title}\n{'=' * len(title)}\n\nText.\n", encoding="utf-8"
        )
    (src / "group" / "index.rst").write_text(
        "Group page\n==========\n\n.. toctree::\n\n   child\n", encoding="utf-8"
    )
    (src / "group" / "child.rst").write_text(
        "Child page\n==========\n\nText.\n", encoding="utf-8"
    )
    out = tmp_path / "out"
    Sphinx(
        srcdir=str(src),
        confdir=str(src),
        outdir=str(out),
        doctreedir=str(tmp_path / "doctrees"),
        buildername="html",
        warningiserror=True,
        status=None,
    ).build()

    for page in ("index", "alpha", "group/child"):
        sidebar = _sidebar((out / f"{page}.html").read_text(encoding="utf-8"))
        assert "hide-on-wide" not in sidebar.split(">", 1)[0], page
        assert "Section Navigation" not in sidebar, page
        for text in (
            "First caption",
            "Second caption",
            "Alpha page",
            "Beta page",
            "Group page",
            "Child page",
        ):
            assert text in sidebar, (page, text)

    alpha = _sidebar((out / "alpha.html").read_text(encoding="utf-8"))
    assert re.search(r'class="[^"]*current[^"]*"[^>]*>\s*<a[^>]*>Alpha page', alpha)
    # The top-level pages are not repeated as navbar links.
    page = (out / "alpha.html").read_text(encoding="utf-8")
    navbar = page[page.index("<header") : page.index("</header>")]
    assert 'href="beta.html"' not in navbar
