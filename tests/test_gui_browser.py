"""Browser regressions of the GUI (opt-in, Playwright).

``AppTest`` runs the page without a browser, so it cannot reproduce what the
browser does between reruns: a tab click that reruns the script, labels the
browser sends back before it has shown a language change, the Back button,
or what the bounds table editor keeps of a paste. These tests start
``optiseed-gui`` headless and drive it with Chromium. They run only when
``OPTISEED_BROWSER_TESTS=1`` is set and Playwright is available (it is not a
project dependency)::

    uv run --with playwright playwright install chromium
    OPTISEED_BROWSER_TESTS=1 uv run --with playwright \\
        pytest -m browser --no-cov tests/test_gui_browser.py
"""

# ruff: noqa: RUF001 (Japanese text uses full-width parentheses)

from __future__ import annotations

import importlib
import os
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from optiseed import api

pytestmark = [
    pytest.mark.browser,
    pytest.mark.skipif(
        os.environ.get("OPTISEED_BROWSER_TESTS") != "1",
        reason="set OPTISEED_BROWSER_TESTS=1 to run the browser tests",
    ),
]

POOL_CSV = "width,height\n0,150\n1,120\n-2,180\n4,101\n"
# Rows of the bounds table as copied from a spreadsheet: tab-separated
# name, kind, lower, upper, levels.
SPACE = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("width", "height"))
BOUNDS_TSV = "width\tcontinuous\t-5\t5\t\nheight\tcontinuous\t100\t200\t"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def url() -> Iterator[str]:
    """Start ``optiseed-gui`` headless and yield its URL."""
    pytest.importorskip("streamlit")
    port = _free_port()
    command = [
        sys.executable,
        "-c",
        "from optiseed.gui import main; main()",
        "--server.headless=true",
        f"--server.port={port}",
        "--server.address=127.0.0.1",
        "--browser.gatherUsageStats=false",
    ]
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("OPTISEED_")
    }
    process = subprocess.Popen(command, env=environment)
    address = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 60
        while True:
            assert process.poll() is None, "the GUI exited"
            try:
                with urllib.request.urlopen(f"{address}/_stcore/health", timeout=2):
                    break
            except OSError:
                assert time.monotonic() < deadline, "the GUI did not start"
                time.sleep(0.5)
        yield address
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


@pytest.fixture
def page(url: str) -> Iterator[Any]:
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch()
        except sync_api.Error as error:
            pytest.skip(f"Chromium is not available: {error}")
        try:
            context = browser.new_context(
                viewport={"width": 1400, "height": 1000}, accept_downloads=True
            )
            # Pasting into the bounds table reads the clipboard.
            context.grant_permissions(["clipboard-read", "clipboard-write"])
            yield context.new_page()
        finally:
            browser.close()


def _settle(page: Any) -> None:
    """Wait until no script run is in progress."""
    page.wait_for_timeout(400)
    page.wait_for_selector(
        '[data-test-script-state="notRunning"]', state="attached", timeout=300_000
    )
    page.wait_for_timeout(400)
    assert not page.get_by_test_id("stException").count()


def _key(key: str) -> str:
    """Return the CSS selector of the element with widget key ``key``."""
    return ".st-key-" + key.replace(":", "-")


def _fill(page: Any, key: str, value: str) -> None:
    field = page.locator(f"{_key(key)} input, {_key(key)} textarea").first
    field.fill(value)
    field.press("Enter")
    _settle(page)


def _click(page: Any, key: str, label: str) -> None:
    page.locator(_key(key)).get_by_text(label, exact=True).click()
    _settle(page)


def _checked(page: Any, key: str) -> str:
    return str(
        page.locator(f"{_key(key)} label:has(input:checked)").first.inner_text()
    ).strip()


def _open_tab(page: Any, name: str) -> None:
    page.get_by_role("tab", name=name, exact=True).click()
    _settle(page)


def _heading(page: Any) -> str:
    panel = page.get_by_role("tabpanel").filter(visible=True)
    return str(panel.get_by_test_id("stHeading").first.inner_text())


def _paste_bounds(page: Any, tsv: str) -> None:
    """Paste ``tsv`` into the bounds table, starting at its first name cell."""
    editor = page.locator("[class*='st-key-space-table-']").first
    # The mouse clicks at viewport coordinates, so the table's first rows must
    # be in view; a partly shown table is not scrolled by Playwright.
    editor.evaluate("element => element.scrollIntoView({block: 'center'})")
    page.wait_for_timeout(200)
    box = editor.bounding_box()
    # The first body cell of the name column, below the header row.
    page.mouse.click(box["x"] + 40, box["y"] + 52)
    page.wait_for_timeout(300)
    page.evaluate("text => navigator.clipboard.writeText(text)", tsv)
    page.keyboard.press("ControlOrMeta+v")
    _settle(page)


def _downloaded_space(page: Any, tmp_path: Path) -> api.Space:
    """Download the space JSON of the space section and return its space."""
    section = page.locator(_key("space:section"))
    button = section.get_by_test_id("stDownloadButton").locator("button").first
    if not button.is_visible():
        # The fill, load and save expander nested in the section.
        section.get_by_test_id("stExpander").locator("summary").nth(1).click()
        _settle(page)
    assert button.is_enabled()
    with page.expect_download() as download:
        button.click()
    assert download.value.suggested_filename == "space.json"
    path = tmp_path / "space.json"
    download.value.save_as(path)
    return api.load_space(path)


def _choose_method(page: Any, method: str) -> None:
    page.locator(_key("method")).click()
    page.get_by_role("option", name=method, exact=True).click()
    _settle(page)


def test_tab_change_does_not_discard_a_running_computation(page: Any, url: str) -> None:
    page.goto(f"{url}/?lang=en")
    _settle(page)
    _fill(page, "n_samples", "512")
    _choose_method(page, "maxpro")
    page.locator(_key("generate")).get_by_role("button").click()
    _settle(page)
    assert _heading(page) == "512 points (maxpro)"

    _fill(page, "n_samples", "1024")
    _fill(page, "seed", "123")
    page.locator(_key("generate")).get_by_role("button").click()
    page.wait_for_timeout(450)
    page.get_by_role("tab", name="Select", exact=True).click()
    _settle(page)
    _open_tab(page, "Generate")
    assert _heading(page) == "1024 points (maxpro)"
    panel = page.get_by_role("tabpanel").filter(visible=True)
    assert "Effective seed: 123" in panel.inner_text()


@pytest.mark.parametrize("delay", [0, 60, 200])
def test_rapid_language_changes_keep_inputs(
    page: Any, url: str, tmp_path: Path, delay: int
) -> None:
    pool = tmp_path / "pool.csv"
    pool.write_text(POOL_CSV)
    page.goto(f"{url}/?lang=ja")
    _settle(page)
    _paste_bounds(page, BOUNDS_TSV)
    _fill(page, "n_samples", "9")
    page.locator(_key("generate")).get_by_role("button").click()
    _settle(page)
    _click(page, "plot_coordinates", "単位超立方体")
    _open_tab(page, "選択")
    _click(page, "select:source", "CSV または JSON をアップロード")
    page.locator(
        f"{_key('select:candidates:upload')} input[type=file]"
    ).set_input_files(str(pool))
    _settle(page)

    for _ in range(3):
        language = page.locator(_key("language"))
        language.get_by_text("English", exact=True).click()
        page.wait_for_timeout(delay)
        language.get_by_text("日本語", exact=True).click()
        _settle(page)

        assert "lang=ja" in page.url
        assert _checked(page, "language") == "日本語"
        # The bounds are kept.
        assert _downloaded_space(page, tmp_path) == SPACE
        assert _checked(page, "plot_coordinates") == "単位超立方体"
        _open_tab(page, "選択")
        assert _checked(page, "select:source") == "CSV または JSON をアップロード"
        assert (
            page.locator(_key("select:candidates:upload"))
            .get_by_text("pool.csv")
            .count()
        )


def test_back_button_restores_the_language(page: Any, url: str) -> None:
    page.goto(f"{url}/?lang=ja")
    _settle(page)
    _click(page, "language", "English")
    assert "lang=en" in page.url
    assert page.get_by_role("tab", name="Generate", exact=True).count()

    page.go_back()
    _settle(page)
    assert "lang=ja" in page.url
    assert _checked(page, "language") == "日本語"
    assert page.get_by_role("tab", name="生成", exact=True).count()

    page.go_forward()
    _settle(page)
    assert "lang=en" in page.url
    assert _checked(page, "language") == "English"
    assert page.get_by_role("tab", name="Generate", exact=True).count()


EXISTING_CSV = "width,height\n-4,110\n0,150\n3.5,190\n"


def _warnings(page: Any) -> list[str]:
    section = page.locator(_key("space:section"))
    return [
        str(text)
        for text in section.get_by_test_id("stAlertContentWarning").all_inner_texts()
    ]


def test_pasted_rows_fill_the_table_and_download_as_space_json(
    page: Any, url: str, tmp_path: Path
) -> None:
    page.goto(f"{url}/?lang=en")
    _settle(page)
    # Five columns, more rows than the table has: rows are added.
    _paste_bounds(
        page,
        "rate\tcontinuous\t0\t1\t\n"
        "depth\tinteger\t1\t4\t\n"
        'solver\tcategorical\t\t\t["a", "b"]\n'
        "flag\tboolean\t\t\t",
    )
    assert _warnings(page) == []
    expected = api.Space.from_parameters(
        (
            api.Continuous("rate", 0, 1),
            api.Integer("depth", 1, 4),
            api.Categorical("solver", ("a", "b")),
            api.Boolean("flag"),
        )
    )
    assert _downloaded_space(page, tmp_path) == expected

    # Bounds without names, pasted at the name cell: the editor drops the
    # values that land in kind, and the names that are numbers are warned
    # about.
    page.get_by_role("button", name="Fill table").click()
    _settle(page)
    _paste_bounds(page, "0\t1\n2\t3")
    assert len(_warnings(page)) == 1
    assert _warnings(page)[0].startswith("Row(s) 1, 2: the name is a number")


def test_space_section_keeps_its_open_state_across_reruns(page: Any, url: str) -> None:
    page.goto(f"{url}/?lang=en")
    _settle(page)
    section = page.locator(
        f"details{_key('space:section')}, {_key('space:section')} details"
    ).first
    summary = section.locator("summary").first
    assert section.get_attribute("open") is not None
    assert (
        "Search space: 2 dimensions (x0, x1) · 16 points · random seed"
        in summary.inner_text()
    )
    # The number of points and the seed are in the section and in its label.
    _fill(page, "n_samples", "12")
    _fill(page, "seed", "42")
    assert "· 12 points · seed 42" in summary.inner_text()
    assert section.get_attribute("open") is not None
    summary.click()
    _settle(page)
    assert section.get_attribute("open") is None
    # A rerun from an input of a tab, and one that changes the section's label.
    _choose(page, "method", "lhs")
    assert section.get_attribute("open") is None
    _click(page, "language", "日本語")
    _settle(page)
    assert "探索空間: 2 次元（x0, x1） · 12 点 · シード 42" in summary.inner_text()
    assert section.get_attribute("open") is None
    summary.click()
    _settle(page)
    assert section.get_attribute("open") is not None
    # Fill the table with three dimensions: the label changes while open.
    section.locator("summary").nth(1).click()
    _settle(page)
    _fill(page, "space:fill_n_dim", "3")
    page.get_by_role("button", name="表に入力").click()
    _settle(page)
    assert "探索空間: 3 次元（x0, x1, x2）" in summary.inner_text()
    assert section.get_attribute("open") is not None


def _panel_text(page: Any) -> str:
    return str(page.get_by_role("tabpanel").filter(visible=True).inner_text())


def _choose(page: Any, key: str, option: str) -> None:
    """Choose ``option`` in the select box with widget key ``key``.

    The select box can still move while the page lays out the result of the
    previous rerun, which closes an open option list or makes a click miss
    it. Bring it into view on a settled page and open the list again until
    the option is shown.
    """
    # Playwright is optional, so resolve its timeout error here, not at import.
    timeout_error: type[Exception] = importlib.import_module(
        "playwright.sync_api"
    ).TimeoutError
    field = page.locator(_key(key))
    choice = page.get_by_role("option", name=option, exact=True)
    for _ in range(4):
        _settle(page)
        field.scroll_into_view_if_needed()
        page.wait_for_timeout(200)
        field.click()
        try:
            choice.wait_for(state="visible", timeout=5_000)
        except timeout_error:  # retried; the final attempt reraises
            page.keyboard.press("Escape")
            continue
        choice.click()
        _settle(page)
        return
    _settle(page)
    field.click()
    choice.click(timeout=10_000)
    _settle(page)


def _press(page: Any, key: str) -> None:
    page.locator(_key(key)).get_by_role("button").click()
    _settle(page)


def test_language_changes_keep_every_tab_result(
    page: Any, url: str, tmp_path: Path
) -> None:
    existing = tmp_path / "existing.csv"
    existing.write_text(EXISTING_CSV)
    page.goto(f"{url}/?lang=ja")
    _settle(page)
    _paste_bounds(page, BOUNDS_TSV)
    _fill(page, "seed", "7")

    _open_tab(page, "手法の比較")
    _press(page, "compare_run")
    _choose(page, "compare:focus", "被覆")
    assert "16 点、5 手法" in _heading(page)

    _open_tab(page, "追加配置")
    page.locator(f"{_key('augment:upload')} input[type=file]").set_input_files(
        str(existing)
    )
    _settle(page)
    _press(page, "augment_run")
    assert _heading(page) == "19 点: 既存点 3 + 新しい点 16（gfp）"

    _open_tab(page, "選択")
    constraints = page.locator(f"{_key('select:constraints')} textarea")
    constraints.fill("width + height <= 160")
    constraints.press("Control+Enter")
    _settle(page)
    _choose(page, "select:criterion", "maxpro")
    criterion = page.locator(f"{_key('select:criterion')} input")
    assert criterion.input_value() == "maxpro"
    _press(page, "select_run")
    assert _heading(page).startswith("生成した候補点 160 個から 16 点を選択")

    # Each reversal clicks the language that is not shown, then immediately
    # the shown one again, so that the browser sends the labels of one
    # language while the script reruns in the other. Every delay is tried
    # with a reversal that settles in Japanese and one that settles in
    # English.
    selector = page.locator(_key("language"))
    current = "日本語"
    for delay in (0, 60, 200):
        for _ in range(2):
            other = "English" if current == "日本語" else "日本語"
            selector.get_by_text(other, exact=True).click()
            page.wait_for_timeout(delay)
            selector.get_by_text(current, exact=True).click()
            _settle(page)
            _assert_tabs_kept(page, english=current == "English")
            # Move to the other language for the next reversal.
            _click(page, "language", other)
            current = other


def _assert_tabs_kept(page: Any, *, english: bool) -> None:
    """Check the Compare, Augment and Select tabs after a language change."""
    assert ("lang=en" if english else "lang=ja") in page.url
    assert _checked(page, "language") == ("English" if english else "日本語")
    stale = "Inputs changed" if english else "入力が変更されました"

    _open_tab(page, "Compare methods" if english else "手法の比較")
    assert _heading(page).startswith(
        "16 points, 5 method(s)" if english else "16 点、5 手法"
    )
    assert stale not in _panel_text(page)
    focus = page.locator(_key("compare:focus"))
    shown = focus.inner_text() + " ".join(
        focus.locator("input").evaluate_all("(inputs) => inputs.map(i => i.value)")
    )
    assert ("Coverage" if english else "被覆") in shown
    assert _download_labels(page)[:3] == (
        ["Metrics (CSV)", "Summary (CSV)", "All (ZIP)"]
        if english
        else ["品質指標（CSV）", "サマリー（CSV）", "すべて（ZIP）"]
    )

    _open_tab(page, "Augment" if english else "追加配置")
    assert _heading(page) == (
        "19 points: 3 existing + 16 new (gfp)"
        if english
        else "19 点: 既存点 3 + 新しい点 16（gfp）"
    )
    assert stale not in _panel_text(page)
    assert page.locator(_key("augment:upload")).get_by_text("existing.csv").count()
    assert _download_labels(page) == (
        [
            "Download design (JSON)",
            "Download all points (CSV)",
            "Download new points (CSV)",
        ]
        if english
        else [
            "計画をダウンロード（JSON）",
            "すべての点をダウンロード（CSV）",
            "新しい点をダウンロード（CSV）",
        ]
    )

    _open_tab(page, "Select" if english else "選択")
    assert stale not in _panel_text(page)
    constraints = page.locator(f"{_key('select:constraints')} textarea")
    assert constraints.input_value() == "width + height <= 160"
    criterion = page.locator(f"{_key('select:criterion')} input")
    assert criterion.input_value() == "maxpro"
    assert _heading(page).startswith(
        "16 of 160 generated candidates selected"
        if english
        else "生成した候補点 160 個から 16 点を選択"
    )
    assert _download_labels(page)[0] == (
        "Download selected points (CSV)"
        if english
        else "選択した点をダウンロード（CSV）"
    )


def _download_labels(page: Any) -> list[str]:
    panel = page.get_by_role("tabpanel").filter(visible=True)
    buttons = panel.get_by_test_id("stDownloadButton")
    return [str(text).strip() for text in buttons.all_inner_texts()]
