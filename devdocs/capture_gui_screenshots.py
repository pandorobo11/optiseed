"""Capture the GUI screenshots of the manual and the README.

This is a development tool, not part of the package. It starts the optiseed
GUI headless on a free local port, drives it with Playwright using fixed
inputs, and writes one optimized PNG per screen and language to
``docs/_static/gui/``: ``<screen>.png`` in English and ``<screen>.ja.png`` in
Japanese (the Japanese manual picks the latter through Sphinx's
``figure_language_filename``). Recapture after every visible change of the
GUI.

Run it from the repository root (Playwright and Pillow are not project
dependencies; ``uv run --with`` provides them for this run only)::

    uv sync --all-groups --all-extras --locked
    scripts/build-docs.sh
    uv run --with playwright playwright install chromium
    uv run --with playwright --with pillow python devdocs/capture_gui_screenshots.py

The manual must be built first: the GUI then shows its documentation links
instead of the build hint. ``--language en`` or ``--language ja`` captures
one language only. The fixed inputs are a
three-dimensional space (``temperature`` 20-80, ``pressure`` 1-5, ``time``
10-60), seed 42, the light theme and a 1600-pixel-wide window at device
scale factor 2. The script stops with an error when the page shows an
exception or an error message.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import Locator, Page, sync_playwright

import optiseed
from optiseed.gui import i18n

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "_static" / "gui"
DOCS_INDEXES = (
    ROOT / "docs" / "_build" / "html" / "index.html",
    ROOT / "docs" / "_build" / "html" / "ja" / "index.html",
)
# Browser locale per language; the ?lang= query parameter sets the page's
# language, and the locale keeps number formatting consistent with it.
LOCALES: dict[str, str] = {"en": "en-US", "ja": "ja-JP"}

WIDTH = 1600
SIDEBAR_WIDTH = 380
# Tall enough that every screen fits without scrolling; images are clipped.
HEIGHT = 3200
SCALE = 2
SEED = "42"

SPACE = optiseed.Space(
    np.array([[20.0, 80.0], [1.0, 5.0], [10.0, 60.0]]),
    ("temperature", "pressure", "time"),
)
# Earlier experiments, all at low temperature and pressure.
EXISTING = np.array(
    [
        [30.0, 1.5, 20.0],
        [35.0, 2.0, 45.0],
        [40.0, 1.2, 15.0],
        [28.0, 2.5, 30.0],
        [45.0, 2.2, 55.0],
        [38.0, 3.0, 25.0],
    ]
)


# Constrained region of the Select screen.
CONSTRAINT = "temperature + 10 * pressure <= 100"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def running_app() -> Iterator[str]:
    """Start ``optiseed-gui`` headless and yield its URL."""
    port = free_port()
    command = [
        sys.executable,
        "-c",
        "from optiseed.gui import main; main()",
        "--server.headless=true",
        f"--server.port={port}",
        "--server.address=127.0.0.1",
        "--browser.gatherUsageStats=false",
        "--theme.base=light",
        "--client.toolbarMode=minimal",
    ]
    environment = dict(os.environ)
    for variable in ("OPTISEED_DOCS_DIR", "OPTISEED_DOCS_URL"):
        environment.pop(variable, None)
    process = subprocess.Popen(command, cwd=ROOT, env=environment)
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 60
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"the GUI exited with status {process.returncode}")
            try:
                with urllib.request.urlopen(f"{url}/_stcore/health", timeout=2):
                    break
            except OSError:
                if time.monotonic() > deadline:
                    raise RuntimeError("the GUI did not start within 60 s") from None
                time.sleep(0.5)
        yield url
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def settle(page: Page) -> None:
    """Wait until the script run has finished and every chart is drawn."""
    page.wait_for_timeout(400)
    page.wait_for_selector(
        '[data-test-script-state="notRunning"]', state="attached", timeout=300_000
    )
    page.wait_for_function(
        "() => !document.querySelector('[data-stale=\"true\"]')", timeout=60_000
    )
    page.wait_for_function(
        """() => [...document.querySelectorAll('[data-testid="stVegaLiteChart"]')]
            .filter((chart) => chart.getClientRects().length > 0)
            .every((chart) => {
                const marks = chart.querySelector('canvas, svg.marks');
                return marks && marks.getBoundingClientRect().height > 50;
            })""",
        timeout=60_000,
    )
    page.wait_for_timeout(800)
    problems = page.locator(
        '[data-testid="stException"], [data-testid="stAlertContentError"]'
    )
    if problems.count():
        raise RuntimeError(f"the page shows an error: {problems.first.inner_text()}")


def sidebar(page: Page) -> Locator:
    return page.get_by_test_id("stSidebar")


def upload(scope: Locator, label: str, path: Path) -> None:
    uploader = scope.get_by_test_id("stFileUploader").filter(has_text=label)
    uploader.locator('input[type="file"]').set_input_files(str(path))


def fill(scope: Locator, label: str, value: str) -> None:
    field = scope.get_by_label(label, exact=True)
    field.fill(value)
    field.press("Enter")


def fill_area(scope: Locator, label: str, value: str) -> None:
    """Fill a text area and apply it (Enter would add a line)."""
    field = scope.get_by_label(label, exact=True)
    field.fill(value)
    field.press("Control+Enter")


def choose(page: Page, scope: Locator, label: str, option: str) -> None:
    scope.get_by_test_id("stSelectbox").filter(has_text=label).click()
    page.get_by_role("option", name=option, exact=True).click()


def press(page: Page, scope: Locator, name: str) -> None:
    """Press a run button and wait for its result: downloads and a chart."""
    scope.get_by_role("button", name=name, exact=True).click()
    # Leave no hover or focus highlight on the button in the screenshot.
    page.mouse.move(WIDTH - 1, 1)
    page.evaluate("() => document.activeElement && document.activeElement.blur()")
    # Every run button shows downloads and at least one chart; waiting for
    # them guards against measuring the page before a delayed rerun.
    scope.get_by_test_id("stDownloadButton").first.wait_for(
        state="visible", timeout=300_000
    )
    scope.get_by_test_id("stVegaLiteChart").first.wait_for(
        state="visible", timeout=300_000
    )
    settle(page)


def open_tab(page: Page, name: str) -> Locator:
    page.get_by_role("tab", name=name, exact=True).click()
    settle(page)
    return page.get_by_role("tabpanel", name=name)


def collapse(scope: Locator, summary: str) -> None:
    details = scope.locator("details").filter(
        has=scope.page.locator("summary", has_text=summary)
    )
    if details.first.get_attribute("open") is not None:
        details.first.locator("summary").click()
        scope.page.wait_for_timeout(500)


def bottom(locator: Locator, margin: int = 16) -> float:
    box = locator.bounding_box()
    if box is None:
        raise RuntimeError("element to clip to is not visible")
    return box["y"] + box["height"] + margin


def save(
    page: Page, name: str, until: Locator | float, *, main_only: bool = False
) -> None:
    """Save the page down to ``until`` as an optimized PNG.

    ``until`` is an element whose bottom ends the image, or a height in CSS
    pixels. With ``main_only``, the image holds the main column without the
    sidebar.
    """
    path = OUTPUT / name
    raw = path.with_suffix(".raw.png")
    # Away from the sidebar, whose collapse arrow shows on hover.
    page.mouse.move(WIDTH - 1, 1)
    # Let expander animations finish before measuring.
    page.wait_for_timeout(1000)
    height = until if isinstance(until, float | int) else bottom(until)
    left, top, right = 0.0, 0.0, float(WIDTH)
    if main_only:
        box = page.get_by_test_id("stMainBlockContainer").bounding_box()
        tabs = page.get_by_role("tablist").bounding_box()
        if box is None or tabs is None:
            raise RuntimeError("the main column is not visible")
        # Wide charts may extend past the column.
        right_edges = page.evaluate(
            """() => [...document.querySelectorAll('[data-testid="stVegaLiteChart"]')]
                .filter((chart) => chart.getClientRects().length > 0)
                .map((chart) => chart.getBoundingClientRect().right)"""
        )
        left = box["x"] - 16
        right = min(max([box["x"] + box["width"], *right_edges]) + 16, WIDTH)
        top = tabs["y"] - 16
    page.screenshot(
        path=str(raw),
        clip={
            "x": left,
            "y": top,
            "width": right - left,
            "height": min(height, HEIGHT) - top,
        },
    )
    with Image.open(raw) as image:
        quantized = image.convert("RGB").quantize(
            colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
        )
        quantized.save(path, optimize=True)
    raw.unlink()
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KiB)")


def capture(page: Page, url: str, data: Path, language: i18n.Language) -> None:
    def t(key: str) -> str:
        return i18n.translate(language, key)

    suffix = "" if language == "en" else f".{language}"
    page.goto(f"{url}/?{i18n.LANGUAGE_QUERY_PARAMETER}={language}")
    settle(page)
    # A wider sidebar shows the whole bounds table.
    page.add_style_tag(
        content=(
            '[data-testid="stSidebar"] {'
            f" width: {SIDEBAR_WIDTH}px !important;"
            f" min-width: {SIDEBAR_WIDTH}px !important; }}"
        )
    )
    page.wait_for_timeout(500)

    side = sidebar(page)
    side.get_by_text(t("sidebar.bounds.fill")).click()
    upload(side, t("sidebar.bounds.upload"), data / "space.json")
    settle(page)
    collapse(side, t("sidebar.bounds.fill"))
    fill(side, t("sidebar.n_samples"), "30")
    fill(side, t("sidebar.seed"), SEED)
    settle(page)

    # Generate: MaxPro with 30 points.
    panel = open_tab(page, t("tab.generate"))
    choose(page, panel, t("common.method"), "maxpro")
    settle(page)
    press(page, panel, t("generate.button"))
    collapse(panel, t("common.config"))
    save(page, f"generate{suffix}.png", panel.get_by_test_id("stVegaLiteChart").first)

    # Compare methods: every method, same inputs.
    panel = open_tab(page, t("tab.compare"))
    press(page, panel, t("compare.button"))
    save(
        page,
        f"compare{suffix}.png",
        panel.get_by_test_id("stVegaLiteChart").first,
        main_only=True,
    )

    # Augment: 14 new MaxPro points around 6 existing ones.
    panel = open_tab(page, t("tab.augment"))
    upload(panel, t("points.upload"), data / "existing.csv")
    settle(page)
    fill(panel, t("augment.n_new"), "14")
    choose(page, panel, t("common.method"), "maxpro")
    settle(page)
    press(page, panel, t("augment.button"))
    collapse(panel, t("common.config"))
    save(
        page,
        f"augment{suffix}.png",
        panel.get_by_test_id("stVegaLiteChart").first,
        main_only=True,
    )

    # Select: 15 points from 150 candidates generated in a constrained region
    # (Generate in the space is the default source; the seed is the sidebar's).
    panel = open_tab(page, t("tab.select"))
    fill_area(panel, t("select.constraints"), CONSTRAINT)
    settle(page)
    fill(panel, t("select.n"), "15")
    settle(page)
    press(page, panel, t("select.button"))
    save(
        page,
        f"select{suffix}.png",
        panel.get_by_test_id("stVegaLiteChart").first,
        main_only=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--language",
        choices=i18n.LANGUAGES,
        action="append",
        help="language to capture (repeatable; default: every language)",
    )
    arguments = parser.parse_args()
    languages: tuple[i18n.Language, ...] = tuple(
        arguments.language or i18n.LANGUAGES
    )
    if not all(index.is_file() for index in DOCS_INDEXES):
        raise SystemExit("build the manual first: scripts/build-docs.sh")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="optiseed-screens-") as directory:
        data = Path(directory)
        (data / "space.json").write_text(
            json.dumps({"bounds": SPACE.bounds.tolist(), "names": list(SPACE.names)})
        )
        optiseed.save_points(EXISTING, data / "existing.csv", space=SPACE)
        with running_app() as url, sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                for language in languages:
                    # A fresh context per language: no session state carries
                    # over between captures.
                    context = browser.new_context(
                        viewport={"width": WIDTH, "height": HEIGHT},
                        device_scale_factor=SCALE,
                        color_scheme="light",
                        locale=LOCALES[language],
                        timezone_id="UTC",
                    )
                    try:
                        capture(context.new_page(), url, data, language)
                    finally:
                        context.close()
            finally:
                browser.close()


if __name__ == "__main__":
    main()
