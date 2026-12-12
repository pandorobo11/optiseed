"""Capture the GUI screenshots of the manual and the README.

This is a development tool, not part of the package. It starts the optiseed
GUI headless on a free local port, drives it with Playwright using fixed
inputs, and writes one optimized PNG per screen to ``docs/_static/gui/``.
Recapture after every visible change of the GUI.

Run it from the repository root (Playwright and Pillow are not project
dependencies; ``uv run --with`` provides them for this run only)::

    uv sync --all-groups --all-extras --locked
    uv run sphinx-build -W -b html docs docs/_build/html
    uv run --with playwright playwright install chromium
    uv run --with playwright --with pillow python devdocs/capture_gui_screenshots.py

The manual must be built first: the GUI then shows its documentation links,
and the ``documentation.png`` screen shows the manual. The fixed inputs are a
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

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "_static" / "gui"
DOCS_INDEX = ROOT / "docs" / "_build" / "html" / "index.html"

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


def feasible_candidates() -> np.ndarray:
    """Return 400 fixed candidates of a constrained region.

    The candidates are uniform points of the space that satisfy
    ``temperature + 10 * pressure <= 100``, rounded to one decimal.
    """
    rng = np.random.default_rng(0)
    lower, upper = SPACE.bounds[:, 0], SPACE.bounds[:, 1]
    points = lower + (upper - lower) * rng.random((4000, SPACE.n_dim))
    feasible = points[points[:, 0] + 10.0 * points[:, 1] <= 100.0]
    return np.round(feasible[:400], 1)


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


def capture(page: Page, url: str, data: Path) -> None:
    page.goto(url)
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
    side.get_by_text("Fill or load the table").click()
    upload(side, "Load space or design JSON", data / "space.json")
    settle(page)
    collapse(side, "Fill or load the table")
    fill(side, "Number of points", "30")
    fill(side, "Seed", SEED)
    settle(page)

    # Generate: MaxPro with 30 points.
    panel = open_tab(page, "Generate")
    choose(page, panel, "Method", "maxpro")
    settle(page)
    press(page, panel, "Generate")
    collapse(panel, "Config")
    save(page, "generate.png", panel.get_by_test_id("stVegaLiteChart").first)

    # Compare methods: every method, same inputs.
    panel = open_tab(page, "Compare methods")
    press(page, panel, "Compare")
    save(
        page,
        "compare.png",
        panel.get_by_test_id("stVegaLiteChart").first,
        main_only=True,
    )

    # Augment: 14 new MaxPro points around 6 existing ones.
    panel = open_tab(page, "Augment")
    upload(panel, "Load points CSV or design JSON", data / "existing.csv")
    settle(page)
    fill(panel, "Number of new points", "14")
    choose(page, panel, "Method", "maxpro")
    settle(page)
    press(page, panel, "Augment")
    collapse(panel, "Config")
    save(
        page,
        "augment.png",
        panel.get_by_test_id("stVegaLiteChart").first,
        main_only=True,
    )

    # Select: 15 points from 400 candidates of a constrained region.
    panel = open_tab(page, "Select")
    upload(panel, "Load candidates CSV or design JSON", data / "candidates.csv")
    settle(page)
    fill(panel, "Number of points to select", "15")
    press(page, panel, "Select")
    save(
        page,
        "select.png",
        panel.get_by_test_id("stVegaLiteChart").first,
        main_only=True,
    )

    # Documentation: the manual inside the GUI.
    side.get_by_text("Show documentation", exact=True).click()
    settle(page)
    frame = page.frame_locator("iframe").first
    frame.locator("h1").first.wait_for(timeout=30_000)
    page.wait_for_timeout(1000)
    save(page, "documentation.png", 900.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()
    if not DOCS_INDEX.is_file():
        raise SystemExit(
            "build the manual first: "
            "uv run sphinx-build -W -b html docs docs/_build/html"
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="optiseed-screens-") as directory:
        data = Path(directory)
        (data / "space.json").write_text(
            json.dumps({"bounds": SPACE.bounds.tolist(), "names": list(SPACE.names)})
        )
        optiseed.save_points(EXISTING, data / "existing.csv", space=SPACE)
        optiseed.save_points(
            feasible_candidates(), data / "candidates.csv", space=SPACE
        )
        with running_app() as url, sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(
                    viewport={"width": WIDTH, "height": HEIGHT},
                    device_scale_factor=SCALE,
                    color_scheme="light",
                    locale="en-US",
                    timezone_id="UTC",
                )
                capture(page, url, data)
            finally:
                browser.close()


if __name__ == "__main__":
    main()
