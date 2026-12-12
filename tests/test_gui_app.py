"""End-to-end tests of the Streamlit page driven by ``AppTest``.

The points generated through the widgets must equal :func:`optiseed.api.sample`
with the same inputs exactly (``np.array_equal``).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

from optiseed import api
from optiseed.gui import APP_PATH

# Generous: the first run imports Streamlit and SciPy, and CI runners on
# Windows and macOS can be slow.
TIMEOUT = 120.0

BOUNDS_TEXT = "width, -5, 5\nheight, 100, 200\nangle, 0, 0.001"
SPACE = api.Space(
    np.array([[-5.0, 5.0], [100.0, 200.0], [0.0, 0.001]]),
    ("width", "height", "angle"),
)
N_SAMPLES = 6

# Widget values (by field) for every method; MaxPro is kept small for speed.
CONFIG_WIDGETS: dict[str, dict[str, Any]] = {
    "sobol": {"scramble": False},
    "lhs": {"optimization": "None", "scramble": True},
    "gfp": {"candidate_ratio": 3},
    "best-candidate": {"candidates_per_point": 4},
    "maxpro": {"swap_iterations": 30, "continuous": True, "max_iterations": 10},
}
CONFIGS: dict[str, api.Config] = {
    "sobol": api.SobolConfig(scramble=False),
    "lhs": api.LHSConfig(optimization=None, scramble=True),
    "gfp": api.GFPConfig(candidate_ratio=3),
    "best-candidate": api.BestCandidateConfig(candidates_per_point=4),
    "maxpro": api.MaxProConfig(swap_iterations=30, max_iterations=10),
}


def _app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    assert not app.exception
    return app


def _fill(
    app: AppTest,
    *,
    method: str,
    seed: str,
    bounds: str = BOUNDS_TEXT,
    n_samples: int = N_SAMPLES,
    config: dict[str, Any] | None = None,
) -> None:
    app.selectbox(key="method").set_value(method).run()
    app.number_input(key="n_samples").set_value(n_samples)
    app.text_area(key="bounds").input(bounds)
    app.text_input(key="seed").input(seed)
    for name, value in (config or {}).items():
        key = f"config:{method}:{name}"
        if isinstance(value, bool):
            app.checkbox(key=key).set_value(value)
        elif isinstance(value, int):
            app.number_input(key=key).set_value(value)
        else:
            app.selectbox(key=key).set_value(value)
    app.run()


def _generate(app: AppTest) -> api.Design:
    app.button(key="generate").click().run()
    assert not app.exception
    assert [error.value for error in app.error] == []
    design = app.session_state["design"]
    assert isinstance(design, api.Design)
    return design


@pytest.mark.parametrize("method", api.list_methods())
@pytest.mark.parametrize("seed", [0, 2**53 + 1, 2**63 - 1])
def test_generated_points_match_api(method: Any, seed: int) -> None:
    app = _app()
    _fill(app, method=method, seed=str(seed), config=CONFIG_WIDGETS[method])
    design = _generate(app)

    expected = api.sample(N_SAMPLES, SPACE, method, config=CONFIGS[method], seed=seed)
    assert np.array_equal(design.points, expected.points)
    assert design == expected
    assert any(str(seed) in element.value for element in app.markdown)


@pytest.mark.parametrize("method", ["sobol", "gfp", "best-candidate"])
def test_default_config_matches_api(method: Any) -> None:
    app = _app()
    _fill(app, method=method, seed="12345")
    design = _generate(app)

    expected = api.sample(N_SAMPLES, SPACE, method, seed=12345)
    assert np.array_equal(design.points, expected.points)
    assert design.config == api.make_config(method)


def test_blank_seed_records_reproducible_effective_seed() -> None:
    app = _app()
    _fill(app, method="lhs", seed="  ", n_samples=5)
    design = _generate(app)

    assert any(f"`{design.seed}`" in element.value for element in app.markdown)
    again = api.sample(5, design.space, "lhs", config=design.config, seed=design.seed)
    assert np.array_equal(design.points, again.points)


def test_unnamed_bounds_use_default_names() -> None:
    app = _app()
    _fill(app, method="sobol", seed="1", bounds="0, 1\n-5, 5", n_samples=4)
    design = _generate(app)
    assert design.space == api.Space(np.array([[0.0, 1.0], [-5.0, 5.0]]))


@pytest.mark.parametrize(
    ("seed", "bounds", "message"),
    [
        ("-1", BOUNDS_TEXT, "decimal integer"),
        (str(2**63), BOUNDS_TEXT, "below 2**63"),
        ("1.5", BOUNDS_TEXT, "decimal integer"),
        ("0", "1, 0", "lower < upper"),
        ("0", "a, 0, 1\n0, 1", "on every line or on none"),
        ("0", "", "at least one line"),
    ],
)
def test_invalid_input_shows_error(seed: str, bounds: str, message: str) -> None:
    app = _app()
    _fill(app, method="sobol", seed=seed, bounds=bounds)
    app.button(key="generate").click().run()

    assert not app.exception
    errors = [error.value for error in app.error]
    assert len(errors) == 1
    assert message in errors[0]
    assert "design" not in app.session_state


def test_page_shows_report_plot_and_downloads() -> None:
    app = _app()
    assert len(app.info) == 1  # prompt before the first design
    _fill(app, method="lhs", seed="3", n_samples=8)
    design = _generate(app)

    assert len(app.dataframe) == 2  # points and quality report
    assert len(app.get("download_button")) == 2
    assert len(app.info) == 0

    app.selectbox(key="plot_y").set_value("width").run()
    assert [info.value for info in app.info] == [
        "Choose two different dimensions to plot."
    ]
    # Changing other widgets keeps the last design on screen.
    assert app.session_state["design"] == design


def test_names_with_special_characters_plot_without_error() -> None:
    app = _app()
    bounds = "x:y, 0, 1\nlength [m], -5, 5"
    _fill(app, method="sobol", seed="0", bounds=bounds, n_samples=4)
    design = _generate(app)
    assert design.space.names == ("x:y", "length [m]")
    assert len(app.dataframe) == 2
    assert len(app.get("download_button")) == 2


def test_one_dimensional_design_has_no_plot_axes() -> None:
    app = _app()
    _fill(app, method="sobol", seed="0", bounds="0, 1", n_samples=4)
    _generate(app)
    keys = {element.key for element in app.selectbox}
    assert "plot_x" not in keys


def test_app_path_points_to_bundled_page() -> None:
    assert APP_PATH == Path(api.__file__).parent / "gui" / "app.py"
    assert APP_PATH.is_file()
