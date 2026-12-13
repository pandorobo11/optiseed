"""Regression pins: ``sample`` outputs for a fixed seed must not change.

The expected points were recorded before :func:`optiseed.augment` was added
and the MaxPro and greedy code was refactored to share it. A deliberate
change of a sampling algorithm must update these values and say so in the
pull request.

Comparisons use a tight tolerance rather than bit equality so that the pins
also hold on every operating system of the CI matrix (stage 2 of MaxPro runs
L-BFGS-B, whose last bits may depend on the platform).
"""

import numpy as np
import pytest

import optiseed

SEED = 20261212
SPACE = optiseed.Space(np.array([[0.0, 1.0], [-5.0, 5.0], [100.0, 200.0]]))

EXPECTED: dict[str, list[list[float]]] = {
    "sobol": [
        [0.34380133729428053, -0.22062896750867367, 193.73723892495036],
        [0.7067254455760121, 2.6313938666135073, 104.93975225836039],
        [0.937722641043365, -4.1373352613300085, 151.101232226938],
        [0.11288830358535051, 1.8387622106820345, 138.09094410389662],
        [0.1815578592941165, -2.869217311963439, 112.72101113572717],
        [0.7600438194349408, 0.6071856338530779, 176.46811231970787],
    ],
    "lhs": [
        [0.45300995446753384, 1.281793487612001, 194.451011985499],
        [0.14749862778399067, 4.069722904551577, 160.3219615601485],
        [0.977482690559667, 2.2964609147901784, 125.05520253877407],
        [0.807666778330444, -3.3575347849759325, 176.3015237334604],
        [0.5303889625809273, -0.4902802688740042, 149.3628212109579],
        [0.22409141228267018, -2.3997396557861617, 112.2408084086755],
    ],
    "gfp": [
        [0.8996481542976308, 2.1520805957280578, 151.66496526410654],
        [0.07004806232366267, -3.552591947113183, 118.47519394257098],
        [0.1980663489832135, 4.077654363139986, 187.2677562177966],
        [0.5461082815559635, -4.4156771499657035, 180.52053409022795],
        [0.053087210125600914, 2.2736429253067483, 104.56970765874729],
        [0.9676602093744071, -1.1215895130840483, 104.38181201096879],
    ],
    "best-candidate": [
        [0.32622856231054587, 1.3763508591678972, 143.95845225303074],
        [0.9375596420635405, 1.032698340575923, 184.33136467537565],
        [0.5461082815559635, -4.4156771499657035, 180.52053409022795],
        [0.9676602093744071, -1.1215895130840483, 104.38181201096879],
        [0.8133840127664066, 3.350712634488307, 136.6775707748775],
        [0.07985512141810835, -4.242566119607634, 137.71674009201112],
    ],
    "maxpro": [
        [0.1260670476564616, 5.0, 162.73612448295808],
        [0.5951047259179649, 3.3897808170393375, 100.0],
        [0.7885377893188031, -5.0, 176.37212062013353],
        [0.0, -3.632210631275461, 114.77185384430287],
        [0.35515704481306787, -1.0233899442302845, 200.0],
        [1.0, 0.6575613884899578, 137.62261683383136],
    ],
}

# Re-recorded with the swap cache. This seed retains the original permutations.
EXPECTED_MAXPRO_DISCRETE = [
    [0.22409141228267018, 4.069722904551577, 160.3219615601485],
    [0.5303889625809273, 2.2964609147901784, 112.2408084086755],
    [0.807666778330444, -3.3575347849759325, 176.3015237334604],
    [0.14749862778399067, -2.3997396557861617, 125.05520253877407],
    [0.45300995446753384, -0.4902802688740042, 194.451011985499],
    [0.977482690559667, 1.281793487612001, 149.3628212109579],
]


def test_every_method_is_pinned() -> None:
    assert list(EXPECTED) == optiseed.list_methods()


@pytest.mark.parametrize("method", list(EXPECTED))
def test_sample_matches_recorded_points(method: optiseed.Method) -> None:
    design = optiseed.sample(6, SPACE, method, seed=SEED)
    # Stage 2 of MaxPro is the only step whose result may vary in its last
    # bits between platforms.
    rtol = 1e-7 if method == "maxpro" else 1e-12
    np.testing.assert_allclose(design.points, EXPECTED[method], rtol=rtol, atol=1e-9)
    assert design.n_existing == 0


@pytest.mark.parametrize("cached", [True, False])
def test_maxpro_stage_one_matches_recorded_points(
    cached: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not cached:
        monkeypatch.setattr("optiseed.strategies.maxpro._CACHE_BYTES", 0)
    config = optiseed.MaxProConfig(continuous=False)
    design = optiseed.sample(6, SPACE, "maxpro", config=config, seed=SEED)
    np.testing.assert_allclose(
        design.points, EXPECTED_MAXPRO_DISCRETE, rtol=1e-12, atol=1e-12
    )
