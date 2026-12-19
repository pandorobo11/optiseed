"""The thread that runs the linear programs."""

import subprocess
import sys
import threading
from typing import Any

import numpy as np
import pytest
from scipy import optimize

from optiseed import api
from optiseed.strategies import _linprog

SPACE = api.Space(np.array([[0, 1]] * 2))


def test_short_lived_threads_share_one_solver_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solvers: set[threading.Thread] = set()
    scipy_linprog = optimize.linprog

    def record(*args: Any, **kwargs: Any) -> Any:
        solvers.add(threading.current_thread())
        return scipy_linprog(*args, **kwargs)

    monkeypatch.setattr(optimize, "linprog", record)
    texts = ("x0+x1<=0.5", "x0+x1==1")  # The box and the hit-and-run center.
    expected = []
    for text in texts:
        solvers.clear()
        expected.append(api.feasible_candidates(SPACE, text, 16, seed=0).points)
        assert len(solvers) == 1, text
    pools: dict[int, list[Any]] = {}

    def generate(key: int) -> None:
        pools[key] = [
            api.feasible_candidates(SPACE, t, 16, seed=0).points for t in texts
        ]

    threads = [threading.Thread(target=generate, args=(k,)) for k in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(solvers) == 1
    solver = solvers.pop()
    assert solver.is_alive()
    assert solver.daemon
    assert solver not in (threading.main_thread(), *threads)
    assert len(pools) == 8
    for pool in pools.values():
        for points, reference in zip(pool, expected, strict=True):
            np.testing.assert_array_equal(points, reference)


def test_solver_errors_reach_the_caller() -> None:
    with pytest.raises(ValueError, match="Invalid input"):
        _linprog.linprog([1.0], A_ub=[[1.0, 2.0]], b_ub=[1.0])
    assert _linprog.linprog([1.0], bounds=(0, 1), method="highs").success


def test_failed_thread_start_can_be_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(thread: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(_linprog, "_tasks", None)
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", fail)
        with pytest.raises(RuntimeError, match="can't start"):
            _linprog.linprog([1.0], bounds=(0, 1), method="highs")
    assert _linprog._tasks is None
    assert _linprog.linprog([1.0], bounds=(0, 1), method="highs").success


@pytest.mark.skipif(sys.platform == "win32", reason="fork is unavailable")
def test_forked_children_solve() -> None:
    # A fresh interpreter: forking the test process itself is not safe.
    code = """
import os, warnings
warnings.simplefilter("ignore", DeprecationWarning)
from optiseed.strategies._linprog import linprog
solve = lambda: linprog([1.0], bounds=(0, 1), method="highs").success
assert solve()
pid = os.fork()
if pid == 0:
    os._exit(0 if solve() else 1)
assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
assert solve()
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
