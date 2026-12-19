"""Linear programs solved on one thread that lives as long as the process."""

from __future__ import annotations

import os
import sys
import threading
from concurrent.futures import Future
from queue import SimpleQueue
from typing import Any

from scipy import optimize

type _Task = tuple[Future[Any], tuple[Any, ...], dict[str, Any]]

_lock = threading.Lock()
_tasks: SimpleQueue[_Task] | None = None


def linprog(*args: Any, **kwargs: Any) -> Any:
    """Call :func:`scipy.optimize.linprog` on the solver thread.

    HiGHS starts a pool of native threads for every thread that calls it and
    stops the pool when the caller ends. On Windows, that shutdown sometimes
    crashes the process, and the GUI runs each interaction on a new thread.
    """
    global _tasks
    with _lock:
        tasks = _tasks
        if tasks is None:
            tasks = SimpleQueue()
            # A daemon is not joined, so its pool is not stopped at exit either.
            threading.Thread(
                target=_serve, args=(tasks,), name="optiseed-linprog", daemon=True
            ).start()
            _tasks = tasks  # Only once a thread serves it.
    future: Future[Any] = Future()
    tasks.put((future, args, kwargs))
    return future.result()


def _serve(tasks: SimpleQueue[_Task]) -> None:
    while True:
        future, args, kwargs = tasks.get()
        try:
            future.set_result(optimize.linprog(*args, **kwargs))
        except BaseException as exc:
            future.set_exception(exc)


def _reset() -> None:
    """Forget the solver thread, which does not exist in a forked child."""
    global _lock, _tasks
    _lock = threading.Lock()
    _tasks = None


if sys.platform != "win32":
    os.register_at_fork(after_in_child=_reset)
