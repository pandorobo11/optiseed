"""Shared pytest configuration."""

import functools
import importlib.util
from collections.abc import Iterator

import pytest

from optiseed.gui import APP_PATH
from optiseed.gui.i18n import LANGUAGE_ENV


@pytest.fixture(autouse=True)
def _no_gui_language(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test without a GUI language chosen by the environment."""
    monkeypatch.delenv(LANGUAGE_ENV, raising=False)


@pytest.fixture(scope="session", autouse=True)
def _reuse_streamlit_startup_work() -> Iterator[None]:
    """Compile the page and scan installed packages once per test process.

    ``AppTest`` compiles the whole page again on every run and scans every
    installed package for components in every new app, which used to take most
    of the GUI tests' time. A Streamlit server does each of them once.

    A test that edits the page or changes how Streamlit compiles it would not
    see its change here; it must run in its own process.
    """
    if importlib.util.find_spec("streamlit") is None:
        yield
        return
    # Not guarded: if a Streamlit upgrade moves these, the tests must say so
    # rather than become slow again.
    from streamlit.components.v2 import manifest_scanner
    from streamlit.runtime.scriptrunner.script_cache import ScriptCache

    page = str(APP_PATH)
    compile_script = ScriptCache.get_bytecode
    compile_page = functools.cache(lambda: compile_script(ScriptCache(), page))

    def get_bytecode(self: ScriptCache, script_path: str) -> object:
        if script_path == page:
            return compile_page()
        return compile_script(self, script_path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ScriptCache, "get_bytecode", get_bytecode)
        patch.setattr(
            manifest_scanner,
            "scan_component_manifests",
            functools.cache(manifest_scanner.scan_component_manifests),
        )
        yield
