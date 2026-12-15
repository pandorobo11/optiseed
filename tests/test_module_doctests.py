"""Run source docstrings in their defining module's namespace."""

import doctest
from importlib import import_module
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src"
MODULES = [
    ".".join(path.relative_to(SOURCE).with_suffix("").parts).removesuffix(".__init__")
    for path in sorted((SOURCE / "optiseed").rglob("*.py"))
    # Importing the Streamlit entry point runs the page. AppTest drives it separately.
    if path != SOURCE / "optiseed/gui/app.py"
]


@pytest.mark.parametrize("module_name", MODULES)
def test_module_doctests(module_name: str) -> None:
    result = doctest.testmod(import_module(module_name))
    assert result.failed == 0
    if module_name in {
        "optiseed.gui.charts",
        "optiseed.gui.comparison",
        "optiseed.gui.runtime",
    }:
        assert result.attempted > 0
