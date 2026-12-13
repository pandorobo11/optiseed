"""Shared pytest configuration."""

import pytest

from optiseed.gui.i18n import LANGUAGE_ENV


@pytest.fixture(autouse=True)
def _no_gui_language(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test without a GUI language chosen by the environment."""
    monkeypatch.delenv(LANGUAGE_ENV, raising=False)
