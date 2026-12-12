"""Sphinx configuration for optiseed."""

import tomllib
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path


def _project_version() -> str:
    try:
        return package_version("optiseed")
    except PackageNotFoundError:
        pyproject = Path(__file__).parents[1] / "pyproject.toml"
        with pyproject.open("rb") as stream:
            project = tomllib.load(stream)["project"]
        return str(project["version"])


project = "optiseed"
copyright = "2026, optiseed contributors"
release = _project_version()
version = release

extensions = [
    "numpydoc",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.mathjax",
]
autosummary_generate = True
numpydoc_show_class_members = False
nitpicky = True

html_theme = "pydata_sphinx_theme"
html_title = f"optiseed {release}"
html_theme_options = {
    "github_url": "https://github.com/pandorobo11/optiseed",
}

exclude_patterns = ["_build"]
