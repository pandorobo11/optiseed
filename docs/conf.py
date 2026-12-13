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
# Parameter and return types are documented by numpydoc in each docstring;
# signature annotations (numpy.typing aliases and the like) would only add
# unresolvable cross-references.
autodoc_typehints = "none"
autodoc_member_order = "bysource"
nitpicky = True
# The build must work offline, so there is no intersphinx. References to
# NumPy, SciPy and the standard library in docstrings are therefore rendered
# as plain text instead of links.
nitpick_ignore_regex = [
    (r"py:.*", r"(numpy|scipy|json|os|argparse|csv|tempfile)(\..*)?"),
]

# Doctest blocks in autodoc'd docstrings run in the namespace of the public
# API, matching the module namespace used by ``pytest --doctest-modules``.
doctest_global_setup = """
import numpy as np
from optiseed.api import *
"""

html_theme = "pydata_sphinx_theme"
html_title = f"optiseed {release}"
# Styles of the conceptual diagrams in docs/methods/_diagrams. Only the css
# folder is a static path, so the GUI screenshots in _static/gui (included
# with ``figure``) are not copied into the build a second time.
html_static_path = ["_static/css"]
html_css_files = ["diagrams.css"]

exclude_patterns = ["_build"]
