"""Sphinx extension providing the ``.. diagram::`` directive.

Includes an inline HTML diagram from ``_diagrams/<language>/<name>.html``
relative to the current document when it exists, falling back to
``_diagrams/<name>.html``. Records the included file with
:meth:`sphinx.environment.BuildEnvironment.note_dependency` so incremental
builds rebuild pages when diagram files change.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective


def resolve_diagram_path(
    doc_dir: Path, name: str, language: str | None
) -> tuple[Path, Path]:
    """Return ``(chosen_path, fallback_path)`` for a diagram name.

    Parameters
    ----------
    doc_dir : pathlib.Path
        Directory containing the reStructuredText document.
    name : str
        Diagram stem (without ``.html``), for example ``"sobol"``.
    language : str or None
        Active Sphinx language code, or ``None`` for default.

    Returns
    -------
    tuple of (pathlib.Path, pathlib.Path)
        ``(chosen, fallback)`` where ``chosen`` is the localized diagram if it
        exists, otherwise ``fallback`` (``_diagrams/<name>.html``).
    """
    diagrams_dir = doc_dir / "_diagrams"
    fallback = diagrams_dir / f"{name}.html"
    if language:
        localized = diagrams_dir / language / f"{name}.html"
        if localized.is_file():
            return localized, fallback
    return fallback, fallback


class DiagramDirective(SphinxDirective):
    """Include a localized HTML diagram with English fallback."""

    required_arguments: ClassVar[int] = 1
    optional_arguments: ClassVar[int] = 0
    final_argument_whitespace: ClassVar[bool] = False
    has_content: ClassVar[bool] = False

    def run(self) -> list[nodes.Node]:
        """Resolve and inline the diagram HTML as a raw node."""
        name = self.arguments[0].strip()
        if not name or "/" in name or "\\" in name or ".." in name:
            error = self.state_machine.reporter.error(
                f"invalid diagram name {name!r}",
                line=self.lineno,
            )
            return [error]

        doc_dir = Path(self.env.doc2path(self.env.docname)).parent
        language = self.env.config.language
        chosen, fallback = resolve_diagram_path(doc_dir, name, language)
        if not chosen.is_file():
            error = self.state_machine.reporter.error(
                f"diagram {name!r} not found (expected {fallback})",
                line=self.lineno,
            )
            return [error]

        self.env.note_dependency(str(chosen))
        html = chosen.read_text(encoding="utf-8")
        return [nodes.raw("", html, format="html")]


def setup(app: Sphinx) -> dict[str, Any]:
    """Register the ``diagram`` directive with Sphinx."""
    app.add_directive("diagram", DiagramDirective)
    return {
        "version": "0.1",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
