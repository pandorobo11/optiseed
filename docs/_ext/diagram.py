"""Sphinx extension providing the ``.. diagram::`` directive.

Includes an inline HTML diagram from ``_diagrams/<language>/<name>.html``
relative to the current document when it exists, falling back to
``_diagrams/<name>.html``. Records the included file with
:meth:`sphinx.environment.BuildEnvironment.note_dependency` so incremental
builds rebuild pages when diagram files change, and records which file was
chosen for each diagram so that adding or removing a localized override marks
the page outdated in the next incremental build (see :func:`get_outdated`).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, ClassVar

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.environment import BuildEnvironment
from sphinx.util.docutils import SphinxDirective

ENV_ATTRIBUTE = "optiseed_diagrams"
"""Environment attribute mapping docnames to their resolved diagrams.

Each value is a set of ``(doc_dir, name, chosen)`` string triples.
"""

DiagramRecord = tuple[str, str, str]


def _records(env: BuildEnvironment) -> dict[str, set[DiagramRecord]]:
    records: dict[str, set[DiagramRecord]] | None = getattr(env, ENV_ATTRIBUTE, None)
    if records is None:
        records = {}
        setattr(env, ENV_ATTRIBUTE, records)
    return records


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
        _records(self.env).setdefault(self.env.docname, set()).add(
            (str(doc_dir), name, str(chosen))
        )
        html = chosen.read_text(encoding="utf-8")
        return [nodes.raw("", html, format="html")]


def get_outdated(
    app: Sphinx,
    env: BuildEnvironment,
    added: set[str],
    changed: set[str],
    removed: set[str],
) -> list[str]:
    """Return documents whose diagrams now resolve to a different file.

    A modified or deleted diagram file is already caught by the dependency
    recorded with ``note_dependency``. Adding a localized override is not,
    because the override did not exist when the page was read; this handler
    re-resolves every recorded diagram and reports pages whose choice changed.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        The Sphinx application (unused).
    env : sphinx.environment.BuildEnvironment
        Build environment holding the recorded diagrams.
    added, changed, removed : set of str
        Documents Sphinx already considers added, changed or removed.

    Returns
    -------
    list of str
        Additional documents to read again.
    """
    language = env.config.language
    skip = added | changed | removed
    outdated: list[str] = []
    for docname, records in sorted(_records(env).items()):
        if docname in skip:
            continue
        for doc_dir, name, chosen in records:
            current, _ = resolve_diagram_path(Path(doc_dir), name, language)
            if str(current) != chosen:
                outdated.append(docname)
                break
    return outdated


def purge_doc(app: Sphinx, env: BuildEnvironment, docname: str) -> None:
    """Forget the diagrams recorded for a document that is read again."""
    _records(env).pop(docname, None)


def merge_info(
    app: Sphinx,
    env: BuildEnvironment,
    docnames: Iterable[str],
    other: BuildEnvironment,
) -> None:
    """Merge diagram records collected by parallel reader processes."""
    records = _records(env)
    other_records = _records(other)
    for docname in docnames:
        if docname in other_records:
            records[docname] = other_records[docname]


def setup(app: Sphinx) -> dict[str, Any]:
    """Register the ``diagram`` directive and its environment handlers."""
    app.add_directive("diagram", DiagramDirective)
    app.connect("env-get-outdated", get_outdated)
    app.connect("env-purge-doc", purge_doc)
    app.connect("env-merge-info", merge_info)
    return {
        "version": "0.1",
        "env_version": 1,
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
