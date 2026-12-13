"""Hatchling build hook that bundles the rendered HTML manual in wheels.

For every non-editable wheel build, the Sphinx sources in ``docs/`` are
rendered with warnings as errors into a temporary directory, which the wheel
includes as ``optiseed/_docs``. ``optiseed-gui`` serves that directory (see
``optiseed.gui.launcher``). Editable installs skip the hook and use the source
checkout's ``docs/_build/html`` instead.

The build runs on a copy of ``docs/``, ``src/`` and ``pyproject.toml`` so that
Sphinx's autosummary output never lands in the project directory. The build
dependencies are declared under
``[tool.hatch.build.targets.wheel.hooks.custom]`` in ``pyproject.toml``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

BUNDLED_DOCS_PATH = "optiseed/_docs"
"""Path of the rendered manual inside the wheel."""


class CustomBuildHook(BuildHookInterface):  # type: ignore[type-arg]
    """Render the Sphinx manual and include it in the wheel."""

    _temporary_directories: tuple[TemporaryDirectory[str], ...] = ()

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        """Build the manual before Hatchling collects the wheel's files."""
        if version == "editable":
            return
        project_root = Path(self.root)
        source = TemporaryDirectory(prefix="optiseed-docs-source-")
        output = TemporaryDirectory(prefix="optiseed-docs-html-")
        try:
            source_root = Path(source.name)
            ignore = shutil.ignore_patterns(
                "_build", "_autosummary", "__pycache__", "*.mo"
            )
            shutil.copytree(project_root / "docs", source_root / "docs", ignore=ignore)
            shutil.copytree(project_root / "src", source_root / "src", ignore=ignore)
            shutil.copy2(
                project_root / "pyproject.toml", source_root / "pyproject.toml"
            )

            environment = dict(os.environ)
            python_path = [str(source_root / "src")]
            if existing := environment.get("PYTHONPATH"):
                python_path.append(existing)
            environment["PYTHONPATH"] = os.pathsep.join(python_path)
            for language, output_dir, doctree_name in (
                ("en", Path(output.name), "doctrees-en"),
                ("ja", Path(output.name) / "ja", "doctrees-ja"),
            ):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "sphinx",
                        "-W",
                        "--keep-going",
                        "-q",
                        "-b",
                        "html",
                        "-D",
                        f"language={language}",
                        # Doctrees outside the output keep them out of the wheel.
                        "-d",
                        str(source_root / doctree_name),
                        str(source_root / "docs"),
                        str(output_dir),
                    ],
                    cwd=source_root,
                    env=environment,
                    check=True,
                )
        except BaseException:
            output.cleanup()
            source.cleanup()
            raise

        self._temporary_directories = (source, output)
        build_data["force_include"][output.name] = BUNDLED_DOCS_PATH

    def finalize(
        self, version: str, build_data: dict[str, Any], artifact_path: str
    ) -> None:
        """Remove the temporary directories after the wheel is built."""
        for directory in self._temporary_directories:
            directory.cleanup()
        self._temporary_directories = ()
