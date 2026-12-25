"""Layer dependency rules of the optiseed package (plan section 1).

Every module under ``src/optiseed`` is parsed with :mod:`ast`; each absolute
import and each relative import (resolved to an absolute name first) of an
``optiseed`` module must be allowed by :data:`ALLOWED_LAYERS`. No module may
import ``pandas``.
"""

import ast
import dataclasses
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "optiseed"
PACKAGE = "optiseed"

# Layer of the importing module -> layers it may import. Importing from one's
# own layer is listed explicitly where it is allowed.
ALLOWED_LAYERS: dict[str, frozenset[str]] = {
    "root": frozenset({"api"}),
    "core": frozenset({"core"}),
    "metrics": frozenset({"core", "metrics"}),
    "strategies": frozenset({"core", "metrics", "strategies"}),
    "io": frozenset({"core", "io"}),
    "api": frozenset({"core", "metrics", "strategies", "io"}),
    "gui": frozenset({"api", "gui"}),
}


def layer_of(module: str) -> str:
    """Return the layer of a fully qualified ``optiseed`` module name."""
    parts = module.split(".")
    if parts[0] != PACKAGE:
        raise ValueError(f"not an optiseed module: {module}")
    if len(parts) == 1:
        return "root"
    layer = parts[1]
    if layer not in ALLOWED_LAYERS or layer == "root":
        raise ValueError(f"module {module} is not in any layer of the table")
    return layer


def module_name(path: Path, root: Path = PACKAGE_ROOT) -> str:
    """Return the dotted module name of a source file under ``root``."""
    relative = path.relative_to(root).with_suffix("")
    parts = [PACKAGE, *relative.parts]
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def imported_modules(source: str, module: str, is_package: bool) -> list[str]:
    """Return every module name imported by ``source`` (relative ones resolved).

    For ``from X import name``, ``X`` is reported, because ``X.name`` belongs to
    the same layer as ``X``. The exception is the root package: for
    ``from optiseed import name`` (or ``from .. import name`` resolving to it),
    ``optiseed.name`` is reported, since ``name`` may be a layer such as
    ``api``.
    """
    package_parts = module.split(".") if is_package else module.split(".")[:-1]
    names: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                keep = len(package_parts) - (node.level - 1)
                if keep < 1:
                    raise ValueError(f"relative import beyond top level in {module}")
                base = ".".join(package_parts[:keep])
                target = f"{base}.{node.module}" if node.module else base
            else:
                target = node.module or ""
            if target == PACKAGE:
                names.extend(f"{target}.{alias.name}" for alias in node.names)
            else:
                names.append(target)
    return names


def violations(source: str, module: str, is_package: bool) -> list[str]:
    """Return human-readable rule violations of one module."""
    importer = layer_of(module)
    problems: list[str] = []
    for name in imported_modules(source, module, is_package):
        top = name.split(".")[0]
        if top == "pandas":
            problems.append(f"{module} imports {name} (pandas is not allowed)")
        if top != PACKAGE:
            continue
        if name.count(".") >= 1 and name.split(".")[1] not in ALLOWED_LAYERS:
            # ``from optiseed import __version__`` and similar root attributes.
            name = PACKAGE
        target = layer_of(name)
        if target not in ALLOWED_LAYERS[importer]:
            problems.append(f"{module} ({importer}) imports {name} ({target})")
    return problems


def _source_files() -> list[Path]:
    return sorted(PACKAGE_ROOT.rglob("*.py"))


def test_source_tree_is_found() -> None:
    names = {module_name(path) for path in _source_files()}
    assert {"optiseed", "optiseed.core.space", "optiseed.strategies.registry"} <= names


@pytest.mark.parametrize(
    "path", _source_files(), ids=lambda path: str(path.relative_to(PACKAGE_ROOT))
)
def test_module_follows_layer_rules(path: Path) -> None:
    module = module_name(path)
    source = path.read_text(encoding="utf-8")
    assert violations(source, module, path.name == "__init__.py") == []


# The checker itself is tested on synthetic sources so that a broken checker
# cannot silently pass the real tree.


@pytest.mark.parametrize(
    ("module", "is_package", "source", "expected"),
    [
        ("optiseed.core.space", False, "from . import validation", ["optiseed.core"]),
        (
            "optiseed.core.space",
            False,
            "from ..strategies import registry",
            ["optiseed.strategies"],
        ),
        ("optiseed.core", True, "from .space import Space", ["optiseed.core.space"]),
        ("optiseed.gui", True, "from .. import api", ["optiseed.api"]),
        ("optiseed.gui.app", False, "from .. import api", ["optiseed.api"]),
        ("optiseed.gui.state", False, "import optiseed.api as api", ["optiseed.api"]),
        (
            "optiseed.core.design",
            False,
            "from optiseed import __version__, api",
            ["optiseed.__version__", "optiseed.api"],
        ),
    ],
)
def test_relative_imports_are_resolved(
    module: str, is_package: bool, source: str, expected: list[str]
) -> None:
    assert imported_modules(source, module, is_package) == expected


def test_relative_import_beyond_top_level_is_rejected() -> None:
    with pytest.raises(ValueError, match="beyond top level"):
        imported_modules("from ... import x", "optiseed.core.space", False)


@pytest.mark.parametrize(
    ("module", "source"),
    [
        ("optiseed.core.design", "from optiseed.strategies import registry"),
        ("optiseed.core.design", "from ..strategies.registry import get_method"),
        ("optiseed.core.design", "from optiseed import __version__"),
        ("optiseed.core.design", "import optiseed.api"),
        ("optiseed.metrics.maxpro", "from optiseed.strategies import maxpro"),
        ("optiseed.strategies.lhs", "from optiseed.io import json_io"),
        ("optiseed.io.json_io", "from optiseed.metrics import distance"),
        ("optiseed.api", "import optiseed.gui"),
        ("optiseed.gui.state", "from optiseed.core.space import Space"),
        ("optiseed.gui.state", "from optiseed.strategies import registry"),
        ("optiseed.gui.app", "from optiseed.core import space"),
        ("optiseed.gui.app", "from ..metrics import distance"),
        ("optiseed", "from optiseed.core.space import Space"),
        ("optiseed.core.space", "import pandas as pd"),
        ("optiseed.gui.app", "from pandas import DataFrame"),
    ],
)
def test_forbidden_imports_are_reported(module: str, source: str) -> None:
    assert violations(source, module, is_package=False) != []


@pytest.mark.parametrize(
    ("module", "is_package", "source"),
    [
        ("optiseed.core.design", False, "from .space import Space\nimport numpy"),
        ("optiseed.strategies.maxpro", False, "from ..metrics.maxpro import x"),
        ("optiseed.api", False, "from optiseed.io import json_io"),
        ("optiseed.gui.state", False, "from optiseed import api"),
        ("optiseed.gui.state", False, "from optiseed.api import sample"),
        ("optiseed.gui.app", False, "from optiseed.gui.state import x\nimport os"),
        ("optiseed.gui", True, "from . import state"),
        ("optiseed", True, "from optiseed.api import sample"),
        ("optiseed", True, "from .api import sample"),
    ],
)
def test_allowed_imports_pass(module: str, is_package: bool, source: str) -> None:
    assert violations(source, module, is_package) == []


def test_unknown_layer_is_an_error() -> None:
    with pytest.raises(ValueError, match="not in any layer"):
        layer_of("optiseed.root")
    with pytest.raises(ValueError, match="not an optiseed module"):
        layer_of("numpy.linalg")


def test_public_data_classes_are_frozen() -> None:
    from optiseed import api

    classes = [
        value
        for name in api.__all__
        if isinstance(value := getattr(api, name), type)
        and dataclasses.is_dataclass(value)
    ]
    assert {api.Space, api.Design, api.QualityReport, api.MaxProConfig} <= set(classes)
    for cls in classes:
        assert getattr(cls, "__dataclass_params__").frozen, cls.__name__  # noqa: B009
