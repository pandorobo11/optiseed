"""Package-level smoke tests and clean-install checks of built distributions."""

import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from textwrap import dedent

import pytest

import optiseed
from optiseed import __version__

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIRECTORY_ENVIRONMENT_VARIABLE = "OPTISEED_TEST_ARTIFACT_DIRECTORY"


def test_package_imports() -> None:
    assert optiseed.__name__ == "optiseed"


def test_version_matches_pyproject() -> None:
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)["project"]
    assert __version__ == project["version"]


def test_console_scripts_are_declared() -> None:
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)["project"]
    assert project["scripts"] == {
        "optiseed-gui": "optiseed.gui:main",
    }


@pytest.fixture(scope="session")
def artifact_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return the externally built wheel and sdist directory, or build one."""
    configured = os.environ.get(ARTIFACT_DIRECTORY_ENVIRONMENT_VARIABLE)
    if configured is not None:
        directory = Path(configured)
        return directory if directory.is_absolute() else PROJECT_ROOT / directory

    directory = tmp_path_factory.mktemp("package-artifacts")
    _run(
        [sys.executable, "-m", "build", "--outdir", str(directory)],
        cwd=PROJECT_ROOT,
    )
    return directory


def _run(
    command: list[str],
    *,
    cwd: Path,
    environment: dict[str, str] | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a packaging command and retain actionable output on failure."""
    result = subprocess.run(
        command,
        cwd=cwd,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        pytest.fail(
            f"command failed with exit code {result.returncode}: {command!r}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    return result


def _clean_environment() -> dict[str, str]:
    environment = dict(os.environ)
    for name in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
        environment.pop(name, None)
    return environment


def _venv_python(venv: Path) -> Path:
    if sys.platform == "win32":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def _create_clean_venv(venv: Path, *, cwd: Path) -> Path:
    _run([sys.executable, "-m", "venv", "--without-pip", str(venv)], cwd=cwd)
    return _venv_python(venv)


def _uv() -> str:
    uv = shutil.which("uv")
    if uv is None:
        pytest.fail("uv executable is required for clean-install package tests")
    return uv


@pytest.fixture(scope="session")
def runtime_constraints(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Export locked versions as constraints without preinstalling dependencies."""
    path = tmp_path_factory.mktemp("package-constraints") / "runtime.txt"
    _run(
        [
            _uv(),
            "export",
            "--quiet",
            "--no-dev",
            "--all-extras",
            "--locked",
            "--no-emit-project",
            "--no-hashes",
            "--output-file",
            str(path),
        ],
        cwd=PROJECT_ROOT,
    )
    return path


def _install_artifact(
    artifact: str, python: Path, constraints: Path, *, cwd: Path
) -> None:
    _run(
        [
            _uv(),
            "pip",
            "install",
            "--python",
            str(python),
            "--constraint",
            str(constraints),
            artifact,
        ],
        cwd=cwd,
        environment=_clean_environment(),
    )


def _venv_script(python: Path, name: str) -> Path:
    suffix = ".exe" if sys.platform == "win32" else ""
    return python.parent / f"{name}{suffix}"


def _check_installed(python: Path, *, cwd: Path) -> None:
    installed_check = dedent(
        f"""
        from importlib.metadata import entry_points, version
        from pathlib import Path
        import sys

        import optiseed

        package_path = Path(optiseed.__file__).resolve()
        assert package_path.is_relative_to(Path(sys.prefix).resolve())
        assert optiseed.__version__ == {__version__!r}
        assert version("optiseed") == {__version__!r}
        assert (package_path.parent / "py.typed").is_file()
        assert "streamlit" not in sys.modules, "import optiseed imported streamlit"

        # The rendered manual is bundled for optiseed-gui (hatch_build.py),
        # and the GUI's lookup finds it.
        docs = package_path.parent / "_docs"
        for page in (
            "index.html",
            "methods/lhs.html",
            "gui.html",
            "api.html",
            "ja/index.html",
            "ja/methods/lhs.html",
            "ja/gui.html",
            "ja/api.html",
        ):
            assert (docs / page).is_file(), page
        assert not (docs / ".doctrees").exists()
        assert not (docs / "ja" / ".doctrees").exists()

        import re
        ja_index = (docs / "ja" / "index.html").read_text(encoding="utf-8")
        assert '<html lang="ja"' in ja_index
        assert "ユーザーガイド" in ja_index, "ja/index.html is not translated"
        switcher = re.compile(
            r'<a class="nav-link pst-navbar-icon" href="([^"]+)" '
            r'lang="(en|ja)" hreflang'
        )
        for page, target, target_lang in (
            ("index.html", "ja/index.html", "ja"),
            ("ja/index.html", "index.html", "en"),
            ("methods/gfp.html", "ja/methods/gfp.html", "ja"),
            ("ja/methods/gfp.html", "methods/gfp.html", "en"),
        ):
            html = (docs / page).read_text(encoding="utf-8")
            links = switcher.findall(html)
            assert links, f"{{page}}: no language switcher link"
            for href, lang in links:
                assert lang == target_lang, (page, href, lang)
                resolved = ((docs / page).parent / href).resolve()
                assert resolved == (docs / target).resolve(), (page, href)
                assert resolved.is_file(), (page, href)

        # The GUI screenshots are bundled per language: the Japanese manual
        # shows <name>.ja.png (figure_language_filename), the English one
        # <name>.png.
        image = re.compile(r'<img [^>]*src="([^"]+\\.png)"')
        for page, suffix in (("gui.html", ".png"), ("ja/gui.html", ".ja.png")):
            sources = image.findall((docs / page).read_text(encoding="utf-8"))
            for name in ("generate", "compare", "augment", "select"):
                matches = [
                    source for source in sources
                    if source.rsplit("/", 1)[-1] == name + suffix
                ]
                assert matches, (page, name + suffix, sources)
                assert ((docs / page).parent / matches[0]).is_file(), (
                    page, matches[0]
                )
        from optiseed.gui.launcher import find_documentation_directory
        assert find_documentation_directory(environ={{}}) == docs.resolve()

        scripts = {{
            entry.name: entry.value
            for entry in entry_points(group="console_scripts")
            if entry.dist is not None and entry.dist.name == "optiseed"
        }}
        assert scripts == {{
            "optiseed-gui": "optiseed.gui:main",
        }}, scripts
        """
    )
    _run(
        [str(python), "-c", installed_check],
        cwd=cwd,
        environment=_clean_environment(),
    )
    # The library works without the gui extra.
    methods = _run(
        [str(python), "-c", "import optiseed; print(*optiseed.list_methods())"],
        cwd=cwd,
        environment=_clean_environment(),
    )
    assert methods.stdout.split() == optiseed.list_methods()
    # There is no command line tool; the GUI console script is installed but
    # not launched here.
    assert not _venv_script(python, "optiseed").exists()
    assert _venv_script(python, "optiseed-gui").is_file()


@pytest.mark.package_artifact
def test_wheel_installs_into_clean_environment_without_extras(
    tmp_path: Path, artifact_directory: Path, runtime_constraints: Path
) -> None:
    wheels = sorted(artifact_directory.glob(f"optiseed-{__version__}-*.whl"))
    assert len(wheels) == 1

    outside_checkout = tmp_path / "outside"
    outside_checkout.mkdir()
    python = _create_clean_venv(tmp_path / "wheel-venv", cwd=outside_checkout)
    _install_artifact(str(wheels[0]), python, runtime_constraints, cwd=outside_checkout)
    _check_installed(python, cwd=outside_checkout)


@pytest.mark.package_artifact
@pytest.mark.package_sdist
def test_sdist_installs_into_clean_environment_without_extras(
    tmp_path: Path, artifact_directory: Path, runtime_constraints: Path
) -> None:
    sdists = sorted(artifact_directory.glob(f"optiseed-{__version__}.tar.gz"))
    assert len(sdists) == 1

    outside_checkout = tmp_path / "outside"
    outside_checkout.mkdir()
    python = _create_clean_venv(tmp_path / "sdist-venv", cwd=outside_checkout)
    _install_artifact(str(sdists[0]), python, runtime_constraints, cwd=outside_checkout)
    _check_installed(python, cwd=outside_checkout)
