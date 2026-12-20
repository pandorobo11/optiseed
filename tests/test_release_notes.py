"""Exercise release note extraction through the workflow's command line."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run(version: str, changelog: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, ROOT / "scripts/release-notes.py", version, changelog],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


@pytest.mark.parametrize(
    ("version", "date"),
    [
        ("0.5.0", "2026-12-20"),
        ("0.4.1", "2026-12-17"),
        ("0.4.0", "2026-12-16"),
        ("0.3.0", "2026-12-16"),
        ("0.2.0", "2026-12-15"),
        ("0.1.0", "2026-12-14"),
    ],
)
def test_published_notes(version: str, date: str) -> None:
    changelog = ROOT / "CHANGELOG.md"
    text = changelog.read_text(encoding="utf-8")
    section = text.split(f"## [{version}] - {date}\n", 1)[1].partition("\n## ")[0]
    result = _run(version, changelog)
    assert result.returncode == 0, result.stderr
    assert result.stdout == section.strip("\n") + "\n"


def test_preserves_markdown_whitespace(tmp_path: Path) -> None:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "## [1.0.0] - 2026-12-15\n \n    code\n\n### Added\ntext  \n\t\n## Other\n",
        encoding="utf-8",
    )
    result = _run("1.0.0", changelog)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "    code\n\n### Added\ntext  \n"


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("## [1.0.01] - 2026-12-15\nnotes", "missing"),
        ("## [1.0.0]\nnotes", "dated heading"),
        ("## [1.0.0] - 2026-02-30\nnotes", "invalid date"),
        ("## [1.0.0] - 2026-12-15\n \n## Other\nnotes", "empty"),
        ("## [1.0.0] - 2026-12-15\nnotes\n## [1.0.0]\nnotes", "duplicate"),
    ],
)
def test_invalid_section(tmp_path: Path, text: str, error: str) -> None:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(text, encoding="utf-8")
    result = _run("1.0.0", changelog)
    assert result.returncode != 0
    assert error in result.stderr
    assert result.stdout == ""


def test_unreleased_is_not_a_version(tmp_path: Path) -> None:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text("## [Unreleased] - 2026-12-15\nnotes", encoding="utf-8")
    result = _run("Unreleased", changelog)
    assert result.returncode != 0
    assert "not a release version" in result.stderr
