"""The README and the Sphinx manual must not mention the repository owner."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = b"pandorobo11"


def _documentation_files() -> list[Path]:
    docs = ROOT / "docs"
    files = [
        path
        for path in docs.rglob("*")
        if path.is_file() and "_build" not in path.relative_to(docs).parts
    ]
    return [ROOT / "README.md", ROOT / "README.ja.md", *sorted(files)]


def test_documentation_files_are_found() -> None:
    files = _documentation_files()
    assert ROOT / "README.md" in files
    assert ROOT / "README.ja.md" in files
    assert ROOT / "docs" / "conf.py" in files
    assert ROOT / "docs" / "index.rst" in files


def test_documentation_does_not_mention_owner_account() -> None:
    offending = [
        str(path.relative_to(ROOT))
        for path in _documentation_files()
        # Every file is scanned as bytes, whatever its extension (``.inc``
        # includes, images with embedded text, ...).
        if FORBIDDEN in path.read_bytes().lower()
    ]
    assert offending == []
