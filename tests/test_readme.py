"""The Python examples in README.md must keep working."""

import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"
README_JA = Path(__file__).resolve().parents[1] / "README.ja.md"
FENCE = re.compile(r"^```(\w+)\n(.*?)^```", re.MULTILINE | re.DOTALL)


def _all_blocks(path: Path) -> list[tuple[str, str]]:
    text = path.read_text(encoding="utf-8")
    return FENCE.findall(text)


def _blocks(language: str, path: Path = README) -> list[str]:
    return [body for lang, body in _all_blocks(path) if lang == language]


def test_readme_ja_code_blocks_match_english() -> None:
    assert _all_blocks(README_JA) == _all_blocks(README)


def test_readme_has_python_examples() -> None:
    assert len(_blocks("python")) >= 1


@pytest.mark.parametrize("index", range(len(_blocks("python"))))
def test_readme_python_example_runs(
    index: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    code = compile(_blocks("python")[index], f"README.md[python {index}]", "exec")
    exec(code, {"__name__": "__readme__"})
