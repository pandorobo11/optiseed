"""Tests of :mod:`optiseed.io.csv_io`."""

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from optiseed.core.space import Space
from optiseed.io.csv_io import read_points, write_points

SPACE = Space(np.array([[0.0, 1.0], [-5.0, 5.0]]), ("a", "b"))


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "points.csv"
    # newline="" keeps "\n" as written; Windows would otherwise translate it.
    path.write_text(text, encoding="utf-8", newline="")
    return path


def test_round_trip_is_bit_exact(tmp_path: Path) -> None:
    points = np.array([[0.1 + 0.2, -3.0000000000000004], [1 / 3, 5.0], [0.0, -5.0]])
    path = tmp_path / "points.csv"
    write_points(points, path, SPACE)
    loaded = read_points(path, SPACE)
    assert loaded.tobytes() == points.tobytes()


def test_written_format(tmp_path: Path) -> None:
    path = tmp_path / "points.csv"
    write_points([[0.5, -1], [np.float64(0.1), 2.5]], path, SPACE)
    assert path.read_bytes() == b"a,b\n0.5,-1.0\n0.1,2.5\n"


def test_names_needing_quotes_round_trip(tmp_path: Path) -> None:
    space = Space(np.array([[0.0, 1.0], [0.0, 1.0]]), ("x, mm", 'angle "deg"'))
    path = tmp_path / "points.csv"
    write_points([[0.25, 0.75]], path, space)
    assert read_points(path, space).tolist() == [[0.25, 0.75]]


def test_byte_order_mark_and_crlf_are_accepted(tmp_path: Path) -> None:
    path = tmp_path / "points.csv"
    path.write_bytes(b"\xef\xbb\xbfa,b\r\n0.5,1\r\n")
    assert read_points(path, SPACE).tolist() == [[0.5, 1.0]]


@pytest.mark.parametrize(
    ("points", "message"),
    [
        ([[0.5, 6.0]], "within bounds"),
        ([[0.5]], "shape"),
        ([[np.nan, 0.0]], "finite"),
    ],
)
def test_write_rejects_invalid_points(
    tmp_path: Path, points: Any, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        write_points(points, tmp_path / "points.csv", SPACE)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "line 1: expected a header row \\['a', 'b'\\], got an empty file"),
        ("x0,x1\n0.5,0\n", "line 1: expected header \\['a', 'b'\\], got"),
        ("b,a\n0.5,0\n", "line 1: expected header"),
        ("a\n0.5\n", "line 1: expected header"),
        ("a,b\n", "at least one data row"),
        ("a,b\n0.5,0\n0.5\n", "line 3: expected 2 columns, got 1"),
        ("a,b\n0.5,0,1\n", "line 2: expected 2 columns, got 3"),
        ("a,b\n0.5,0\n\n0.5,0\n", "line 3: expected 2 columns, got 0"),
        ("a,b\n0.5,abc\n", "line 2, column 'b': expected a number, got 'abc'"),
        ("a,b\n0.5,\n", "line 2, column 'b': expected a number, got ''"),
        ("a,b\nnan,0\n", "line 2, column 'a': expected a finite number"),
        ("a,b\n0.5,0\n0.5,-inf\n", "line 3, column 'b': expected a finite number"),
        ("a,b\n0.5,1e400\n", "line 2, column 'b': expected a finite number"),
        ("a,b\n1.5,0\n", "line 2, column 'a': expected a value within \\[0.0, 1.0\\]"),
        ("a,b\n0.5,0\n0.5,-5.000001\n", "line 3, column 'b': expected a value within"),
    ],
)
def test_invalid_files_are_rejected(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        read_points(_write(tmp_path, text), SPACE)


def test_line_numbers_count_quoted_newlines(tmp_path: Path) -> None:
    space = Space(np.array([[0.0, 1.0]]), ("multi\nline",))
    path = _write(tmp_path, '"multi\nline"\n0.5\n2.0\n')
    with pytest.raises(ValueError, match="line 4, column"):
        read_points(path, space)


def test_space_must_be_a_space(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected space to be a Space"):
        write_points([[0.5]], tmp_path / "p.csv", [[0, 1]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expected space to be a Space"):
        read_points(tmp_path / "p.csv", [[0, 1]])  # type: ignore[arg-type]


def test_missing_file_raises_os_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_points(tmp_path / "missing.csv", SPACE)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('a,b\n"0".5,1.0\n', "line 2: malformed CSV"),
        ('a,b\n0.5,"1.0\n', "line 2: malformed CSV"),
    ],
)
def test_malformed_quoting_is_rejected(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        read_points(_write(tmp_path, text), SPACE)


def test_header_only_error_names_a_line(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="line 2: expected at least one data row"):
        read_points(_write(tmp_path, "a,b\n"), SPACE)


def test_name_starting_with_bom_round_trips(tmp_path: Path) -> None:
    space = Space(np.array([[0.0, 1.0], [0.0, 1.0]]), ("\ufeffwidth", "b"))
    path = tmp_path / "points.csv"
    write_points([[0.25, 0.75]], path, space)
    assert read_points(path, space).tolist() == [[0.25, 0.75]]


@pytest.mark.parametrize("separator", [";", "\t"])
def test_header_with_alternate_separator_stays_one_cell(
    tmp_path: Path, separator: str
) -> None:
    space = Space(np.array([[0.0, 1.0], [0.0, 1.0]]), (f"a{separator}=1+1", "b"))
    path = tmp_path / "points.csv"
    write_points([[0.25, 0.75]], path, space)
    first_line = path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == f'"a{separator}=1+1","b"'
    # A spreadsheet importing with this separator keeps the quoted name whole.
    header = next(csv.reader([first_line], delimiter=separator))
    assert not any(cell.lstrip().startswith("=") for cell in header)
    assert read_points(path, space).tolist() == [[0.25, 0.75]]


def test_plain_header_is_not_quoted(tmp_path: Path) -> None:
    path = tmp_path / "points.csv"
    write_points([[0.25, 0.75]], path, Space(np.array([[0.0, 1.0]] * 2), ("a", "b")))
    assert path.read_text(encoding="utf-8").splitlines()[0] == "a,b"
