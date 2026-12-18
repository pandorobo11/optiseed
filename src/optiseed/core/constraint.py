"""Translate a limited expression grammar into vectorized NumPy operations."""

from __future__ import annotations

import ast
import itertools
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Never, cast

import numpy as np
import numpy.typing as npt
from scipy.linalg import qr

from optiseed.core.space import Boolean, Categorical, Space
from optiseed.core.validation import as_float_array

type _Points = npt.NDArray[np.float64]
type _Mask = npt.NDArray[np.bool_]
type _Value = _Points | _Mask
type _Operation = Callable[[_Points, _Mask, _Points | None], _Value]

_FUNCTIONS = {
    "abs": np.absolute,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "log": np.log,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "min": np.minimum,
    "max": np.maximum,
}
_CONSTANTS = {"pi": np.pi, "e": np.e}
_BINARY = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.divide,
    ast.Pow: np.power,
}
_UNARY = {ast.UAdd: np.positive, ast.USub: np.negative, ast.Not: np.logical_not}
_COMPARE = {
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
}
_MAX_DEPTH = 48
_MAX_LENGTH = 4096

# Consume complete string literals before interpreting comments or backticks.
_TOKEN = re.compile(
    r"""`(?:[^`]|``)*`|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|#.*|['"()`\[\]{}]"""
)


def _apply(op: np.ufunc, operands: list[_Operation]) -> _Operation:
    def run(points: _Points, valid: _Mask, errors: _Points | None) -> _Value:
        value = operands[0](points, valid, errors)
        if len(operands) == 1:
            value = op(value)
        for operand in operands[1:]:
            value = op(value, operand(points, valid, errors))
        valid &= ~np.isnan(value)
        return value

    return run


def _unit_rows(rows: tuple[_Points, _Points], space: Space) -> tuple[_Points, _Points]:
    a, b = rows
    lo, hi = space.bounds.T
    with np.errstate(all="ignore"):
        matrix = a * (hi - lo)
        rhs = b - a @ lo
        scale = np.maximum(np.max(np.abs(matrix), axis=1), np.abs(rhs))
        scale[scale == 0] = 1
        matrix /= scale[:, None]
        rhs /= scale
    if not (np.isfinite(matrix).all() and np.isfinite(rhs).all()):
        raise ValueError(
            "expected finite unit constraints, got overflow; rescale the expression"
        )
    return matrix, rhs


@dataclass(frozen=True)
class _Reconstruction:
    """Independent equations and dependent columns in original units."""

    a: _Points
    b: _Points
    columns: npt.NDArray[np.intp]

    @cached_property
    def propagation(self) -> _Points:
        # A free-coordinate dot product of length m, one subtraction,
        # then rank-r LU factorization and two triangular solves (r each).
        # gamma(k) models accumulated rounding, ignoring pivot growth.
        # This estimates typical error, not a bound for ill-conditioned LU.
        r = len(self.columns)
        free = self.a.copy()
        free[:, self.columns] = 0
        k = np.count_nonzero(free, axis=1) + 1 + 3 * r
        ku = k * (np.finfo(float).eps / 2)
        return np.asarray(
            np.abs(np.linalg.inv(self.a[:, self.columns])) * (ku / (1 - ku)),
            dtype=float,
        )

    def errors(self, points: _Points) -> _Points:
        # Perturb each equation by its own absolute term sum, then
        # propagate through the pivot block. Free coordinates are inputs.
        residual = np.abs(self.b) + np.abs(points) @ np.abs(self.a).T
        errors = np.zeros_like(points)
        errors[:, self.columns] = residual @ self.propagation.T
        return errors


def _chain(
    ops: list[np.ufunc], operands: list[_Operation], coefficients: list[_Points | None]
) -> _Operation:
    def run(points: _Points, valid: _Mask, errors: _Points | None) -> _Mask:
        left = operands[0](points, valid, errors)
        result = np.ones(len(points), dtype=bool)
        for op, operand, row in zip(ops, operands[1:], coefficients, strict=True):
            right = operand(points, valid, errors)
            if errors is not None and op in (np.less_equal, np.greater_equal, np.equal):
                # One epsilon per evaluated operand, even for nonlinear
                # comparisons. Only affine rows propagate solve errors.
                eps = np.finfo(float).eps
                limit = eps * np.abs(left) + eps * np.abs(right)
                if row is not None:
                    limit = limit + errors @ row
                close = (np.abs(left - right) <= limit) & np.isfinite(limit)
                result &= close if op is np.equal else op(left, right) | close
            else:
                result &= op(left, right)
            left = right
        return result

    return run


@dataclass(frozen=True)
class _Affine:
    """Coefficients including offset, and absolute scale before cancellation."""

    values: _Points
    # None identifies a column-free subtree evaluated just like the predicate.
    scale: float | None
    terms: _Points

    def reliable_row(self) -> _Points | None:
        coefficients = np.abs(self.values[:-1])
        error = 4 * _MAX_DEPTH * np.finfo(float).eps * self.terms
        reliable = coefficients > error
        if reliable.any():
            values = self.values.copy()
            values[:-1][~reliable] = 0
            return values

        return None

    def walk_row(self, space: Space, *, equality: bool) -> _Points | None:
        if (row := self.reliable_row()) is not None:
            return row
        coefficients = np.abs(self.values[:-1])
        # No reliable direction. Only diagnose contradictions that exceed
        # the possible variation plus conservative reduction padding.
        offset = float(self.values[-1])
        with np.errstate(over="ignore"):
            variation = coefficients @ np.abs(space.bounds).max(axis=1)
            if (
                abs(offset) if equality else offset
            ) > variation + 4 * _MAX_DEPTH * np.finfo(float).eps * self.magnitude:
                if equality:
                    raise ValueError(
                        "expected consistent linear equalities, got incompatible rows"
                    )
                raise ValueError(
                    "expected feasible linear constraints, got no solution "
                    "inside the bounds"
                )
        return None

    @property
    def magnitude(self) -> float:
        return abs(float(self.values[-1])) if self.scale is None else self.scale


def _safe_scale(values: _Points, magnitude: float) -> bool:
    # Relative roundoff padding assumes normal arithmetic. Leave room for
    # an epsilon-sized perturbation even after scaling by the largest term.
    absolute = np.abs(values)
    minimum = np.finfo(float).tiny / np.finfo(float).eps
    floor = minimum * max(1.0, float(absolute.max()))
    return bool(
        np.isfinite(absolute).all()
        and np.all((absolute == 0) | (absolute >= floor))
        and np.isfinite(magnitude)
        and (magnitude == 0 or magnitude >= minimum)
    )


class _Line:
    def __init__(self, number: int, source: str, space: Space) -> None:
        self.eq_row: _Affine | None = None
        self.number = number
        self.space = space
        self.names = names = space.names
        self.indent = len(source) - len(source.lstrip(" \t"))
        self.quoted: dict[int, str] = {}
        chars = list(source[self.indent :])
        depth = 0
        for match in _TOKEN.finditer(source[self.indent :]):
            token = match[0]
            start, end = match.span()
            if token.startswith("#"):
                del chars[start:]
                break
            if token in {"'", '"', "`"}:
                hint = (
                    "; a name containing a line break cannot be quoted, use x[i]"
                    if token == "`"
                    and any("\n" in name or "\r" in name for name in names)
                    else ""
                )
                self.error(
                    start,
                    f"unexpected {token!r}, expected a complete name or number{hint}",
                )
            if token.startswith(("'", '"')):
                continue
            if token.startswith("`"):
                if start and ("_" + chars[start - 1]).isidentifier():
                    self.error(start, "expected an operator before quoted name")
                self.quoted[start] = token
                # Resolve by position, preserving columns and avoiding aliasing
                # with actual dimension names made of underscores.
                chars[start:end] = "_" * len(token)
            elif token in "([{":
                depth += 1
                if depth > _MAX_DEPTH:
                    self.error(start, "expression nested too deeply")
            else:
                depth -= 1
        self.source = "".join(chars)

    def error(self, offset: int, message: str) -> Never:
        raise ValueError(
            f"line {self.number}, column {self.indent + offset + 1}: {message}"
        )

    def parse(self) -> tuple[_Operation, list[_Affine]]:
        try:
            root = ast.parse(self.source, mode="eval").body
        except SyntaxError as exc:
            self.error(max(0, (exc.offset or 1) - 1), f"invalid syntax: {exc.msg}")
        except (ValueError, RecursionError, OverflowError):
            self.error(0, "invalid or excessively nested expression")
        condition = self.build(root, boolean=True)
        try:
            with np.errstate(all="ignore", under="raise"):
                rows = self.linear_rows(root)
        except FloatingPointError:
            # A coefficient can underflow all the way to zero.
            rows = None
        return condition, rows or []

    def linear_rows(self, node: ast.expr) -> list[_Affine] | None:
        """Extract complete conjunctions only, with the constant in the last slot."""
        rows: list[_Affine] = []
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            for clause in node.values:
                part = self.linear_rows(clause)
                if part is None:
                    return None
                rows.extend(part)
            return rows
        if not isinstance(node, ast.Compare) or type(node.ops[0]) not in _COMPARE:
            return None
        left = self.affine(node.left)
        for op, expr in zip(node.ops, node.comparators, strict=True):
            right = self.affine(expr)
            if left is None or right is None:
                return None
            row = left.values - right.values
            if isinstance(op, (ast.Gt, ast.GtE)):
                row = -row
            if not _safe_scale(row, left.magnitude + right.magnitude):
                return None
            rows.append(
                _Affine(
                    row,
                    left.magnitude + right.magnitude,
                    left.terms + right.terms,
                )
            )
            left = right
        return rows

    def affine(self, node: ast.expr) -> _Affine | None:
        """Reduce a validated arithmetic subtree to coefficients and an offset."""
        part = self._reduce(node)
        if part is None or not _safe_scale(part.values, part.magnitude):
            return None
        return part

    def _reduce(self, node: ast.expr) -> _Affine | None:
        if isinstance(node, ast.UnaryOp):
            operand = self.affine(node.operand)
            if operand is None or isinstance(node.op, ast.UAdd):
                return operand
            return _Affine(-operand.values, operand.scale, operand.terms)
        if isinstance(node, ast.BinOp):
            a, b = self.affine(node.left), self.affine(node.right)
            if a is None or b is None:
                return None
            x, y = a.values, b.values
            constant = a.scale is None and b.scale is None
            if isinstance(node.op, (ast.Add, ast.Sub)):
                values = x + y if isinstance(node.op, ast.Add) else x - y
                return _Affine(
                    values,
                    None if constant else a.magnitude + b.magnitude,
                    a.terms + b.terms,
                )
            if isinstance(node.op, ast.Mult) and (a.scale is None or b.scale is None):
                values = y * float(x[-1]) if a.scale is None else x * float(y[-1])
                return _Affine(
                    values,
                    None if constant else a.magnitude * b.magnitude,
                    a.magnitude * b.terms if a.scale is None else b.magnitude * a.terms,
                )
            if isinstance(node.op, ast.Div) and b.scale is None and y[-1] != 0:
                return _Affine(
                    x / float(y[-1]),
                    None if constant else a.magnitude / b.magnitude,
                    a.terms / abs(float(y[-1])),
                )
            return None
        result = np.zeros(self.space.n_dim + 1)
        index = self.column(node)
        if index is not None:
            result[index] = 1
            return _Affine(
                result, float(np.abs(self.space.bounds[index]).max()), result[:-1]
            )
        elif isinstance(node, ast.Constant):
            result[-1] = float(cast(int | float, node.value))
        elif isinstance(node, ast.Name):
            result[-1] = _CONSTANTS[self.name(node)]
        else:
            return None
        return _Affine(result, None, result[:-1])

    def offset(self, node: ast.expr) -> int:
        # AST columns count UTF-8 bytes, while diagnostics count characters.
        return len(self.source.encode()[: node.col_offset].decode())

    def name(self, node: ast.Name) -> str:
        # Preserve exact spelling even for Python's NFKC-normalized identifiers.
        return self.source.encode()[node.col_offset : node.end_col_offset].decode()

    def column(self, node: ast.expr) -> int | None:
        pos = self.offset(node)
        if isinstance(node, ast.Name):
            name = self.name(node)
            if pos in self.quoted:
                token = self.quoted[pos]
                if len(name) != len(token):
                    self.error(pos, "expected an operator after quoted name")
                name = token[1:-1].replace("``", "`")
            elif name in _CONSTANTS:
                return None
            elif name in _FUNCTIONS:
                self.error(pos, f"expected a call to {name}, got bare function name")
            if name not in self.names:
                self.error(pos, f"unknown name {name!r}, expected one of {self.names}")
            index = self.names.index(name)
            return index
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and self.name(node.value) == "x"
        ):
            sub = node.slice
            if (
                not isinstance(sub, ast.Constant)
                or type(sub.value) is not int
                or not 0 <= sub.value < len(self.names)
            ):
                self.error(
                    self.offset(sub),
                    f"expected integer index in [0, {len(self.names)}), "
                    f"got {ast.get_source_segment(self.source, sub)!r}",
                )
            index = sub.value
            return index
        return None

    def comparison_coefficients(self, nodes: list[ast.expr]) -> list[_Points | None]:
        with np.errstate(all="ignore"):
            parts = [self.affine(node) for node in nodes]
            return [
                np.abs(a.values[:-1] - b.values[:-1])
                if a is not None and b is not None
                else None
                for a, b in itertools.pairwise(parts)
            ]

    def equality(self, node: ast.Compare, depth: int) -> _Operation:
        column, literal = node.left, node.comparators[0]
        if isinstance(column, ast.Constant):
            column, literal = literal, column
        index = self.column(column)
        pos = self.offset(node)
        if isinstance(node.ops[0], ast.Eq) and (
            index is None
            or not isinstance(self.space.parameters[index], (Boolean, Categorical))
        ):
            left = self.build(node.left, False, depth + 1)
            right = self.build(node.comparators[0], False, depth + 1)
            try:
                with np.errstate(all="ignore", under="raise"):
                    a, b = self.affine(node.left), self.affine(node.comparators[0])
                    if not depth and a is not None and b is not None:
                        row = _Affine(
                            a.values - b.values,
                            a.magnitude + b.magnitude,
                            a.terms + b.terms,
                        )
                        if _safe_scale(row.values, row.magnitude):
                            self.eq_row = row
            except FloatingPointError:
                pass
            if self.eq_row is None:
                self.error(
                    pos,
                    "expected an affine numeric equality on its own line, "
                    "got a nested or unsupported comparison; try abs(lhs - rhs) <= tol",
                )

            return _chain([np.equal], [left, right], [np.abs(self.eq_row.values[:-1])])
        if index is None or not isinstance(literal, ast.Constant):
            self.error(pos, "expected a nominal column and literal")
        p = self.space.parameters[index]
        if isinstance(p, Categorical) and isinstance(literal.value, str):
            if literal.value not in p.levels:
                self.error(pos, f"unknown label {literal.value!r} for {p.name}")
            code = p.levels.index(literal.value)
        elif isinstance(p, Boolean) and isinstance(literal.value, bool):
            code = int(literal.value)
        else:
            self.error(
                pos, "expected a category label or boolean literal for its column"
            )
        op = np.equal if isinstance(node.ops[0], ast.Eq) else np.not_equal
        return lambda points, valid, errors: op(points[:, index], code)

    def build(self, node: ast.expr, boolean: bool, depth: int = 0) -> _Operation:
        pos = self.offset(node)
        if depth > _MAX_DEPTH:
            self.error(pos, "expression nested too deeply")

        def child(expr: ast.expr, condition: bool = False) -> _Operation:
            return self.build(expr, condition, depth + 1)

        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            if isinstance(node.op, ast.Not) == boolean:
                return _apply(_UNARY[type(node.op)], [child(node.operand, boolean)])
        if boolean:
            index = self.column(node)
            if index is not None and isinstance(self.space.parameters[index], Boolean):
                return lambda points, valid, errors: points[:, index] == 1
            if isinstance(node, ast.BoolOp):
                op = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
                return _apply(op, [child(v, True) for v in node.values])
            if isinstance(node, ast.Compare):
                if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                    return self.equality(node, depth)
                if any(type(op) not in _COMPARE for op in node.ops):
                    self.error(
                        pos, "expected <, <=, > or >=, got unsupported comparison"
                    )
                nodes = [node.left, *node.comparators]
                return _chain(
                    [_COMPARE[type(op)] for op in node.ops],
                    [child(v) for v in nodes],
                    self.comparison_coefficients(nodes),
                )
            self.error(pos, f"expected a boolean condition, got {type(node).__name__}")

        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _apply(_BINARY[type(node.op)], [child(node.left), child(node.right)])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = self.name(node.func)
            if name not in _FUNCTIONS or node.keywords:
                self.error(
                    pos, f"expected a supported positional function call, got {name!r}"
                )
            many = name in {"min", "max"}
            if (many and len(node.args) < 2) or (not many and len(node.args) != 1):
                expected = "at least two arguments" if many else "one argument"
                self.error(pos, f"expected {expected} for {name}, got {len(node.args)}")
            return _apply(_FUNCTIONS[name], [child(arg) for arg in node.args])
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            try:
                number = float(cast(int | float, node.value))
            except OverflowError:
                self.error(pos, "expected a real number, got oversized integer")
            return lambda points, valid, errors: np.asarray(number)
        if (
            isinstance(node, ast.Name)
            and pos not in self.quoted
            and self.name(node) in _CONSTANTS
        ):
            number = _CONSTANTS[self.name(node)]
            return lambda points, valid, errors: np.asarray(number)
        index = self.column(node)
        if index is not None:
            if isinstance(self.space.parameters[index], (Boolean, Categorical)):
                self.error(pos, "expected numeric column, got nominal column")
            return lambda points, valid, errors: points[:, index]
        self.error(pos, f"expected arithmetic, got unsupported {type(node).__name__}")


@dataclass(frozen=True)
class ConstraintExpression:
    """A parsed condition on numeric coordinates and encoded nominal values.

    Parameters
    ----------
    text : str
        Source text, with one condition per non-blank line.
    space : Space
        Names and order of the coordinate columns.

    Examples
    --------
    >>> condition = ConstraintExpression("x0 < 1", Space([[0, 2]]))
    >>> condition([[0.5], [1.5]]).tolist()
    [True, False]
    """

    text: str
    space: Space
    _rows: tuple[_Affine, ...] = field(init=False, repr=False, compare=False)
    _equalities: tuple[_Affine, ...] = field(init=False, repr=False, compare=False)
    _conditions: tuple[_Operation, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.space, Space):
            raise ValueError(f"expected Space, got {type(self.space).__name__}")
        if not isinstance(self.text, str) or len(self.text) > _MAX_LENGTH:
            raise ValueError(
                f"line 1, column 1: expected text of at most {_MAX_LENGTH} characters"
            )
        equalities = []
        conditions = []
        rows = []
        for number, source in enumerate(
            self.text.replace("\r\n", "\n").replace("\r", "\n").split("\n"), 1
        ):
            line = _Line(number, source, self.space)
            if line.source.strip():
                condition, extracted = line.parse()
                conditions.append(condition)
                rows.extend(extracted)
                if line.eq_row is not None:
                    line.eq_row.values.setflags(write=False)
                    equalities.append(line.eq_row)
        if not conditions:
            raise ValueError("line 1, column 1: expected a condition, got empty input")
        object.__setattr__(self, "_conditions", tuple(conditions))
        object.__setattr__(self, "_equalities", tuple(equalities))
        for row in rows:
            row.values.setflags(write=False)
        object.__setattr__(self, "_rows", tuple(rows))

    @cached_property
    def _reconstruction(self) -> _Reconstruction | None:
        # Use the same scaled pivots for the walk and for arbitrary input
        # points. A cancelled identity needs only local comparison error.
        rows = [v for r in self._equalities if (v := r.reliable_row()) is not None]
        if not rows:
            return None
        matrix = np.asarray(rows)
        a, b = matrix[:, :-1], -matrix[:, -1]
        normalized, _ = _unit_rows((a, b), self.space)
        rank = np.linalg.matrix_rank(normalized)
        independent = qr(normalized.T, pivoting=True, mode="economic")[2][:rank]
        columns = qr(normalized[independent], pivoting=True, mode="economic")[2][:rank]
        return _Reconstruction(a[independent], b[independent], columns.astype(np.intp))

    def _equality_rows(self) -> tuple[_Points, _Points]:
        """Return A, b for numeric A x == b in original column order."""
        return self._walk_rows(equality=True)

    def _walk_rows(self, *, equality: bool = False) -> tuple[_Points, _Points]:
        source = self._equalities if equality else self._rows
        rows = np.asarray(
            [
                v
                for r in source
                if (v := r.walk_row(self.space, equality=equality)) is not None
            ],
            dtype=np.float64,
        ).reshape(-1, self.space.n_dim + 1)
        return rows[:, :-1], -rows[:, -1]

    def _linear_rows(self, *, relax_roundoff: bool = False) -> tuple[_Points, _Points]:
        """Return A, b for A x <= b in original column order, relaxing strictness."""
        # Preserve the original padded LP (including small residuals) for
        # reproducible rejection pools. Only the walk needs exact planes.
        rows = np.asarray([r.values for r in self._rows], dtype=np.float64).reshape(
            -1, self.space.n_dim + 1
        )
        rhs = -rows[:, -1]
        if relax_roundoff:
            # Allow for rounding in both the predicate and affine reduction,
            # including cancellation such as x + 1e16 <= 1e16.
            with np.errstate(over="ignore"):
                rhs += (
                    4
                    * _MAX_DEPTH
                    * np.finfo(float).eps
                    * np.array([r.magnitude for r in self._rows])
                )
        return rows[:, :-1], rhs

    def __call__(self, points: npt.ArrayLike) -> _Mask:
        """Return a boolean mask for a batch of real coordinates.

        Parameters
        ----------
        points : array_like
            Shape ``(m, space.n_dim)``. Bounds are not checked.

        Returns
        -------
        numpy.ndarray
            Shape ``(m,)``. Any NaN in a row or intermediate makes it infeasible.
        """
        array = as_float_array(points, "points")
        if array.ndim != 2 or array.shape[1] != self.space.n_dim:
            raise ValueError(
                f"expected points of shape (m, {self.space.n_dim}), got {array.shape}"
            )
        valid = ~np.isnan(array).any(axis=1)
        with np.errstate(all="ignore"):
            errors = None
            if self._equalities:
                system = self._reconstruction
                errors = (
                    np.zeros_like(array) if system is None else system.errors(array)
                )
            for condition in self._conditions:
                valid &= cast(_Mask, condition(array, valid, errors))
        return valid


def parse_constraint(text: str, space: Space) -> ConstraintExpression:
    """Parse conditions without executing Python code.

    Parameters
    ----------
    text : str
        Combine conditions across lines with AND. Numeric inequalities allow
        logic. Each numeric equality must occupy a whole line and have
        affine sides. Only expressions with numeric equalities allow small
        reconstruction and arithmetic errors in ``==``, ``<=`` and ``>=``.
        Strict comparisons are always exact. Compare
        categorical columns with declared string labels using ``==`` or ``!=``.
        Boolean columns support logic and comparisons with ``True`` or
        ``False``. Arithmetic on nominal codes is rejected.
    space : Space
        Search space defining the dimension names.

    Returns
    -------
    ConstraintExpression
        Reusable vectorized predicate.

    Examples
    --------
    >>> test = parse_constraint("0 < x[0] <= pi", Space([[0, 4]]))
    >>> test([[0], [3], [4]]).tolist()
    [False, True, False]
    """
    return ConstraintExpression(text, space)


type _Predicate = Callable[[_Points], _Mask]


def _resolve_constraint(
    constraint: str | ConstraintExpression | _Predicate, space: Space
) -> ConstraintExpression | _Predicate:
    """Bind text to the space and reject expressions bound elsewhere."""
    if isinstance(constraint, str):
        constraint = parse_constraint(constraint, space)
    if isinstance(constraint, ConstraintExpression):
        if constraint.space != space:
            raise ValueError(
                "expected constraint for the same space, got different "
                "parameter definitions"
            )
    elif not callable(constraint):
        raise ValueError(
            f"expected constraint text or callable, got {type(constraint).__name__}"
        )
    return constraint


def _constraint_mask(constraint: _Predicate, batch: _Points) -> _Mask:
    """Apply a predicate to an owned batch and require one decision per row."""
    size = len(batch)
    batch.setflags(write=False)
    mask = constraint(batch)
    # A masked array would pass as an ndarray, but its masked entries
    # (such as the square root of a negative number) are not decisions.
    if not isinstance(mask, np.ndarray) or isinstance(mask, np.ma.MaskedArray):
        raise ValueError(
            f"expected boolean array of shape ({size},), got {type(mask).__name__}"
        )
    if mask.shape != (size,) or mask.dtype != np.bool_:
        raise ValueError(
            f"expected boolean array of shape ({size},), got {mask.dtype} {mask.shape}"
        )
    return mask
