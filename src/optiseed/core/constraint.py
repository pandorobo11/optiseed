"""Translate a limited expression grammar into vectorized NumPy operations."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Never, cast

import numpy as np
import numpy.typing as npt

from optiseed.core.space import Boolean, Categorical, Continuous, Space
from optiseed.core.validation import as_float_array

type _Points = npt.NDArray[np.float64]
type _Mask = npt.NDArray[np.bool_]
type _Value = _Points | _Mask
type _Operation = Callable[[_Points, _Mask], _Value]

# Half-widths relative to the largest pre-cancellation column contribution.
_EQUALITY_TOLERANCE = 1e-6  # Public predicate and rejection LP.
_WALK_TOLERANCE = 1e-9  # Concentrates generated points near an equality.
_EQUALITY_ERROR = (
    "expected `==` between numeric parameters to be a linear equation on its own "
    "line, such as `a + b == 1`; for other conditions, use a range such as "
    "`0.49 <= a * b <= 0.51`"
)

_SYNTAX_ERROR = (
    "could not read this condition; expected a form such as `a + 10*b <= 100`"
)
_COMBINE_ERROR = (
    "unsupported operator `{}`; use `and` or `or` to combine conditions, or write "
    "one condition per line"
)
_NUMBER_ERROR = "expected an operator between a number and a name, such as `2*a`"
# Hints for a syntax error at exactly this symbol. Each states a grammar fact
# that holds whatever the user meant; other errors get ``_SYNTAX_ERROR``.
_SYNTAX_HINTS = {
    "=": "unexpected `=`; write `==` for equality, or `<=` / `>=` for an inequality",
    "&": _COMBINE_ERROR.format("&"),
    "|": _COMBINE_ERROR.format("|"),
}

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
_UNSUPPORTED = {
    ast.BitAnd: "&",
    ast.BitOr: "|",
    ast.BitXor: "^",
    ast.Mod: "%",
    ast.FloorDiv: "//",
    ast.MatMult: "@",
    ast.LShift: "<<",
    ast.RShift: ">>",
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


class _InfeasibleError(ValueError):
    """Linear constraints that appear to have no solution inside the bounds."""


def _apply(op: np.ufunc, operands: list[_Operation]) -> _Operation:
    def run(points: _Points, valid: _Mask) -> _Value:
        value = operands[0](points, valid)
        if len(operands) == 1:
            value = op(value)
        for operand in operands[1:]:
            value = op(value, operand(points, valid))
        valid &= ~np.isnan(value)
        return value

    return run


def _chain(ops: list[np.ufunc], operands: list[_Operation]) -> _Operation:
    def run(points: _Points, valid: _Mask) -> _Mask:
        left = operands[0](points, valid)
        result = np.ones(len(points), dtype=bool)
        for op, operand in zip(ops, operands[1:], strict=True):
            right = operand(points, valid)
            result &= op(left, right)
            left = right
        return result

    return run


@dataclass(frozen=True)
class _Exact:
    """Exact coefficients and constant of a side of an equality."""

    row: list[Fraction]
    # Absolute coefficient sums before cancellation.
    terms: list[Fraction]
    # Whether no column occurs, not even with a coefficient of zero.
    constant: bool = False


@dataclass(frozen=True)
class _Equality:
    """Half-widths of the band that stands for an equality."""

    predicate: float
    walk: float
    continuous: bool


@dataclass(frozen=True)
class _Affine:
    """Coefficients including offset, and absolute scale before cancellation."""

    values: _Points
    # None identifies a column-free subtree evaluated just like the predicate.
    scale: float | None
    # Absolute coefficient sums before cancellation.
    terms: _Points
    equality: _Equality | None = None
    # Exact coefficients and constant of an equality in unit coordinates.
    unit_row: _Points | None = None

    def sides(self) -> tuple[_Affine, ...]:
        """Return an equality as two opposite inequalities, without its width."""
        if self.equality is None:
            return (self,)
        return (self, _Affine(-self.values, self.scale, self.terms, self.equality))

    def walk_row(self, space: Space) -> _Points | None:
        coefficients = np.abs(self.values[:-1])
        error = 4 * _MAX_DEPTH * np.finfo(float).eps * self.terms
        reliable = coefficients > error
        if reliable.any():
            values = self.values.copy()
            values[:-1][~reliable] = 0
            return values

        # No reliable direction. Only diagnose contradictions that exceed
        # the possible variation plus conservative reduction padding.
        offset = float(self.values[-1])
        with np.errstate(over="ignore"):
            variation = coefficients @ np.abs(space.bounds).max(axis=1)
            if (
                offset
                > variation + 4 * _MAX_DEPTH * np.finfo(float).eps * self.magnitude
            ):
                raise _InfeasibleError(
                    "the linear constraints appear to have no solution inside the "
                    "bounds; check the constraints or parameter bounds"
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
            offset = max(0, (exc.offset or 1) - 1)
            self.error(offset, self.syntax_hint(offset, exc.msg))
        except (ValueError, RecursionError, OverflowError):
            self.error(0, "invalid or excessively nested expression")
        if (
            isinstance(root, ast.Compare)
            and len(root.ops) == 1
            and isinstance(root.ops[0], ast.Eq)
            and not self.nominal(root)
        ):
            return self.numeric_equality(root)
        condition = self.build(root, boolean=True)
        try:
            with np.errstate(all="ignore", under="raise"):
                rows = self.linear_rows(root)
        except FloatingPointError:
            # A coefficient can underflow all the way to zero.
            rows = None
        return condition, rows or []

    def syntax_hint(self, offset: int, reason: str) -> str:
        """Describe a syntax error from the symbol at ``offset`` alone."""
        symbol, following = self.source[offset : offset + 1], self.source[offset + 1 :]
        if reason.startswith(("invalid character", "invalid non-printable")):
            return (
                f"unexpected character {symbol!r}; use ASCII characters such as "
                "`<=`, `>=`, `*`, and plain digits"
            )
        if symbol.isdecimal() and following[:1].isalpha():
            return _NUMBER_ERROR
        return _SYNTAX_HINTS.get(symbol, _SYNTAX_ERROR)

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
                # Underflow in auxiliary sums must not discard a valid LP row.
                with np.errstate(under="ignore"):
                    terms = (
                        a.magnitude * b.terms
                        if a.scale is None
                        else b.magnitude * a.terms
                    )
                return _Affine(
                    values,
                    None if constant else a.magnitude * b.magnitude,
                    terms,
                )
            if isinstance(node.op, ast.Div) and b.scale is None and y[-1] != 0:
                with np.errstate(under="ignore"):
                    terms = a.terms / abs(float(y[-1]))
                return _Affine(
                    x / float(y[-1]),
                    None if constant else a.magnitude / b.magnitude,
                    terms,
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

    def nominal(self, node: ast.Compare) -> bool:
        """Return whether any side is a label, a truth value or a nominal column."""
        for side in (node.left, *node.comparators):
            if isinstance(side, ast.Constant) and isinstance(side.value, (str, bool)):
                return True
            if self.nominal_parameter(side) is not None:
                return True
        return False

    def nominal_parameter(self, side: ast.expr) -> int | None:
        """Return the index of the categorical or boolean parameter, if it is one."""
        try:
            index = self.column(side)
        except ValueError:
            return None  # Reported once the side itself is evaluated.
        if index is not None and isinstance(
            self.space.parameters[index], (Boolean, Categorical)
        ):
            return index
        return None

    def numeric_equality(self, node: ast.Compare) -> tuple[_Operation, list[_Affine]]:
        sides = (node.left, node.comparators[0])
        for side in sides:
            self.build(side, False, 1)
        pos = self.offset(node)
        bounds = self.space.bounds
        try:
            left, right = (self.exact(side) for side in sides)
            if left is None or right is None:
                self.error(pos, _EQUALITY_ERROR)
            terms = [x + y for x, y in zip(left.terms, right.terms, strict=True)]
            row = [x - y for x, y in zip(left.row, right.row, strict=True)]
            values = np.array([float(x) for x in row])
            underflow = any(x and not y for x, y in zip(row, values, strict=True))
            if (left.constant and right.constant) or underflow:
                self.error(pos, _EQUALITY_ERROR)
            # Moving to unit coordinates before rounding keeps large offsets
            # from shifting the walk's narrow band.
            low, high = ([Fraction(str(x)) for x in side] for side in bounds.T.tolist())
            *steps, shift = row
            moved = [x * (v - u) for x, u, v in zip(steps, low, high, strict=True)]
            shift += sum(x * u for x, u in zip(steps, low, strict=True))
            unit_row = np.array([float(x) for x in (*moved, shift)])
            with np.errstate(over="raise"):
                weights = np.array([float(x) for x in terms])
                scale = float(np.max(weights * (bounds[:, 1] - bounds[:, 0])))
                coefficients, offset = values[:-1], float(values[-1])
                magnitude = float(
                    np.abs(coefficients) @ np.abs(bounds).max(axis=1) + abs(offset)
                )
        except ArithmeticError:
            self.error(pos, _EQUALITY_ERROR)
        continuous = any(
            coefficient != 0 and isinstance(parameter, Continuous)
            for coefficient, parameter in zip(
                coefficients, self.space.parameters, strict=True
            )
        )
        # Levels meet an equality up to roundoff of the final sum or not at
        # all: a share of the declared range could admit neighboring levels.
        unit = 4 * _MAX_DEPTH * np.finfo(float).eps
        if continuous:
            widths = _EQUALITY_TOLERANCE * scale, _WALK_TOLERANCE * scale
        else:
            widths = unit * magnitude, unit * magnitude
        equality = _Equality(*widths, continuous)

        origin, start = bounds[:, 0], float(unit_row[-1])

        def holds(points: _Points, valid: _Mask) -> _Mask:
            if continuous:
                # Measure from the lower bounds, as the walk does. Summing
                # epoch-sized values would lose more than the tolerance.
                residual = np.abs((points - origin) @ coefficients + start)
                return np.asarray(residual <= equality.predicate)
            terms = points * coefficients
            residual = np.abs(terms.sum(axis=1) + offset)
            size = np.abs(terms).sum(axis=1) + abs(offset)
            return np.asarray(np.isfinite(size) & (residual <= unit * size))

        sums = np.abs(coefficients)
        return holds, [_Affine(values, magnitude, sums, equality, unit_row)]

    def exact(self, node: ast.expr) -> _Exact | None:
        """Reduce an affine side with rational arithmetic, or return ``None``.

        Taking the decimals as written keeps constants such as
        ``1000.1 - 1000`` free of cancellation errors.
        """
        row = [Fraction(0)] * (self.space.n_dim + 1)
        index = self.column(node)
        if index is not None:
            row[index] = Fraction(1)
            return _Exact(row, row[:-1])
        if isinstance(node, ast.UnaryOp):
            side = self.exact(node.operand)
            if side is None or isinstance(node.op, ast.UAdd):
                return side
            return _Exact([-x for x in side.row], side.terms, side.constant)
        if isinstance(node, ast.BinOp):
            a, b = self.exact(node.left), self.exact(node.right)
            if a is None or b is None:
                return None
            if isinstance(node.op, (ast.Add, ast.Sub)):
                sign = 1 if isinstance(node.op, ast.Add) else -1
                return _Exact(
                    [x + sign * y for x, y in zip(a.row, b.row, strict=True)],
                    [x + y for x, y in zip(a.terms, b.terms, strict=True)],
                    a.constant and b.constant,
                )
            if isinstance(node.op, ast.Mult) and a.constant:
                a, b = b, a
            if not b.constant or not isinstance(node.op, (ast.Mult, ast.Div)):
                return None
            factor = b.row[-1] if isinstance(node.op, ast.Mult) else 1 / b.row[-1]
            return _Exact(
                [x * factor for x in a.row],
                [x * abs(factor) for x in a.terms],
                a.constant,
            )
        if isinstance(node, ast.Constant):
            if node.value in (np.inf, -np.inf):
                self.error(self.offset(node), "expected a finite number, got inf")
            row[-1] = Fraction(str(node.value))
        elif isinstance(node, ast.Name):
            row[-1] = Fraction(str(_CONSTANTS[self.name(node)]))
        else:
            return None
        return _Exact(row, row[:-1], True)

    def equality(self, node: ast.Compare) -> _Operation:
        pos = self.offset(node)
        if not self.nominal(node):
            self.error(
                pos,
                "`!=` works only with categorical and boolean parameters; for "
                "numeric parameters, use `<` or `>` (such as `a < 0.99 or a > 1.01`)",
            )
        literal = node.comparators[0]
        index = self.nominal_parameter(node.left)
        if index is None:
            literal = node.left
            index = self.nominal_parameter(node.comparators[0])
        if index is None:
            for side in (node.left, node.comparators[0]):
                self.column(side)  # Report an unknown name first.
            self.error(
                pos,
                "compare a categorical parameter with a quoted label (such as "
                "`mat == 'A'`), or a boolean parameter with `True` or `False`",
            )
        p = self.space.parameters[index]
        value = literal.value if isinstance(literal, ast.Constant) else None
        got = f", got {value!r}" if isinstance(literal, ast.Constant) else ""
        if isinstance(p, Categorical):
            if not isinstance(value, str):
                self.error(
                    pos,
                    f"expected a quoted label for categorical parameter {p.name!r}, "
                    f"such as {p.levels[0]!r}{got}",
                )
            if value not in p.levels:
                self.error(
                    pos,
                    f"unknown label {value!r} for {p.name!r}; expected one of "
                    f"{', '.join(map(repr, p.levels))}",
                )
            code = p.levels.index(value)
        else:
            if not isinstance(value, bool):
                self.error(
                    pos,
                    f"expected `True` or `False` for boolean parameter {p.name!r}{got}",
                )
            code = int(value)
        op = np.equal if isinstance(node.ops[0], ast.Eq) else np.not_equal
        return lambda points, valid: op(points[:, index], code)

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
                return lambda points, valid: points[:, index] == 1
            if isinstance(node, ast.BoolOp):
                op = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
                return _apply(op, [child(v, True) for v in node.values])
            if isinstance(node, ast.Compare):
                if any(isinstance(op, ast.Eq) for op in node.ops) and not self.nominal(
                    node
                ):
                    self.error(pos, _EQUALITY_ERROR)
                if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                    return self.equality(node)
                if any(type(op) not in _COMPARE for op in node.ops):
                    self.error(
                        pos,
                        "unsupported comparison; use `<`, `<=`, `>`, `>=`, or a "
                        "single `==` or `!=`",
                    )
                return _chain(
                    [_COMPARE[type(op)] for op in node.ops],
                    [child(v) for v in [node.left, *node.comparators]],
                )
            self.unsupported(node)
            self.error(
                pos, "expected a condition with a comparison, such as `a + b <= 1`"
            )

        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _apply(_BINARY[type(node.op)], [child(node.left), child(node.right)])
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            # A quoted name is a parameter, never a function.
            and self.offset(node.func) not in self.quoted
        ):
            name = self.name(node.func)
            if name not in _FUNCTIONS:
                self.error(
                    pos,
                    f"unknown function `{name}`, expected one of "
                    f"{', '.join(f'`{known}`' for known in _FUNCTIONS)}",
                )
            if node.keywords:
                self.error(
                    pos,
                    "named arguments are not supported; pass values directly, such as "
                    "`min(a, b)`",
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
            return lambda points, valid: np.asarray(number)
        if (
            isinstance(node, ast.Name)
            and pos not in self.quoted
            and self.name(node) in _CONSTANTS
        ):
            number = _CONSTANTS[self.name(node)]
            return lambda points, valid: np.asarray(number)
        index = self.column(node)
        if index is not None:
            if isinstance(self.space.parameters[index], (Boolean, Categorical)):
                kind = type(self.space.parameters[index]).__name__.lower()
                self.error(
                    pos,
                    f"expected a numeric parameter, got {kind} parameter "
                    f"{self.names[index]!r}; compare it with `==` or `!=` instead",
                )
            return lambda points, valid: points[:, index]
        self.unsupported(node)
        self.error(pos, "expected a numeric expression, such as `2*a + b`")

    def unsupported(self, node: ast.expr) -> None:
        """Raise for a comma or an unknown operator; otherwise return."""
        pos = self.offset(node)
        if isinstance(node, ast.Tuple) and node.elts:
            self.error(
                pos,
                "unexpected comma; write one condition per line, and write numbers "
                "without commas",
            )
        if isinstance(node, ast.BinOp) and type(node.op) in _UNSUPPORTED:
            symbol = _UNSUPPORTED[type(node.op)]
            if symbol in {"&", "|"}:
                self.error(pos, _COMBINE_ERROR.format(symbol))
            self.error(
                pos,
                f"unsupported operator `{symbol}`; expected `+`, `-`, `*`, `/` or "
                "`**` (power)",
            )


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
    _conditions: tuple[_Operation, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.space, Space):
            raise ValueError(f"expected Space, got {type(self.space).__name__}")
        if not isinstance(self.text, str) or len(self.text) > _MAX_LENGTH:
            raise ValueError(
                f"line 1, column 1: expected text of at most {_MAX_LENGTH} characters"
            )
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
        if not conditions:
            raise ValueError("line 1, column 1: expected a condition, got empty input")
        object.__setattr__(self, "_conditions", tuple(conditions))
        for row in rows:
            row.values.setflags(write=False)
            row.terms.setflags(write=False)
        object.__setattr__(self, "_rows", tuple(rows))

    @property
    def _continuous_equality(self) -> bool:
        return any(row.equality and row.equality.continuous for row in self._rows)

    def _walk_rows(self) -> tuple[_Points, _Points]:
        """Drop unreliable directions for the walk only, preserving LP rows.

        Equalities are left to :meth:`_walk_bands`.
        """
        kept = [
            v
            for r in self._rows
            if r.equality is None and (v := r.walk_row(self.space)) is not None
        ]
        rows = np.asarray(kept, dtype=np.float64).reshape(-1, self.space.n_dim + 1)
        return rows[:, :-1], -rows[:, -1]

    def _walk_bands(self) -> tuple[_Points, _Points]:
        """Return A, b for A u <= b of the equalities in unit coordinates."""
        rows, widths = [], []
        for row in self._rows:
            if row.equality is not None and row.unit_row is not None:
                rows += [row.unit_row, -row.unit_row]
                widths += [row.equality.walk] * 2
        bands = np.asarray(rows, dtype=np.float64).reshape(-1, self.space.n_dim + 1)
        return bands[:, :-1], np.asarray(widths, dtype=np.float64) - bands[:, -1]

    def _linear_rows(self, *, relax_roundoff: bool = False) -> tuple[_Points, _Points]:
        """Return A, b for A x <= b in original column order, relaxing strictness."""
        expanded = [r for row in self._rows for r in row.sides()]
        rows = np.asarray([r.values for r in expanded], dtype=np.float64).reshape(
            -1, self.space.n_dim + 1
        )
        rhs = -rows[:, -1] + np.array(
            [r.equality.predicate if r.equality else 0.0 for r in expanded]
        )
        if relax_roundoff:
            # Allow for rounding in both the predicate and affine reduction,
            # including cancellation such as x + 1e16 <= 1e16.
            with np.errstate(over="ignore"):
                rhs += (
                    4
                    * _MAX_DEPTH
                    * np.finfo(float).eps
                    * np.array([r.magnitude for r in expanded])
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
            for condition in self._conditions:
                valid &= cast(_Mask, condition(array, valid))
        return valid


def parse_constraint(text: str, space: Space) -> ConstraintExpression:
    """Parse conditions without executing Python code.

    Parameters
    ----------
    text : str
        Conditions combine across lines with AND. Put each affine numeric
        equality on its own line. Its absolute residual may be at most
        1e-6 times the maximum over columns of the column range times its
        sum of absolute coefficients on both sides before cancellation.
        Without continuous columns only roundoff is allowed.
        Use inequalities for a custom band. Compare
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
                "expected constraint for the same space, got different names or bounds"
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
