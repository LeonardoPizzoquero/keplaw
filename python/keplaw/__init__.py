"""Finds the formula behind a table of numbers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from keplaw._keplaw import Formula, __version__, clean_names, discover_columns

__all__ = ["Discovery", "Formula", "__version__", "clean_names", "discover", "predict"]


@dataclass(frozen=True)
class Discovery:
    """The result of a search."""

    formulas: tuple[Formula, ...]
    """From short to long, each more accurate than the ones before."""
    best: Formula
    """The formula with the best balance of accuracy and length."""
    is_exact: bool
    """The best formula fits all rows, and there are enough rows for that to mean something."""
    names: tuple[str, ...]
    """The names of the inputs in the formulas, in the order of the columns."""
    seconds: float
    """How long the search took."""

    def predict(self, X: Any, formula: Formula | None = None) -> list[float]:  # noqa: N803
        """The values of the best formula, or of another one of the list, on the rows of ``X``."""
        return predict(formula or self.best, X)


def discover(
    X: Any,  # noqa: N803
    y: Iterable[float],
    names: Sequence[str] | None = None,
    *,
    seconds: float = 30.0,
    threads: int = 0,
    expansions: int | None = None,
) -> Discovery:
    """Search formulas that give ``y`` from the columns of ``X``.

    ``X`` is a table of numbers, row by row: a NumPy array, a pandas or Polars data frame, a list of rows, or a
    mapping from names to columns. ``names`` replaces the names of the columns. Names that cannot stand in a
    formula are changed: see ``Discovery.names``.

    The search ends after ``seconds``, or earlier if a formula fits exactly. ``threads=0`` uses all processors.
    With ``expansions`` and enough time, the result does not depend on the speed of the computer.
    """
    columns, found_names = _columns(X)
    chosen = clean_names([str(name) for name in names or found_names or [f"x{i}" for i in range(len(columns))]])
    formulas, best, is_exact, taken = discover_columns(columns, _values(y), chosen, seconds, threads, expansions)
    return Discovery(tuple(formulas), formulas[best], is_exact, tuple(chosen), taken)


def predict(formula: Formula, X: Any) -> list[float]:  # noqa: N803
    """The values of a formula on the rows of ``X``, with the columns in the order of the search."""
    return formula.predict_columns(_columns(X)[0])


def _values(values: Any) -> list[float]:
    plain = values.tolist() if hasattr(values, "tolist") else values
    return [float(value) for value in plain]


def _columns(table: Any) -> tuple[list[list[float]], list[str] | None]:
    """The columns of a table, and their names if it has any."""
    if isinstance(table, Mapping):
        return [_values(column) for column in table.values()], [str(name) for name in table]
    if hasattr(table, "columns"):
        return [_values(table[name]) for name in table.columns], [str(name) for name in table.columns]
    rows = table.tolist() if hasattr(table, "tolist") else list(table)
    if not all(isinstance(row, Sequence) for row in rows):
        raise ValueError("X needs two dimensions: rows and columns")
    if len({len(row) for row in rows}) > 1:
        raise ValueError("the rows of X have different lengths")
    return [[float(value) for value in column] for column in zip(*rows, strict=True)], None
