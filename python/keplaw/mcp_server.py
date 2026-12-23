"""MCP server: lets an AI agent find the formula behind a table of numbers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server import MCPServer

from keplaw import Discovery, discover
from keplaw._keplaw import Formula, read_csv

MAX_SECONDS = 120.0

mcp = MCPServer("keplaw")


@mcp.tool(structured_output=True)
def find_formula(columns: dict[str, list[float]], target: str, seconds: float = 20.0) -> dict[str, Any]:
    """Find a formula for one column of a table from the others. `columns` maps names to values.

    The answer has formulas from short to accurate, and the best balance. "is_exact" means that the best one fits
    every row: only then call it a law, and only for the range of the data. Otherwise it is an approximation: give
    its r2_on_new_rows. For a table in a file, use find_formula_in_file, and do not copy the numbers."""
    if target not in columns:
        return {"error": f"there is no column {target!r}"}
    inputs = {name: values for name, values in columns.items() if name != target}
    try:
        return _answer(discover(inputs, columns[target], seconds=_limit(seconds)), target)
    except ValueError as problem:
        return {"error": str(problem)}


@mcp.tool(structured_output=True)
def find_formula_in_file(
    path: str, target: str | None = None, inputs: list[str] | None = None, seconds: float = 20.0
) -> dict[str, Any]:
    """Like find_formula, for a file with a header line and commas, semicolons or tabs.

    Without `target` it explains the last column. `inputs` limits the columns used: leave out identifiers, and
    columns that were computed from the target."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
        names, columns, target_name, values, ignored, skipped = read_csv(text, target, inputs)
        found = discover(dict(zip(names, columns, strict=True)), values, seconds=_limit(seconds))
    except (OSError, ValueError) as problem:
        return {"error": str(problem)}
    return _answer(found, target_name) | {
        "rows": len(values),
        "columns_without_numbers": ignored,
        "incomplete_rows_skipped": skipped,
    }


def _limit(seconds: float) -> float:
    return min(max(seconds, 1.0), MAX_SECONDS)


def _answer(found: Discovery, target: str) -> dict[str, Any]:
    return {
        "target": target,
        "best": _formula(found.best),
        "is_exact": found.is_exact,
        "formulas": [_formula(formula) for formula in found.formulas],
        "seconds": round(found.seconds, 2),
    }


def _formula(formula: Formula) -> dict[str, Any]:
    return {
        "formula": formula.text,
        "size": formula.size,
        "r2": _r2(formula.error),
        "r2_on_new_rows": _r2(formula.error_on_new_rows),
    }


def _r2(error: float) -> float:
    return round(1 - error**2, 6)


def run() -> None:
    mcp.run()


if __name__ == "__main__":
    run()
