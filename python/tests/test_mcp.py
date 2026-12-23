import pytest

pytest.importorskip("mcp")

from keplaw.mcp_server import find_formula, find_formula_in_file

SIDES = [float(i) for i in range(1, 41)]


def test_finds_a_formula_in_columns():
    answer = find_formula({"side": SIDES, "area": [6 * side**2 for side in SIDES]}, "area")
    assert answer["is_exact"]
    assert answer["best"]["formula"] == "6*side**2"
    assert answer["best"]["r2"] == 1


def test_finds_a_formula_in_a_file(tmp_path):
    table = tmp_path / "table.csv"
    rows = "".join(f"n{i},{i},{i * i}\n" for i in range(1, 41))
    table.write_text("name,side,area\n" + rows + "n41,,3\n", encoding="utf-8")
    answer = find_formula_in_file(str(table), "area")
    assert answer["best"]["formula"] == "side**2"
    assert (answer["rows"], answer["columns_without_numbers"]) == (40, ["name"])
    assert answer["incomplete_rows_skipped"] == 1


def test_errors_are_answers(tmp_path):
    assert "no column" in find_formula({"x": SIDES}, "y")["error"]
    assert "all values" in find_formula({"x": SIDES, "y": [1.0] * 40}, "y")["error"]
    assert "error" in find_formula_in_file(str(tmp_path / "missing.csv"))
