import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import keplaw

RNG = np.random.default_rng(7)


@pytest.fixture(scope="module")
def pendulum() -> pd.DataFrame:
    table = pd.DataFrame({"length (m)": RNG.uniform(0.1, 3, 120), "g": RNG.uniform(1, 20, 120)})
    table["period"] = 2 * np.pi * np.sqrt(table["length (m)"] / table["g"])
    return table


def test_reads_data_frames_and_cleans_names(pendulum):
    found = keplaw.discover(pendulum[["length (m)", "g"]], pendulum["period"])
    assert found.is_exact
    assert found.names == ("length_m", "g")
    assert str(found.best).endswith("*sqrt(length_m)/sqrt(g)")
    assert found.best.r2 == pytest.approx(1)


def test_the_text_is_python(pendulum):
    found = keplaw.discover(pendulum[["length (m)", "g"]].to_numpy(), pendulum["period"].to_numpy(), ["l", "g"])
    value = eval(found.best.text, {"sqrt": math.sqrt}, {"l": 2.0, "g": 9.8})
    assert value == pytest.approx(2 * math.pi * math.sqrt(2 / 9.8))
    assert found.predict([[2.0, 9.8]]) == pytest.approx([value])


def test_reads_lists_and_mappings():
    x = [float(i) for i in range(1, 41)]
    y = [3 * v**2 + 1 for v in x]
    from_rows = keplaw.discover([[v] for v in x], y)
    from_columns = keplaw.discover({"x0": x}, y)
    assert from_rows.best.text == from_columns.best.text == "3*x0**2 + 1"
    assert from_columns.predict({"x0": [10.0]}) == pytest.approx([301])


def test_the_list_can_be_used_too():
    x = np.linspace(0, 6, 90)
    y = np.sin(x) + 0.3 * x + RNG.normal(0, 0.05, 90)
    found = keplaw.discover(x[:, None], y, ["t"], expansions=16)
    assert not found.is_exact
    assert [f.size for f in found.formulas] == sorted(f.size for f in found.formulas)
    assert len(found.predict(x[:, None], found.formulas[0])) == 90


@pytest.mark.parametrize(
    ("rows", "target", "message"),
    [
        ([[1.0], [2.0]], [1.0, 2.0], "at least 3"),
        ([[1.0], [2.0], [math.nan]], [1.0, 2.0, 4.0], "finite"),
        ([[1.0], [2.0], [3.0]], [5.0, 5.0, 5.0], "the same"),
        ([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], "two dimensions"),
        ([[1.0], [2.0, 3.0], [3.0]], [1.0, 2.0, 4.0], "different lengths"),
    ],
)
def test_explains_unusable_tables(rows, target, message):
    with pytest.raises(ValueError, match=message):
        keplaw.discover(rows, target)


def test_the_command_runs(tmp_path):
    table = tmp_path / "squares.csv"
    table.write_text("side,area\n" + "".join(f"{i},{i * i}\n" for i in range(1, 41)), encoding="utf-8")
    command = [sys.executable, "-m", "keplaw.cli", str(table)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert "area = side**2" in result.stdout
