"""Real tables without a known law: how well does a formula predict rows it has not seen?

A quarter of the rows is hidden. Of the others, 20% only choose one formula from the list of each program, by the
same rule for both. Every table is split three times; the median counts.

    python benchmarks/tables.py                  keplaw
    python benchmarks/tables.py --program pysr   the rival (pip install pysr)
    python benchmarks/tables.py --compare        both results, a straight line and LightGBM side by side

The UCI tables need: pip install openpyxl xlrd. The comparison needs lightgbm.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import zipfile
from typing import Any

import numpy as np
from common import DATA, Array, download, evaluate, pmlb, pysr, pysr_text, run_all

# Fixed before either program saw any of them.
PMLB_TABLES = [
    "1027_ESL",
    "1089_USCrime",
    "659_sleuth_ex1714",
    "1096_FacultySalaries",
    "192_vineyard",
    "228_elusage",
    "542_pollution",
    "687_sleuth_ex1605",
    "527_analcatdata_election2000",
    "706_sleuth_case1202",
    "210_cloud",
    "678_visualizing_environmental",
    "663_rabe_266",
    "665_sleuth_case2002",
    "_deprecated_207_autoPrice",
    "229_pwLinear",
    "519_vinnie",
    "1028_SWD",
    "1029_LEV",
    "503_wind",
    "215_2dplanes",
    "344_mv",
]
UCI_TABLES = {
    "uci_airfoil": (291, "airfoil+self+noise", "airfoil_self_noise.dat"),
    "uci_concrete": (165, "concrete+compressive+strength", "Concrete_Data.xls"),
    "uci_yacht": (243, "yacht+hydrodynamics", "yacht_hydrodynamics.data"),
    "uci_energy_heating": (242, "energy+efficiency", "ENB2012_data.xlsx"),
    "uci_power_plant": (294, "combined+cycle+power+plant", "CCPP/Folds5x2_pp.xlsx"),
}
MOST_ROWS = 2000
SPLITS = 3
A_WIN = 0.01


def uci(name: str) -> tuple[Array, Array]:
    number, title, member = UCI_TABLES[name]
    path = download(f"https://archive.ics.uci.edu/static/public/{number}/{title}.zip", f"uci/{number}.zip")
    content = zipfile.ZipFile(path).read(member)
    if member.endswith(".xlsx"):
        import openpyxl  # noqa: PLC0415

        sheet = openpyxl.load_workbook(io.BytesIO(content), read_only=True).worksheets[0]
        width = 9 if name == "uci_energy_heating" else 5
        rows = [row[:width] for row in sheet.iter_rows(min_row=2, values_only=True) if row[0] is not None]
    elif member.endswith(".xls"):
        import xlrd  # noqa: PLC0415

        old_sheet = xlrd.open_workbook(file_contents=content).sheet_by_index(0)
        rows = [old_sheet.row_values(i) for i in range(1, old_sheet.nrows)]
    else:
        rows = [[float(cell) for cell in line.split()] for line in content.decode().splitlines() if line.strip()]
    table = np.array(rows, dtype=float)
    return table[:, :-1], table[:, -1]


def split(name: str, seed: int) -> list[Array]:
    """Inputs and target of the rows to search, to choose and to judge."""
    x, y = uci(name) if name in UCI_TABLES else pmlb(name)[:2]
    order = np.random.default_rng(seed).permutation(len(y))
    hidden = max(1, round(len(y) * 0.25))
    judging, rest = order[:hidden], order[hidden:][:MOST_ROWS]
    choosing = max(1, round(len(rest) * 0.2))
    return [part[rows] for rows in (rest[choosing:], rest[:choosing], judging) for part in (x, y)]


def search(name: str, seed: int, program: str, seconds: float, threads: int) -> dict[str, Any]:
    x, y = split(name, seed)[:2]
    names = [f"v{i}" for i in range(x.shape[1])]
    start = time.perf_counter()
    if program == "keplaw":
        import keplaw  # noqa: PLC0415 - the rival runs without it

        found = keplaw.discover(x, y, names, seconds=seconds, threads=threads)
        formulas = [formula.text for formula in found.formulas]
    else:
        table = pysr(x, y, seconds, threads, ["tanh"]).sort_values("complexity")
        formulas = [pysr_text(str(equation), float(y.std()), names) for equation in table["equation"]]
    return {"seconds": time.perf_counter() - start, "formulas": formulas}


def r2(predicted: Array, y: Array) -> float:
    return float(1 - ((predicted - y) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-300))


def symbols(formula: str) -> int:
    return len(re.findall(r"[A-Za-z_]\w*|\d+\.?\d*(?:e[-+]?\d+)?|[-+*/]", formula.replace("**", "^")))


def judge(name: str, seed: int, formulas: list[str]) -> tuple[float, int]:
    """R2 on hidden rows of the formula that predicts the choosing rows best, and its length."""
    x, y, x_choice, y_choice, x_hidden, y_hidden = split(name, seed)
    names = [f"v{i}" for i in range(x.shape[1])]

    def predict(formula: str, rows: Array) -> Array:
        values = evaluate(formula, names, rows)
        return np.where(np.isfinite(values) & (np.abs(values) < 1e300), values, y.mean())

    chosen = min(formulas, key=lambda formula: ((predict(formula, x_choice) - y_choice) ** 2).mean())
    return r2(predict(chosen, x_hidden), y_hidden), symbols(chosen)


def simple_methods(name: str, seed: int) -> tuple[float, float]:
    """R2 on hidden rows of a linear regression and of LightGBM (not a number for short tables)."""
    import lightgbm  # noqa: PLC0415

    x, y, x_choice, y_choice, x_hidden, y_hidden = split(name, seed)
    x, y = np.vstack([x, x_choice]), np.concatenate([y, y_choice])
    center, scale = x.mean(0), x.std(0) + 1e-300

    def design(rows: Array) -> Array:
        return np.column_stack([np.ones(len(rows)), (rows - center) / scale])

    line = np.linalg.lstsq(design(x), y, rcond=None)[0]
    linear = r2(design(x_hidden) @ line, y_hidden)
    if len(y) <= 60:
        return linear, float("nan")
    trees = lightgbm.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1).fit(x, y)
    return linear, r2(np.asarray(trees.predict(x_hidden)), y_hidden)


def compare(names: list[str]) -> None:
    print(f"{'':34s}{'keplaw':>15s}{'PySR':>15s}{'line':>9s}{'LightGBM':>10s}   (R2, symbols)")
    scores = []
    for name in names:
        rows = []
        for program in ("keplaw", "pysr"):
            paths = [DATA / f"tables-{program}" / f"{name}-{seed}.json" for seed in range(SPLITS)]
            found = [json.loads(path.read_text(encoding="utf-8"))["formulas"] for path in paths]
            rows.append(np.median([judge(name, seed, formulas) for seed, formulas in enumerate(found)], axis=0))
        line, trees = np.median([simple_methods(name, seed) for seed in range(SPLITS)], axis=0)
        scores.append((rows[0][0], rows[1][0], line, trees, rows[0][1], rows[1][1]))
        ours, theirs = (f"{score:8.3f} ({length:3.0f})" for score, length in rows)
        print(f"{name:34s}{ours:>15s}{theirs:>15s}{line:9.3f}{trees:10.3f}")
    table = np.array(scores)
    for rival, column in (("PySR", 1), ("a straight line", 2), ("LightGBM", 3)):
        known = ~np.isnan(table[:, column])
        gap = table[known, 0] - table[known, column]
        wins, losses = int((gap > A_WIN).sum()), int((gap < -A_WIN).sum())
        print(f"against {rival}: {wins} wins, {losses} losses, {len(gap) - wins - losses} ties")
    print(f"median length: keplaw {np.median(table[:, 4]):.0f}, PySR {np.median(table[:, 5]):.0f} symbols")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--program", choices=["keplaw", "pysr"], default="keplaw")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--at-once", type=int, default=1, help="searches at the same time")
    options = parser.parse_args()
    names = [*PMLB_TABLES, *UCI_TABLES]
    if options.compare:
        compare(names)
        return
    jobs = [(name, seed, options.program, options.seconds, options.threads) for name in names for seed in range(SPLITS)]
    results = list(run_all(search, jobs, DATA / f"tables-{options.program}", options.at_once))
    print(f"{options.program}: {len(results)} searches done; now run with --compare")


if __name__ == "__main__":
    main()
