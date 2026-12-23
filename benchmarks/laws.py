"""Laws with a known answer: is the formula right outside of the data too?

112 laws are Feynman's equations solved for another variable (laws.json), so that no program can know them by heart;
14 are the differential equations of the Strogatz collection. The rows come from fixed seeds.

    python benchmarks/laws.py                  the exact numbers
    python benchmarks/laws.py --noise 0.01     errors of 1% of the spread in the target
    python benchmarks/laws.py --program pysr   the rival (pip install pysr)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA, Array, evaluate, pmlb, pysr, pysr_text, run_all

LAWS = {
    f"{law['name']}__{law['solved_for']}": law for law in json.loads(Path(__file__).with_name("laws.json").read_text())
}
STROGATZ = [
    f"strogatz_{name}{i}"
    for name in ("bacres", "barmag", "glider", "lv", "predprey", "shearflow", "vdp")
    for i in (1, 2)
]
TRAINING_ROWS, JUDGING_ROWS = 400, 1000


def rows_of(law: dict[str, Any]) -> tuple[list[str], list[Array]]:
    """Names of the inputs, and the rows to search and to judge: these from ranges twice as wide."""
    names, solved_for = list(law["ranges"]), law["solved_for"]
    inputs = [name for name in names if name != solved_for]
    generator = np.random.default_rng(sum(map(ord, law["name"])))
    tables = []
    for wide, count in ((False, TRAINING_ROWS), (True, JUDGING_ROWS)):
        ranges = [
            (low / 2 if low > 0 else low * 2, high * 2) if wide else (low, high) for low, high in law["ranges"].values()
        ]
        x = np.column_stack([generator.uniform(low, high, 40_000) for low, high in ranges])
        value = evaluate(law["formula"], names, x)
        defined = np.flatnonzero(np.isfinite(value))[:count]
        table = np.column_stack([x[defined][:, [names.index(name) for name in inputs]], value[defined]])
        answer = x[defined, names.index(solved_for)]
        # Where the equation has several solutions, only rows of this one count.
        right = np.isclose(evaluate(law["law"], [*inputs, "target"], table), answer, rtol=1e-6)
        tables.append(np.column_stack([table, answer])[right])
    return [*inputs, "target"], tables


def problem(name: str) -> tuple[list[str], Array, Array]:
    if name in LAWS:
        names, (search, judge) = rows_of(LAWS[name])
        return names, search, judge
    x, y, names = pmlb(name)
    table = np.column_stack([x, y])[np.random.default_rng(7).permutation(len(y))]
    return names, table[:300], table[300:]


def solve(name: str, program: str, noise: float, seconds: float, threads: int) -> dict[str, Any]:
    names, search, judge = problem(name)
    x, y = search[:, :-1], search[:, -1]
    y = y + np.random.default_rng(len(name)).normal(0, 1, len(y)) * noise * y.std()
    start = time.perf_counter()
    if program == "keplaw":
        import keplaw  # noqa: PLC0415 - the rival runs without it

        found = keplaw.discover(x, y, names, seconds=seconds, threads=threads)
        formula, used = found.best.text, list(found.names)
    else:
        law = LAWS.get(name, {}).get("law", "")
        extra = [short for short, long in (("tanh", "tanh"), ("asin", "arcsin"), ("acos", "arccos")) if long in law]
        table = pysr(x, y, seconds, threads, extra)
        # Its own rule: the best score among the formulas with up to 1.5 times the lowest loss.
        good = table[table["loss"] <= 1.5 * table["loss"].min()]
        formula, used = pysr_text(str(good.loc[good["score"].fillna(0).idxmax()]["equation"]), y.std(), names), names
    taken = time.perf_counter() - start
    answer = judge[:, -1]
    misses = np.abs(evaluate(formula, used, judge[:, :-1]) - answer) / np.abs(answer)
    miss = float(np.median(np.where(np.isfinite(misses), misses, np.inf)))
    return {"name": name, "miss": min(miss, 1e300), "seconds": taken, "formula": formula}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--program", choices=["keplaw", "pysr"], default="keplaw")
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--at-once", type=int, default=1, help="problems at the same time")
    options = parser.parse_args()
    names = sorted([*LAWS, *STROGATZ])
    jobs = [(name, options.program, options.noise, options.seconds, options.threads) for name in names]
    out = DATA / f"laws-{options.program}-{options.noise}"
    results = list(run_all(solve, jobs, out, options.at_once))
    limit = 1e-6 if options.noise == 0 else options.noise
    for result in results:
        if result["miss"] >= limit:
            print(f"not found: {result['name']}: {result['formula'][:110]}")
    solved = sum(result["miss"] < limit for result in results)
    typical = np.median([result["seconds"] for result in results])
    print(f"{options.program}, noise {options.noise}: {solved} of {len(results)} laws, median {typical:.1f} s")


if __name__ == "__main__":
    main()
