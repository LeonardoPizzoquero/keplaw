"""What both benchmarks share: downloads, reading formulas back, and the rival."""

from __future__ import annotations

import gzip
import json
import os
import re
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

DATA = Path(".data")
PMLB = "https://github.com/EpistasisLab/pmlb/raw/master/datasets/{0}/{0}.tsv.gz"
FUNCTIONS = {
    **{name: getattr(np, name) for name in ("sin", "cos", "exp", "sqrt", "tanh", "arcsin", "arccos", "log", "abs")},
    "square": np.square,
    "ln": np.log,
    "pi": np.pi,
}


def download(url: str, name: str) -> Path:
    path = DATA / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
    return path


def pmlb(name: str) -> tuple[Array, Array, list[str]]:
    """Inputs, target and names of the inputs of a table of the Penn Machine Learning Benchmarks."""
    with gzip.open(download(PMLB.format(name), f"pmlb/{name}.tsv.gz"), "rt") as lines:
        header = next(lines).strip().split("\t")
        table = np.array([[float(cell) for cell in line.split("\t")] for line in lines if line.strip()])
    target = header.index("target")
    names = [name for name in header if name != "target"]
    return np.delete(table, target, axis=1), table[:, target], names


def evaluate(formula: str, names: Sequence[str], x: Array) -> Array:
    """The values of a formula. They are not finite where it is not defined."""
    with np.errstate(all="ignore"):
        values = eval(formula, dict(FUNCTIONS), {name: x[:, i] for i, name in enumerate(names)})
        return np.asarray(values * np.ones(len(x)), dtype=float)


def pysr(x: Array, y: Array, seconds: float, threads: int, extra: Sequence[str] = ()) -> Any:
    """The hall of fame of PySR, with settings that follow its tuning guide. The target is scaled to spread 1."""
    os.environ["PYTHON_JULIACALL_THREADS"] = str(threads)
    os.environ["PYTHON_JULIACALL_HANDLE_SIGNALS"] = "yes"
    from pysr import PySRRegressor  # noqa: PLC0415 - starts Julia

    waves = ("sin", "cos", "exp", "log")
    model = PySRRegressor(
        niterations=10**7,
        timeout_in_seconds=seconds,
        populations=3 * threads,
        population_size=40,
        ncycles_per_iteration=300,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sqrt", "exp", "log", "sin", "cos", "square", *extra],
        nested_constraints={outer: dict.fromkeys(waves, 0) for outer in waves},
        maxsize=35,
        precision=64,
        parallelism="multithreading",
        early_stop_condition="stop_if(loss, complexity) = loss < 1e-20",
        progress=False,
        verbosity=0,
        temp_equation_file=True,
    )
    model.fit(x, y / y.std(), variable_names=[f"v{i}" for i in range(x.shape[1])])
    return model.equations_


def pysr_text(equation: str, scale: float, names: Sequence[str]) -> str:
    named = re.sub(r"\bv(\d+)\b", lambda match: names[int(match[1])], equation)
    return f"{scale!r}*({named.replace('^', '**')})"


def run_all(work: Callable[..., Any], jobs: Sequence[tuple[Any, ...]], out: Path, at_once: int) -> Iterator[Any]:
    """The results of all jobs, in order. Finished ones are read from ``out``, so a run can be continued."""
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / ("-".join(str(part) for part in job[:2]) + ".json") for job in jobs]
    open_jobs = [(job, path) for job, path in zip(jobs, paths, strict=True) if not path.exists()]
    with ProcessPoolExecutor(at_once) as pool:
        for _, path, result in pool.map(_run, [(work, job, path) for job, path in open_jobs]):
            print(f"  {path.stem}: {json.dumps(result)[:150]}", flush=True)
    for path in paths:
        yield json.loads(path.read_text(encoding="utf-8"))


def _run(task: tuple[Callable[..., Any], tuple[Any, ...], Path]) -> tuple[None, Path, Any]:
    work, job, path = task
    result = work(*job)
    path.write_text(json.dumps(result), encoding="utf-8")
    return None, path, result
