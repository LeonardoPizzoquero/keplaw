# keplaw

[![ci](https://github.com/LeonardoPizzoquero/keplaw/actions/workflows/ci.yml/badge.svg)](https://github.com/LeonardoPizzoquero/keplaw/actions/workflows/ci.yml)

**Finds the formula behind a table of numbers. Exact laws usually take a few seconds. Written in Rust, for the
command line, Python and AI agents.**

[Português](README.pt-BR.md)

Eight planets, their distance to the Sun and the length of their year:

```
$ keplaw examples/planets.csv
  size     R2  R2 on new rows  formula
     1  -0.001          -0.307  13000
     3  0.961           0.883  1810*distance_au
     4  0.981           0.888  69.5*distance_au**2
*    5  0.999           0.999  365.064*distance_au**1.5
...
period_days = 365.064*distance_au**1.5
```

That is Kepler's third law. Other programs for this task (*symbolic regression*) let random formulas compete and mutate.
keplaw calculates instead: it tests every pair of thousands of short expressions with linear algebra.

## Results

Compared with [PySR](https://github.com/MilesCranmer/PySR) 2.7.3 on the same data and the same computer (Ryzen 5 3500X), with 4 threads and
30 seconds per problem. Each test set was opened **once**, with the code frozen and the goal written before.

**Finding a known law.** 112 equations from Feynman's lectures, solved for another variable so that no program knows
them by heart, and 14 differential equations. A law counts if it also holds on ranges twice as wide.

| 126 laws | keplaw | PySR |
|---|---|---|
| exact numbers | **104** | 65 |
| numbers with 1% of error | **108** | 88 |
| median time, exact numbers | **1.1 s** | 30 s |

**Predicting rows of real tables.** 27 tables without a known law, from vineyards to concrete. A win is a median R² on hidden
rows that is higher by more than 0.01.

| 27 tables | wins | losses | ties |
|---|---|---|---|
| keplaw against PySR | **14** | 5 | 8 |
| keplaw against a linear regression | **14** | 8 | 5 |
| keplaw against LightGBM (19 larger tables) | 6 | **7** | 6 |

The formulas had 20 symbols in the median, those of PySR 31.

**The released version.** After these tests the code was rewritten for readers, and a few defects were fixed. Version 0.1.0
then ran the same tests again: 112 laws with exact numbers (median 3 seconds), 115 with 1% of error, and 15 wins, 4 losses
and 8 ties against PySR on the tables, with 13 symbols in the median. These data were known by then, so this only shows
that nothing got worse.

### Limits

- **On messy tables the lead over PySR may be luck.** With 14 wins and 5 losses, chance alone gives a gap like this in
  about 6% of cases. An earlier version lost to PySR on 21 other tables, 1 to 8.
- **30 seconds is short for PySR.** It keeps improving with time; longer runs were not compared.
- **A formula is not always the best tool.** On 8 of the 27 tables a plain linear regression predicted better.
- Long laws with several functions inside each other are often missed.
- Up to about 10 input columns work well. With more, choose the likely ones with `--inputs`.
- Larger tables are searched on 2,000 random rows.

## Install

```bash
pip install keplaw            # Python 3.11 or newer; brings the command too
```

Programs without Python are on the [releases page](https://github.com/LeonardoPizzoquero/keplaw/releases). With Rust:
`cargo install --git https://github.com/LeonardoPizzoquero/keplaw`.

## Use

```bash
keplaw table.csv --target force --inputs mass,distance --seconds 30
```

The table needs a header line. It may have commas, tabs or semicolons (then with decimal commas). `--json` prints JSON.

```python
import keplaw

found = keplaw.discover(X, y, seconds=30)  # NumPy, pandas, Polars, lists or a dictionary of columns
found.best.text  # "9.8*mass/distance**2"
found.is_exact  # does it fit every row?
found.predict(X_new)
for formula in found.formulas:  # from short to accurate
    print(formula.size, formula.error_on_new_rows, formula.text)
```

In Rust: [`keplaw::discover`](src/lib.rs).

### With AI agents

```bash
pip install "keplaw[mcp]"
claude mcp add keplaw -- keplaw mcp
```

The tools `find_formula_in_file` and `find_formula` return formulas with their error on new rows. There is also
[`llms.txt`](llms.txt) and a [skill](skills/keplaw/SKILL.md).

## How it works

1. **Direct search.** A library holds thousands of short expressions of the inputs: powers, differences, sines,
   exponentials. If `f` and `g` are two of them, linear algebra gives the best `a`, `b` and `c` of `y = a + b·f + c·g`
   without trying values, and a few matrix products do it for all pairs at once. With logarithms, the same step finds
   products such as `y = a · x₁^p · x₂^q · f^r`. It runs again after undoing a root, an inverse or a logarithm around
   the formula.
2. **Guided growth**, if nothing fits exactly. The derivative of the result with respect to each part of a formula shows
   where a new term would explain most of the remaining error. The best changes are kept, and all numbers are fitted
   again.
3. **Choice.** Every formula in the list must earn its length, on rows left out of its own fit. Formulas that would jump
   or divide by zero between the known rows are dropped.

## Reproduce

```bash
python benchmarks/laws.py                    # and with --noise 0.01, --program pysr
python benchmarks/tables.py                  # then --program pysr, then --compare
```

The scripts download the tables from [PMLB](https://github.com/EpistasisLab/pmlb) and the
[UCI repository](https://archive.ics.uci.edu). The equations come from the
[AI Feynman](https://arxiv.org/abs/1905.11481) database.

## License

[MIT](LICENSE)
