# AGENTS.md

Guidance for AI coding agents (and humans) working **on** this repository.
To **use** keplaw as a tool, read [`llms.txt`](llms.txt) and the [skill](skills/keplaw/SKILL.md).

## Project in one paragraph

keplaw finds formulas that explain one column of a table from the others (symbolic regression). It is a Rust library
with a command, Python bindings and an MCP server. It does not use evolution. First, the *direct search* tests every
pair of a library of short expressions against the target with linear algebra. If nothing fits exactly, *guided
growth* improves the best formulas: derivatives tell where in a formula a new term would explain most of the error.

## Checks (all must pass before a commit)

| Command | What it checks |
|---|---|
| `cargo fmt --all --check` | formatting |
| `cargo clippy --workspace --all-targets -- -D warnings` | lint |
| `cargo test --release` | Rust tests; without `--release` they take many minutes |
| `pip install -e ".[mcp,dev]"` then `pytest` | Python tests; install again after a change in Rust |
| `ruff check . && ruff format --check . && mypy` | Python lint, formatting, types |

After a change to the search, also run the benchmarks (one to two hours):
`python benchmarks/laws.py`, the same with `--noise 0.01`, and `python benchmarks/tables.py`.

On Windows, set `CARGO_TARGET_DIR` to a short path if the linker cannot open a file.

## Layout

| Path | Contents |
|---|---|
| `src/lib.rs` | public API: checks, the order of the two searches, the choice of the best formula |
| `src/expr.rs` | formulas as trees: simplify, write, evaluate, differentiate |
| `src/direct/mod.rs` | direct search: sums in plain space, products in the space of logarithms |
| `src/direct/library.rs`, `block.rs` | the short expressions it combines |
| `src/direct/pairs.rs`, `src/kernel.rs` | all pairs against all targets; the only `unsafe` code is in `kernel.rs` |
| `src/direct/problem.rs`, `transform.rs` | powers that multiply everything; functions around the formula |
| `src/growth/mod.rs` | guided growth, and which formulas are shown |
| `src/growth/expand.rs`, `terms.rs` | the changes tried on a formula |
| `src/growth/fit.rs` | fits numbers (Levenberg-Marquardt), rounds them, weighs length against accuracy |
| `src/growth/front.rs`, `caution.rs` | best formulas per length; rejects formulas that are absurd between rows |
| `src/csv.rs`, `names.rs`, `rows.rs`, `cli.rs` | tables, names of columns, sampling, the command |
| `python/` | bindings, Python API, MCP server and their tests |
| `benchmarks/` | laws with a known answer and real tables, with PySR as rival |

## Conventions

- **Same input, same result.** No random numbers without a fixed seed. Only the time limit may change a result, and
  `expansions` removes that.
- **Never oversell a formula.** `is_exact` needs at least 30 rows and an error below the tolerance. The error on new
  rows is always reported next to the error on known rows.
- **Benchmark honesty.** The laws and tables in `benchmarks/` have been opened, so they are development data now: a
  better score there proves nothing new. A new claim needs data that nobody looked at, a goal written before the run,
  and one run. Report where keplaw loses.
- `unsafe` stays in `src/kernel.rs`, each with a `SAFETY` comment and a test.
- English in code and documentation; `README.pt-BR.md` mirrors `README.md`. Conventional Commits.

## Definition of done

1. All checks pass. 2. New behaviour has tests; fixes have a regression test. 3. README (both languages), `llms.txt`
and the skill are updated if the command or the API changed.
