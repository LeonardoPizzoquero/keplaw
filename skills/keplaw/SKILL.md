---
name: keplaw
description: Find the formula behind a table of numbers with keplaw (symbolic regression). Use when the user has measurements, a CSV or two or more columns of numbers and asks for an equation, a law, a formula, a curve fit with an unknown shape, or how one quantity depends on others.
---

# Find a formula with keplaw

1. Look at the table first: which column is the target, and which columns could cause it? Leave out identifiers and
   columns that were computed from the target.
2. Run it (install with `pip install keplaw`):

   ```bash
   keplaw table.csv --target y --inputs a,b,c --json
   ```

3. Read the result:
   - `is_exact: true`: the formula fits every row. Say so, and give the formula and the range of the data.
   - `is_exact: false`: it is an approximation. Give the best formula and its R² on new rows
     (`1 - error_on_new_rows²`), and a shorter one from the list if it is nearly as good.
4. Check that it makes sense: units, signs, and what happens for very small and very large inputs. A number such as
   9.81 or 6.283 may be a known constant; say it is a guess.
5. If only prediction matters, compare with a linear model and gradient boosting before you recommend the formula.

Never call a formula a law of nature because it fits. With fewer than 30 rows, many formulas fit.
