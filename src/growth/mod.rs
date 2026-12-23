//! Guided growth: improves whole formulas instead of trying random changes.
//!
//! The derivative of the result with respect to a node says how a change of that node would show in the result.
//! With it, one matrix product tells for every node `s` and every term `h` of a library how much of the remaining
//! error `s + c h` or `s (1 + c h)` would explain. The best changes are made, and then all numbers are fitted again.

mod caution;
mod expand;
mod fit;
mod front;
mod terms;

use rayon::prelude::*;
use std::collections::HashSet;

use self::caution::Caution;
use self::expand::Expander;
pub use self::fit::{Fit, Table, balance};
use self::front::Front;
use crate::clock::Clock;
use crate::expr::{Expr, Function};

/// No formula gets longer than this many symbols.
pub const LONGEST: usize = 40;
/// Formulas expanded at the same time.
const BATCH: usize = 8;

/// A formula and its error on rows left out of its own fit.
pub struct Checked {
    pub fit: Fit,
    pub error_on_new_rows: f64,
}

pub struct Limits<'a> {
    pub clock: &'a Clock,
    /// Stop as soon as the error is below this.
    pub tolerance: f64,
    /// Stop after expanding this many formulas.
    pub expansions: usize,
}

/// Grows formulas from `seeds` and returns the best of every useful length, shortest first.
pub fn grow(table: &Table, seeds: Vec<Expr>, limits: &Limits) -> Vec<Checked> {
    let caution = Caution::new(table);
    let expander = Expander::new(table);
    let mut front = Front::new();
    let mut seen: HashSet<String> = HashSet::new();
    let start: Vec<Fit> = seeds
        .into_iter()
        .chain(simplest(table))
        .collect::<Vec<_>>()
        .into_par_iter()
        .filter(|expr| expr.size() <= LONGEST + 25)
        .filter_map(|expr| table.fit(expr, 12))
        .collect();
    // Formulas that are too long are not kept, but the best few may become shorter ones.
    let mut too_long: Vec<Fit> = vec![];
    for fit in start {
        seen.insert(fit.expr.shape());
        if fit.size > LONGEST { too_long.push(fit) } else { front.offer(fit, table, &caution) }
    }
    too_long.sort_by(|a, b| a.error.total_cmp(&b.error));
    too_long.truncate(4);
    let mut expansions = 0;
    while !limits.clock.is_over() && expansions < limits.expansions && front.best_error(LONGEST) >= limits.tolerance {
        let mut batch = std::mem::take(&mut too_long);
        while batch.len() < BATCH {
            let Some(fit) = front.next() else { break };
            batch.push(fit);
        }
        if batch.is_empty() {
            break;
        }
        expansions += batch.len();
        let expand = |fit: &Fit| {
            if limits.clock.is_over() { expand::Expansion::default() } else { expander.expand(fit, &seen) }
        };
        let expanded: Vec<_> = batch.par_iter().map(expand).collect();
        for expansion in expanded {
            seen.extend(expansion.shapes);
            expansion.fits.into_iter().for_each(|fit| front.offer(fit, table, &caution));
        }
    }
    choose(table, front)
}

/// A line in every input, and an exponential if the target allows one.
fn simplest(table: &Table) -> Vec<Expr> {
    let mean = table.target.iter().sum::<f64>() / table.target.len() as f64;
    let positive = table.target.iter().all(|y| *y > 0.0);
    let mut simplest = vec![];
    for column in 0..table.columns.len() {
        let input = Expr::Variable(column);
        simplest.push(input.clone().times(1e-3 * table.spread).plus(mean));
        if positive {
            simplest.push(Expr::call(Function::Exp, input.times(1e-6).plus(mean.ln())));
        }
    }
    simplest
}

/// For every length, the formula that best predicts rows left out of its own fit; then only those that are worth
/// their length.
fn choose(table: &Table, front: Front) -> Vec<Checked> {
    let rows = table.target.len();
    let folds = match rows {
        0..25 => rows,
        25..300 => 10,
        _ => 5,
    };
    let part = |fold: usize, inside: bool| {
        let chosen: Vec<usize> = (0..rows).filter(|row| (row % folds == fold) == inside).collect();
        let pick = |values: &Vec<f64>| chosen.iter().map(|&row| values[row]).collect();
        Table::new(table.columns.iter().map(pick).collect(), pick(&table.target))
    };
    let parts: Vec<(Table, Table)> = (0..folds).map(|fold| (part(fold, false), part(fold, true))).collect();
    let check = |fit: Fit| {
        // With so few rows, a fit without some of them says nothing.
        if rows < 8 {
            return Checked { error_on_new_rows: fit.error.max(1e-15), fit };
        }
        let missed = |(rest, left_out): &(Table, Table)| {
            rest.fit(fit.expr.clone(), 6).map_or(f64::INFINITY, |again| left_out.squared_error(&again.expr))
        };
        let total: f64 = parts.iter().map(missed).sum();
        Checked { error_on_new_rows: (total / rows as f64).sqrt() / table.spread, fit }
    };
    let mut all: Vec<Checked> =
        front.into_best(4).into_par_iter().map(check).filter(|checked| checked.error_on_new_rows.is_finite()).collect();
    all.sort_by(|a, b| a.fit.size.cmp(&b.fit.size).then(a.error_on_new_rows.total_cmp(&b.error_on_new_rows)));
    let (mut lowest_error, mut lowest_cost) = (f64::MAX, f64::MAX);
    all.retain(|checked| {
        let cost = checked.fit.description_length(rows, 0.5);
        let better = checked.error_on_new_rows < lowest_error * 0.995 && cost < lowest_cost;
        if better {
            (lowest_error, lowest_cost) = (checked.error_on_new_rows, cost);
        }
        better
    });
    all.into_par_iter().map(|checked| Checked { fit: table.round(checked.fit), ..checked }).collect()
}
