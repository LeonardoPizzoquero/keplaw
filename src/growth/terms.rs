//! The terms that growth may add to a formula, with their values on a sample of the rows.

use rayon::prelude::*;
use std::collections::HashSet;
use std::f64::consts::PI;

use super::fit::Table;
use crate::expr::{Expr, Function};
use crate::linalg::norm;

/// Rows used to rank the terms, spread evenly over the table.
const SAMPLE: usize = 400;
const MOST: usize = 5000;

pub struct Terms {
    /// Rows of the sample.
    pub rows: Vec<usize>,
    pub exprs: Vec<Expr>,
    /// Values on the sample, term after term, each scaled to a mean square of one, and their squares.
    pub values: Vec<f32>,
    pub squares: Vec<f32>,
}

fn var(column: usize) -> Expr {
    Expr::Variable(column)
}

fn times(factors: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::product(factors.into_iter().collect())
}

fn range(values: &[f64]) -> (f64, f64) {
    values.iter().fold((f64::MAX, f64::MIN), |(low, high), v| (low.min(*v), high.max(*v)))
}

/// Sines and cosines of `argument` that make the given number of half turns over its range.
fn waves(argument: &Expr, (low, high): (f64, f64), half_turns: &[f64]) -> Vec<Expr> {
    let width = high - low;
    if width.is_nan() || width <= 0.0 || width.is_infinite() {
        return vec![];
    }
    let wave = |half_turns: &f64| {
        let inside = argument.clone().times(half_turns * PI / width);
        [Expr::call(Function::Sin, inside.clone()), Expr::call(Function::Cos, inside)]
    };
    half_turns.iter().flat_map(wave).collect()
}

fn single(column: usize, values: &[f64]) -> Vec<Expr> {
    let x = || var(column);
    let (low, high) = range(values);
    let width = high - low;
    let mut terms = waves(&x(), (low, high), &[0.5, 1.0, 2.0, 3.0, 4.0, 6.0]);
    for rate in [1.0, 3.0, 8.0] {
        terms.extend([-rate, rate].map(|rate| Expr::call(Function::Exp, x().times(rate / width))));
    }
    for middle in [0.1, 0.3, 0.5, 0.7, 0.9] {
        for steepness in [4.0, 12.0] {
            let slope = steepness / width;
            terms.push(Expr::call(Function::Tanh, x().times(slope).plus(-slope * (low + middle * width))));
        }
    }
    for distance in [0.05, 0.3, 1.0] {
        let above_low = || x().plus(distance * width - low);
        terms.push(above_low().fixed_power(-1.0));
        terms.push(x().times(-1.0).plus(distance * width + high).fixed_power(-1.0));
        terms.push(Expr::call(Function::Log, above_low()));
        terms.push(above_low().fixed_power(0.5));
    }
    terms
}

/// Terms of two inputs, most of them not symmetric.
fn double(i: usize, j: usize, columns: &[Vec<f64>]) -> Vec<Expr> {
    let power = |exponent: f64| times([var(i), var(j).fixed_power(exponent)]);
    let mut terms: Vec<Expr> = [-1.0, 0.5, -0.5, 2.0, -2.0].map(power).into();
    terms.push(times([var(i), Expr::call(Function::Log, var(j))]));
    let second = range(&columns[j]);
    if columns.len() <= 8 {
        terms.extend(waves(&var(j), second, &[1.0, 2.0]).into_iter().map(|wave| times([var(i), wave])));
        terms.push(times([var(i), Expr::call(Function::Exp, var(j).times(-2.0 / (second.1 - second.0)))]));
    }
    if i < j {
        let product = || times([var(i), var(j)]);
        terms.push(product());
        terms.push(Expr::sum(vec![var(i), var(j)]).fixed_power(-1.0));
        let values: Vec<f64> = columns[i].iter().zip(&columns[j]).map(|(a, b)| a * b).collect();
        let (low, high) = range(&values);
        terms.extend(waves(&product(), (low, high), &[1.0, 2.0, 3.0]));
        terms.push(Expr::call(Function::Exp, product().times(-2.0 / (high - low))));
        terms.push(product().fixed_power(0.5));
        terms.push(product().fixed_power(-1.0));
    }
    terms
}

fn triple(i: usize, j: usize, k: usize) -> Vec<Expr> {
    let mut terms = vec![times([var(i), var(j), var(k)])];
    for [a, b, c] in [[i, j, k], [i, k, j], [j, k, i]] {
        terms.push(times([var(a), var(b), var(c).fixed_power(-1.0)]));
        terms.push(times([var(c), var(a).fixed_power(-1.0), var(b).fixed_power(-1.0)]));
    }
    terms
}

fn all_terms(columns: &[Vec<f64>]) -> Vec<Expr> {
    let inputs = columns.len();
    let mut terms = vec![];
    for i in 0..inputs {
        terms.extend([1.0, 2.0, 0.5, -1.0, 3.0, -2.0, -0.5].map(|exponent| var(i).fixed_power(exponent)));
        terms.push(Expr::call(Function::Log, var(i)));
    }
    terms.extend((0..inputs).flat_map(|i| single(i, &columns[i])));
    for i in 0..inputs {
        terms.extend((0..inputs).filter(|&j| j != i).flat_map(|j| double(i, j, columns)));
    }
    if inputs <= 7 {
        for i in 0..inputs {
            for j in i + 1..inputs {
                terms.extend((j + 1..inputs).flat_map(|k| triple(i, j, k)));
            }
        }
    }
    terms.truncate(MOST);
    terms
}

impl Terms {
    pub fn new(table: &Table) -> Self {
        let total = table.target.len();
        let rows: Vec<usize> = (0..total).step_by(total.div_ceil(SAMPLE).max(1)).collect();
        let count = rows.len();
        let scaled = |term: &Expr| -> Option<Vec<f64>> {
            let values = term.evaluate(&table.columns, total);
            if values.iter().any(|v| !v.is_finite()) {
                return None;
            }
            let sample: Vec<f64> = rows.iter().map(|&row| values[row]).collect();
            let size = norm(&sample) / (count as f64).sqrt();
            (size > 1e-250 && size < 1e250).then(|| sample.iter().map(|v| v / size).collect())
        };
        let exprs = all_terms(&table.columns);
        let values: Vec<Option<Vec<f64>>> = exprs.par_iter().map(scaled).collect();
        let mut terms = Self { rows, exprs: vec![], values: vec![], squares: vec![] };
        let mut seen = HashSet::new();
        for (expr, values) in exprs.into_iter().zip(values) {
            let Some(values) = values else { continue };
            let mean = values.iter().sum::<f64>() / count as f64;
            if values.iter().all(|v| (v - mean).abs() < 1e-7) {
                continue;
            }
            let key: f64 = values.iter().enumerate().map(|(i, v)| v * ((i * 7919 % 101) as f64 - 50.3)).sum();
            if seen.insert((key.abs() * 1e5).round() as i64) {
                terms.values.extend(values.iter().map(|v| *v as f32));
                terms.squares.extend(values.iter().map(|v| (v * v) as f32));
                terms.exprs.push(expr);
            }
        }
        terms
    }

    pub fn sample(&self, values: &[f64]) -> Vec<f64> {
        self.rows.iter().map(|&row| values[row]).collect()
    }
}
