//! The changes worth trying on one formula.

use std::collections::HashSet;

use super::LONGEST;
use super::fit::{Fit, Table};
use super::terms::Terms;
use crate::expr::{Expr, Slopes};
use crate::kernel::multiply_transposed;
use crate::linalg::{dot, norm, orthonormal, project_out};

/// Most additions tried for one formula, and for one node of it.
const ADDITIONS: usize = 28;
const ADDITIONS_PER_NODE: usize = 4;
/// Steps that a changed formula gets to find its numbers.
const FIT_STEPS: usize = 8;

pub struct Expander<'a> {
    table: &'a Table,
    terms: Terms,
}

#[derive(Default)]
pub struct Expansion {
    pub fits: Vec<Fit>,
    /// Shapes tried, whether they were any good or not.
    pub shapes: Vec<String>,
}

/// A place in the formula where a term may join.
struct Site<'a> {
    node: usize,
    /// `s (1 + c h)` instead of `s + c h`.
    multiplies: bool,
    inside_function: bool,
    /// How the result moves with the term, on the sample.
    effect: Vec<f64>,
    expr: &'a Expr,
}

struct Addition {
    gain: f64,
    node: usize,
    multiplies: bool,
    term: usize,
    scale: f64,
}

/// For every node, parents first: is it inside a function?
fn inside_function(expr: &Expr) -> Vec<bool> {
    fn walk(expr: &Expr, inside: bool, out: &mut Vec<bool>) {
        out.push(inside);
        match expr {
            Expr::Number(_) | Expr::Variable(_) => {}
            Expr::Call(_, inner) => walk(inner, true, out),
            Expr::Power { base, .. } => walk(base, inside, out),
            Expr::Sum(parts) | Expr::Product(parts) => parts.iter().for_each(|part| walk(part, inside, out)),
        }
    }
    let mut out = vec![];
    walk(expr, false, &mut out);
    out
}

impl<'a> Expander<'a> {
    pub fn new(table: &'a Table) -> Self {
        Self { table, terms: Terms::new(table) }
    }

    /// Fits all promising changes whose shape is not in `seen`.
    pub fn expand(&self, fit: &Fit, seen: &HashSet<String>) -> Expansion {
        let values = fit.expr.evaluate_nodes(&self.table.columns, self.table.target.len());
        let slopes = fit.expr.differentiate(&values);
        let mut changed = vec![];
        if fit.size < LONGEST - 2 && !self.terms.exprs.is_empty() {
            let Some(additions) = self.additions(&fit.expr, &values, &slopes) else { return Expansion::default() };
            changed.extend(additions);
        }
        changed.extend(simplifications(&fit.expr, &values));
        let mut tried = HashSet::new();
        let mut fits = vec![];
        for expr in changed {
            let shape = expr.shape();
            if expr.size() > LONGEST || expr.is_steep() || seen.contains(&shape) || !tried.insert(shape) {
                continue;
            }
            fits.extend(self.table.fit(expr, FIT_STEPS).filter(|fit| fit.error < 1.0));
        }
        Expansion { fits, shapes: tried.into_iter().collect() }
    }

    /// Terms that would explain most of what the formula leaves, after all its numbers move along.
    /// `None` if it leaves nothing.
    fn additions(&self, expr: &Expr, values: &[Vec<f64>], slopes: &Slopes) -> Option<Vec<Expr>> {
        let sample = |values: &[f64]| self.terms.sample(values);
        let numbers = orthonormal(slopes.numbers.iter().map(|slope| sample(slope)), 1e-7);
        let missing: Vec<f64> = self.table.target.iter().zip(&values[0]).map(|(y, value)| y - value).collect();
        let mut missing = sample(&missing);
        project_out(&mut missing, &numbers);
        let size = norm(&missing);
        if size.is_nan() || size <= 0.0 {
            return None;
        }
        missing.iter_mut().for_each(|v| *v /= size);
        let sites = self.sites(expr, values, slopes);
        let mut additions = self.rank(&sites, &numbers, &missing, size);
        additions.sort_by(|a, b| b.gain.total_cmp(&a.gain));
        additions.truncate(ADDITIONS);
        Some(additions.iter().map(|addition| self.apply(expr, addition)).collect())
    }

    fn sites<'e>(&self, expr: &'e Expr, values: &[Vec<f64>], slopes: &Slopes) -> Vec<Site<'e>> {
        let inside = inside_function(expr);
        let mut sites = vec![];
        for (node, part) in expr.nodes().into_iter().enumerate() {
            let effect = self.terms.sample(&slopes.nodes[node]);
            if effect.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let scaled = effect.iter().zip(self.terms.sample(&values[node])).map(|(a, b)| a * b).collect();
            let site =
                |multiplies, effect| Site { node, multiplies, inside_function: inside[node], effect, expr: part };
            sites.push(site(false, effect));
            if !matches!(part, Expr::Number(_)) {
                sites.push(site(true, scaled));
            }
        }
        sites
    }

    /// The best terms of every site.
    ///
    /// With `w` the effect of a site and `h` a term, the change shows as `w h`. What it explains needs the products of
    /// `w h` with what is missing and with the directions of the numbers: all are products of `h` with a fixed vector.
    fn rank(&self, sites: &[Site], numbers: &[Vec<f64>], missing: &[f64], size: f64) -> Vec<Addition> {
        let rows = missing.len();
        let width = numbers.len() + 1;
        let scales: Vec<f64> =
            sites.iter().map(|site| (norm(&site.effect) / (rows as f64).sqrt()).max(1e-300)).collect();
        let mut directions = Vec::with_capacity(sites.len() * width * rows);
        let mut weights = Vec::with_capacity(sites.len() * rows);
        for (site, scale) in sites.iter().zip(&scales) {
            for direction in std::iter::once(missing).chain(numbers.iter().map(Vec::as_slice)) {
                directions.extend(site.effect.iter().zip(direction).map(|(w, d)| (w / scale * d) as f32));
            }
            weights.extend(site.effect.iter().map(|w| ((w / scale) * (w / scale)) as f32));
        }
        let count = self.terms.exprs.len();
        let mut along = vec![0f32; count * sites.len() * width];
        let mut lengths = vec![0f32; count * sites.len()];
        multiply_transposed(&self.terms.values, &directions, rows, &mut along, sites.len() * width);
        multiply_transposed(&self.terms.squares, &weights, rows, &mut lengths, sites.len());

        let price = (rows as f64).ln() / rows as f64 * 0.5;
        let mut additions = vec![];
        for (s, site) in sites.iter().enumerate() {
            let judge = |term: usize| {
                let start = (term * sites.len() + s) * width;
                let (with_missing, with_numbers) = (along[start], &along[start + 1..start + width]);
                let length = lengths[term * sites.len() + s];
                // What is left of the change after the numbers that the formula has already.
                let new = length - dot(with_numbers, with_numbers);
                if new.is_nan() || new <= 1e-3 * length {
                    return None;
                }
                let share = f64::from(with_missing * with_missing / new);
                let gain = share - price * (self.terms.exprs[term].size() + 3) as f64;
                let scale = f64::from(with_missing) / f64::from(new) * size / scales[s];
                (gain > 0.0).then_some(Addition { gain, node: site.node, multiplies: site.multiplies, term, scale })
            };
            let mut best: Vec<Addition> = (0..count).filter_map(judge).collect();
            best.sort_by(|a, b| b.gain.total_cmp(&a.gain));
            best.truncate(ADDITIONS_PER_NODE);
            // A function inside a function is hard to fit and hard to read.
            best.retain(|addition| !(site.inside_function && self.terms.exprs[addition.term].has_function()));
            debug_assert!(!site.multiplies || !matches!(site.expr, Expr::Number(_)));
            additions.extend(best);
        }
        additions
    }

    fn apply(&self, expr: &Expr, addition: &Addition) -> Expr {
        let term = &self.terms.exprs[addition.term];
        // The library holds scaled values.
        let sample = self.terms.sample(&term.evaluate(&self.table.columns, self.table.target.len()));
        let scale = addition.scale / (norm(&sample) / (sample.len() as f64).sqrt());
        let scaled = term.clone().times(scale);
        expr.replace_at(addition.node, &|node| {
            if addition.multiplies {
                Expr::product(vec![node.clone(), scaled.clone().plus(1.0)])
            } else {
                Expr::sum(vec![node.clone(), scaled.clone()])
            }
        })
    }
}

/// Shorter versions of a formula, and versions with a simple power around one part.
fn simplifications(expr: &Expr, values: &[Vec<f64>]) -> Vec<Expr> {
    let mut simpler = vec![];
    for (position, node) in expr.nodes().into_iter().enumerate() {
        let is_number = matches!(node, Expr::Number(_));
        let mean = values[position].iter().sum::<f64>() / values[position].len() as f64;
        if !is_number && mean.is_finite() {
            simpler.push(expr.replace_at(position, &|_| Expr::Number(mean)));
        }
        let parts = match node {
            Expr::Number(_) | Expr::Variable(_) => 0,
            Expr::Call(..) | Expr::Power { .. } => 1,
            Expr::Sum(parts) | Expr::Product(parts) => parts.len(),
        };
        for removed in 0..parts {
            let without = |parts: &[Expr]| -> Vec<Expr> {
                parts.iter().enumerate().filter(|(i, _)| *i != removed).map(|(_, part)| part.clone()).collect()
            };
            simpler.push(expr.replace_at(position, &|node| match node {
                Expr::Call(_, inner) | Expr::Power { base: inner, .. } => (**inner).clone(),
                Expr::Sum(terms) => Expr::sum(without(terms)),
                Expr::Product(factors) => Expr::product(without(factors)),
                other => other.clone(),
            }));
        }
        if !is_number {
            let powers = [2.0, 0.5, -1.0].map(|e| expr.replace_at(position, &|node| node.clone().fixed_power(e)));
            simpler.extend(powers);
        }
    }
    simpler
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::Function;

    #[test]
    fn finds_the_missing_factor() {
        let x: Vec<f64> = (0..200).map(|i| 1.0 + f64::from(i * 37 % 200) / 50.0).collect();
        let z: Vec<f64> = (0..200).map(|i| 1.0 + f64::from(i * 71 % 200) / 50.0).collect();
        let y = x.iter().zip(&z).map(|(x, z)| (0.8 * x).sin() * (1.0 + 0.5 * z)).collect();
        let table = Table::new(vec![x, z], y);
        let start = Expr::call(Function::Sin, Expr::Variable(0).times(0.8)).times(2.0);
        let fit = table.fit(start, 10).unwrap();
        assert!(fit.error > 0.1);
        let expansion = Expander::new(&table).expand(&fit, &HashSet::new());
        assert!(expansion.fits.iter().any(|fit| fit.error < 1e-6));
    }

    #[test]
    fn simplifies_by_leaving_parts_out() {
        let expr = Expr::sum(vec![Expr::Variable(0), Expr::Variable(1)]);
        let values = expr.evaluate_nodes(&[vec![1.0], vec![2.0]], 1);
        let simpler = simplifications(&expr, &values);
        assert!(simpler.contains(&Expr::Variable(0)) && simpler.contains(&Expr::Variable(1)));
    }
}
