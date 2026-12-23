//! The direct search: no evolution and no random steps, only a large library of short expressions and linear algebra.
//!
//! In plain space it finds `y = a + b f + c g`, and in the space of logarithms `y = a * x1^p * x2^q * ... * f^r * g^s`,
//! for every pair `f`, `g` of the library, with all numbers solved exactly. The same search runs on the target
//! after undoing a root, an inverse, a logarithm and other functions around the formula.

mod block;
mod library;
mod pairs;
mod problem;
mod transform;

use rayon::prelude::*;
use std::collections::BTreeMap;

use self::block::{Block, SAMPLE, monomial_expr, monomial_value, tune};
use self::library::{Depth, Library};
use self::pairs::{Match, Units, match_pairs};
pub use self::problem::Found;
use self::problem::{Powers, Problem, better};
use self::transform::{Transform, undo_all};
use crate::clock::Clock;
use crate::expr::{Expr, Function};
use crate::linalg::{dot, least_squares, norm, orthonormal, project_out};

/// An error this small means that the formula fits; no need to look for a simpler variant of it.
const FITS: f64 = 1e-6;
/// Pairs that leave less than this share of the target are candidates for an exact formula.
const PRACTICALLY_ALL: f32 = 3e-6;
/// With fewer rows almost anything fits, so a perfect fit says little.
pub const ENOUGH_ROWS: usize = 30;

pub struct Outcome {
    pub found: Vec<Found>,
    /// The cheapest formula that explains everything, if there is one.
    pub exact: Option<Found>,
}

/// Runs the quick pass, and the deep one if the quick one came close.
pub fn search(columns: &[Vec<f64>], target: &[f64], tolerance: f64, clock: &Clock) -> Outcome {
    let problem = Problem::new(columns, target, tolerance);
    let all: Vec<usize> = (0..columns.len()).collect();
    let (nothing, powers) = (vec![], problem.separable_powers());
    let rest: Vec<usize> = all.iter().copied().filter(|i| !powers.iter().any(|(column, _)| column == i)).collect();
    let mut found: Vec<Found> = vec![];
    let mut is_exact = false;
    for depth in [Depth::Quick, Depth::Deep] {
        let best = found.iter().map(|f| f.error).fold(1.0, f64::min);
        if depth == Depth::Deep && (problem.real_rows < ENOUGH_ROWS || best > 0.05) {
            break;
        }
        if !powers.is_empty() && !rest.is_empty() {
            is_exact = Search::new(&problem, &rest, &powers, depth, clock).run(&mut found);
        }
        is_exact =
            is_exact || (!clock.is_over() && Search::new(&problem, &all, &nothing, depth, clock).run(&mut found));
        if is_exact || clock.is_over() {
            break;
        }
    }
    let is_exact = is_exact && problem.real_rows >= ENOUGH_ROWS;
    let shortest = found.iter().filter(|f| f.error < tolerance).min_by(|a, b| a.cost.total_cmp(&b.cost));
    let exact = shortest.filter(|_| is_exact).cloned();
    Outcome { found, exact }
}

/// The target of a search in logarithms: `transform(shift + sign * product)`.
struct LogTarget {
    transform: &'static Transform,
    shift: f64,
    sign: f64,
    product: Vec<f64>,
    logs: Vec<f64>,
}

/// The target of a search in plain space: `transform(sum / monomial)`.
struct PlainTarget {
    transform: &'static Transform,
    /// Position among the monomials of the library.
    monomial: Option<usize>,
    sum: Vec<f64>,
}

impl PlainTarget {
    fn is_simple(&self, monomials: usize) -> bool {
        self.monomial.is_none_or(|i| self.transform.with_many_powers && i < monomials)
    }
}

struct Search<'a> {
    problem: &'a Problem,
    clock: &'a Clock,
    depth: Depth,
    library: Library,
    /// Powers that multiply the formula, and what they are worth on every row.
    powers: &'a Powers,
    powers_value: Vec<f64>,
    powers_cost: f32,
    /// The target after undoing each function around the formula.
    insides: Vec<(&'static Transform, Vec<f64>)>,
    /// Logarithms of the inputs that are never zero.
    input_logs: Vec<(usize, Vec<f64>)>,
    ones: Vec<f64>,
}

fn logs(values: &[f64]) -> Vec<f64> {
    values.iter().map(|v| v.abs().ln()).collect()
}

fn is_odd(exponent: f64) -> bool {
    exponent.fract() == 0.0 && exponent as i64 % 2 != 0
}

/// A power that a person would find in a law: whole or half.
fn power(base: Expr, exponent: f64) -> Expr {
    Expr::power(base, exponent, (exponent * 2.0).fract() != 0.0)
}

fn odd_exponent_cost(exponent: f64) -> f32 {
    if (exponent * 2.0).fract() == 0.0 { 0.0 } else { 3.0 }
}

impl<'a> Search<'a> {
    fn new(problem: &'a Problem, columns: &[usize], powers: &'a Powers, depth: Depth, clock: &'a Clock) -> Self {
        let powers_value: Vec<f64> = problem.rows.iter().map(|row| monomial_value(powers, row)).collect();
        let target: Vec<f64> = problem.target.iter().zip(&powers_value).map(|(y, p)| y / p).collect();
        let nonzero = columns.iter().filter(|&&i| problem.columns[i].iter().all(|v| *v != 0.0));
        Self {
            problem,
            clock,
            depth,
            library: Library::new(&problem.rows, columns, depth),
            powers,
            powers_value,
            powers_cost: powers.iter().map(|(_, exponent)| 0.5 + exponent.abs() as f32 * 0.5).sum(),
            insides: undo_all(&target, !powers.is_empty()),
            input_logs: nonzero.map(|&i| (i, logs(&problem.columns[i]))).collect(),
            ones: vec![1.0; problem.target.len()],
        }
    }

    /// Adds what it finds to `found`, and stops as soon as something explains everything.
    fn run(&self, found: &mut Vec<Found>) -> bool {
        if self.clock.is_over() {
            return false;
        }
        self.products(found) || (!self.clock.is_over() && self.sums(found))
    }

    fn has_exact(&self, found: &[Found]) -> bool {
        found.iter().any(|f| f.error < self.problem.tolerance)
    }

    fn keep(&self, new: Vec<Found>, found: &mut Vec<Found>) -> bool {
        let exact = self.has_exact(&new);
        found.extend(new);
        exact
    }

    fn values(&self, blocks: &[Block]) -> Vec<Vec<f64>> {
        blocks.iter().map(|block| self.problem.rows.iter().map(|row| block.node.value(row)).collect()).collect()
    }

    /// The whole formula, from its inside.
    fn finish(&self, transform: &Transform, values: &[f64], inside: Expr, cost: f32) -> Found {
        let predicted: Vec<f64> =
            values.iter().zip(&self.powers_value).map(|(z, power)| (transform.apply)(*z) * power).collect();
        Found {
            error: self.problem.error(&predicted),
            expr: Expr::product(vec![monomial_expr(self.powers), (transform.wrap)(inside)]),
            cost: cost + transform.cost + self.powers_cost,
        }
    }

    // ---------- Products: linear algebra on the logarithms.

    fn products(&self, found: &mut Vec<Found>) -> bool {
        let targets = self.log_targets();
        if self.keep(targets.iter().filter_map(|t| self.fit_product(t, &[])).collect(), found) {
            return true;
        }
        // The powers of the inputs are part of every fit, so they are taken out of everything before the search.
        let inputs = self.input_logs.iter().map(|(_, logs)| logs[..SAMPLE].to_vec());
        let basis = orthonormal(std::iter::once(self.ones[..SAMPLE].to_vec()).chain(inputs), 1e-9);
        let factors = self.library.factors.par_iter().enumerate().map(|(i, block)| (i, logs(&block.values)));
        let factors = Units::new(factors, &basis);
        let units = Units::new(targets.par_iter().enumerate().map(|(i, t)| (i, &t.logs)), &basis);
        if units.is_empty() {
            return false;
        }
        let fit = |target: usize, blocks: &[Block]| self.fit_product(&targets[target], blocks);
        self.keep(self.best_pairs(&self.library.factors, &factors, &units, &[], &fit), found)
    }

    fn log_targets(&self) -> Vec<LogTarget> {
        let mut targets = vec![];
        for (transform, inside) in self.insides.iter().filter(|(transform, _)| transform.new_in_logs) {
            let forms: &[(f64, f64)] =
                if transform.common { &[(0.0, 1.0), (1.0, 1.0), (1.0, -1.0)] } else { &[(0.0, 1.0)] };
            for &(shift, sign) in forms {
                let product: Vec<f64> = inside.iter().map(|z| (z - shift) * sign).collect();
                if product.iter().all(|v| *v != 0.0) {
                    targets.push(LogTarget { transform, shift, sign, logs: logs(&product), product });
                }
            }
        }
        targets
    }

    fn fit_product(&self, target: &LogTarget, blocks: &[Block]) -> Option<Found> {
        let free = self.fit_product_once(target, blocks, 2e-6)?;
        if free.error < FITS {
            return Some(free);
        }
        better(Some(free), self.fit_product_once(target, blocks, 0.08), self.problem.real_rows)
    }

    /// Exponents closer than `snap` to a whole or half number become that number.
    fn fit_product_once(&self, target: &LogTarget, blocks: &[Block], snap: f64) -> Option<Found> {
        let rows = target.logs.len();
        let values = self.values(blocks);
        let block_logs: Vec<Vec<f64>> = values.iter().map(|v| logs(v)).collect();
        let mut columns: Vec<&[f64]> = vec![&self.ones];
        columns.extend(self.input_logs.iter().map(|(_, logs)| logs.as_slice()));
        columns.extend(block_logs.iter().map(Vec::as_slice));
        let mut solution = least_squares(&columns, &target.logs)?;
        if solution[1..].iter().any(|exponent| exponent.abs() > 6.0) {
            return None;
        }
        for exponent in &mut solution[1..] {
            let twelfth = (*exponent * 12.0).round() / 12.0;
            let half = (*exponent * 2.0).round() / 2.0;
            if (*exponent - half).abs() < snap {
                *exponent = half;
            } else if (*exponent - twelfth).abs() < 2e-6 {
                *exponent = twelfth;
            }
        }
        let explained = |row: usize| (1..solution.len()).map(|k| solution[k] * columns[k][row]).sum::<f64>();
        let level = (0..rows).map(|row| target.logs[row] - explained(row)).sum::<f64>() / rows as f64;
        solution[0] = level;
        let sum = |row: usize| solution.iter().zip(&columns).map(|(b, column)| b * column[row]).sum::<f64>();
        let mut product: Vec<f64> = (0..rows).map(|row| sum(row).exp()).collect();
        let mut factors = vec![Expr::Number(level.exp())];
        let mut cost = 0.5;
        let mut restore_signs = |exponent: f64, values: &[f64]| {
            if is_odd(exponent) {
                product.iter_mut().zip(values).for_each(|(p, v)| *p *= v.signum());
            }
        };
        let (of_inputs, of_blocks) = solution[1..].split_at(self.input_logs.len());
        for (&exponent, (column, _)) in of_inputs.iter().zip(&self.input_logs) {
            if exponent.abs() >= 1e-9 {
                let has_root = exponent.fract() != 0.0 && self.problem.columns[*column].iter().any(|v| *v < 0.0);
                let input = Expr::Variable(*column);
                let base = if has_root { Expr::call(Function::Abs, input) } else { input };
                factors.push(power(base, exponent));
                cost += 0.6 + exponent.abs().min(3.0) as f32 * 0.4 + odd_exponent_cost(exponent);
                restore_signs(exponent, &self.problem.columns[*column]);
            }
        }
        for ((&exponent, block), values) in of_blocks.iter().zip(blocks).zip(&values) {
            if exponent.abs() >= 1e-9 {
                let base = block.node.to_expr();
                let base = if exponent.fract() == 0.0 { base } else { Expr::call(Function::Abs, base) };
                factors.push(power(base, exponent));
                cost += block.cost + 0.5 + odd_exponent_cost(exponent);
                restore_signs(exponent, values);
            }
        }
        let same_sign = product.iter().zip(&target.product).filter(|(a, b)| a.signum() == b.signum()).count();
        let sign = if same_sign * 2 < rows { -target.sign } else { target.sign };
        let inside: Vec<f64> = product.iter().map(|p| target.shift + sign * p).collect();
        let expr = Expr::product(factors).times(sign).plus(target.shift);
        let cost = if target.shift == 0.0 { cost } else { cost + 0.8 };
        Some(self.finish(target.transform, &inside, expr, cost))
    }

    // ---------- Sums: linear algebra on the values.

    fn sums(&self, found: &mut Vec<Found>) -> bool {
        let targets = self.plain_targets();
        let basis = orthonormal([self.ones[..SAMPLE].to_vec()], 1e-9);
        let terms = self.library.terms.par_iter().enumerate().map(|(i, block)| (i, block.values.as_slice()));
        let terms = Units::new(terms, &basis);
        let units = Units::new(targets.par_iter().enumerate().map(|(i, t)| (i, &t.sum)), &basis);
        let fit = |target: usize, blocks: &[Block]| self.fit_sum(&targets[target], blocks);
        if self.keep(self.best_pairs(&self.library.terms, &terms, &units, &[], &fit), found) {
            return true;
        }
        if self.keep(self.growing_sums(&targets, &terms, &units, &basis), found) {
            return true;
        }
        !self.clock.is_over() && self.sums_of_three(&targets, &terms, &units, found)
    }

    fn plain_targets(&self) -> Vec<PlainTarget> {
        let monomials = &self.library.monomials;
        let values = |monomial: &Block| self.values(std::slice::from_ref(monomial)).swap_remove(0);
        let most = self.depth.pick(150, 500);
        let mut targets = vec![];
        for (transform, inside) in &self.insides {
            targets.push(PlainTarget { transform, monomial: None, sum: inside.clone() });
            let count = if transform.with_many_powers { most } else { most / 6 };
            for (i, monomial) in monomials.iter().take(count).enumerate() {
                let sum = inside.iter().zip(values(monomial)).map(|(z, m)| z * m).collect();
                targets.push(PlainTarget { transform, monomial: Some(i), sum });
            }
        }
        targets
    }

    fn fit_sum(&self, target: &PlainTarget, blocks: &[Block]) -> Option<Found> {
        let with_number = self.fit_sum_once(target, blocks, true)?;
        if with_number.error < FITS {
            return Some(with_number);
        }
        better(Some(with_number), self.fit_sum_once(target, blocks, false), self.problem.real_rows)
    }

    /// `with_number` adds a number to the blocks.
    fn fit_sum_once(&self, target: &PlainTarget, blocks: &[Block], with_number: bool) -> Option<Found> {
        let rows = target.sum.len();
        let values = self.values(blocks);
        let columns: Vec<&[f64]> = std::iter::once(&self.ones).chain(&values).map(Vec::as_slice).collect();
        let skip = usize::from(!with_number);
        let mut solution = vec![0.0; skip];
        solution.extend(least_squares(&columns[skip..], &target.sum)?);
        if solution[0].abs() < 1e-9 * norm(&target.sum) / (rows as f64).sqrt() {
            solution[0] = 0.0;
        }
        let sum = |row: usize| solution.iter().zip(&columns).map(|(b, column)| b * column[row]).sum::<f64>();
        let mut inside: Vec<f64> = (0..rows).map(sum).collect();
        let mut cost = if solution[0] == 0.0 { 0.0 } else { 0.7 };
        let mut terms = vec![Expr::Number(solution[0])];
        for (block, scale) in blocks.iter().zip(&solution[1..]) {
            terms.push(block.node.to_expr().times(*scale));
            cost += block.cost + 0.6;
        }
        let mut expr = Expr::sum(terms);
        if let Some(i) = target.monomial {
            let monomial = &self.library.monomials[i];
            let divisor = self.values(std::slice::from_ref(monomial)).swap_remove(0);
            inside.iter_mut().zip(divisor).for_each(|(z, m)| *z /= m);
            expr = Expr::product(vec![expr, monomial.node.to_expr().fixed_power(-1.0)]);
            cost += monomial.cost;
        }
        Some(self.finish(target.transform, &inside, expr, cost))
    }

    /// Adds the term that explains most of what is left and solves again, up to seven terms.
    fn growing_sums(&self, targets: &[PlainTarget], terms: &Units, units: &Units, basis: &[Vec<f64>]) -> Vec<Found> {
        let grow = |k: usize| -> Vec<Found> {
            let target = &targets[units.origins[k]];
            if !target.is_simple(3) {
                return vec![];
            }
            let mut found = vec![];
            // Once for accuracy alone, once with a preference for short terms.
            for price in [0.0f32, 0.004] {
                let mut basis = basis.to_vec();
                let mut rest: Vec<f64> = units.get(k).iter().map(|x| f64::from(*x)).collect();
                let mut blocks: Vec<Block> = vec![];
                for _ in 0..7 {
                    if norm(&rest) as f32 <= 1e-6 {
                        break;
                    }
                    let Some((term, direction)) = self.next_term(terms, &rest, &basis, price) else { break };
                    let amount = dot(&direction, &rest);
                    rest.iter_mut().zip(&direction).for_each(|(a, b)| *a -= amount * b);
                    basis.push(direction);
                    blocks.push(self.library.terms[term].clone());
                    if blocks.len() > 2 {
                        found.extend(self.fit_sum_once(target, &blocks, true));
                    }
                }
            }
            found
        };
        (0..units.len()).into_par_iter().flat_map_iter(grow).collect()
    }

    /// The block that explains most of `rest`, and its direction outside of `basis`.
    fn next_term(&self, terms: &Units, rest: &[f64], basis: &[Vec<f64>], price: f32) -> Option<(usize, Vec<f64>)> {
        let blocks = &self.library.terms;
        let narrow: Vec<f32> = rest.iter().map(|x| *x as f32).collect();
        let length = norm(rest) as f32;
        let mut ranking: Vec<(f32, usize)> = (0..terms.len().min(6000))
            .map(|i| {
                let along = dot(terms.get(i), &narrow);
                (along * along / length / length - price * blocks[terms.origins[i]].cost, i)
            })
            .collect();
        ranking.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut best: Option<(f64, usize, Vec<f64>)> = None;
        for &(_, i) in ranking.iter().take(40) {
            let block = &blocks[terms.origins[i]];
            let mut direction: Vec<f64> = block.values[..SAMPLE].to_vec();
            let before = norm(&direction);
            project_out(&mut direction, basis);
            let after = norm(&direction);
            if after.is_nan() || after <= 1e-4 * before {
                continue;
            }
            direction.iter_mut().for_each(|x| *x /= after);
            let gain = dot(&direction, rest).powi(2) / dot(rest, rest) - f64::from(price) * f64::from(block.cost);
            if best.as_ref().is_none_or(|(other, ..)| gain > *other) {
                best = Some((gain, terms.origins[i], direction));
            }
        }
        best.map(|(_, term, direction)| (term, direction))
    }

    /// Fixes one strong term at a time and searches the best pair for what it leaves.
    fn sums_of_three(&self, targets: &[PlainTarget], terms: &Units, units: &Units, found: &mut Vec<Found>) -> bool {
        let blocks = &self.library.terms;
        let common = terms.len().min(self.depth.pick(2000, 4000));
        let mut targets_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (k, &target) in units.origins.iter().enumerate() {
            if !targets[target].is_simple(self.depth.pick(6, 14)) {
                continue;
            }
            let strength = |i: usize| dot(terms.get(i), units.get(k)).powi(2) - 0.002 * blocks[terms.origins[i]].cost;
            let mut ranking: Vec<(f32, usize)> = (0..common).map(|i| (strength(i), i)).collect();
            ranking.sort_by(|a, b| b.0.total_cmp(&a.0));
            for &(_, i) in ranking.iter().take(self.depth.pick(8, 16)) {
                targets_of.entry(i).or_default().push(target);
            }
        }
        for (i, chosen) in targets_of {
            if self.clock.is_over() {
                break;
            }
            let fixed = &blocks[terms.origins[i]];
            let basis = orthonormal([self.ones[..SAMPLE].to_vec(), fixed.values.to_vec()], 1e-9);
            let origins = terms.origins[..common].par_iter();
            let rest = Units::new(origins.map(|&origin| (origin, blocks[origin].values.as_slice())), &basis);
            let units = Units::new(chosen.par_iter().map(|&target| (target, &targets[target].sum)), &basis);
            if units.is_empty() {
                continue;
            }
            let fit = |target: usize, blocks: &[Block]| self.fit_sum(&targets[target], blocks);
            if self.keep(self.best_pairs(blocks, &rest, &units, std::slice::from_ref(fixed), &fit), found) {
                return true;
            }
        }
        false
    }

    /// Fits the best pairs of the library exactly, and searches the numbers inside the most promising ones.
    /// `fixed` blocks are part of every fit.
    fn best_pairs(
        &self,
        blocks: &[Block],
        library: &Units,
        targets: &Units,
        fixed: &[Block],
        fit: &(dyn Fn(usize, &[Block]) -> Option<Found> + Sync),
    ) -> Vec<Found> {
        let matches = match_pairs(library, targets, PRACTICALLY_ALL);
        let block = |entry: usize| &blocks[library.origins[entry]];
        let cost = |m: &Match| block(m.first).cost + if m.first == m.second { 0.0 } else { block(m.second).cost };
        let mut chosen: Vec<(f32, usize, Match)> = matches.complete.iter().map(|(t, m)| (cost(m), *t, *m)).collect();
        let place = |(_, target, m): &(f32, usize, Match)| (*target, m.first, m.second);
        chosen.sort_by(|a, b| a.0.total_cmp(&b.0).then(place(a).cmp(&place(b))));
        chosen.truncate(2000);
        let best = matches.best.iter().enumerate().flat_map(|(t, best)| best.iter().map(move |m| (0.0, t, *m)));
        chosen.extend(best.filter(|(.., m)| m.share > 0.0));

        let fit_match = |(_, target, m): &(f32, usize, Match)| {
            let target = targets.origins[*target];
            let mut used = fixed.to_vec();
            used.push(block(m.first).clone());
            if m.first != m.second {
                used.push(block(m.second).clone());
            }
            fit(target, &used).map(|found| (target, used, found))
        };
        let mut fits: Vec<(usize, Vec<Block>, Found)> = chosen.par_iter().filter_map(fit_match).collect();
        let mut found: Vec<Found> = fits.iter().map(|(.., found)| found.clone()).collect();
        if self.has_exact(&found) {
            return found;
        }
        let rows = self.problem.real_rows;
        fits.sort_by(|a, b| a.2.criterion(rows).total_cmp(&b.2.criterion(rows)));
        if fixed.is_empty() {
            let weight = |f: &Found| f.error * (1.0 + 0.05 * f64::from(f.cost));
            let mut short = fits.clone();
            short.sort_by(|a, b| weight(&a.2).total_cmp(&weight(&b.2)));
            short.retain(|(.., f)| f.cost < 6.0);
            short.truncate(24);
            fits.truncate(40);
            fits.extend(short);
        } else {
            fits.truncate(6);
        }
        found.par_extend(fits.into_par_iter().filter_map(|(target, used, _)| {
            let (mut tuned, moved) = tune(&used, &|used| fit(target, used), &|f: &Found| f.error)?;
            tuned.cost += moved as f32;
            Some(tuned)
        }));
        found
    }
}
