//! Rejects formulas that fit the rows seen and would be absurd between them.

use super::fit::{Fit, Table};
use crate::expr::Expr;

/// Below this error the formula follows the data so well that it needs no further proof.
const TRUSTED: f64 = 0.05;

pub struct Caution {
    /// The inputs, each moved a little.
    neighbours: Vec<Vec<f64>>,
    /// The inputs, mixed between rows.
    mixtures: Vec<Vec<f64>>,
}

/// A fixed sequence of numbers between -1 and 1 (xorshift), so that every run gives the same result.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

impl Caution {
    pub fn new(table: &Table) -> Self {
        let mut noise = Noise(88_172_645_463_325_252);
        let (mut neighbours, mut mixtures) = (vec![], vec![]);
        for column in &table.columns {
            let rows = column.len();
            mixtures
                .push((0..rows).map(|_| column[((noise.next() * 0.5 + 0.5) * rows as f64) as usize % rows]).collect());
            neighbours.push(move_a_little(column, &mut noise));
        }
        Self { neighbours, mixtures }
    }

    pub fn accepts(&self, fit: &Fit, table: &Table) -> bool {
        if fit.error < TRUSTED {
            return true;
        }
        let rows = table.target.len();
        let here = fit.expr.evaluate(&table.columns, rows);
        let nearby = fit.expr.evaluate(&self.neighbours, rows);
        let change: f64 = here.iter().zip(&nearby).map(|(a, b)| (a - b) * (a - b)).sum();
        let is_calm = (change / rows as f64).sqrt() < 0.5 * table.spread;
        is_calm && (fit.error < 2.0 * TRUSTED || !self.may_divide_by_zero(&fit.expr))
    }

    /// Has a divisor that gets close to zero, or changes its sign, for some mixture of the inputs.
    fn may_divide_by_zero(&self, expr: &Expr) -> bool {
        expr.nodes().into_iter().any(|node| match node {
            Expr::Power { base, exponent, .. } if *exponent < 0.0 && !matches!(**base, Expr::Variable(_)) => {
                let divisors = base.evaluate(&self.mixtures, self.mixtures[0].len());
                let sign = divisors[0].signum();
                let mut sizes: Vec<f64> = divisors.iter().map(|v| v.abs()).collect();
                sizes.sort_by(f64::total_cmp);
                divisors.iter().any(|v| v.signum() != sign || !v.is_finite())
                    || sizes[0] < 0.02 * sizes[sizes.len() / 2]
            }
            _ => false,
        })
    }
}

/// Moves every value to one up to 4% of the ranks away. Ranks, not distances: inputs may span many sizes. A value
/// that many rows share stays if the move does not leave them.
fn move_a_little(column: &[f64], noise: &mut Noise) -> Vec<f64> {
    let last = column.len() - 1;
    let mut sorted = column.to_vec();
    sorted.sort_by(f64::total_cmp);
    let reach = (0.04 * column.len() as f64).max(0.5);
    let mut moved = |value: &f64| {
        let below = sorted.partition_point(|other| other < value);
        let up_to = sorted.partition_point(|other| other <= value);
        let middle = (below + up_to - 1) as f64 / 2.0;
        let rank = (middle + reach * noise.next()).clamp(0.0, last as f64);
        let copies = up_to - below;
        if copies > 1 && (rank - middle).abs() < copies as f64 / 2.0 {
            return *value;
        }
        let (whole, part) = (rank.floor() as usize, rank.fract());
        sorted[whole] * (1.0 - part) + sorted[(whole + 1).min(last)] * part
    };
    column.iter().map(&mut moved).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> Table {
        let x: Vec<f64> = (0..100).map(|i| f64::from(i * 37 % 100) / 10.0).collect();
        Table::new(vec![x.clone()], x)
    }

    fn accepts(expr: Expr) -> bool {
        let table = table();
        let fit = Fit { size: expr.size(), expr, error: 0.5 };
        Caution::new(&table).accepts(&fit, &table)
    }

    #[test]
    fn accepts_a_line_and_rejects_a_pole() {
        assert!(accepts(Expr::Variable(0).times(2.0)));
        assert!(!accepts(Expr::Variable(0).plus(-5.05).fixed_power(-1.0)));
    }

    #[test]
    fn rejects_waves_faster_than_the_rows() {
        let fast = Expr::call(crate::expr::Function::Sin, Expr::Variable(0).times(400.0)).times(5.0);
        assert!(!accepts(fast));
    }
}
