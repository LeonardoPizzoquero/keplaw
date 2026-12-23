//! What the direct search works on, how it scores a formula, and which powers it can take out at once.

use super::block::SAMPLE;
use crate::expr::Expr;
use crate::linalg::{dot, least_squares};

/// The table, repeated if it is shorter than the sample that the search needs.
pub struct Problem {
    pub columns: Vec<Vec<f64>>,
    pub rows: Vec<Vec<f64>>,
    pub target: Vec<f64>,
    /// Rows before repeating them.
    pub real_rows: usize,
    /// A formula with an error below this is exact.
    pub tolerance: f64,
}

/// A formula with its cost and its error: the part of the spread of the target that it leaves unexplained.
#[derive(Clone, Debug)]
pub struct Found {
    pub expr: Expr,
    pub cost: f32,
    pub error: f64,
}

impl Found {
    /// Lower is better: rewards accuracy, and asks a longer formula to earn its length.
    pub fn criterion(&self, rows: usize) -> f64 {
        let rows = rows as f64;
        2.0 * rows * self.error.max(1e-12).ln() + f64::from(self.cost) * rows.ln()
    }
}

/// The one with the lower criterion, or the only one.
pub fn better(a: Option<Found>, b: Option<Found>, rows: usize) -> Option<Found> {
    match (a, b) {
        (Some(a), Some(b)) => Some(if b.criterion(rows) < a.criterion(rows) { b } else { a }),
        (a, b) => a.or(b),
    }
}

/// Column and exponent of the inputs that multiply everything else.
pub type Powers = Vec<(usize, f64)>;

impl Problem {
    pub fn new(columns: &[Vec<f64>], target: &[f64], tolerance: f64) -> Self {
        let real_rows = target.len();
        let total = if real_rows < SAMPLE { real_rows * SAMPLE.div_ceil(real_rows) } else { real_rows };
        let repeat = |values: &[f64]| -> Vec<f64> { values.iter().copied().cycle().take(total).collect() };
        let columns: Vec<Vec<f64>> = columns.iter().map(|column| repeat(column)).collect();
        let rows = (0..total).map(|row| columns.iter().map(|column| column[row]).collect()).collect();
        Self { columns, rows, target: repeat(target), real_rows, tolerance }
    }

    pub fn error(&self, predicted: &[f64]) -> f64 {
        let mean = self.target.iter().sum::<f64>() / self.target.len() as f64;
        let missed: f64 = predicted.iter().zip(&self.target).map(|(a, b)| (a - b) * (a - b)).sum();
        let total: f64 = self.target.iter().map(|y| (y - mean) * (y - mean)).sum();
        if missed.is_finite() { (missed / total).sqrt() } else { 1e9 }
    }

    /// Powers that seem to multiply everything else: those that stay the same everywhere in a cubic fit of the
    /// logarithms, without interacting with other inputs.
    pub fn separable_powers(&self) -> Powers {
        let (inputs, rows) = (self.columns.len(), self.target.len());
        if inputs < 2 {
            return vec![];
        }
        let centered = |column: &Vec<f64>| -> Vec<f64> {
            let logs: Vec<f64> = column.iter().map(|v| v.abs().ln()).collect();
            let mean = logs.iter().sum::<f64>() / rows as f64;
            logs.iter().map(|v| v - mean).collect()
        };
        let logs: Vec<Vec<f64>> = self.columns.iter().map(centered).collect();
        let target: Vec<f64> = self.target.iter().map(|v| v.abs().ln()).collect();
        if logs.iter().flatten().chain(&target).any(|v| !v.is_finite()) {
            return vec![];
        }
        let couples: Vec<(usize, usize)> = (0..inputs).flat_map(|i| (i..inputs).map(move |j| (i, j))).collect();
        let mut terms = vec![vec![1.0; rows]];
        terms.extend(logs.iter().cloned());
        terms.extend(couples.iter().map(|&(i, j)| logs[i].iter().zip(&logs[j]).map(|(a, b)| a * b).collect()));
        terms.extend(logs.iter().map(|column| column.iter().map(|a| a * a * a).collect()));
        if terms.len() * 3 > rows {
            return vec![];
        }
        let views: Vec<&[f64]> = terms.iter().map(Vec::as_slice).collect();
        let Some(solution) = least_squares(&views, &target) else { return vec![] };
        let residual: Vec<f64> = (0..rows)
            .map(|row| target[row] - solution.iter().zip(&terms).map(|(b, term)| b * term[row]).sum::<f64>())
            .collect();
        let noise = (dot(&residual, &residual) / (rows - solution.len()) as f64).sqrt();
        let size = |v: &[f64]| (dot(v, v) / rows as f64).sqrt();
        let root = (rows as f64).sqrt();
        let quiet = (4.0 * noise / root).max(1e-7) * 1.6;
        let steady = |input: usize| {
            let uncertainty = noise / size(&logs[input]) / root * 1.6;
            let power = (solution[input + 1] * 2.0).round() / 2.0;
            let close = (solution[input + 1] - power).abs() < (3.5 * uncertainty).max(1e-6);
            let interacts = couples.iter().enumerate().any(|(k, &(i, j))| {
                let at = inputs + 1 + k;
                (i == input || j == input) && solution[at].abs() * size(&terms[at]) > quiet
            });
            (power != 0.0 && close && uncertainty < 0.12 && !interacts).then_some((input, power))
        };
        (0..inputs).filter_map(steady).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn takes_out_the_power_that_multiplies_everything() {
        let a: Vec<f64> = (0..300).map(|i| 1.0 + f64::from(i * 37 % 101) / 25.0).collect();
        let b: Vec<f64> = (0..300).map(|i| 1.0 + f64::from(i * 53 % 97) / 40.0).collect();
        let y: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a * a * (1.0 + b.sin())).collect();
        let problem = Problem::new(&[a, b], &y, 1e-9);
        assert_eq!(problem.separable_powers(), [(0, 2.0)]);
    }

    #[test]
    fn short_tables_are_repeated() {
        let problem = Problem::new(&[vec![1.0, 2.0, 3.0]], &[2.0, 4.0, 6.0], 1e-9);
        assert!(problem.rows.len() >= SAMPLE && problem.rows.len().is_multiple_of(3));
        assert_eq!((problem.real_rows, problem.target[3]), (3, 2.0));
    }
}
