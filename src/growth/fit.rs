//! Fitting the numbers of a formula to a table.

use crate::expr::Expr;
use crate::linalg::{dot, norm, solve_positive, spread};

/// A formula with its fitted numbers.
#[derive(Clone, Debug)]
pub struct Fit {
    pub expr: Expr,
    pub size: usize,
    /// The part of the spread of the target that the formula leaves unexplained.
    pub error: f64,
}

impl Fit {
    /// What is left unexplained plus the length of the formula, in nats. `weight` is the price of length.
    pub fn description_length(&self, rows: usize, weight: f64) -> f64 {
        let rows = rows as f64;
        let numbers = self.expr.numbers().len() as f64;
        rows * self.error.max(1e-12).ln() + weight * (2.5 * self.size as f64 + 0.5 * numbers * rows.ln())
    }
}

/// Which of several formulas balances accuracy and length best: the lowest.
///
/// This is the description length with one more thought: the smaller the error, the more digits every number needs.
/// It matters for short tables, where a few numbers can make almost anything fit.
pub fn balance(fit: &Fit, rows: usize) -> f64 {
    let digits = -fit.error.max(1e-12).ln() * fit.expr.numbers().len() as f64;
    fit.description_length(rows, 1.0) + digits
}

pub struct Table {
    pub columns: Vec<Vec<f64>>,
    pub target: Vec<f64>,
    pub spread: f64,
}

impl Table {
    pub fn new(columns: Vec<Vec<f64>>, target: Vec<f64>) -> Self {
        let spread = spread(&target).max(1e-300);
        Self { columns, target, spread }
    }

    pub fn squared_error(&self, expr: &Expr) -> f64 {
        let predicted = expr.evaluate(&self.columns, self.target.len());
        let total: f64 = predicted.iter().zip(&self.target).map(|(a, b)| (a - b) * (a - b)).sum();
        if total.is_finite() { total } else { f64::INFINITY }
    }

    fn relative(&self, squared_error: f64) -> f64 {
        (squared_error / self.target.len() as f64).sqrt() / self.spread
    }

    pub fn error(&self, expr: &Expr) -> f64 {
        self.relative(self.squared_error(expr))
    }

    /// Moves all numbers to the nearest best values (Levenberg-Marquardt), in at most `steps` steps. `None` if the
    /// formula has too many numbers for the table, or no finite values.
    pub fn fit(&self, mut expr: Expr, steps: usize) -> Option<Fit> {
        let rows = self.target.len();
        let mut numbers = expr.numbers();
        let too_many = numbers.len() > (rows / 2).max(2) || numbers.len() >= rows;
        if too_many || numbers.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut error = self.squared_error(&expr);
        if !error.is_finite() {
            return None;
        }
        let perfect = 1e-26 * self.spread * self.spread * rows as f64;
        let mut damping = 1e-3;
        for step in 0..steps {
            if numbers.is_empty() {
                break;
            }
            let system = System::new(self, &expr)?;
            let Some((better, squared)) = system.improve(self, &expr, &numbers, error, &mut damping) else { break };
            let gain = 1.0 - squared / error;
            expr = expr.with_numbers(&better);
            (numbers, error) = (better, squared);
            if (gain < 1e-4 && step > 1) || error <= perfect {
                break;
            }
        }
        if expr.is_steep() {
            return None;
        }
        Some(Fit { size: expr.size(), expr, error: self.relative(error) })
    }

    /// The same formula with as few digits as keep its error. Terms that do nothing disappear.
    pub fn round(&self, fit: Fit) -> Fit {
        let limit = fit.error * 1.0005 + 1e-10;
        let mut expr = fit.expr.rebuilt();
        let mut numbers = expr.numbers();
        for i in 0..numbers.len() {
            let digits =
                |digits: usize| format!("{:.digits$e}", numbers[i]).parse().expect("a written number can be read");
            let shorter = std::iter::once(0.0).chain((1..10).map(digits)).find_map(|number| {
                let mut trial = numbers.clone();
                trial[i] = number;
                let expr = expr.with_numbers(&trial);
                (self.error(&expr) <= limit).then_some((expr, trial))
            });
            if let Some(shorter) = shorter {
                (expr, numbers) = shorter;
            }
        }
        let expr = expr.rebuilt();
        Fit { size: expr.size(), error: self.error(&expr), expr }
    }
}

/// The normal equations for a small move of the numbers, with every number scaled to the same importance.
struct System {
    matrix: Vec<Vec<f64>>,
    right: Vec<f64>,
    scales: Vec<f64>,
}

impl System {
    fn new(table: &Table, expr: &Expr) -> Option<Self> {
        let values = expr.evaluate_nodes(&table.columns, table.target.len());
        let slopes = expr.differentiate(&values).numbers;
        let scales: Vec<f64> = slopes.iter().map(|slope| norm(slope)).collect();
        if scales.iter().any(|scale| !scale.is_finite()) {
            return None;
        }
        let scales: Vec<f64> = scales.into_iter().map(|scale| if scale > 0.0 { scale } else { 1.0 }).collect();
        let missing: Vec<f64> = table.target.iter().zip(&values[0]).map(|(y, value)| y - value).collect();
        let entry = |i: usize, j: usize| if j <= i { dot(&slopes[i], &slopes[j]) / scales[i] / scales[j] } else { 0.0 };
        let count = slopes.len();
        let matrix = (0..count).map(|i| (0..count).map(|j| entry(i, j)).collect()).collect();
        let right = slopes.iter().zip(&scales).map(|(slope, scale)| dot(slope, &missing) / scale).collect();
        Some(Self { matrix, right, scales })
    }

    /// Tries shorter and shorter moves until one lowers the squared error.
    fn improve(
        &self,
        table: &Table,
        expr: &Expr,
        numbers: &[f64],
        error: f64,
        damping: &mut f64,
    ) -> Option<(Vec<f64>, f64)> {
        for _ in 0..6 {
            let mut matrix = self.matrix.clone();
            for (i, row) in matrix.iter_mut().enumerate() {
                row[i] += *damping;
            }
            let Some(step) = solve_positive(&matrix, &self.right) else {
                *damping *= 10.0;
                continue;
            };
            let moved =
                numbers.iter().zip(&step).zip(&self.scales).map(|((number, step), scale)| number + step / scale);
            let moved: Vec<f64> = moved.collect();
            let squared = table.squared_error(&expr.with_numbers(&moved));
            if squared < error {
                *damping = (*damping * 0.1).max(1e-12);
                return Some((moved, squared));
            }
            *damping = if *damping < 1e-6 { 1e-4 } else { *damping * 10.0 };
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::Function;

    fn table() -> Table {
        let x: Vec<f64> = (0..60).map(|i| f64::from(i) * 0.1).collect();
        let y = x.iter().map(|x| 2.5 * (1.3 * x + 0.4).sin() - 1.0).collect();
        Table::new(vec![x], y)
    }

    #[test]
    fn recovers_numbers_inside_a_function() {
        let inside = Expr::Variable(0).times(1.2).plus(0.6);
        let start = Expr::call(Function::Sin, inside).times(2.0).plus(-0.5);
        let table = table();
        let fit = table.round(table.fit(start, 30).unwrap());
        assert!(fit.error < 1e-8);
        assert_eq!(fit.expr.to_text(&["x".into()]), "2.5*sin(1.3*x + 0.4) - 1");
    }

    #[test]
    fn rounding_drops_terms_that_do_nothing() {
        let table = Table::new(vec![vec![1.0, 2.0, 3.0]], vec![2.0, 4.0, 6.0]);
        let expr = Expr::sum(vec![Expr::Variable(0).times(2.0), Expr::Variable(0).fixed_power(2.0).times(1e-17)]);
        let fit = Fit { size: expr.size(), expr, error: 0.0 };
        assert_eq!(table.round(fit).expr, Expr::Variable(0).times(2.0));
    }

    #[test]
    fn refuses_more_numbers_than_the_table_can_hold() {
        let short = Table::new(vec![vec![1.0, 2.0, 3.0]], vec![1.0, 4.0, 9.0]);
        let many = Expr::Variable(0).times(2.0).plus(1.0).fixed_power(2.0).times(3.0).plus(4.0);
        assert!(short.fit(many, 5).is_none());
    }
}
