//! The little linear algebra that the search needs, on plain vectors.

use std::iter::Sum;
use std::ops::Mul;

pub fn dot<T: Copy + Mul<Output = T> + Sum>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).map(|(x, y)| *x * *y).sum()
}

pub fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

/// Removes from `v` everything that the orthonormal `basis` explains. The second pass cleans rounding errors.
pub fn project_out(v: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for b in basis {
            let amount = dot(v, b);
            v.iter_mut().zip(b).for_each(|(x, y)| *x -= amount * y);
        }
    }
}

/// An orthonormal basis of the columns. Columns that add less than `tolerance` of themselves are left out.
pub fn orthonormal(columns: impl IntoIterator<Item = Vec<f64>>, tolerance: f64) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = vec![];
    for mut column in columns {
        let before = norm(&column);
        project_out(&mut column, &basis);
        let after = norm(&column);
        if after > tolerance * before && after.is_finite() {
            column.iter_mut().for_each(|x| *x /= after);
            basis.push(column);
        }
    }
    basis
}

/// Least squares by orthogonalization. `None` if the columns are (nearly) dependent.
pub fn least_squares(columns: &[&[f64]], target: &[f64]) -> Option<Vec<f64>> {
    let count = columns.len();
    let scales: Vec<f64> = columns.iter().map(|c| norm(c).max(1e-300)).collect();
    let mut q: Vec<Vec<f64>> =
        columns.iter().zip(&scales).map(|(c, scale)| c.iter().map(|x| x / scale).collect()).collect();
    let mut upper = vec![vec![0.0; count]; count];
    let mut rest = target.to_vec();
    let mut solution = vec![0.0; count];
    for i in 0..count {
        let length = norm(&q[i]);
        if length.is_nan() || length <= 1e-10 {
            return None;
        }
        upper[i][i] = length;
        q[i].iter_mut().for_each(|x| *x /= length);
        let (done, open) = q.split_at_mut(i + 1);
        let current = &done[i];
        for (offset, column) in open.iter_mut().enumerate() {
            let amount = dot(current, column);
            upper[i][i + 1 + offset] = amount;
            column.iter_mut().zip(current).for_each(|(x, y)| *x -= amount * y);
        }
        let amount = dot(current, &rest);
        solution[i] = amount;
        rest.iter_mut().zip(current).for_each(|(x, y)| *x -= amount * y);
    }
    for i in (0..count).rev() {
        for j in i + 1..count {
            solution[i] -= upper[i][j] * solution[j];
        }
        solution[i] /= upper[i][i];
    }
    Some(solution.iter().zip(&scales).map(|(x, scale)| x / scale).collect())
}

/// Solves a symmetric positive definite system; only the lower triangle of `matrix` is read.
pub fn solve_positive(matrix: &[Vec<f64>], right: &[f64]) -> Option<Vec<f64>> {
    let n = right.len();
    let mut lower = vec![vec![0.0; n]; n];
    let mut z = vec![0.0; n];
    for i in 0..n {
        for j in 0..=i {
            let s = matrix[i][j] - (0..j).map(|q| lower[i][q] * lower[j][q]).sum::<f64>();
            if i != j {
                lower[i][j] = s / lower[j][j];
            } else if s > 1e-14 {
                lower[i][i] = s.sqrt();
            } else {
                return None;
            }
        }
        z[i] = (right[i] - (0..i).map(|q| lower[i][q] * z[q]).sum::<f64>()) / lower[i][i];
    }
    for i in (0..n).rev() {
        z[i] = (z[i] - (i + 1..n).map(|q| lower[q][i] * z[q]).sum::<f64>()) / lower[i][i];
    }
    Some(z)
}

/// A standard deviation that divides by the number of values.
pub fn spread(values: &[f64]) -> f64 {
    let count = values.len().max(1) as f64;
    let mean = values.iter().sum::<f64>() / count;
    (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / count).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn least_squares_finds_the_coefficients() {
        let ones = vec![1.0; 5];
        let x: Vec<f64> = (0..5).map(f64::from).collect();
        let y: Vec<f64> = x.iter().map(|x| 3.0 - 2.0 * x).collect();
        let solution = least_squares(&[&ones, &x], &y).unwrap();
        assert!((solution[0] - 3.0).abs() < 1e-12 && (solution[1] + 2.0).abs() < 1e-12);
    }

    #[test]
    fn least_squares_refuses_repeated_columns() {
        let x = [1.0, 2.0, 3.0];
        assert!(least_squares(&[&x, &x], &x).is_none());
    }

    #[test]
    fn solve_positive_matches_a_known_system() {
        let solution = solve_positive(&[vec![4.0, 0.0], vec![2.0, 3.0]], &[8.0, 7.0]).unwrap();
        assert!((solution[0] - 1.25).abs() < 1e-12 && (solution[1] - 1.5).abs() < 1e-12);
    }
}
