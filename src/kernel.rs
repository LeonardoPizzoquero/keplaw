//! The only `unsafe` code: matrix products, and the innermost loop compiled for wide processors.
#![allow(unsafe_code)]

/// `out = left * rightᵀ`, all row by row. `left` has `inner` columns, and so has `right`.
///
/// `out_stride` is the distance between two rows of `out`; the entries between them are left alone.
pub fn multiply_transposed(left: &[f32], right: &[f32], inner: usize, out: &mut [f32], out_stride: usize) {
    if inner == 0 {
        return;
    }
    let (rows, columns) = (left.len() / inner, right.len() / inner);
    if rows == 0 || columns == 0 {
        return;
    }
    assert!(columns <= out_stride && (rows - 1) * out_stride + columns <= out.len());
    let stride = inner as isize;
    // SAFETY: both inputs hold whole rows of `inner` values, and the assertion above bounds every write to `out`.
    unsafe {
        matrixmultiply::sgemm(
            rows,
            inner,
            columns,
            1.0,
            left.as_ptr(),
            stride,
            1,
            right.as_ptr(),
            1,
            stride,
            0.0,
            out.as_mut_ptr(),
            out_stride as isize,
            1,
        );
    }
}

/// One library entry against many others, for all targets at once.
pub struct Row<'a> {
    /// How the entry explains each target alone.
    pub first: &'a [f32],
    /// The same for the other entries, one after the other.
    pub others: &'a [f32],
    /// The correlation of the entry with each of the others.
    pub correlations: &'a [f32],
    /// The best share so far of each target.
    pub best: &'a [f32],
    /// A share above this is as good as everything.
    pub complete: f32,
}

/// Two entries more alike than this count as one.
pub const LEAST_DIFFERENCE: f32 = 1e-4;

/// Collects the others that, together with the first entry, explain more of any target than its best so far.
#[inline(always)]
fn promising_generic(row: &Row, found: &mut Vec<usize>) {
    for (i, (second, &correlation)) in row.others.chunks_exact(row.first.len()).zip(row.correlations).enumerate() {
        let left = 1.0 - correlation * correlation;
        if left < LEAST_DIFFERENCE {
            continue;
        }
        let scale = 1.0 / left;
        let mut any = 0u32;
        for ((a, b), best) in row.first.iter().zip(second).zip(row.best) {
            let share = (a * a + b * b - 2.0 * correlation * a * b) * scale;
            any |= u32::from((share > *best) | (share > row.complete));
        }
        if any != 0 {
            found.push(i);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn promising_wide(row: &Row, found: &mut Vec<usize>) {
    promising_generic(row, found);
}

/// Runs [`promising_generic`] in the widest version that this processor has. `found` is emptied first.
pub fn promising(row: &Row, found: &mut Vec<usize>) {
    found.clear();
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, which is all that the function asks for.
        return unsafe { promising_wide(row, found) };
    }
    promising_generic(row, found);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplies_row_by_row() {
        let mut out = [9.0; 6];
        multiply_transposed(&[1.0, 2.0, 3.0, 4.0], &[1.0, 0.0, 1.0, 1.0], 2, &mut out, 3);
        assert_eq!(out, [1.0, 3.0, 9.0, 3.0, 7.0, 9.0]);
    }

    #[test]
    fn wide_and_generic_agree() {
        let first: Vec<f32> = (0..37).map(|i| (i as f32 * 0.7).sin()).collect();
        let others: Vec<f32> = (0..370).map(|i| (i as f32 * 0.3).cos()).collect();
        let correlations: Vec<f32> = (0..10).map(|i| i as f32 / 9.0).collect();
        for limit in [0.2, 0.9, 2.0, 30.0] {
            let best = vec![limit; 37];
            let row = Row { first: &first, others: &others, correlations: &correlations, best: &best, complete: 99.0 };
            let (mut wide, mut generic) = (vec![7], vec![]);
            promising(&row, &mut wide);
            promising_generic(&row, &mut generic);
            assert_eq!(wide, generic);
            assert!(!wide.contains(&9)); // the same entry twice
        }
    }
}
