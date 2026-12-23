//! Which rows the search sees, and in which order.

/// Up to `most` of `total` rows in a random order that is always the same.
///
/// The order matters: the direct search looks at the first rows only, and the first rows of a table sorted by time
/// or by size are not like the others.
pub fn choose(total: usize, most: usize) -> Vec<usize> {
    let mut rows: Vec<usize> = (0..total).collect();
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let count = most.min(total);
    for i in 0..count {
        // SplitMix64; the slight preference for low rows of a remainder does not matter here.
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^= mixed >> 31;
        rows.swap(i, i + (mixed % (total - i) as u64) as usize);
    }
    rows.truncate(count);
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn takes_every_row_once() {
        let mut rows = choose(500, 2000);
        assert_ne!(rows, (0..500).collect::<Vec<_>>());
        rows.sort_unstable();
        assert_eq!(rows, (0..500).collect::<Vec<_>>());
    }

    #[test]
    fn a_large_table_is_sampled_all_over() {
        let rows = choose(1_000_000, 1000);
        assert_eq!(rows.len(), 1000);
        let late = rows.iter().filter(|&&row| row >= 500_000).count();
        assert!((400..600).contains(&late));
    }
}
