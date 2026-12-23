//! Tests every pair of library entries against every target at once.
//!
//! With entries and targets scaled to length one, the share of a target that a pair explains needs only three
//! products: each entry with the target, and the entries with each other. All of them come from matrix products.

use rayon::prelude::*;
use std::ops::Range;

use super::block::SAMPLE;
use crate::kernel::{Row, multiply_transposed, promising};
use crate::linalg::{norm, project_out};

/// Vectors of length one, stored one after the other, and the position each had before the useless ones left.
#[derive(Default)]
pub struct Units {
    pub origins: Vec<usize>,
    pub values: Vec<f32>,
}

impl Units {
    /// Takes what `basis` explains out of every vector and scales the rest to length one.
    pub fn new<V: AsRef<[f64]> + Send>(vectors: impl ParallelIterator<Item = (usize, V)>, basis: &[Vec<f64>]) -> Self {
        let scaled: Vec<(usize, Vec<f32>)> =
            vectors.filter_map(|(origin, v)| unit(v.as_ref(), basis).map(|unit| (origin, unit))).collect();
        let mut units = Self::default();
        for (origin, unit) in scaled {
            units.origins.push(origin);
            units.values.extend(unit);
        }
        units
    }

    pub fn len(&self) -> usize {
        self.origins.len()
    }

    pub fn is_empty(&self) -> bool {
        self.origins.is_empty()
    }

    pub fn get(&self, i: usize) -> &[f32] {
        &self.values[i * SAMPLE..(i + 1) * SAMPLE]
    }
}

fn unit(values: &[f64], basis: &[Vec<f64>]) -> Option<Vec<f32>> {
    let mut rest = values[..SAMPLE].to_vec();
    if rest.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let before = norm(&rest);
    project_out(&mut rest, basis);
    let after = norm(&rest);
    (after > 1e-8 * before).then(|| rest.iter().map(|x| (x / after) as f32).collect())
}

/// One or two library entries and the share of the target that they explain. A single entry is a pair with itself.
#[derive(Clone, Copy, Default)]
pub struct Match {
    pub share: f32,
    pub first: usize,
    pub second: usize,
}

pub struct Matches {
    /// Target and match, for all that explain practically everything.
    pub complete: Vec<(usize, Match)>,
    /// The best single entry and the best pair of every target.
    pub best: Vec<[Match; 2]>,
}

const FIRST_STEP: usize = 64;
const SECOND_STEP: usize = 512;
/// More complete matches than this, per thread, are ways of writing the same formula.
const MOST_COMPLETE: usize = 4000;

/// A pair that leaves less than `missing` of a target is complete.
pub fn match_pairs(library: &Units, targets: &Units, missing: f32) -> Matches {
    let (entries, count) = (library.len(), targets.len());
    let mut with_targets = vec![0f32; entries * count];
    multiply_transposed(&library.values, &targets.values, SAMPLE, &mut with_targets, count);
    let scan = Scan { library, with_targets: &with_targets, count, complete_share: 1.0 - missing };
    let nothing = || Matches { complete: vec![], best: vec![[Match::default(); 2]; count] };
    let starts: Vec<usize> = (0..entries).step_by(FIRST_STEP).collect();
    let workspace = || Workspace {
        matches: nothing(),
        correlations: vec![0.0; FIRST_STEP * SECOND_STEP],
        best_shares: vec![0.0; count],
        promising: vec![],
    };
    starts
        .par_iter()
        .fold(workspace, |mut workspace, &start| {
            scan.rows(start, &mut workspace);
            workspace
        })
        .map(|workspace| workspace.matches)
        .reduce(nothing, |mut a, b| {
            a.complete.extend(b.complete);
            for (mine, other) in a.best.iter_mut().flatten().zip(b.best.iter().flatten()) {
                if other.share > mine.share {
                    *mine = *other;
                }
            }
            a
        })
}

/// What one thread needs, so that it asks for memory once.
struct Workspace {
    matches: Matches,
    correlations: Vec<f32>,
    /// The share of the best pair of every target.
    best_shares: Vec<f32>,
    promising: Vec<usize>,
}

struct Scan<'a> {
    library: &'a Units,
    with_targets: &'a [f32],
    count: usize,
    complete_share: f32,
}

impl Scan<'_> {
    fn of_entry(&self, entry: usize) -> &[f32] {
        &self.with_targets[entry * self.count..(entry + 1) * self.count]
    }

    /// All pairs whose first entry is one of the `FIRST_STEP` from `start` on.
    fn rows(&self, start: usize, work: &mut Workspace) {
        let entries = self.library.len();
        let firsts = start..entries.min(start + FIRST_STEP);
        for first in firsts.clone() {
            self.single(first, &mut work.matches);
        }
        let values = |range: Range<usize>| &self.library.values[range.start * SAMPLE..range.end * SAMPLE];
        for from in (start..entries).step_by(SECOND_STEP) {
            let seconds = from..entries.min(from + SECOND_STEP);
            let out = &mut work.correlations;
            multiply_transposed(values(firsts.clone()), values(seconds.clone()), SAMPLE, out, SECOND_STEP);
            for first in firsts.clone() {
                let row = (first - start) * SECOND_STEP;
                self.pairs(first, from.max(first + 1)..seconds.end, row + from.max(first + 1) - from, work);
            }
        }
    }

    /// One entry with each of `seconds`, whose correlations start at position `at` of the workspace.
    fn pairs(&self, first: usize, seconds: Range<usize>, at: usize, work: &mut Workspace) {
        if seconds.is_empty() {
            return;
        }
        let row = Row {
            first: self.of_entry(first),
            others: &self.with_targets[seconds.start * self.count..seconds.end * self.count],
            correlations: &work.correlations[at..at + seconds.len()],
            best: &work.best_shares,
            complete: self.complete_share,
        };
        promising(&row, &mut work.promising);
        let matches = &mut work.matches;
        for &i in &work.promising {
            let correlation = row.correlations[i];
            let scale = 1.0 / (1.0 - correlation * correlation);
            let others = &row.others[i * self.count..];
            let second = seconds.start + i;
            for (target, (a, b)) in row.first.iter().zip(others).enumerate() {
                let share = (a * a + b * b - 2.0 * correlation * a * b) * scale;
                let found = Match { share, first, second };
                if share > self.complete_share && matches.complete.len() < MOST_COMPLETE {
                    matches.complete.push((target, found));
                }
                if share > matches.best[target][1].share {
                    matches.best[target][1] = found;
                }
            }
        }
        if !work.promising.is_empty() {
            work.best_shares.iter_mut().zip(&work.matches.best).for_each(|(share, best)| *share = best[1].share);
        }
    }

    fn single(&self, entry: usize, matches: &mut Matches) {
        for (target, value) in self.of_entry(entry).iter().enumerate() {
            let found = Match { share: value * value, first: entry, second: entry };
            if found.share > matches.best[target][0].share {
                matches.best[target][0] = found;
            }
            if found.share > self.complete_share && matches.complete.len() < MOST_COMPLETE {
                matches.complete.push((target, found));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(speed: f64) -> Vec<f64> {
        (0..SAMPLE).map(|i| (i as f64 * speed).sin()).collect()
    }

    #[test]
    fn finds_the_two_parts_of_a_sum() {
        let library: Vec<Vec<f64>> = (1..200).map(|i| wave(f64::from(i) * 0.013)).collect();
        let target: Vec<f64> = library[17].iter().zip(&library[140]).map(|(a, b)| 2.0 * a - 0.1 * b).collect();
        let entries = Units::new(library.into_par_iter().enumerate(), &[]);
        let targets = Units::new(vec![(0, target)].into_par_iter(), &[]);
        let matches = match_pairs(&entries, &targets, 3e-6);
        let best = matches.best[0][1];
        assert_eq!((best.first, best.second), (17, 140));
        assert!(matches.complete.iter().any(|(_, found)| (found.first, found.second) == (17, 140)));
        assert_eq!(matches.best[0][0].first, 17);
    }
}
