//! The best few formulas of every length, and which of them were expanded already.

use super::LONGEST;
use super::caution::Caution;
use super::fit::{Fit, Table};

const PER_SIZE: usize = 30;

struct Entry {
    fit: Fit,
    expanded: bool,
}

pub struct Front {
    /// By size, each sorted by error.
    entries: Vec<Vec<Entry>>,
    /// How often each size had its turn.
    turns: Vec<usize>,
}

impl Front {
    pub fn new() -> Self {
        Self { entries: (0..=LONGEST).map(|_| vec![]).collect(), turns: vec![0; LONGEST + 1] }
    }

    /// The lowest error with at most `size` symbols.
    pub fn best_error(&self, size: usize) -> f64 {
        self.entries[..=size].iter().flatten().map(|entry| entry.fit.error).fold(1.0, f64::min)
    }

    /// Keeps the formula if it is good for its length, not a copy, and sound.
    pub fn offer(&mut self, fit: Fit, table: &Table, caution: &Caution) {
        if fit.size > LONGEST || fit.error.is_nan() || fit.error >= 1.0 || fit.error > 1.1 * self.best_error(fit.size) {
            return;
        }
        let same_size = &mut self.entries[fit.size];
        let copy = same_size.iter().any(|entry| (entry.fit.error / fit.error - 1.0).abs() < 1e-5);
        let full = same_size.len() >= PER_SIZE && same_size[PER_SIZE - 1].fit.error <= fit.error;
        if copy || full || !caution.accepts(&fit, table) {
            return;
        }
        same_size.push(Entry { fit, expanded: false });
        same_size.sort_by(|a, b| a.fit.error.total_cmp(&b.fit.error));
        same_size.truncate(PER_SIZE);
    }

    /// The next formula to expand: the best of the size that had the fewest turns.
    pub fn next(&mut self) -> Option<Fit> {
        let open = |size: &usize| self.entries[*size].iter().any(|entry| !entry.expanded);
        let size = (0..=LONGEST).filter(open).min_by_key(|&size| (self.turns[size], size))?;
        self.turns[size] += 1;
        let entry = self.entries[size].iter_mut().find(|entry| !entry.expanded)?;
        entry.expanded = true;
        Some(entry.fit.clone())
    }

    /// The best `count` formulas of every size.
    pub fn into_best(self, count: usize) -> Vec<Fit> {
        self.entries
            .into_iter()
            .flat_map(|same_size| same_size.into_iter().take(count))
            .map(|entry| entry.fit)
            .collect()
    }
}
