//! A time limit that the parts of the search share.

use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub struct Clock {
    start: Instant,
    limit: Duration,
}

impl Clock {
    pub fn new(start: Instant, limit: Duration) -> Self {
        Self { start, limit }
    }

    pub fn is_over(&self) -> bool {
        self.start.elapsed() >= self.limit
    }
}
