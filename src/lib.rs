//! Finds the formula behind a table of numbers.
//!
//! ```
//! let distance: Vec<f64> = (1..=40).map(|i| f64::from(i) * 0.1).collect();
//! let mass: Vec<f64> = (1..=40).map(|i| f64::from(i * 17 % 41)).collect();
//! let force: Vec<f64> = distance.iter().zip(&mass).map(|(d, m)| 9.8 * m / (d * d)).collect();
//!
//! let names = ["distance".to_string(), "mass".to_string()];
//! let found = keplaw::discover(&[distance, mass], &force, &names, &keplaw::Options::default())?;
//! assert!(found.is_exact);
//! assert_eq!(found.best().text, "9.8*mass/distance**2");
//! # Ok::<(), keplaw::Error>(())
//! ```
//!
//! The search has two parts. The [direct search](discover) tests every pair of a large library of short
//! expressions with linear algebra; it finds most physical laws in about a second. If nothing fits exactly, guided
//! growth improves the best formulas step by step, and the result is a list from short to accurate.

mod clock;
mod direct;
mod expr;
mod growth;
mod kernel;
mod linalg;
mod names;
mod rows;

pub mod cli;
pub mod csv;

use std::fmt;
use std::time::{Duration, Instant};

use self::clock::Clock;
use self::direct::{ENOUGH_ROWS, Found};
pub use self::expr::{Expr, Function};
use self::growth::{Limits, Table, balance};
pub use self::names::clean_names;
use self::names::is_usable;

/// The fewest rows that a table may have.
pub const FEWEST_ROWS: usize = 3;

/// How long and how hard to search.
#[derive(Clone, Debug)]
pub struct Options {
    /// Time limit in seconds. The result comes within a second or two of it, or earlier if a formula fits exactly.
    pub seconds: f64,
    /// Number of threads; 0 uses all processors.
    pub threads: usize,
    /// A formula is exact if it leaves less than this part of the spread of the target unexplained.
    pub tolerance: f64,
    /// Larger tables are searched on this many rows, picked at random but always the same.
    pub most_rows: usize,
    /// Stop growing after this many formulas. With enough time, every run then gives the same result.
    pub expansions: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self { seconds: 30.0, threads: 0, tolerance: 1e-9, most_rows: 2000, expansions: usize::MAX }
    }
}

/// Why a table cannot be searched.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// There are fewer rows than [`FEWEST_ROWS`].
    TooFewRows(usize),
    /// There is no input column.
    NoInputs,
    /// This input column has another length than the target.
    UnequalLengths(String),
    /// This column has a value that is not a finite number.
    NotFinite(String),
    /// All values of the target are the same.
    ConstantTarget,
    /// The number of names is not the number of input columns.
    NameCount,
    /// This name is repeated, is not an identifier or is the name of a function. See [`clean_names`].
    BadName(String),
    /// This option has a value that makes no sense.
    BadOption(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewRows(rows) => write!(f, "the table has {rows} rows, and at least {FEWEST_ROWS} are needed"),
            Self::NoInputs => write!(f, "there is no input column"),
            Self::UnequalLengths(name) => write!(f, "column {name} is not as long as the target"),
            Self::NotFinite(name) => write!(f, "column {name} has a value that is not a finite number"),
            Self::ConstantTarget => write!(f, "all values of the target are the same"),
            Self::NameCount => write!(f, "every input column needs one name"),
            Self::BadName(name) => write!(f, "{name:?} cannot be the name of a column in a formula"),
            Self::BadOption(name) => write!(f, "the value of the option {name} makes no sense"),
        }
    }
}

impl std::error::Error for Error {}

/// One formula of the result.
#[derive(Clone, Debug)]
pub struct Formula {
    /// The formula as Python would write it, with `sin`, `cos`, `exp`, `log`, `tanh`, `abs`, `sqrt`, `arcsin`, `arccos`.
    pub text: String,
    /// The formula as a tree.
    pub expr: Expr,
    /// Length in symbols: numbers, variables, functions and operators count one each.
    pub size: usize,
    /// The part of the spread of the target that the formula leaves unexplained, on all rows: 0 is perfect, and 1 is no
    /// better than the mean.
    pub error: f64,
    /// The same error on rows left out of the fit: what to expect on new rows of the same kind.
    pub error_on_new_rows: f64,
}

impl Formula {
    /// The value of the formula on every row of the input columns, given in the order of the search.
    /// It is not a finite number where the formula is not defined.
    #[must_use]
    pub fn predict(&self, columns: &[Vec<f64>]) -> Vec<f64> {
        self.expr.evaluate(columns, columns.first().map_or(0, Vec::len))
    }

    /// The coefficient of determination on all rows of the search: 1 is perfect.
    #[must_use]
    pub fn r2(&self) -> f64 {
        1.0 - self.error * self.error
    }
}

/// The result of a search.
#[derive(Clone, Debug)]
pub struct Discovery {
    /// Formulas from short to long, each more accurate than the ones before. Never empty.
    pub formulas: Vec<Formula>,
    /// Position of the formula with the best balance of accuracy and length.
    pub best: usize,
    /// The best formula fits all rows, up to the tolerance, and there are enough rows for that to mean something.
    pub is_exact: bool,
    /// How long the search took.
    pub seconds: f64,
}

impl Discovery {
    /// The formula with the best balance of accuracy and length.
    #[must_use]
    pub fn best(&self) -> &Formula {
        &self.formulas[self.best]
    }
}

/// Finds formulas for `target` from the input `columns`.
///
/// # Errors
///
/// If the table, a name or an option cannot be used; see [`Error`].
pub fn discover(columns: &[Vec<f64>], target: &[f64], names: &[String], options: &Options) -> Result<Discovery, Error> {
    let start = Instant::now();
    check(columns, target, names, options)?;
    let search = || search(columns, target, names, options, start);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(options.threads).build();
    Ok(pool.map_or_else(|_| search(), |pool| pool.install(search)))
}

fn check(columns: &[Vec<f64>], target: &[f64], names: &[String], options: &Options) -> Result<(), Error> {
    if target.len() < FEWEST_ROWS {
        return Err(Error::TooFewRows(target.len()));
    }
    if columns.is_empty() {
        return Err(Error::NoInputs);
    }
    if names.len() != columns.len() {
        return Err(Error::NameCount);
    }
    for (i, (name, column)) in names.iter().zip(columns).enumerate() {
        if !is_usable(name) || names[..i].contains(name) {
            return Err(Error::BadName(name.clone()));
        }
        if column.len() != target.len() {
            return Err(Error::UnequalLengths(name.clone()));
        }
        if column.iter().any(|v| !v.is_finite()) {
            return Err(Error::NotFinite(name.clone()));
        }
    }
    if target.iter().any(|v| !v.is_finite()) {
        return Err(Error::NotFinite("target".into()));
    }
    if target.iter().all(|v| *v == target[0]) {
        return Err(Error::ConstantTarget);
    }
    if !(options.seconds > 0.0 && options.seconds < 1e7) {
        return Err(Error::BadOption("seconds"));
    }
    if options.tolerance.is_nan() || options.tolerance < 0.0 {
        return Err(Error::BadOption("tolerance"));
    }
    if options.most_rows < FEWEST_ROWS {
        return Err(Error::BadOption("most_rows"));
    }
    Ok(())
}

/// The part of the time that the direct search may take.
const DIRECT_SHARE: f64 = 0.57;
/// Formulas of the direct search that growth starts from, besides the best of every length.
const SEEDS: usize = 60;

fn search(columns: &[Vec<f64>], target: &[f64], names: &[String], options: &Options, start: Instant) -> Discovery {
    let chosen = rows::choose(target.len(), options.most_rows);
    let pick = |values: &[f64]| -> Vec<f64> { chosen.iter().map(|&row| values[row]).collect() };
    let mut table = Table::new(columns.iter().map(|column| pick(column)).collect(), pick(target));
    if table.spread <= 1e-300 {
        // The rows picked happen to be all the same; use everything.
        table = Table::new(columns.to_vec(), target.to_vec());
    }
    let whole = Table::new(columns.to_vec(), target.to_vec());
    let finish = |expr: Expr, error_on_new_rows: Option<f64>| {
        let error = whole.error(&expr);
        let text = expr.to_text(names);
        let size = expr.size();
        Formula { text, expr, size, error, error_on_new_rows: error_on_new_rows.unwrap_or(error) }
    };

    let clock = |share: f64| Clock::new(start, Duration::from_secs_f64(options.seconds * share));
    let outcome = direct::search(&table.columns, &table.target, options.tolerance, &clock(DIRECT_SHARE));
    let rows = table.target.len();
    // Rounding may cost a little of the tolerance. All rows count, not only those of the search.
    let fits_all = |formula: &Formula| formula.error < 1.2 * options.tolerance;
    if let Some(exact) = outcome.exact {
        let expr = shorten(&table, exact.expr, &outcome.found, options, &clock(1.0));
        let formula = finish(expr, None);
        if fits_all(&formula) {
            let seconds = start.elapsed().as_secs_f64();
            return Discovery { formulas: vec![formula], best: 0, is_exact: true, seconds };
        }
    }
    let enough = rows >= ENOUGH_ROWS;
    let limits = Limits {
        clock: &clock(1.0),
        tolerance: if enough { options.tolerance } else { 0.0 },
        expansions: options.expansions,
    };
    let checked = growth::grow(&table, seeds(&outcome.found, rows), &limits);
    let length = |i: &usize| balance(&checked[*i].fit, rows);
    let best = (0..checked.len()).min_by(|a, b| length(a).total_cmp(&length(b)));
    let mut formulas: Vec<Formula> =
        checked.into_iter().map(|c| finish(c.fit.expr, Some(c.error_on_new_rows))).collect();
    if formulas.is_empty() {
        let mean = target.iter().sum::<f64>() / target.len() as f64;
        formulas.push(finish(Expr::Number(mean), None));
    }
    let best = best.unwrap_or(0);
    let is_exact = enough && fits_all(&formulas[best]);
    Discovery { formulas, best, is_exact, seconds: start.elapsed().as_secs_f64() }
}

/// An exact formula of up to this many symbols is taken as it is.
const SHORT: usize = 10;
/// How many formulas may grow in search of a shorter one.
const SHORTENING: usize = 64;

/// The numbers of an exact formula with as few digits as possible. A long one may be a clumsy way of writing the law,
/// or a very good approximation, so growth gets a chance to find one that is shorter and exact as well.
fn shorten(table: &Table, exact: Expr, found: &[Found], options: &Options, clock: &Clock) -> Expr {
    let exact = table.fit(exact.clone(), 10).map_or(exact, |fit| table.round(fit).expr);
    if exact.size() <= SHORT {
        return exact;
    }
    let mut start = seeds(found, table.target.len());
    start.push(exact.clone());
    let limits = Limits { clock, tolerance: 0.0, expansions: SHORTENING.min(options.expansions) };
    let grown = growth::grow(table, start, &limits).into_iter().map(|checked| checked.fit);
    let shorter = grown.filter(|fit| fit.error < options.tolerance && fit.size < exact.size());
    shorter.min_by_key(|fit| fit.size).map_or(exact, |fit| fit.expr)
}

/// The formulas worth improving: each that is better than all shorter ones, and those with the best balance.
fn seeds(found: &[Found], rows: usize) -> Vec<Expr> {
    let mut found: Vec<&Found> = found.iter().filter(|f| f.error < 1.0).collect();
    found.sort_by(|a, b| a.cost.total_cmp(&b.cost).then(a.error.total_cmp(&b.error)));
    let mut lowest = 1.0;
    let mut seeds = vec![];
    for f in &found {
        if f.error < lowest * 0.998 {
            lowest = f.error;
            seeds.push(f.expr.clone());
        }
    }
    found.sort_by(|a, b| a.criterion(rows).total_cmp(&b.criterion(rows)));
    seeds.extend(found.iter().take(SEEDS).map(|f| f.expr.clone()));
    seeds
}
