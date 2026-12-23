//! Python bindings: thin wrappers, the rest is in `python/keplaw/__init__.py`.

use pyo3::prelude::*;

#[pymodule]
mod _keplaw {
    use keplaw::{Expr, Options};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    #[pymodule_export]
    #[allow(non_upper_case_globals)]
    const __version__: &str = env!("CARGO_PKG_VERSION");

    /// One formula of a result.
    #[pyclass(frozen, module = "keplaw")]
    struct Formula {
        /// The formula as Python would write it.
        #[pyo3(get)]
        text: String,
        /// Length in symbols.
        #[pyo3(get)]
        size: usize,
        /// The part of the spread of the target left unexplained, on all rows.
        #[pyo3(get)]
        error: f64,
        /// The same on rows left out of the fit.
        #[pyo3(get)]
        error_on_new_rows: f64,
        /// The coefficient of determination: 1 is perfect.
        #[pyo3(get)]
        r2: f64,
        expr: Expr,
    }

    #[pymethods]
    impl Formula {
        fn predict_columns(&self, columns: Vec<Vec<f64>>) -> Vec<f64> {
            self.expr.evaluate(&columns, columns.first().map_or(0, Vec::len))
        }

        fn __repr__(&self) -> String {
            format!("Formula({:?}, size={}, r2={:.6})", self.text, self.size, self.r2)
        }

        fn __str__(&self) -> &str {
            &self.text
        }
    }

    /// Formulas from short to long, the position of the best, whether it is exact, and the time taken.
    type Found = (Vec<Formula>, usize, bool, f64);

    #[pyfunction]
    fn discover_columns(
        py: Python<'_>,
        columns: Vec<Vec<f64>>,
        target: Vec<f64>,
        names: Vec<String>,
        seconds: f64,
        threads: usize,
        expansions: Option<usize>,
    ) -> PyResult<Found> {
        let expansions = expansions.unwrap_or(usize::MAX);
        let options = Options { seconds, threads, expansions, ..Options::default() };
        let found = py
            .detach(|| keplaw::discover(&columns, &target, &names, &options))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let convert = |f: keplaw::Formula| Formula {
            r2: f.r2(),
            text: f.text,
            size: f.size,
            error: f.error,
            error_on_new_rows: f.error_on_new_rows,
            expr: f.expr,
        };
        let formulas = found.formulas.into_iter().map(convert).collect();
        Ok((formulas, found.best, found.is_exact, found.seconds))
    }

    /// Turns any names into identifiers that can stand in a formula.
    #[pyfunction]
    fn clean_names(names: Vec<String>) -> Vec<String> {
        keplaw::clean_names(&names)
    }

    /// Names, input columns, name of the target, target, ignored columns and number of skipped rows.
    type Table = (Vec<String>, Vec<Vec<f64>>, String, Vec<f64>, Vec<String>, usize);

    #[pyfunction]
    fn read_csv(text: &str, target: Option<&str>, inputs: Option<Vec<String>>) -> PyResult<Table> {
        let data = keplaw::csv::read(text, target, inputs.as_deref()).map_err(PyValueError::new_err)?;
        Ok((data.names, data.columns, data.target_name, data.target, data.ignored_columns, data.skipped_rows))
    }

    /// Runs the command line and returns its exit status.
    #[pyfunction]
    fn run_cli(py: Python<'_>, arguments: Vec<String>) -> u8 {
        py.detach(|| keplaw::cli::run(arguments))
    }
}
