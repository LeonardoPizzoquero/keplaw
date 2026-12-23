//! The command line, shared by the Rust program and the Python package.

use std::fmt::Write as _;
use std::io::Read as _;

use crate::csv::{Data, read};
use crate::{Discovery, Formula, Options, discover};

const HELP: &str = "\
Finds the formula behind a table of numbers.

Usage: keplaw TABLE [options]

  TABLE                 a file with a header line and commas, semicolons or tabs; - reads standard input

  -t, --target NAME     the column to explain (default: the last one)
  -i, --inputs A,B      use only these input columns (default: all others with numbers)
  -s, --seconds N       time limit (default: 30); a formula that fits exactly ends the search earlier
  -j, --threads N       threads (default: all processors)
      --expansions N    stop growing after N formulas, for a result that does not depend on the time
      --json            print the result as JSON
  -h, --help            show this help
  -V, --version         show the version

Exit status: 0 done, 2 error (message on standard error).
";

struct Arguments {
    path: String,
    target: Option<String>,
    inputs: Option<Vec<String>>,
    options: Options,
    json: bool,
}

/// What the arguments ask for: a text to print, or a search.
enum Request {
    Show(String),
    Search(Box<Arguments>),
}

/// Runs the command with the given arguments (without the name of the program) and returns the exit status.
pub fn run(arguments: impl IntoIterator<Item = String>) -> u8 {
    match execute(arguments) {
        Ok(output) => {
            print!("{output}");
            0
        }
        Err(message) => {
            eprintln!("keplaw: {message}");
            2
        }
    }
}

fn execute(arguments: impl IntoIterator<Item = String>) -> Result<String, String> {
    let arguments = match parse(arguments)? {
        Request::Show(text) => return Ok(text),
        Request::Search(arguments) => arguments,
    };
    let data = read(&load(&arguments.path)?, arguments.target.as_deref(), arguments.inputs.as_deref())?;
    if !data.ignored_columns.is_empty() {
        eprintln!("keplaw: left out columns without numbers: {}", data.ignored_columns.join(", "));
    }
    if data.skipped_rows > 0 {
        eprintln!("keplaw: skipped {} incomplete rows", data.skipped_rows);
    }
    let found = discover(&data.columns, &data.target, &data.names, &arguments.options).map_err(|e| e.to_string())?;
    Ok(if arguments.json { as_json(&found, &data) } else { as_table(&found, &data) })
}

fn parse(arguments: impl IntoIterator<Item = String>) -> Result<Request, String> {
    let mut path = None;
    let (mut target, mut inputs, mut json) = (None, None, false);
    let mut options = Options::default();
    let mut rest = arguments.into_iter();
    while let Some(argument) = rest.next() {
        let mut value = || rest.next().ok_or_else(|| format!("{argument} needs a value"));
        match argument.as_str() {
            "-h" | "--help" => return Ok(Request::Show(HELP.into())),
            "-V" | "--version" => return Ok(Request::Show(format!("keplaw {}\n", env!("CARGO_PKG_VERSION")))),
            "-t" | "--target" => target = Some(value()?),
            "-i" | "--inputs" => inputs = Some(value()?.split(',').map(|name| name.trim().to_string()).collect()),
            "-s" | "--seconds" => options.seconds = number(&argument, &value()?)?,
            "-j" | "--threads" => options.threads = number(&argument, &value()?)?,
            "--expansions" => options.expansions = number(&argument, &value()?)?,
            "--json" => json = true,
            other if other.starts_with('-') && other != "-" => {
                return Err(format!("unknown option {other}; see --help"));
            }
            _ if path.is_some() => return Err(format!("unexpected argument {argument}; see --help")),
            _ => path = Some(argument),
        }
    }
    let path = path.ok_or("which table? See --help")?;
    Ok(Request::Search(Box::new(Arguments { path, target, inputs, options, json })))
}

fn number<T: std::str::FromStr>(option: &str, value: &str) -> Result<T, String> {
    value.parse().map_err(|_| format!("{value:?} is not a valid value for {option}"))
}

fn load(path: &str) -> Result<String, String> {
    let mut text = String::new();
    let result = if path == "-" {
        std::io::stdin().read_to_string(&mut text).map(|_| ())
    } else {
        std::fs::read_to_string(path).map(|content| text = content)
    };
    result.map(|()| text).map_err(|error| format!("{path}: {error}"))
}

fn as_table(found: &Discovery, data: &Data) -> String {
    let mut out = String::from("  size     R2  R2 on new rows  formula\n");
    for (i, formula) in found.formulas.iter().enumerate() {
        let mark = if i == found.best { '*' } else { ' ' };
        let (known, new) = (r2_text(formula.error), r2_text(formula.error_on_new_rows));
        let _ = writeln!(out, "{mark} {:4}  {known}  {new:>14}  {}", formula.size, formula.text);
    }
    let verdict = if found.is_exact { "fits all rows exactly" } else { "best balance of accuracy and length" };
    let _ = writeln!(out, "\n{} = {}\n({verdict}; {:.1} s)", data.target_name, found.best().text, found.seconds);
    out
}

/// Rounds down, so that only a perfect fit shows as 1.
fn r2_text(error: f64) -> String {
    let r2 = 1.0 - error * error;
    let rounded = if error < 1e-6 { 1.0 } else { (r2 * 1e3).floor() / 1e3 };
    if rounded > -10.0 { format!("{rounded:.3}") } else { "< -10".into() }
}

fn as_json(found: &Discovery, data: &Data) -> String {
    let formula = |f: &Formula| {
        format!(
            r#"{{"formula": {}, "size": {}, "error": {}, "error_on_new_rows": {}}}"#,
            quote(&f.text),
            f.size,
            json_number(f.error),
            json_number(f.error_on_new_rows)
        )
    };
    let all: Vec<String> = found.formulas.iter().map(|f| format!("    {}", formula(f))).collect();
    format!(
        "{{\n  \"target\": {},\n  \"best\": {},\n  \"is_exact\": {},\n  \"seconds\": {:.3},\n  \"formulas\": [\n{}\n  ]\n}}\n",
        quote(&data.target_name),
        formula(found.best()),
        found.is_exact,
        found.seconds,
        all.join(",\n")
    )
}

fn json_number(value: f64) -> String {
    if value.is_finite() { format!("{value:?}") } else { "null".into() }
}

fn quote(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failure(arguments: &[&str]) -> String {
        execute(arguments.iter().map(ToString::to_string)).unwrap_err()
    }

    #[test]
    fn explains_wrong_arguments() {
        assert!(failure(&[]).contains("--help"));
        assert!(failure(&["--fast"]).contains("unknown option --fast"));
        assert!(failure(&["a.csv", "b.csv"]).contains("unexpected argument b.csv"));
        assert!(failure(&["a.csv", "-s"]).contains("needs a value"));
        assert!(failure(&["a.csv", "-s", "soon"]).contains("not a valid value"));
        assert!(failure(&["no such file.csv"]).contains("no such file.csv"));
    }

    #[test]
    fn quotes_text_for_json() {
        assert_eq!(quote("a \"b\"\n"), r#""a \"b\"\u000a""#);
    }

    #[test]
    fn only_a_perfect_fit_shows_as_one() {
        assert_eq!((r2_text(0.0).as_str(), r2_text(0.001).as_str()), ("1.000", "0.999"));
    }
}
