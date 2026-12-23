//! Reads tables of numbers from text: commas, semicolons or tabs, with a header line.

use crate::names::clean_names;

/// A table split into input columns and a target.
#[derive(Clone, Debug, PartialEq)]
pub struct Data {
    /// Names of the input columns, ready for a formula.
    pub names: Vec<String>,
    /// The input columns.
    pub columns: Vec<Vec<f64>>,
    /// The name of the target as the file has it.
    pub target_name: String,
    /// The target.
    pub target: Vec<f64>,
    /// Columns left out because most of their values are not numbers.
    pub ignored_columns: Vec<String>,
    /// Rows left out because a value is missing or is not a number.
    pub skipped_rows: usize,
}

/// Reads `text`. The target is the column of that name, or the last one. `inputs` limits the input columns.
///
/// With semicolons between the values, numbers may have a decimal comma.
///
/// # Errors
///
/// A message for people, if the header is missing, a named column does not exist or is not made of numbers, or no row
/// is complete.
pub fn read(text: &str, target: Option<&str>, inputs: Option<&[String]>) -> Result<Data, String> {
    let text = text.trim_start_matches('\u{feff}');
    let mut lines = text.lines().filter(|line| !line.trim().is_empty());
    let header = lines.next().ok_or("the table is empty")?;
    let separator = [';', '\t', ','].into_iter().find(|&c| header.contains(c)).unwrap_or(',');
    let header = split(header, separator);
    let cells: Vec<Vec<String>> = lines.map(|line| split(line, separator)).collect();
    if header.iter().all(|name| number(name, separator).is_some()) {
        return Err("the first line must have the names of the columns".into());
    }
    let find = |name: &str| {
        let place = header.iter().position(|other| other == name);
        place.ok_or_else(|| format!("there is no column {name:?}; the columns are: {}", header.join(", ")))
    };
    let target = target.map_or(Ok(header.len() - 1), find)?;
    let wanted: Vec<usize> = match inputs {
        Some(names) => names.iter().map(|name| find(name)).collect::<Result<_, _>>()?,
        None => (0..header.len()).filter(|&i| i != target).collect(),
    };
    if wanted.contains(&target) {
        return Err(format!("column {:?} cannot be the target and an input", header[target]));
    }
    let value = |row: &Vec<String>, column: usize| row.get(column).and_then(|cell| number(cell, separator));
    let is_numeric = |column: usize| cells.iter().filter(|row| value(row, column).is_some()).count() * 2 > cells.len();
    let (numeric, other): (Vec<usize>, Vec<usize>) = wanted.into_iter().partition(|&column| is_numeric(column));
    let named = |columns: &[usize]| -> Vec<String> { columns.iter().map(|&i| header[i].clone()).collect() };
    if let Some(name) = other.first().filter(|_| inputs.is_some()).or((!is_numeric(target)).then_some(&target)) {
        return Err(format!("most values of column {:?} are not numbers", header[*name]));
    }
    let row_values = |row: &Vec<String>| -> Option<(Vec<f64>, f64)> {
        let inputs = numeric.iter().map(|&column| value(row, column)).collect::<Option<_>>()?;
        Some((inputs, value(row, target)?))
    };
    let rows: Vec<(Vec<f64>, f64)> = cells.iter().filter_map(row_values).collect();
    if rows.is_empty() {
        return Err("no row has a number in every column".into());
    }
    Ok(Data {
        names: clean_names(&named(&numeric)),
        columns: (0..numeric.len()).map(|i| rows.iter().map(|(inputs, _)| inputs[i]).collect()).collect(),
        target_name: header[target].clone(),
        target: rows.iter().map(|(_, target)| *target).collect(),
        ignored_columns: named(&other),
        skipped_rows: cells.len() - rows.len(),
    })
}

fn number(cell: &str, separator: char) -> Option<f64> {
    let value: Option<f64> = match cell.parse() {
        Err(_) if separator != ',' => cell.replace('.', "").replacen(',', ".", 1).parse().ok(),
        parsed => parsed.ok(),
    };
    value.filter(|v| v.is_finite())
}

/// Splits a line into cells. Quotes protect separators, and two quotes in a row stand for one.
fn split(line: &str, separator: char) -> Vec<String> {
    let mut cells = vec![String::new()];
    let mut quoted = false;
    let mut characters = line.trim_end_matches('\r').chars().peekable();
    while let Some(c) = characters.next() {
        let cell = cells.last_mut().expect("there is always a cell");
        match c {
            '"' if quoted && characters.peek() == Some(&'"') => {
                characters.next();
                cell.push('"');
            }
            '"' => quoted = !quoted,
            c if c == separator && !quoted => cells.push(String::new()),
            c => cell.push(c),
        }
    }
    cells.into_iter().map(|cell| cell.trim().to_string()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_inputs_and_target() {
        let data = read("a,\"b, wide\",city,y\n1,2,Rome,3\n4,,Oslo,6\n7,8,Bern,9\n", None, None).unwrap();
        assert_eq!(data.names, ["a", "b_wide"]);
        assert_eq!(data.columns, [[1.0, 7.0], [2.0, 8.0]]);
        assert_eq!(data.target, [3.0, 9.0]);
        assert_eq!((data.ignored_columns, data.skipped_rows), (vec!["city".to_string()], 1));
    }

    #[test]
    fn reads_decimal_commas() {
        let data = read("y;x\n1,5;2\n1.234,5;3\n", Some("y"), None).unwrap();
        assert_eq!((data.target, data.columns), (vec![1.5, 1234.5], vec![vec![2.0, 3.0]]));
    }

    #[test]
    fn explains_what_is_wrong() {
        assert!(read("a,b\n1,2", Some("c"), None).unwrap_err().contains("the columns are: a, b"));
        assert!(read("1,2\n3,4", None, None).unwrap_err().contains("names"));
        assert!(read("a,b\nx,2", None, Some(&["a".into()])).unwrap_err().contains("not numbers"));
        assert!(read("", None, None).is_err());
    }
}
