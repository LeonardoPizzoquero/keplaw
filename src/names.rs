//! Names of columns that can stand in a formula.

/// Names with a meaning of their own in a formula or in Python.
const RESERVED: [&str; 16] = [
    "sin", "cos", "exp", "log", "tanh", "abs", "sqrt", "arcsin", "arccos", "and", "or", "not", "in", "is", "if",
    "lambda",
];

pub fn is_usable(name: &str) -> bool {
    let is_part = |c: char| c.is_alphanumeric() || c == '_';
    let starts_well = name.chars().next().is_some_and(|c| is_part(c) && !c.is_numeric());
    starts_well && name.chars().all(is_part) && !RESERVED.contains(&name)
}

/// Turns any names into different identifiers: `"mass (kg)"` becomes `mass_kg`, and `exp` becomes `exp_`.
#[must_use]
pub fn clean_names<S: AsRef<str>>(names: &[S]) -> Vec<String> {
    let mut clean: Vec<String> = vec![];
    for (i, name) in names.iter().enumerate() {
        let words = name.as_ref().split(|c: char| !(c.is_alphanumeric() || c == '_')).filter(|word| !word.is_empty());
        let mut base = words.collect::<Vec<_>>().join("_");
        if base.is_empty() {
            base = format!("x{i}");
        }
        if base.starts_with(char::is_numeric) {
            base.insert(0, '_');
        }
        if RESERVED.contains(&base.as_str()) {
            base.push('_');
        }
        let mut unique = base.clone();
        let mut copy = 2;
        while clean.contains(&unique) {
            unique = format!("{base}_{copy}");
            copy += 1;
        }
        clean.push(unique);
    }
    clean
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn makes_different_identifiers() {
        let clean = clean_names(&["mass (kg)", "exp", "2nd", "", "mass-kg", "pressão"]);
        assert_eq!(clean, ["mass_kg", "exp_", "_2nd", "x3", "mass_kg_2", "pressão"]);
        assert!(clean.iter().all(|name| is_usable(name)));
    }

    #[test]
    fn refuses_functions_and_operators() {
        assert!(!is_usable("log") && !is_usable("a-b") && !is_usable("") && !is_usable("1a"));
    }
}
