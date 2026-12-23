//! The library as a user sees it.

use keplaw::{Discovery, Error, Options, discover};

/// Numbers spread evenly between `low` and `high`, in an order that looks random.
fn spread(rows: u32, step: u32, low: f64, high: f64) -> Vec<f64> {
    (0..rows).map(|i| low + (high - low) * f64::from(i * step % rows) / f64::from(rows - 1)).collect()
}

fn search(columns: &[(&str, Vec<f64>)], law: impl Fn(&[f64]) -> f64, options: &Options) -> Discovery {
    let rows = columns[0].1.len();
    let row = |i: usize| columns.iter().map(|(_, column)| column[i]).collect::<Vec<f64>>();
    let target: Vec<f64> = (0..rows).map(|i| law(&row(i))).collect();
    let names: Vec<String> = columns.iter().map(|(name, _)| (*name).to_string()).collect();
    let values: Vec<Vec<f64>> = columns.iter().map(|(_, column)| column.clone()).collect();
    discover(&values, &target, &names, options).unwrap()
}

#[test]
fn finds_newtons_law() {
    let columns =
        [("m1", spread(211, 37, 1.0, 9.0)), ("m2", spread(211, 53, 1.0, 9.0)), ("r", spread(211, 97, 0.5, 4.0))];
    let found = search(&columns, |v| 6.674e-11 * v[0] * v[1] / (v[2] * v[2]), &Options::default());
    assert!(found.is_exact);
    assert_eq!(found.best().text, "6.674e-11*m1*m2/r**2");
}

#[test]
fn finds_the_law_of_cosines() {
    let columns =
        [("a", spread(211, 37, 1.0, 5.0)), ("b", spread(211, 53, 1.0, 5.0)), ("angle", spread(211, 97, 0.1, 3.0))];
    let law = |v: &[f64]| (v[0] * v[0] + v[1] * v[1] - 2.0 * v[0] * v[1] * v[2].cos()).sqrt();
    let found = search(&columns, law, &Options::default());
    assert!(found.is_exact);
    assert_eq!(found.best().text, "sqrt(a**2 + b**2 - 2*a*b*cos(angle))");
}

#[test]
fn finds_keplers_law_in_eight_planets() {
    let distance = vec![0.387, 0.723, 1.0, 1.524, 5.203, 9.537, 19.19, 30.07];
    let period = [87.97, 224.70, 365.26, 686.98, 4332.6, 10759.0, 30689.0, 60195.0];
    let options = Options { expansions: 100, seconds: 60.0, ..Options::default() };
    let found = discover(&[distance], &period, &["distance".into()], &options).unwrap();
    let best = &found.best().text;
    assert!(best.starts_with("365.") && best.ends_with("*distance**1.5"), "{best}");
    assert!(!found.is_exact, "eight rows prove nothing");
}

/// Enough time for `expansions` to be the only limit.
fn limited() -> Options {
    Options { expansions: 24, seconds: 300.0, ..Options::default() }
}

fn noisy() -> Discovery {
    let columns = [("x", spread(151, 37, 0.0, 6.0)), ("z", spread(151, 53, -2.0, 2.0))];
    let law = |v: &[f64]| 3.0 * v[0].sin() + v[1] * v[1] + 0.05 * (v[0] * 977.0 + v[1] * 613.0).sin();
    search(&columns, law, &limited())
}

#[test]
fn the_list_goes_from_short_to_accurate() {
    let found = noisy();
    assert!(!found.is_exact);
    assert!(found.formulas.is_sorted_by(|a, b| a.size < b.size && a.error > b.error));
    assert!(found.best().r2() > 0.99 && found.best().error_on_new_rows < 0.1);
}

#[test]
fn every_run_gives_the_same_result() {
    let texts = |found: Discovery| found.formulas.into_iter().map(|f| f.text).collect::<Vec<_>>();
    assert_eq!(texts(noisy()), texts(noisy()));
}

#[test]
fn predictions_match_the_error() {
    let columns = [("x", spread(151, 37, 1.0, 6.0))];
    let found = search(&columns, |v| 2.0 / v[0] + 1.0, &Options::default());
    let predicted = found.best().predict(&[vec![1.0, 2.0, 4.0]]);
    for (value, expected) in predicted.iter().zip([3.0, 2.0, 1.5]) {
        assert!((value - expected).abs() < 1e-9);
    }
}

#[test]
fn large_sorted_tables_work() {
    let x: Vec<f64> = (0..50_000).map(|i| f64::from(i) / 5000.0).collect();
    let found = search(&[("t", x)], |v| 4.0 * (-0.5 * v[0]).exp(), &Options::default());
    assert!(found.is_exact);
    assert_eq!(found.best().text, "4*exp(-0.5*t)");
}

#[test]
fn roots_of_negative_columns_can_be_computed() {
    let columns = [("energy", spread(211, 37, -9.0, -1.0)), ("m", spread(211, 53, 1.0, 5.0))];
    let found = search(&columns, |v| (-v[0]).sqrt() * v[1], &Options::default());
    assert!(found.is_exact);
    let value = found.best().predict(&[vec![-4.0], vec![3.0]])[0];
    assert!((value - 6.0).abs() < 1e-6, "{} gives {value}", found.best().text);
}

#[test]
fn exact_means_all_rows_of_a_large_table() {
    let x: Vec<f64> = (0..30_000).map(|i| 1.0 + f64::from(i) / 1000.0).collect();
    // One row in ten thousand is different, and the search sees none of them.
    let y: Vec<f64> = x.iter().enumerate().map(|(i, x)| x * x + if i % 10_000 == 23 { 5.0 } else { 0.0 }).collect();
    let found = discover(&[x], &y, &["x".into()], &limited()).unwrap();
    assert!(!found.is_exact);
    assert_eq!(found.best().text, "x**2");
}

#[test]
fn explains_unusable_tables() {
    let ask = |columns: &[Vec<f64>], target: &[f64], name: &str, options: &Options| {
        discover(columns, target, &vec![name.to_string(); columns.len()], options).unwrap_err()
    };
    let (x, y) = (vec![1.0, 2.0, 3.0], [2.0, 4.0, 7.0]);
    let usual = Options::default();
    assert_eq!(ask(std::slice::from_ref(&x), &y[..2], "x", &usual), Error::TooFewRows(2));
    assert_eq!(ask(&[], &y, "x", &usual), Error::NoInputs);
    assert_eq!(ask(&[vec![1.0]], &y, "x", &usual), Error::UnequalLengths("x".into()));
    assert_eq!(ask(&[vec![1.0, f64::NAN, 3.0]], &y, "x", &usual), Error::NotFinite("x".into()));
    assert_eq!(ask(std::slice::from_ref(&x), &[5.0; 3], "x", &usual), Error::ConstantTarget);
    assert_eq!(ask(std::slice::from_ref(&x), &y, "sin", &usual), Error::BadName("sin".into()));
    assert_eq!(ask(&[x.clone(), x.clone()], &y, "x", &usual), Error::BadName("x".into()));
    let none = Options { seconds: 0.0, ..Options::default() };
    assert_eq!(ask(&[x], &y, "x", &none), Error::BadOption("seconds"));
}

#[test]
fn constant_columns_and_tiny_tables_do_no_harm() {
    let found = discover(
        &[vec![1.0, 2.0, 3.0, 4.0], vec![7.0; 4]],
        &[2.1, 3.9, 6.0, 8.1],
        &["x".into(), "same".into()],
        &limited(),
    )
    .unwrap();
    assert!(found.best().r2() > 0.99);
}
