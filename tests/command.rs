//! The command as a user sees it.

use std::io::Write as _;
use std::process::{Command, Output, Stdio};

const TABLE: &str = "city;side;area\nA;1,5;2,25\nB;2;4\nC;3;9\nD;4;16\nE;5,5;30,25\nF;7;49\n";

fn keplaw(arguments: &[&str], input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_keplaw"))
        .args(arguments)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    child.wait_with_output().unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[test]
fn prints_the_formula() {
    let output = keplaw(&["-", "--expansions", "8"], TABLE);
    assert!(output.status.success());
    assert!(text(&output.stdout).contains("\narea = side**2\n"), "{}", text(&output.stdout));
    assert!(text(&output.stderr).contains("without numbers: city"));
}

#[test]
fn prints_json() {
    let output = keplaw(&["-", "--json", "--expansions", "8", "-t", "side", "-i", "area"], TABLE);
    let json = text(&output.stdout);
    assert!(json.contains(r#""target": "side""#) && json.contains(r#""formula": "sqrt(area)""#), "{json}");
}

#[test]
fn fails_with_a_message() {
    let output = keplaw(&["-", "-t", "volume"], TABLE);
    assert_eq!(output.status.code(), Some(2));
    assert!(text(&output.stderr).contains("no column \"volume\""));
    assert!(output.stdout.is_empty());
}

#[test]
fn shows_help_and_version() {
    assert!(text(&keplaw(&["--help"], "").stdout).contains("Usage: keplaw"));
    assert!(text(&keplaw(&["-V"], "").stdout).contains(env!("CARGO_PKG_VERSION")));
}
