//! The `keplaw` command.

use std::process::ExitCode;

fn main() -> ExitCode {
    ExitCode::from(keplaw::cli::run(std::env::args().skip(1)))
}
