use std::process::ExitCode;

use cursus_server::app::{Machine, run};
use cursus_server::cli::Cli;

#[tokio::main]
async fn main() -> ExitCode {
    run(Cli::parse_normalized(), &Machine::real()).await
}
