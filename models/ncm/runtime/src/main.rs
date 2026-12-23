use std::process::ExitCode;

use ncm_server::app::{Machine, run};
use ncm_server::cli::Cli;

#[tokio::main]
async fn main() -> ExitCode {
    run(Cli::parse_normalized(), &Machine::real()).await
}
