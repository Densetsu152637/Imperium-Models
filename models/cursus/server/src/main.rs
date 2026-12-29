use std::process::ExitCode;

use cursus_server::app::{Machine, check_serving_route, run};
use cursus_server::cli::Cli;

fn main() -> ExitCode {
    let cli = Cli::parse_normalized();
    if let Err(error) = check_serving_route(&cli) {
        eprintln!("cursus-server: {error}");
        return ExitCode::FAILURE;
    }
    serve(cli)
}

#[tokio::main]
async fn serve(cli: Cli) -> ExitCode {
    run(cli, &Machine::real()).await
}
