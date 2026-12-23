use std::process::ExitCode;

use ncm_guard::loss::DEVICE_LOST_EXIT;
use ncm_server::app::start;
use ncm_server::cli::Cli;

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse_normalized();
    let running = match start(cli).await {
        Ok(running) => running,
        Err(message) => {
            eprintln!("ncm-server: {message}");
            return ExitCode::FAILURE;
        }
    };
    let stop = running.stop_signal();
    tokio::spawn(async move {
        tokio::signal::ctrl_c().await.ok();
        stop.notify_one();
    });
    let device_loss = running.wait_for_device_loss();
    tokio::select! {
        ended = running.wait() => match ended {
            Ok(()) => ExitCode::SUCCESS,
            Err(message) => {
                eprintln!("ncm-server: {message}");
                ExitCode::FAILURE
            }
        },
        // Not a return: ending the runtime waits for its threads, and one may be stuck in a call
        // to the lost device.
        _ = device_loss => std::process::exit(DEVICE_LOST_EXIT.into()),
    }
}
