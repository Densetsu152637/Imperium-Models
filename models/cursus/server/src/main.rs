use std::process::ExitCode;

use clap::Parser;
use cursus_server::app::{Machine, check_serving_route, run_with_placement};
use cursus_server::cli::{ServingArgs, normalize_args};

fn main() -> ExitCode {
    launch(ServingArgs::parse_from(normalize_args(std::env::args())))
}

fn launch(args: ServingArgs) -> ExitCode {
    #[cfg(test)]
    if tests::DEFER_REFUSAL.with(std::cell::Cell::get) {
        return serve(args);
    }
    if let Err(error) = check_serving_route(args.placement()) {
        eprintln!("cursus-server: {error}");
        return ExitCode::FAILURE;
    }
    serve(args)
}

fn serve(args: ServingArgs) -> ExitCode {
    #[cfg(test)]
    tests::RUNTIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    enter_runtime(args)
}

#[tokio::main]
async fn enter_runtime(args: ServingArgs) -> ExitCode {
    let placement = args.placement();
    run_with_placement(args.cli, &Machine::real(), placement).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub(super) static RUNTIMES: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        pub(super) static DEFER_REFUSAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    fn launch_rejected(args: ServingArgs) -> ExitCode {
        let defer = std::env::var("CURSUS_PUBLIC_CONTROL").as_deref() == Ok("enter-runtime");
        DEFER_REFUSAL.with(|flag| flag.set(defer));
        let result = launch(args);
        DEFER_REFUSAL.with(|flag| flag.set(false));
        result
    }

    #[test]
    fn process_admission_refuses_before_the_tokio_runtime() {
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = port.local_addr().unwrap().port().to_string();
        let argv = ["cursus-server", "--device", "cpu", "--random-weights", "--port", &port];
        let valid = ["--cpu-vocab-suffix", "32"];
        for extra in [&[][..], &["--add-model", "tiny=random:loop-tiny"][..]] {
            let denied = ServingArgs::try_parse_from(
                argv.into_iter().chain(extra.iter().copied()).chain(valid),
            )
            .unwrap();
            assert_eq!(launch_rejected(denied), ExitCode::FAILURE);
        }
        assert_eq!(RUNTIMES.load(Ordering::Relaxed), 0, "split entered the Tokio runtime");
        let ordinary = ServingArgs::try_parse_from(argv).unwrap();
        assert_eq!(launch(ordinary), ExitCode::FAILURE);
        assert_eq!(RUNTIMES.load(Ordering::Relaxed), 1);
    }
}
