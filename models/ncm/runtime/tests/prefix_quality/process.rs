use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

pub(super) const MAX_RESULT_BYTES: u64 = 16_384;
const POLL_INTERVAL: Duration = Duration::from_millis(10);
const REAP_LIMIT: Duration = Duration::from_secs(5);

fn stop_and_reap(child: &mut Child, reason: &str) -> String {
    let kill = child.kill();
    let start = Instant::now();
    // try_wait reaps an exited process, and keeps cleanup bounded if the OS cannot stop it.
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return reason.to_owned(),
            Ok(None) if start.elapsed() < REAP_LIMIT => thread::sleep(POLL_INTERVAL),
            Ok(None) => return format!("{reason}; kill result {kill:?}; child did not exit"),
            Err(wait) => return format!("{reason}; kill result {kill:?}; reap failed: {wait}"),
        }
    }
}

pub(super) fn run(command: &mut Command, timeout: Duration) -> Result<(), String> {
    let mut child = command
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("cannot start child: {error}"))?;
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(Some(status)) => return Err(format!("child exited with {status}")),
            Ok(None) if start.elapsed() < timeout => thread::sleep(POLL_INTERVAL),
            Ok(None) => return Err(stop_and_reap(&mut child, "child deadline exceeded")),
            Err(error) => {
                return Err(stop_and_reap(&mut child, &format!("cannot check child: {error}")));
            }
        }
    }
}

pub(super) fn read_bounded(file: File) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    file.take(MAX_RESULT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "cannot read child result")?;
    if bytes.len() as u64 > MAX_RESULT_BYTES {
        return Err("child result exceeded the output limit".into());
    }
    Ok(bytes)
}

fn check_source_status(declared: &str, bytes: &[u8]) -> Result<(), String> {
    let status = std::str::from_utf8(bytes).map_err(|_| "invalid Git status output")?;
    let mut observed = None;
    for line in status.lines() {
        if let Some(revision) = line.strip_prefix("# branch.oid ") {
            if observed.replace(revision).is_some() {
                return Err("Git returned more than one source revision".into());
            }
        } else if !line.starts_with("# branch.head ")
            && !line.starts_with("# branch.upstream ")
            && !line.starts_with("# branch.ab ")
        {
            return Err("the source checkout has changes or untracked files".into());
        }
    }
    match observed {
        Some(revision) if revision == declared => Ok(()),
        Some(_) => Err("manifest revision differs from observed Git HEAD".into()),
        None => Err("Git did not report a source revision".into()),
    }
}

pub(super) fn verify_source(declared: &str) -> Result<(), String> {
    // A regular file avoids pipe backpressure. Retain at most MAX_RESULT_BYTES from Git.
    let mut output = tempfile::tempfile().map_err(|_| "cannot capture Git status")?;
    let stdout = output.try_clone().map_err(|_| "cannot capture Git status")?;
    let mut git = Command::new("git");
    git.current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_COMMON_DIR")
        .env("GIT_OPTIONAL_LOCKS", "0")
        .args([
            "-c",
            "core.fsmonitor=false",
            "status",
            "--porcelain=v2",
            "--branch",
            "--no-ahead-behind",
            "--untracked-files=normal",
            "--ignore-submodules=none",
        ])
        .stdout(stdout);
    run(&mut git, Duration::from_secs(30))
        .map_err(|error| format!("Git status failed: {error}"))?;
    output.seek(SeekFrom::Start(0)).map_err(|_| "cannot rewind Git status")?;
    check_source_status(declared, &read_bounded(output)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_revision_requires_matching_clean_head() {
        let revision = "1".repeat(40);
        let clean = format!(
            "# branch.oid {revision}\n# branch.head evaluation\n# branch.upstream origin/main\n\
             # branch.ab +? -?\n"
        );
        assert!(check_source_status(&revision, clean.as_bytes()).is_ok());
        assert!(check_source_status(&"2".repeat(40), clean.as_bytes()).is_err());
        assert!(check_source_status(&revision, b"# branch.head main\n").is_err());
        for change in [
            "? untracked.txt",
            "1 M. N... tracked.txt",
            "1 .M N... tracked.txt",
            "u UU N... conflict.txt",
        ] {
            let dirty = format!("{clean}{change}\n");
            assert!(check_source_status(&revision, dirty.as_bytes()).is_err());
        }
    }

    #[test]
    fn deadline_stops_and_reaps_child() {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command.args(["--ignored", "--exact", "process::tests::timeout_probe"]);
        command.stdout(Stdio::null());
        let result = run(&mut command, Duration::from_secs(1));
        assert_eq!(result, Err("child deadline exceeded".into()));
    }

    #[test]
    #[ignore = "subprocess fixture for the deadline regression"]
    fn timeout_probe() {
        thread::sleep(Duration::from_secs(30));
    }
}
