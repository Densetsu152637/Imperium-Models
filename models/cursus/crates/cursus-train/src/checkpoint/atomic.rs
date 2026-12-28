use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

use crate::{Error, Result};

pub(super) fn sidecar(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    name.into()
}

pub(super) fn parent(path: &Path) -> &Path {
    path.parent().filter(|path| !path.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."))
}

pub(super) fn temp(path: &Path) -> io::Result<tempfile::NamedTempFile> {
    tempfile::NamedTempFile::new_in(parent(path))
}

pub(super) fn lock(path: &Path) -> Result<File> {
    let file =
        OpenOptions::new().write(true).create(true).truncate(false).open(sidecar(path, ".lock"))?;
    file.try_lock().map_err(|_| Error::Admission("checkpoint path is already being updated"))?;
    Ok(file)
}

/// A directory sync can fail after the commit point. Its status travels with the successful
/// publication so the caller can stop further work without presenting a retryable step failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Durability {
    /// File contents were synced and directory durability was confirmed where supported.
    Synced,
    /// Replacement succeeded, but the directory sync could not be confirmed.
    DirectoryUnconfirmed,
}

pub(super) fn publish(temporary: tempfile::NamedTempFile, path: &Path) -> io::Result<Durability> {
    temporary.persist(path).map_err(|error| error.error)?;
    Ok(directory_durability(path))
}

/// Publish a new export and fail if any file already owns that directory entry.
pub(crate) fn publish_export(
    temporary: tempfile::NamedTempFile,
    path: &Path,
) -> io::Result<Durability> {
    temporary.persist_noclobber(path).map_err(|error| error.error)?;
    Ok(directory_durability(path))
}

fn directory_durability(_path: &Path) -> Durability {
    #[cfg(unix)]
    if File::open(parent(_path)).and_then(|directory| directory.sync_all()).is_err() {
        return Durability::DirectoryUnconfirmed;
    }
    Durability::Synced
}
