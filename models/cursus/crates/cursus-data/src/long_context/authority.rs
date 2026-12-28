//! Verify local read authority before performing I/O.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Error as IoError, ErrorKind, Read};
use std::path::{Path, PathBuf};

use super::model::{Grant, GrantRecord, LocalFile, ModelIdentity, PermissionUse, Stage, Trusted};
use super::{invalid, sha256, valid_sha256};
use crate::error::{IoContext, Result};

pub const GRANT_VERSION: &str = "princeps-long-context-grants/1";

type GrantKey = (String, PermissionUse, Stage);

pub(super) struct Grants {
    by_scope: BTreeMap<GrantKey, Grant>,
    now: u64,
}

#[derive(Clone, Copy)]
pub(super) struct Approval {
    expires_unix: u64,
}

impl Approval {
    pub(super) fn min(self, other: Self) -> Self {
        Self { expires_unix: self.expires_unix.min(other.expires_unix) }
    }

    pub(super) fn require_live(self, subject: &str, now: u64) -> Result<()> {
        if self.expires_unix <= now {
            return Err(invalid(format!("{subject}: expired grant")));
        }
        Ok(())
    }
}

impl Grants {
    pub(super) fn load(trusted: &Trusted<'_>) -> Result<Self> {
        if sha256(trusted.grants) != trusted.grants_sha256 {
            return Err(invalid("grant record differs from independently pinned digest"));
        }
        let record: GrantRecord = serde_json::from_slice(trusted.grants)?;
        if record.version != GRANT_VERSION {
            return Err(invalid("unknown grant record version"));
        }
        let mut by_scope = BTreeMap::new();
        for grant in record.entries {
            if !valid_sha256(&grant.fingerprint) {
                return Err(invalid("invalid grant fingerprint"));
            }
            let scope = (grant.fingerprint.clone(), grant.permission_use, grant.stage);
            if by_scope.insert(scope, grant).is_some() {
                return Err(invalid("duplicate fingerprint/use/stage grant"));
            }
        }
        Ok(Self { by_scope, now: trusted.now_unix() })
    }

    pub(super) fn require(
        &self,
        subject: &str,
        fingerprint: &str,
        scope: (PermissionUse, Stage),
        model: Option<&ModelIdentity>,
    ) -> Result<Approval> {
        let key = (fingerprint.to_owned(), scope.0, scope.1);
        let grant = self.by_scope.get(&key).ok_or_else(|| {
            invalid(format!("{subject}: absent or stale fingerprint/use/stage grant"))
        })?;
        let approval = Approval { expires_unix: grant.expires_unix };
        approval.require_live(subject, self.now)?;
        if grant.model_corpus.as_ref() != model {
            return Err(invalid(format!(
                "{subject}: missing or changed open model corpus identity"
            )));
        }
        Ok(approval)
    }
}

/// Trusted file reader. The builder calls it only with an authorized local path and byte cap.
pub trait Reader {
    /// Return exact bytes from one granted pathname, reading at most the pinned size plus one.
    fn read(&self, file: &LocalFile) -> std::io::Result<Vec<u8>>;
}

/// Reader for a caller-controlled local, read-only corpus root.
/// The caller keeps this tree and its parents free of concurrent untrusted writers.
pub struct LocalReader {
    root: PathBuf,
}

impl LocalReader {
    /// Use one trusted local root for corpus and tokenizer inputs.
    pub fn new(root: &Path) -> Result<Self> {
        let root = fs::canonicalize(root).ctx("resolving trusted corpus root")?;
        if !root.is_dir() || root.to_string_lossy().starts_with(r"\\?\UNC\") {
            return Err(invalid("corpus root must be a local directory"));
        }
        Ok(Self { root })
    }
}

impl Reader for LocalReader {
    fn read(&self, file: &LocalFile) -> std::io::Result<Vec<u8>> {
        if !local_path(&file.path) {
            return Err(IoError::new(ErrorKind::InvalidInput, "expected a portable local path"));
        }
        let mut path = self.root.clone();
        let mut components = file.path.split('/').peekable();
        while let Some(component) = components.next() {
            path.push(component);
            let metadata = fs::symlink_metadata(&path)?;
            if is_link(&metadata) {
                return Err(IoError::new(
                    ErrorKind::PermissionDenied,
                    "source link or reparse point",
                ));
            }
            if components.peek().is_none() && !metadata.is_file() {
                return Err(IoError::new(ErrorKind::InvalidInput, "source is not a regular file"));
            }
        }
        let input = File::open(path)?;
        if !input.metadata()?.is_file() {
            return Err(IoError::new(ErrorKind::InvalidInput, "source is not a regular file"));
        }
        let mut bytes = Vec::new();
        input.take(file.bytes.saturating_add(1)).read_to_end(&mut bytes)?;
        Ok(bytes)
    }
}

#[cfg(windows)]
fn is_link(metadata: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    const REPARSE_POINT: u32 = 0x400;
    metadata.file_attributes() & REPARSE_POINT != 0
}

#[cfg(not(windows))]
fn is_link(metadata: &fs::Metadata) -> bool {
    metadata.file_type().is_symlink()
}

pub(super) fn local_path(path: &str) -> bool {
    path.split('/').all(|component| {
        !component.is_empty()
            && !component.ends_with(['.', ' '])
            && !component.chars().any(|ch| {
                ch.is_control() || matches!(ch, '\\' | ':' | '?' | '*' | '<' | '>' | '|' | '"')
            })
            && !windows_device(component)
    })
}

fn windows_device(component: &str) -> bool {
    let name = component.split('.').next().unwrap_or_default().trim_end().to_ascii_uppercase();
    matches!(name.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$")
        || ["COM", "LPT"].into_iter().any(|prefix| {
            name.strip_prefix(prefix).is_some_and(|number| {
                matches!(
                    number,
                    "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
                )
            })
        })
}

pub(super) fn checked_read(
    reader: &impl Reader,
    file: &LocalFile,
    subject: &str,
    approval: Approval,
    trusted: &Trusted<'_>,
) -> Result<Vec<u8>> {
    approval.require_live(subject, trusted.now_unix())?;
    let bytes = reader.read(file).ctx(format!("{subject}: source unavailable"))?;
    if bytes.len() as u64 != file.bytes {
        return Err(invalid(format!("{subject}: missing or truncated source bytes")));
    }
    if sha256(&bytes) != file.sha256 {
        return Err(invalid(format!("{subject}: source digest changed")));
    }
    Ok(bytes)
}
