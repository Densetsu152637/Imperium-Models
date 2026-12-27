//! Environment variables that were renamed with the runtime.

/// `get(name)` for a `CURSUS_*` variable, else the value under its pre-rename `NCM` prefix, with a
/// deprecation warning. The old names are read for one release.
pub fn renamed<T>(name: &str, get: impl Fn(&str) -> Option<T>) -> Option<T> {
    get(name).or_else(|| {
        let old = format!("NCM{}", name.strip_prefix("CURSUS")?);
        let value = get(&old)?;
        eprintln!("warning: {old} is deprecated and is read for one more release; set {name}");
        Some(value)
    })
}
