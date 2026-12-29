//! Disposable controls for synthetic server unit fixtures.

pub(crate) fn active(fault: &str) -> bool {
    std::env::var("CURSUS_PUBLIC_CONTROL").as_deref() == Ok(fault)
}
