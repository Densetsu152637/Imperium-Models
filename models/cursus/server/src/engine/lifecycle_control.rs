//! Disposable hosted controls for private Flex fixtures. Absent from production builds.

use std::sync::Mutex;

pub(crate) const FAULT_ENV: &str = "CURSUS_LIFECYCLE_FAULT";
pub(crate) const CHILD_ENV: &str = "CURSUS_LIFECYCLE_CHILD";

pub(crate) fn active(fault: &str) -> bool {
    std::env::var(FAULT_ENV).as_deref() == Ok(fault)
}

pub(crate) struct CloseObserver {
    pub(crate) omit_cancel: bool,
    pub(crate) closed: Box<dyn FnOnce(bool) + Send>,
}

pub(crate) struct RetirementObserver {
    pub(crate) omit_served: bool,
    pub(crate) between_counts: Box<dyn FnOnce() + Send>,
    pub(crate) settled: Box<dyn FnOnce() + Send>,
}

#[derive(Default)]
pub(crate) struct HttpObservations {
    close: Mutex<Option<CloseObserver>>,
    retirement: Mutex<Option<RetirementObserver>>,
}

impl HttpObservations {
    pub(crate) fn observe_close(
        &self,
        omit_cancel: bool,
        closed: impl FnOnce(bool) + Send + 'static,
    ) {
        let observer = CloseObserver { omit_cancel, closed: Box::new(closed) };
        assert!(self.close.lock().unwrap().replace(observer).is_none());
    }

    pub(crate) fn observe_retirement(
        &self,
        omit_served: bool,
        between_counts: impl FnOnce() + Send + 'static,
        settled: impl FnOnce() + Send + 'static,
    ) {
        let observer = RetirementObserver {
            omit_served,
            between_counts: Box::new(between_counts),
            settled: Box::new(settled),
        };
        assert!(self.retirement.lock().unwrap().replace(observer).is_none());
    }

    pub(crate) fn take_close(&self) -> Option<CloseObserver> {
        self.close.lock().unwrap().take()
    }

    pub(crate) fn take_retirement(&self) -> Option<RetirementObserver> {
        self.retirement.lock().unwrap().take()
    }
}
