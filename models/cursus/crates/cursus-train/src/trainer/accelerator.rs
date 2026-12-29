use std::{cell::Cell, marker::PhantomData, rc::Rc};

use crate::{Error, Result};

thread_local! {
    static CALLS: Cell<Option<usize>> = const { Cell::new(None) };
}

pub(crate) struct Tripwire(PhantomData<Rc<()>>);

impl Tripwire {
    pub(crate) fn arm() -> Self {
        CALLS.with(|calls| {
            assert!(calls.replace(Some(0)).is_none(), "accelerator tripwire is already armed");
        });
        Self(PhantomData)
    }

    pub(crate) fn calls(&self) -> usize {
        CALLS.with(|calls| calls.get().expect("armed accelerator tripwire"))
    }
}

impl Drop for Tripwire {
    fn drop(&mut self) {
        CALLS.with(|calls| calls.set(None));
    }
}

pub(super) fn before_driver() -> Result<()> {
    CALLS.with(|calls| {
        if let Some(count) = calls.get() {
            calls.set(Some(count + 1));
            return Err(Error::Admission("synthetic accelerator tripwire"));
        }
        Ok(())
    })
}

pub(crate) fn discovery_control() -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        super::cuda::probe_start(None).map(|_| ())
    }
    #[cfg(not(feature = "cuda"))]
    before_driver()
}

#[cfg(feature = "cuda")]
pub(super) fn drop_before_driver<T>(value: T) {
    if before_driver().is_err() {
        // Once armed, the tripwire must never invoke a native destructor, even on a regression.
        std::mem::forget(value);
    }
}
