use cursus_guard::start::{GpuArgs, Load, Start, check_start};

use crate::{Error, Result, state::StopReason};

pub(super) fn probe_start(limit: Option<u64>) -> Result<Start> {
    #[cfg(test)]
    before_driver(Call::Discovery)?;
    check_start(&*reader(), &stock(), Load::Full, limit).map_err(|message| {
        if cursus_guard::loss::DeviceLost::from_message(&message).is_some() {
            Error::Stop(StopReason::DeviceLost)
        } else {
            Error::Admission("device start guard refused")
        }
    })
}

fn stock() -> GpuArgs {
    GpuArgs { max_core_offset: Some(0), max_memory_offset: Some(0), ..GpuArgs::default() }
}

#[cfg(not(test))]
fn reader() -> Box<dyn cursus_guard::start::GpuReader + Send + Sync> {
    cursus_guard::start::system_reader()
}

#[cfg(test)]
fn reader() -> Box<dyn cursus_guard::start::GpuReader + Send + Sync> {
    Box::new(inert::Reader)
}

#[cfg(test)]
pub(crate) use inert::{
    Call, Tripwire, before_driver, discovery_control, loader_control, require_flex,
    worker_unwind_control,
};

#[cfg(test)]
mod inert {
    use std::sync::{
        Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    use burn::tensor::Device;
    use cursus_guard::start::{Card, GpuReader, PciAddress};

    use crate::{Error, Result, operation::guarded};

    #[derive(Clone, Copy)]
    pub(crate) enum Call {
        Discovery,
        Loader,
        #[cfg(feature = "cuda")]
        Runtime,
        #[cfg(feature = "cuda")]
        Guard,
        Seed,
        Sync,
        Worker,
        Teardown,
    }

    static SERIAL: Mutex<()> = Mutex::new(());
    static ARMED: AtomicBool = AtomicBool::new(false);
    static CALLS: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];

    pub(crate) struct Tripwire {
        _serial: MutexGuard<'static, ()>,
    }

    impl Tripwire {
        pub(crate) fn arm() -> Self {
            let serial = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            for count in &CALLS {
                count.store(0, Ordering::Relaxed);
            }
            ARMED.store(true, Ordering::Release);
            Self { _serial: serial }
        }

        pub(crate) fn calls(&self) -> usize {
            CALLS.iter().map(|count| count.load(Ordering::Acquire)).sum()
        }

        pub(crate) fn at(&self, call: Call) -> usize {
            CALLS[call as usize].load(Ordering::Acquire)
        }
    }

    impl Drop for Tripwire {
        fn drop(&mut self) {
            ARMED.store(false, Ordering::Release);
        }
    }

    fn record(call: Call) {
        if ARMED.load(Ordering::Acquire) {
            CALLS[call as usize].fetch_add(1, Ordering::AcqRel);
        }
    }

    pub(crate) fn before_driver(call: Call) -> Result<()> {
        record(call);
        Err(Error::Admission("synthetic accelerator tripwire"))
    }

    pub(crate) fn require_flex(device: &Device, call: Call) -> Result<()> {
        if *device != Device::flex() {
            before_driver(call)?;
            return Err(Error::Admission("only Flex tensor I/O is available in trainer tests"));
        }
        Ok(())
    }

    pub(super) struct Reader;

    impl GpuReader for Reader {
        fn used(&self) -> std::result::Result<PciAddress, String> {
            record(Call::Loader);
            Err("inert FIT test loader".into())
        }

        fn cards(&self) -> std::result::Result<Vec<Card>, String> {
            record(Call::Loader);
            Err("inert FIT test loader".into())
        }
    }

    pub(crate) fn discovery_control() -> Result<()> {
        super::probe_start(None).map(|_| ())
    }

    pub(crate) fn loader_control() -> Result<()> {
        let result =
            super::check_start(&*super::reader(), &super::stock(), super::Load::Full, None)
                .map_err(|_| Error::Admission("inert FIT test loader"))?;
        if result.warnings.is_empty() {
            return Err(Error::Admission("inert FIT test loader unexpectedly succeeded"));
        }
        Ok(())
    }

    pub(crate) fn worker_unwind_control() -> Result<()> {
        struct InertGuard;
        impl Drop for InertGuard {
            fn drop(&mut self) {
                let _refused = before_driver(Call::Teardown);
            }
        }

        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    guarded(|| {
                        let _guard = InertGuard;
                        assert!(before_driver(Call::Worker).is_err());
                        panic!("synthetic accelerator worker panic");
                    })
                })
                .join()
                .map_err(|_| Error::Admission("inert worker escaped containment"))?
        })
    }
}
