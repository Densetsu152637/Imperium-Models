//! The cards' clocks and free memory from NVIDIA's management library, and the address of the one
//! CUDA uses from its driver. Neither creates a CUDA context or puts work on a card.

use std::ffi::{CStr, c_char};

use cudarc::driver::sys;
use nvml_wrapper::Nvml;
use nvml_wrapper::enum_wrappers::device::{Clock, PerformanceState};
use nvml_wrapper::error::NvmlError;

use crate::clocks::{CardClocks, ClockReading};
use crate::start::{Card, GpuReader, PciAddress};

pub(crate) struct SystemReader;

fn reading(device: &nvml_wrapper::Device, clock: Clock) -> ClockReading {
    let top = PerformanceState::Zero;
    ClockReading {
        offset: device.clock_offset(clock.clone(), top).ok().map(|o| o.clock_offset_mhz),
        top_state: device.min_max_clock_of_pstate(clock.clone(), top).ok().map(|(_, max)| max),
        stock: device.max_clock_info(clock).ok(),
    }
}

fn card(device: &nvml_wrapper::Device) -> Result<Card, NvmlError> {
    let pci = device.pci_info()?;
    Ok(Card {
        address: PciAddress(pci.domain, pci.bus, pci.device),
        clocks: CardClocks {
            core: reading(device, Clock::Graphics),
            memory: reading(device, Clock::Memory),
        },
        free: device.memory_info().ok().map(|m| m.free),
    })
}

impl GpuReader for SystemReader {
    fn used(&self) -> Result<PciAddress, String> {
        // Without the management library there is no driver either, and the binding would panic.
        Nvml::init().map_err(|e| e.to_string())?;
        let mut device = 0;
        let mut name: [c_char; 32] = [0; 32];
        // SAFETY: `device` and `name` outlive the calls, and the driver writes a terminated
        // string of at most the length it is given.
        unsafe {
            sys::cuInit(0).result().map_err(|e| e.to_string())?;
            sys::cuDeviceGet(&mut device, 0).result().map_err(|e| e.to_string())?;
            sys::cuDeviceGetPCIBusId(name.as_mut_ptr(), name.len() as i32, device)
                .result()
                .map_err(|e| e.to_string())?;
            CStr::from_ptr(name.as_ptr()).to_string_lossy().parse()
        }
    }

    fn cards(&self) -> Result<Vec<Card>, String> {
        let nvml = Nvml::init().map_err(|e| e.to_string())?;
        let count = nvml.device_count().map_err(|e| e.to_string())?;
        // A card that cannot be read is left out: the used one is looked up by its address.
        Ok((0..count).filter_map(|i| card(&nvml.device_by_index(i).ok()?).ok()).collect())
    }
}
