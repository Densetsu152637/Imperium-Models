//! The card's clocks and free memory from NVIDIA's management library. Reading them needs no CUDA
//! context and puts no work on the card.

use nvml_wrapper::Nvml;
use nvml_wrapper::enum_wrappers::device::{Clock, PerformanceState};

use crate::clocks::{CardClocks, ClockReading};
use crate::start::GpuReader;

pub(crate) struct NvmlReader;

fn reading(device: &nvml_wrapper::Device, clock: Clock) -> ClockReading {
    let top = PerformanceState::Zero;
    ClockReading {
        offset: device.clock_offset(clock.clone(), top).ok().map(|o| o.clock_offset_mhz),
        top_state: device.min_max_clock_of_pstate(clock.clone(), top).ok().map(|(_, max)| max),
        stock: device.max_clock_info(clock).ok(),
    }
}

/// `read` for every card. CUDA may number the cards differently, so the callers judge all.
fn each_card<T>(
    read: impl Fn(&nvml_wrapper::Device) -> Result<T, nvml_wrapper::error::NvmlError>,
) -> Result<Vec<T>, String> {
    let nvml = Nvml::init().map_err(|e| e.to_string())?;
    let count = nvml.device_count().map_err(|e| e.to_string())?;
    (0..count)
        .map(|i| nvml.device_by_index(i).and_then(|d| read(&d)).map_err(|e| e.to_string()))
        .collect()
}

impl GpuReader for NvmlReader {
    fn clocks(&self) -> Result<Vec<CardClocks>, String> {
        each_card(|d| {
            Ok(CardClocks { core: reading(d, Clock::Graphics), memory: reading(d, Clock::Memory) })
        })
    }

    fn free_memory(&self) -> Result<u64, String> {
        let free = each_card(|d| Ok(d.memory_info()?.free))?;
        free.into_iter().min().ok_or_else(|| "no NVIDIA card found".into())
    }
}
