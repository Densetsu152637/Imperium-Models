//! The check before a program first touches the card: its clocks, and the memory it may hold.

use crate::clocks::{CardClocks, ClockCeiling, compare};
use crate::memory::{gib, pool_cap};

/// What the card reports before any work is on it, or a script of it in tests.
pub trait GpuReader {
    /// Every card's clocks.
    fn clocks(&self) -> Result<Vec<CardClocks>, String>;

    /// Free bytes on the card (with several cards, on the fullest one).
    fn free_memory(&self) -> Result<u64, String>;
}

/// Command-line flags of every program that can run on CUDA.
#[derive(clap::Args, Debug, Clone, PartialEq, Eq)]
pub struct GpuArgs {
    /// CUDA only: MHz the core clock may be above stock; higher and the program does not start.
    #[arg(long, value_name = "MHZ", default_value_t = 0)]
    pub max_core_offset: u32,
    /// CUDA only: MHz the memory clock may be above stock; higher and the program does not start.
    #[arg(long, value_name = "MHZ", default_value_t = 0)]
    pub max_memory_offset: u32,
    /// CUDA only: start despite clocks above the ceiling. For a person who accepts that the
    /// driver may reset and the computer may freeze; scripts should not pass it.
    #[arg(long)]
    pub allow_raised_clocks: bool,
    /// CUDA only: MiB of the memory free at the start to leave to other programs.
    #[arg(long, value_name = "MIB", default_value_t = 1024)]
    pub vram_reserve: u64,
}

impl Default for GpuArgs {
    fn default() -> Self {
        Self {
            max_core_offset: 0,
            max_memory_offset: 0,
            allow_raised_clocks: false,
            vram_reserve: 1024,
        }
    }
}

/// A start that may go on.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Start {
    /// Bytes the program's pool may hold ([`pool_cap`]).
    pub cap: Option<u64>,
    /// What could not be checked or was overridden, for the log.
    pub warnings: Vec<String>,
}

/// Checks the card before a CUDA start: refuses clocks above the ceiling (unless
/// `allow_raised_clocks`) and a card with no memory to spare, and returns the pool's cap, at
/// most `limit` bytes. What the card does not report is a warning, not a refusal.
pub fn check_start(
    reader: &dyn GpuReader,
    args: &GpuArgs,
    limit: Option<u64>,
) -> Result<Start, String> {
    let ceiling = ClockCeiling { core: args.max_core_offset, memory: args.max_memory_offset };
    let mut warnings = Vec::new();
    match reader.clocks() {
        Ok(cards) if cards.is_empty() => warnings.push("no card reports its clocks".into()),
        Ok(cards) => {
            let (over, unknown) = compare(&cards, ceiling);
            if !over.is_empty() && !args.allow_raised_clocks {
                return Err(format!(
                    "not starting on the GPU: {}. Sustained load on raised clocks can reset the \
                     driver and freeze the computer. Set the card to stock clocks; for a card \
                     sold with raised clocks set --max-core-offset or --max-memory-offset; to \
                     take the risk pass --allow-raised-clocks",
                    over.join(", ")
                ));
            }
            warnings.extend(over.into_iter().map(|o| format!("{o}: started all the same")));
            warnings.extend(unknown);
        }
        Err(error) => warnings.push(format!("the card's clocks cannot be read: {error}")),
    }
    let free = reader
        .free_memory()
        .map_err(|e| warnings.push(format!("the card's free memory cannot be read: {e}")))
        .ok();
    let reserve = args.vram_reserve << 20;
    let cap = pool_cap(free, reserve, limit);
    if let (Some(free), Some(0)) = (free, cap) {
        return Err(format!(
            "not starting on the GPU: {:.2} GiB of its memory is free and {:.2} GiB stays \
             reserved for other programs (--vram-reserve)",
            gib(free),
            gib(reserve),
        ));
    }
    Ok(Start { cap, warnings })
}

/// The reader for this build's CUDA device.
pub fn system_reader() -> Box<dyn GpuReader + Send + Sync> {
    #[cfg(feature = "cuda")]
    return Box::new(crate::nvml::NvmlReader);
    #[cfg(not(feature = "cuda"))]
    Box::new(NoReader)
}

/// A build without CUDA reads no card.
#[cfg(not(feature = "cuda"))]
struct NoReader;

#[cfg(not(feature = "cuda"))]
impl GpuReader for NoReader {
    fn clocks(&self) -> Result<Vec<CardClocks>, String> {
        Err("this build has no CUDA support".into())
    }

    fn free_memory(&self) -> Result<u64, String> {
        Err("this build has no CUDA support".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clocks::ClockReading;

    struct Card {
        core: Option<i32>,
        memory: Option<i32>,
        free: Result<u64, String>,
    }

    impl GpuReader for Card {
        fn clocks(&self) -> Result<Vec<CardClocks>, String> {
            let reading = |offset| ClockReading { offset, ..Default::default() };
            Ok(vec![CardClocks { core: reading(self.core), memory: reading(self.memory) }])
        }

        fn free_memory(&self) -> Result<u64, String> {
            self.free.clone()
        }
    }

    const GIB: u64 = 1 << 30;

    fn card(core: i32, memory: i32) -> Card {
        Card { core: Some(core), memory: Some(memory), free: Ok(8 * GIB) }
    }

    #[test]
    fn stock_clocks_start_with_a_cap_below_the_free_memory() {
        let start = check_start(&card(0, 0), &GpuArgs::default(), None).unwrap();
        assert_eq!(start, Start { cap: Some(7 * GIB), warnings: vec![] });
        let limited = check_start(&card(-50, 0), &GpuArgs::default(), Some(2 * GIB)).unwrap();
        assert_eq!(limited.cap, Some(2 * GIB));
    }

    #[test]
    fn raised_clocks_are_refused_with_the_reason() {
        for (reader, what) in [(card(1, 0), "core"), (card(0, 1000), "memory")] {
            let refusal = check_start(&reader, &GpuArgs::default(), None).unwrap_err();
            assert!(refusal.contains(&format!("the {what} clock of GPU 0")), "{refusal}");
            assert!(refusal.contains("--allow-raised-clocks"), "{refusal}");
        }
        let args = GpuArgs { max_core_offset: 100, max_memory_offset: 1000, ..Default::default() };
        assert!(check_start(&card(100, 1000), &args, None).unwrap().warnings.is_empty());
        assert!(check_start(&card(101, 1000), &args, None).is_err());
    }

    #[test]
    fn a_person_can_override_the_refusal_and_is_warned() {
        let args = GpuArgs { allow_raised_clocks: true, ..Default::default() };
        let start = check_start(&card(300, 1000), &args, None).unwrap();
        assert_eq!(start.warnings.len(), 2);
        assert!(start.warnings[0].contains("300 MHz above stock"));
    }

    #[test]
    fn what_cannot_be_read_is_a_warning() {
        let reader = Card { core: None, memory: Some(0), free: Err("no driver".into()) };
        let start = check_start(&reader, &GpuArgs::default(), Some(GIB)).unwrap();
        assert_eq!(start.cap, Some(GIB));
        assert_eq!(start.warnings.len(), 2, "{:?}", start.warnings);
        // One unreadable domain does not hide the other.
        let reader = Card { core: None, memory: Some(500), free: Ok(GIB) };
        assert!(check_start(&reader, &GpuArgs::default(), None).is_err());
    }

    #[test]
    fn a_full_card_is_refused() {
        let reader = Card { free: Ok(GIB), ..card(0, 0) };
        let refusal = check_start(&reader, &GpuArgs::default(), None).unwrap_err();
        assert!(refusal.contains("--vram-reserve"), "{refusal}");
    }
}
