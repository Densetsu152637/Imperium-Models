//! The check before a program first touches the card: its clocks, and the memory it may hold.
//!
//! The clocks are read at every start and never kept: a tuning tool can change them at any time.

use crate::clocks::{CardClocks, ClockCeiling, judge};
use crate::memory::{gib, pool_cap};

/// Where a card sits on the PCI bus: domain, bus, device. The CUDA driver and NVIDIA's management
/// library number the cards differently; this is what they share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PciAddress(pub u32, pub u32, pub u32);

impl std::str::FromStr for PciAddress {
    type Err = String;

    /// Reads `0000:01:00.0`.
    fn from_str(text: &str) -> Result<Self, String> {
        let parts = text.split('.').next().unwrap_or_default().split(':');
        let numbers: Vec<u32> = parts.map_while(|p| u32::from_str_radix(p, 16).ok()).collect();
        match numbers[..] {
            [domain, bus, device] => Ok(Self(domain, bus, device)),
            _ => Err(format!("`{text}` is not a PCI address")),
        }
    }
}

/// What one card reports before any work is on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Card {
    pub address: PciAddress,
    pub clocks: CardClocks,
    /// Free bytes, if known.
    pub free: Option<u64>,
}

/// The computer's cards, or a script of them in tests.
pub trait GpuReader {
    /// The address of CUDA device 0, the one these programs use.
    fn used(&self) -> Result<PciAddress, String>;

    /// Every card that can be read.
    fn cards(&self) -> Result<Vec<Card>, String>;
}

/// The card CUDA uses; the others do not matter.
fn used_card(reader: &dyn GpuReader) -> Result<Card, String> {
    let used = reader.used()?;
    let cards = reader.cards()?;
    cards
        .into_iter()
        .find(|card| card.address == used)
        .ok_or_else(|| "the management library does not list the card that CUDA uses".into())
}

/// How a program uses the card, which sets its default clock ceiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Load {
    /// Short requests with pauses: no ceiling, only a warning.
    Serving,
    /// Full load for long, the case that reset the driver: core 150 MHz, memory 0. The 150 is a
    /// judgement that leaves room for cards sold with raised clocks, not a measurement.
    Full,
}

impl Load {
    fn ceiling(self) -> ClockCeiling {
        match self {
            Self::Serving => ClockCeiling::default(),
            Self::Full => ClockCeiling { core: Some(150), memory: Some(0) },
        }
    }
}

/// Command-line flags of every program that can run on CUDA.
#[derive(clap::Args, Debug, Clone, PartialEq, Eq)]
pub struct GpuArgs {
    /// CUDA only: do not start when the core clock is more than this above stock. Without it
    /// cursus-server only warns and cursus-bench allows 150.
    #[arg(long, value_name = "MHZ")]
    pub max_core_offset: Option<u32>,
    /// CUDA only: do not start when the memory clock is more than this above stock. Without it
    /// cursus-server only warns and cursus-bench allows 0.
    #[arg(long, value_name = "MHZ")]
    pub max_memory_offset: Option<u32>,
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
            max_core_offset: None,
            max_memory_offset: None,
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

/// Checks the card before a CUDA start: refuses clocks above the ceiling (that of `args`, else
/// the default of `load`) and a card with no memory to spare, and returns the pool's cap, at most
/// `limit` bytes. What the card does not report is a warning, not a refusal.
pub fn check_start(
    reader: &dyn GpuReader,
    args: &GpuArgs,
    load: Load,
    limit: Option<u64>,
) -> Result<Start, String> {
    let card = match used_card(reader) {
        Ok(card) => card,
        Err(error) => {
            let warning = format!("the card's clocks and free memory cannot be checked: {error}");
            return Ok(Start { cap: limit, warnings: vec![warning] });
        }
    };
    let default = load.ceiling();
    let ceiling = ClockCeiling {
        core: args.max_core_offset.or(default.core),
        memory: args.max_memory_offset.or(default.memory),
    };
    let verdict = judge(&card.clocks, ceiling);
    let mut warnings = verdict.warnings;
    let (over, flags): (Vec<_>, Vec<_>) = verdict.over.into_iter().unzip();
    if !over.is_empty() && !args.allow_raised_clocks {
        return Err(format!(
            "not starting on the GPU: {}. Sustained load on raised clocks can reset the driver \
             and freeze the computer. Set the card to stock clocks, or allow exactly this with {}",
            over.join(" and "),
            flags.join(" "),
        ));
    }
    warnings.extend(over.into_iter().map(|o| format!("{o}: started all the same")));
    if card.free.is_none() {
        warnings.push("the card's free memory cannot be read".into());
    }
    let reserve = args.vram_reserve << 20;
    let cap = pool_cap(card.free, reserve, limit);
    if let (Some(free), Some(0)) = (card.free, cap) {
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
    return Box::new(crate::nvml::SystemReader);
    #[cfg(not(feature = "cuda"))]
    Box::new(NoReader)
}

/// A build without CUDA reads no card.
#[cfg(not(feature = "cuda"))]
struct NoReader;

#[cfg(not(feature = "cuda"))]
impl GpuReader for NoReader {
    fn used(&self) -> Result<PciAddress, String> {
        Err("this build has no CUDA support".into())
    }

    fn cards(&self) -> Result<Vec<Card>, String> {
        Err("this build has no CUDA support".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clocks::ClockReading;

    const GIB: u64 = 1 << 30;
    const HERE: PciAddress = PciAddress(0, 1, 0);
    const OTHER: PciAddress = PciAddress(0, 2, 0);

    struct Cards {
        used: PciAddress,
        cards: Vec<Card>,
    }

    impl GpuReader for Cards {
        fn used(&self) -> Result<PciAddress, String> {
            Ok(self.used)
        }

        fn cards(&self) -> Result<Vec<Card>, String> {
            Ok(self.cards.clone())
        }
    }

    fn card(address: PciAddress, core: Option<i32>, memory: Option<i32>, free: u64) -> Card {
        let reading = |offset| ClockReading { offset, ..Default::default() };
        let clocks = CardClocks { core: reading(core), memory: reading(memory) };
        Card { address, clocks, free: Some(free) }
    }

    fn one(core: i32, memory: i32) -> Cards {
        Cards { used: HERE, cards: vec![card(HERE, Some(core), Some(memory), 8 * GIB)] }
    }

    fn check(reader: &Cards, args: GpuArgs, load: Load) -> Result<Start, String> {
        check_start(reader, &args, load, None)
    }

    #[test]
    fn both_libraries_name_the_same_address() {
        assert_eq!("00000000:0A:00.0".parse(), Ok(PciAddress(0, 10, 0)));
        assert_eq!("0000:0a:00.0".parse(), Ok(PciAddress(0, 10, 0)));
        assert!("gpu 0".parse::<PciAddress>().is_err() && "1:2".parse::<PciAddress>().is_err());
    }

    #[test]
    fn stock_clocks_start_with_a_cap_below_the_free_memory() {
        for load in [Load::Serving, Load::Full] {
            let start = check(&one(0, 0), GpuArgs::default(), load).unwrap();
            assert_eq!(start, Start { cap: Some(7 * GIB), warnings: vec![] });
        }
        let limited = check_start(&one(-50, 0), &GpuArgs::default(), Load::Full, Some(2 * GIB));
        assert_eq!(limited.unwrap().cap, Some(2 * GIB));
    }

    #[test]
    fn serving_warns_of_raised_clocks_and_refuses_only_above_a_ceiling_that_was_set() {
        let start = check(&one(45, 1000), GpuArgs::default(), Load::Serving).unwrap();
        assert_eq!(start.warnings.len(), 2, "{start:?}");
        assert!(start.warnings[1].contains("memory clock is 1000 MHz above stock"));
        let args = GpuArgs { max_memory_offset: Some(500), ..Default::default() };
        let refusal = check(&one(45, 1000), args, Load::Serving).unwrap_err();
        assert!(refusal.ends_with("--max-memory-offset 1000"), "{refusal}");
    }

    #[test]
    fn full_load_refuses_by_default_and_names_the_flags_that_allow_it() {
        assert!(check(&one(150, 0), GpuArgs::default(), Load::Full).unwrap().warnings.is_empty());
        let refusal = check(&one(151, 1000), GpuArgs::default(), Load::Full).unwrap_err();
        let flags = "--max-core-offset 151 --max-memory-offset 1000";
        assert!(refusal.ends_with(flags) && refusal.contains("freeze the computer"), "{refusal}");
        let args = GpuArgs {
            max_core_offset: Some(151),
            max_memory_offset: Some(1000),
            ..Default::default()
        };
        assert!(check(&one(151, 1000), args, Load::Full).is_ok());
        let args = GpuArgs { allow_raised_clocks: true, ..Default::default() };
        let start = check(&one(300, 1000), args, Load::Full).unwrap();
        assert_eq!(start.warnings.len(), 2);
    }

    #[test]
    fn only_the_card_that_cuda_uses_is_judged() {
        // A small second card with raised clocks and no free memory.
        let used = card(HERE, Some(0), Some(0), 8 * GIB);
        let other = card(OTHER, Some(400), Some(1000), GIB / 2);
        let both = Cards { used: HERE, cards: vec![other, used] };
        let start = check(&both, GpuArgs::default(), Load::Full).unwrap();
        assert_eq!(start, Start { cap: Some(7 * GIB), warnings: vec![] });
        let swapped = Cards { used: OTHER, ..both };
        assert!(check(&swapped, GpuArgs::default(), Load::Full).is_err());
        // No match: a warning, and no cap taken from another card.
        let unlisted = Cards { used: HERE, cards: vec![other] };
        let start = check(&unlisted, GpuArgs::default(), Load::Full).unwrap();
        assert_eq!((start.cap, start.warnings.len()), (None, 1));
    }

    #[test]
    fn what_cannot_be_read_is_a_warning_and_hides_nothing_else() {
        let mut reader = Cards { used: HERE, cards: vec![card(HERE, None, Some(0), GIB)] };
        reader.cards[0].free = None;
        let start = check_start(&reader, &GpuArgs::default(), Load::Full, Some(GIB)).unwrap();
        assert_eq!((start.cap, start.warnings.len()), (Some(GIB), 2));
        let raised = Cards { used: HERE, cards: vec![card(HERE, None, Some(500), 8 * GIB)] };
        assert!(check(&raised, GpuArgs::default(), Load::Full).is_err());
    }

    #[test]
    fn a_full_card_is_refused() {
        let reader = Cards { used: HERE, cards: vec![card(HERE, Some(0), Some(0), GIB)] };
        let refusal = check(&reader, GpuArgs::default(), Load::Serving).unwrap_err();
        assert!(refusal.contains("--vram-reserve"), "{refusal}");
    }
}
