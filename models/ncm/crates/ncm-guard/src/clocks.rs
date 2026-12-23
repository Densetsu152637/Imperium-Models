//! The clock ceiling: how far above its stock clocks a card may run and still be used.
//!
//! Sustained CUDA load on raised clocks has reset the driver and frozen the computer where the
//! same load at stock clocks ran clean, so programs that load the card fully for long refuse
//! raised clocks by default ([`crate::start::Load`]).

/// What a card reports about one clock domain, MHz; `None` where the driver does not say.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClockReading {
    /// The offset set through the driver's own interface.
    pub offset: Option<i32>,
    /// The highest clock of the top performance state, as it is now.
    pub top_state: Option<u32>,
    /// The highest clock the card supports at stock.
    pub stock: Option<u32>,
}

impl ClockReading {
    /// MHz above stock (negative: below), or `None` when the card reports nothing to tell by.
    ///
    /// The larger of the offset and the top state's lead over the stock maximum: an offset set by
    /// a tuning tool can leave the driver's own offset at 0 and still show in the state's clock.
    pub fn raise(&self) -> Option<i32> {
        let lead = match (self.top_state, self.stock) {
            (Some(top), Some(stock)) => Some(top as i32 - stock as i32),
            _ => None,
        };
        self.offset.max(lead)
    }
}

/// One card's core and memory clocks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CardClocks {
    pub core: ClockReading,
    pub memory: ClockReading,
}

/// How far above stock each domain may be, MHz; `None`: any raise is allowed, with a warning.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClockCeiling {
    pub core: Option<u32>,
    pub memory: Option<u32>,
}

/// What a card's clocks mean under a ceiling.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Verdict {
    /// Per domain above its ceiling: what is wrong, and the flag that would allow exactly that.
    pub over: Vec<(String, String)>,
    /// Raised domains without a ceiling, and domains that cannot be read.
    pub warnings: Vec<String>,
}

/// Judges `card` under `ceiling`.
pub fn judge(card: &CardClocks, ceiling: ClockCeiling) -> Verdict {
    let mut verdict = Verdict::default();
    for (name, reading, limit) in
        [("core", card.core, ceiling.core), ("memory", card.memory, ceiling.memory)]
    {
        match (reading.raise(), limit) {
            (None, _) => verdict.warnings.push(format!("the {name} clock cannot be read")),
            (Some(raise), Some(limit)) if raise > limit as i32 => verdict.over.push((
                format!("the {name} clock is {raise} MHz above stock (allowed: {limit})"),
                format!("--max-{name}-offset {raise}"),
            )),
            (Some(raise), None) if raise > 0 => verdict.warnings.push(format!(
                "the {name} clock is {raise} MHz above stock; raised clocks have reset the driver \
                 and frozen the computer under sustained load"
            )),
            _ => {}
        }
    }
    verdict
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reading(offset: Option<i32>, top: Option<u32>, stock: Option<u32>) -> ClockReading {
        ClockReading { offset, top_state: top, stock }
    }

    #[test]
    fn a_raise_shows_in_the_offset_or_in_the_top_state() {
        assert_eq!(reading(Some(300), None, None).raise(), Some(300));
        // Set by a tuning tool: the driver's own offset stays 0.
        assert_eq!(reading(Some(0), Some(16001), Some(15001)).raise(), Some(1000));
        assert_eq!(reading(Some(0), Some(15001), Some(15001)).raise(), Some(0));
        assert_eq!(reading(None, Some(2900), Some(3000)).raise(), Some(-100));
        assert_eq!(reading(None, Some(2900), None).raise(), None);
    }

    #[test]
    fn each_domain_has_its_own_ceiling() {
        let card = CardClocks {
            core: reading(Some(100), None, None),
            memory: reading(Some(500), None, None),
        };
        let judge = |core, memory| judge(&card, ClockCeiling { core, memory });
        assert_eq!(judge(Some(0), Some(0)).over.len(), 2);
        assert_eq!(judge(Some(100), Some(500)), Verdict::default());
        let over = judge(Some(100), Some(499)).over;
        assert_eq!(over.len(), 1);
        assert_eq!(over[0].0, "the memory clock is 500 MHz above stock (allowed: 499)");
        assert_eq!(over[0].1, "--max-memory-offset 500");
    }

    #[test]
    fn without_a_ceiling_a_raise_is_a_warning() {
        let card =
            CardClocks { core: reading(Some(100), None, None), memory: ClockReading::default() };
        let verdict = judge(&card, ClockCeiling::default());
        assert!(verdict.over.is_empty());
        assert!(verdict.warnings[0].contains("100 MHz above stock"), "{verdict:?}");
        assert!(verdict.warnings[1].contains("memory clock cannot be read"), "{verdict:?}");
    }
}
