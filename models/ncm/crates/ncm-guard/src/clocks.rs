//! The clock ceiling: how far above its stock clocks a card may run and still be used.
//!
//! Sustained CUDA load on raised clocks has reset the driver and frozen the computer where the
//! same load at stock clocks ran clean, so CUDA programs refuse raised clocks by default.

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

/// How far above stock each domain may be, MHz.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClockCeiling {
    pub core: u32,
    pub memory: u32,
}

/// The domains of `cards` above `ceiling`, and those that cannot be read, each as a sentence.
pub fn compare(cards: &[CardClocks], ceiling: ClockCeiling) -> (Vec<String>, Vec<String>) {
    let (mut over, mut unknown) = (Vec::new(), Vec::new());
    for (i, card) in cards.iter().enumerate() {
        for (name, reading, limit) in
            [("core", card.core, ceiling.core), ("memory", card.memory, ceiling.memory)]
        {
            match reading.raise() {
                Some(raise) if raise > limit as i32 => over.push(format!(
                    "the {name} clock of GPU {i} is {raise} MHz above stock (allowed: {limit})"
                )),
                Some(_) => {}
                None => unknown.push(format!("the {name} clock of GPU {i} cannot be read")),
            }
        }
    }
    (over, unknown)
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
        let over = |core, memory| compare(&[card], ClockCeiling { core, memory }).0;
        assert_eq!(over(0, 0).len(), 2);
        assert_eq!(over(100, 500).len(), 0);
        let memory = over(100, 499);
        assert!(memory.len() == 1 && memory[0].contains("memory clock of GPU 0 is 500 MHz"));
    }
}
