use serde::{Deserialize, Serialize};

/// Independently selectable extensions to the ordinary dense controls.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mechanism {
    AdaptiveHalting,
    DelayedFeedback,
    OneCorrection,
    DepthMixing,
}

impl Mechanism {
    /// Canonical order for evaluation and persistence.
    pub const ALL: [Self; 4] =
        [Self::AdaptiveHalting, Self::DelayedFeedback, Self::OneCorrection, Self::DepthMixing];
}

/// Off-by-default switches for a pilot's independent mechanism comparisons.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Switches {
    pub adaptive_halting: bool,
    pub delayed_feedback: bool,
    pub one_correction: bool,
    pub depth_mixing: bool,
}

impl Switches {
    /// Returns whether the manifest includes the selected mechanism.
    pub fn enabled(self, mechanism: Mechanism) -> bool {
        match mechanism {
            Mechanism::AdaptiveHalting => self.adaptive_halting,
            Mechanism::DelayedFeedback => self.delayed_feedback,
            Mechanism::OneCorrection => self.one_correction,
            Mechanism::DepthMixing => self.depth_mixing,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Mechanism, Switches};

    #[test]
    fn switches_default_off_and_select_independently() {
        let off: Switches = serde_json::from_str("{}").unwrap();
        assert_eq!(off, Switches::default());
        assert!(Mechanism::ALL.into_iter().all(|arm| !off.enabled(arm)));

        for (arm, expected) in Mechanism::ALL.into_iter().zip([
            r#"{"adaptive_halting":true}"#,
            r#"{"delayed_feedback":true}"#,
            r#"{"one_correction":true}"#,
            r#"{"depth_mixing":true}"#,
        ]) {
            let switches: Switches = serde_json::from_str(expected).unwrap();
            assert_eq!(
                Mechanism::ALL
                    .into_iter()
                    .filter(|&item| switches.enabled(item))
                    .collect::<Vec<_>>(),
                [arm]
            );
        }
        assert!(serde_json::from_str::<Switches>(r#"{"halting":true}"#).is_err());
    }
}
