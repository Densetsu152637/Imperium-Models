//! Counter-based randomness: every draw is a pure function of a seed and a counter, so the data
//! order needs no stored state beyond the cursor, and the one stateful generator ([`Rng`], for
//! train modes) round-trips through a checkpoint as a single `u64`.

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// The SplitMix64 finaliser: a bijective scramble of one word.
pub fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// A draw determined by `seed` and `counter`.
pub fn hash2(seed: u64, counter: u64) -> u64 {
    mix(seed.wrapping_mul(GOLDEN) ^ mix(counter.wrapping_add(GOLDEN)))
}

/// A uniform value in `[0, 1)` from a draw.
pub fn unit(draw: u64) -> f64 {
    (draw >> 11) as f64 / (1u64 << 53) as f64
}

/// A stateful SplitMix64 generator. Its state is one word ([`Rng::state`]).
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: mix(seed ^ 0xA5A5_A5A5_5A5A_5A5A) }
    }

    pub fn from_state(state: u64) -> Self {
        Self { state }
    }

    pub fn state(&self) -> u64 {
        self.state
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GOLDEN);
        mix(self.state)
    }

    /// Uniform in `[0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        unit(self.next_u64())
    }

    /// Uniform in `0..n` (`n > 0`).
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_are_pure_and_spread() {
        assert_eq!(hash2(3, 9), hash2(3, 9));
        assert_ne!(hash2(3, 9), hash2(4, 9));
        assert_ne!(hash2(3, 9), hash2(3, 10));
        let u = unit(hash2(1, 1));
        assert!((0.0..1.0).contains(&u));
    }

    #[test]
    fn state_round_trips() {
        let mut a = Rng::new(7);
        a.next_u64();
        let mut b = Rng::from_state(a.state());
        assert_eq!(a.next_u64(), b.next_u64());
    }
}
