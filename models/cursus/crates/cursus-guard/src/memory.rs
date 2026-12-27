//! The memory cap: what a program's pool may hold beside the other programs on the card.
//!
//! CubeCL's CUDA pool is sized against the card's whole memory (`cubecl-cuda`, `runtime.rs`) and
//! has no setting for a cap, so the pool can push other programs' memory out. The cap is
//! therefore worked out once at the start, from what is free then, and the pool is compared with
//! it between requests or steps: growth within one of them shows only afterwards.

/// Bytes the pool may hold: `free` less `reserve`, and at most `limit`. `None`: no cap, because
/// neither the free memory nor a limit is known.
pub fn pool_cap(free: Option<u64>, reserve: u64, limit: Option<u64>) -> Option<u64> {
    match (free.map(|f| f.saturating_sub(reserve)), limit) {
        (Some(room), Some(limit)) => Some(room.min(limit)),
        (room, limit) => room.or(limit),
    }
}

/// `bytes` in GiB, for messages.
pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cap_leaves_the_reserve_and_keeps_the_limit() {
        assert_eq!(pool_cap(Some(10), 3, None), Some(7));
        assert_eq!(pool_cap(Some(10), 3, Some(5)), Some(5));
        assert_eq!(pool_cap(Some(10), 3, Some(9)), Some(7));
        assert_eq!(pool_cap(Some(2), 3, None), Some(0));
        assert_eq!(pool_cap(None, 3, Some(5)), Some(5));
        assert_eq!(pool_cap(None, 3, None), None);
    }
}
