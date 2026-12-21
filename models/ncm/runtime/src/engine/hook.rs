use super::*;

/// Runs `f` with hooks over a request's grammar constraint (the scan over each check pass's
/// tokens, the pick of every autoregressive token, both advancing the constraint) when it has
/// one; plain hooks otherwise.
pub(crate) fn with_hooks<T>(
    constraint: &mut Option<Box<dyn Constraint>>,
    sampler: &mut Sampler,
    ids: Specials,
    f: impl FnOnce(&mut ncm_model::hybrid::Hooks) -> T,
) -> T {
    use std::cell::RefCell;
    if constraint.is_none() {
        return f(&mut ncm_model::hybrid::Hooks::default());
    }
    let shared = RefCell::new((constraint.take(), sampler));
    let mut scan = |proposed: &[i32]| {
        let mut s = shared.borrow_mut();
        let Some(c) = s.0.as_mut() else { return proposed.len() };
        let mut n = 0;
        for &t in proposed {
            if !c.allows(t as u32) {
                break;
            }
            c.advance(t as u32);
            n += 1;
        }
        n
    };
    let mut pick = |row: &[f32]| {
        let mut s = shared.borrow_mut();
        let (c, sampler) = &mut *s;
        let token = sampler.pick(row, c.as_deref()).unwrap_or(ids.im_end);
        if let Some(c) = c.as_mut() {
            c.advance(token);
        }
        token as i32
    };
    let out = {
        let mut hooks = ncm_model::hybrid::Hooks {
            scan: Some(&mut scan),
            pick: Some(&mut pick),
            ..Default::default()
        };
        f(&mut hooks)
    };
    *constraint = shared.into_inner().0;
    out
}
