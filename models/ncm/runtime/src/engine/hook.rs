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
        let token = sampler.pick_next(row, c.as_deref(), ids, None);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scoring::track;
    use crate::testing::{BYTE_TOKENIZER_SIZE, byte_tokenizer};

    #[test]
    fn synthetic_stop_from_invalid_logits_fails_scoring() {
        let ids = Vocab::new(byte_tokenizer(), BYTE_TOKENIZER_SIZE).unwrap().ids;
        let (observer, trace) = track(None, 0, vec![]);
        let mut constraint = Some(observer);
        let mut sampler = Sampler::new(SamplingParams::default());
        with_hooks(&mut constraint, &mut sampler, ids, |hooks| {
            let pick = hooks.pick.as_mut().unwrap();
            let row = vec![f32::NEG_INFINITY; BYTE_TOKENIZER_SIZE];
            assert_eq!(pick(&row), ids.im_end as i32);
        });
        assert!(trace.finish().is_err());
    }

    #[test]
    fn scoring_requires_ar_rows_and_excludes_the_stop() {
        let ids = Vocab::new(byte_tokenizer(), BYTE_TOKENIZER_SIZE).unwrap().ids;
        let params = SamplingParams::GREEDY;
        assert!(!hybrid_options(params, None, ids).ar_only);
        let (observer, trace) = track(None, 0, vec![]);
        let mut constraint = Some(observer);
        assert!(hybrid_options(params, constraint.as_deref(), ids).ar_only);
        let mut sampler = Sampler::new(params);
        with_hooks(&mut constraint, &mut sampler, ids, |hooks| {
            let pick = hooks.pick.as_mut().unwrap();
            let mut row = vec![0.0; BYTE_TOKENIZER_SIZE];
            row[65] = 1.0;
            assert_eq!(pick(&row), 65);
            row[ids.im_end as usize] = 2.0;
            assert_eq!(pick(&row), ids.im_end as i32);
        });
        let scores = trace.finish().unwrap();
        assert_eq!(scores["content"].as_array().unwrap().len(), 1);
        assert_eq!(scores["content"][0]["token_id"], 65);
    }
}
