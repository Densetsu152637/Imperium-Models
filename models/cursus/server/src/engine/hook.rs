use super::*;

/// Runs `f` with hooks over a request's grammar constraint (the scan over each check pass's
/// tokens, the pick of every autoregressive token, both advancing the constraint) when it has
/// one; plain hooks otherwise.
pub(crate) fn with_hooks<T>(
    constraint: &mut Option<Box<dyn Constraint>>,
    sampler: &mut Sampler,
    ids: Specials,
    f: impl FnOnce(&mut cursus_model::legacy::hybrid::Hooks) -> T,
) -> T {
    use std::cell::RefCell;
    if constraint.is_none() {
        return f(&mut cursus_model::legacy::hybrid::Hooks::default());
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
        let mut hooks = cursus_model::legacy::hybrid::Hooks {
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
    fn nonzero_temperature_scores_use_fast_cpu_rows_and_the_host_sampler() {
        use cursus_model::{NcmConfig, tiny_hybrid, tiny_v2};

        let ids = Vocab::new(byte_tokenizer(), BYTE_TOKENIZER_SIZE).unwrap().ids;
        let params = SamplingParams { temperature: 0.5, ..Default::default() };
        let (observer, trace) = track(None, 0, vec![65]);
        let mut constraint = Some(observer);
        let opts = hybrid_options(params, constraint.as_deref(), ids);
        let device = make_device(DeviceChoice::Cpu, FloatDType::F32).unwrap();
        let cfg = NcmConfig { vocab_size: BYTE_TOKENIZER_SIZE, ..tiny_hybrid(tiny_v2(2, 2, 4)) };
        let model = HybridLm::new(&cfg, &device);
        let session = FastSession::new(&model, 256, &device);
        assert!(opts.ar_only && session.serves(&opts));
        assert_eq!(opts.temperature, 0.0);
        assert_eq!(hybrid_options(params, None, ids).temperature, 0.5);

        let mut sampler = Sampler::new(params);
        assert!(!sampler.is_greedy());
        with_hooks(&mut constraint, &mut sampler, ids, |hooks| {
            let pick = hooks.pick.as_mut().unwrap();
            let mut row = vec![f32::NEG_INFINITY; BYTE_TOKENIZER_SIZE];
            row[64] = 0.0;
            row[65] = -120.0;
            assert_eq!(pick(&row), 65);
        });
        let score = trace.finish().unwrap()["sequence_logprob"].as_f64().unwrap();
        assert!((score + 120.0).abs() < 1e-3);
    }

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
