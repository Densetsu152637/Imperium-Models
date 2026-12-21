use super::*;

impl Batcher {
    // ------------------------------------------------------------------ decoding

    pub(super) fn decode_step(&mut self) {
        let rows: Vec<usize> = (0..self.slots.len())
            .filter(|&i| self.slots[i].active.as_ref().is_some_and(|a| a.phase == Phase::Decode))
            .collect();
        if rows.is_empty() {
            return;
        }
        {
            let mut report = self.report.lock().unwrap_or_else(|p| p.into_inner());
            report.decode_steps += 1;
            report.decode_rows += rows.len() as u64;
        }
        for &i in &rows {
            let a = self.slots[i].active.as_mut().expect("decoding");
            a.steps += 1;
            a.rows += rows.len();
        }
        match &self.model {
            Model::Tok(_) => self.tok_step(&rows),
            Model::Ncm(_) => self.ncm_step(&rows),
            Model::Hybrid(_) => self.hybrid_step(&rows),
        }
    }

    /// The hybrid at block granularity: every decoding slot opens its block if it has none,
    /// then one batched block pass per pass mode over the slots due one (a first pass, a
    /// re-decode or a recheck), and one batched fill pass over the slots on their
    /// autoregressive fill; slots whose block is done emit its tokens.
    fn hybrid_step(&mut self, rows: &[usize]) {
        let capacity = self.core.capacity;
        let ids = self.ids();
        let Model::Hybrid(model) = &self.model else { unreachable!("the hybrid") };
        // Open the blocks.
        let mut done = Vec::new();
        for &i in rows {
            let Slot { caches: Caches::Hybrid(session), active: Some(a), .. } = &mut self.slots[i]
            else {
                unreachable!("a decoding hybrid slot")
            };
            let h = a.hybrid.as_mut().expect("a hybrid request");
            if h.run.is_none() {
                let room = capacity.saturating_sub(session.tokens().len());
                let limit = a.max_tokens.saturating_sub(a.emitted).min(room);
                if limit == 0 {
                    done.push((i, Finish::Length));
                    continue;
                }
                h.run = Some(session.begin_block(model, limit, &h.opts));
            }
        }
        // Block passes, one batch per mode.
        let mut due: Vec<(usize, PassMode, DrawSettings)> = Vec::new();
        for &i in rows {
            let Slot { caches: Caches::Hybrid(session), active: Some(a), .. } = &mut self.slots[i]
            else {
                continue;
            };
            let Some(h) = a.hybrid.as_mut() else { continue };
            let Some(run) = &h.run else { continue };
            if run.phase() == BlockPhase::Pass {
                let (mode, settings) = session.prepare_pass(model, run, &h.opts);
                due.push((i, mode, settings));
            }
        }
        let mut modes: Vec<PassMode> = due.iter().map(|d| d.1).collect();
        modes.dedup();
        modes.sort_by_key(|m| format!("{m:?}"));
        modes.dedup();
        for mode in modes {
            let group: Vec<&(usize, PassMode, DrawSettings)> =
                due.iter().filter(|d| d.1 == mode).collect();
            let key: Vec<usize> = group.iter().map(|d| d.0).collect();
            let settings: Vec<DrawSettings> = group.iter().map(|d| d.2.clone()).collect();
            let results = {
                let sessions = hybrid_sessions(&self.slots, &key);
                block_pass_slots(model, &sessions, mode, &settings, &mut self.hybrid_graphs)
            };
            for (&i, result) in key.iter().zip(results) {
                let Slot { caches: Caches::Hybrid(session), active: Some(a), .. } =
                    &mut self.slots[i]
                else {
                    unreachable!("a decoding hybrid slot")
                };
                let Active { constraint, sampler, hybrid, .. } = a;
                let h = hybrid.as_mut().expect("a hybrid request");
                let run = h.run.as_mut().expect("an open block");
                with_hooks(constraint, sampler, ids, |hooks| {
                    session.apply_pass(model, run, result, &h.opts, hooks)
                });
            }
        }
        // Fill passes, one batch per draw kind.
        for sampled in [false, true] {
            let mut key = Vec::new();
            let mut settings = Vec::new();
            for &i in rows {
                let Slot { caches: Caches::Hybrid(session), active: Some(a), .. } =
                    &mut self.slots[i]
                else {
                    continue;
                };
                let Some(h) = a.hybrid.as_mut() else { continue };
                let Some(run) = &h.run else { continue };
                if run.phase() == BlockPhase::Fill && run.fill_sampled(&h.opts) == sampled {
                    settings.push(session.prepare_fill(model, run, &h.opts));
                    key.push(i);
                }
            }
            if key.is_empty() {
                continue;
            }
            let (tokens, logp) = {
                let sessions = hybrid_sessions(&self.slots, &key);
                ar_pass_slots(model, &sessions, sampled, &settings, &mut self.hybrid_graphs)
            };
            for ((&i, row_tokens), logp) in key.iter().zip(tokens).zip(logp) {
                let Slot { caches: Caches::Hybrid(session), active: Some(a), .. } =
                    &mut self.slots[i]
                else {
                    unreachable!("a decoding hybrid slot")
                };
                let Active { constraint, sampler, hybrid, .. } = a;
                let h = hybrid.as_mut().expect("a hybrid request");
                let run = h.run.as_mut().expect("an open block");
                let p = run.next_position();
                let mut row = || -> Vec<f32> {
                    logp.clone()
                        .narrow(1, p, 1)
                        .into_data()
                        .convert::<f32>()
                        .try_to_vec::<f32>()
                        .expect("f32")
                };
                with_hooks(constraint, sampler, ids, |hooks| {
                    session.apply_fill(run, row_tokens[p], &mut row, &h.opts, hooks)
                });
            }
        }
        // Blocks done: close them together (one batched backbone step) and emit their tokens.
        let closing: Vec<usize> =
            rows.iter()
                .copied()
                .filter(|&i| !done.iter().any(|d| d.0 == i))
                .filter(|&i| {
                    self.slots[i].active.as_ref().and_then(|a| a.hybrid.as_ref()).is_some_and(|h| {
                        h.run.as_ref().is_some_and(|r| r.phase() == BlockPhase::Done)
                    })
                })
                .collect();
        if !closing.is_empty() {
            let runs: Vec<BlockRun> = closing
                .iter()
                .map(|&i| {
                    let a = self.slots[i].active.as_mut().expect("decoding");
                    a.hybrid.as_mut().expect("hybrid").run.take().expect("a done block")
                })
                .collect();
            let blocks = {
                let mut picked: Vec<Option<&mut Slot>> = self.slots.iter_mut().map(Some).collect();
                let mut sessions: Vec<&mut FastSession> = closing
                    .iter()
                    .map(|&i| match &mut picked[i].take().expect("one row per slot").caches {
                        Caches::Hybrid(c) => &mut **c,
                        _ => unreachable!("slots hold caches of the hybrid"),
                    })
                    .collect();
                FastSession::end_blocks(model, &mut sessions, runs)
            };
            for (&i, block) in closing.iter().zip(blocks) {
                let a = self.slots[i].active.as_mut().expect("decoding");
                a.hybrid.as_mut().expect("hybrid").acceptance.add(&block.stats);
                let mut ended = None;
                for &t in &block.tokens {
                    if let Some(f) = emit(a, t as u32, ids) {
                        ended = Some(f);
                        break;
                    }
                }
                if ended.is_none() && (block.stopped || block.tokens.is_empty()) {
                    ended = Some(Finish::Length);
                }
                if let Some(f) = ended {
                    done.push((i, f));
                }
            }
        }
        for (i, f) in done {
            self.finish(i, f);
        }
    }

    /// Token baseline: each slot takes its next token from its logits (host sampler), emits it,
    /// and the slots that go on feed their tokens back in one batched step.
    fn tok_step(&mut self, rows: &[usize]) {
        let ids = self.ids();
        let capacity = self.core.capacity;
        let mut feed = Vec::new();
        for &i in rows {
            let a = self.slots[i].active.as_mut().expect("decoding");
            let token = match a.next.take() {
                Some(token) => token,
                None => {
                    let logits = read_logits(a.out.as_ref().expect("logits after the prompt"));
                    a.sampler.pick(&logits, a.constraint.as_deref()).unwrap_or(ids.im_end)
                }
            };
            if let Some(c) = &mut a.constraint {
                c.advance(token);
            }
            match emit(a, token, ids) {
                Some(finish) => self.finish(i, finish),
                None if a.history.len() >= capacity => self.finish(i, Finish::Length),
                None => feed.push((i, token as i32)),
            }
        }
        #[cfg(feature = "cuda")]
        let feed = self.tok_graph_step(feed);
        if feed.is_empty() {
            return;
        }
        let tokens: Vec<i32> = feed.iter().map(|f| f.1).collect();
        let input = self.int_tensor(&tokens, tokens.len());
        let Model::Tok(model) = &self.model else { unreachable!("the token baseline") };
        let logits = {
            let mut caches = slot_caches_tok(&mut self.slots, &feed);
            model.step_slots(input, &mut caches)
        };
        for (row, &(i, token)) in feed.iter().enumerate() {
            let a = self.slots[i].active.as_mut().expect("decoding");
            a.history.push(token);
            a.out = Some(logits.clone().narrow(0, row, 1));
        }
    }

    /// Feeds the unconstrained rows of `feed` through their slot set's graph (CUDA, graphs on),
    /// which also draws their next tokens; returns the rows left to step eagerly.
    #[cfg(feature = "cuda")]
    fn tok_graph_step(&mut self, feed: Vec<(usize, i32)>) -> Vec<(usize, i32)> {
        if !ncm_model::fused::graphs_active(self.device()) {
            return feed;
        }
        let (graphed, eager): (Vec<_>, Vec<_>) = feed.into_iter().partition(|&(i, _)| {
            self.slots[i].active.as_ref().is_some_and(|a| a.constraint.is_none())
        });
        if graphed.is_empty() {
            return eager;
        }
        let key: Vec<usize> = graphed.iter().map(|f| f.0).collect();
        let tokens: Vec<i32> = graphed.iter().map(|f| f.1).collect();
        let input = self.int_tensor(&tokens, tokens.len());
        let settings: Vec<_> =
            key.iter().map(|&i| self.slots[i].active.as_ref().expect("decoding").device).collect();
        let Model::Tok(model) = &self.model else { unreachable!("the token baseline") };
        let out = {
            let mut caches = slot_caches_tok(&mut self.slots, &graphed);
            self.tok_graphs.step(model, &key, input, &mut caches, &settings)
        };
        let Some(out) = out else {
            // No graph for this set: everything steps eagerly.
            return graphed.into_iter().chain(eager).collect();
        };
        let next = read_ids(&out);
        for (row, &(i, token)) in graphed.iter().enumerate() {
            let a = self.slots[i].active.as_mut().expect("decoding");
            a.history.push(token);
            a.next = Some(next[row]);
            a.out = None;
            a.device.counter = a.device.counter.wrapping_add(1);
        }
        eager
    }

    /// NCM: one concept per slot. The concept each slot wrote last step is appended first
    /// (deferred, so that on CUDA the append and the next decoder pass run as one graph replay
    /// of the slot set, [`ncm_model::ncm::GraphedNcmSlots`]); then the next concept is written
    /// from each slot's condition (pending prompt tokens forced first).
    fn ncm_step(&mut self, rows: &[usize]) {
        if self.core.speculate && self.ncm_speculate_step(rows) {
            return;
        }
        #[cfg(feature = "cuda")]
        if let Some(picked) = self.ncm_graph_step(rows) {
            self.ncm_emit(rows, &picked, &vec![0; rows.len()]);
            return;
        }
        self.ncm_append_deferred(rows);
        let ids = self.ids();
        let device = self.device().clone();
        let Model::Ncm(model) = &self.model else { unreachable!("the NCM") };
        let cond = Tensor::cat(
            rows.iter()
                .map(|&i| {
                    self.slots[i].active.as_ref().expect("decoding").out.clone().expect("cond")
                })
                .collect(),
            0,
        );
        let b = rows.len();
        // Per row: forced tokens, host choice (sampled or constrained), or the device argmax.
        let forced: Vec<Vec<i32>> = rows
            .iter()
            .map(|&i| std::mem::take(&mut self.slots[i].active.as_mut().expect("decoding").pending))
            .collect();
        let host: Vec<bool> = rows
            .iter()
            .map(|&i| {
                let a = self.slots[i].active.as_ref().expect("decoding");
                !a.sampler.is_greedy() || a.constraint.is_some()
            })
            .collect();
        let mut ended = vec![false; b];
        let picked = {
            let (mut caches, mut actives) = slot_caches_ncm(&mut self.slots, rows);
            let mut pick = |j: usize, logits: &Tensor<3>| -> Tensor<2, Int> {
                let device_only = (0..b).all(|r| !host[r] && forced[r].get(j).is_none());
                if device_only {
                    return logits.clone().argmax(2).reshape([b, 1]);
                }
                let v = logits.dims()[2];
                let all = read_logits(logits);
                let tokens: Vec<i32> = (0..b)
                    .map(|r| {
                        if let Some(&t) = forced[r].get(j) {
                            return t;
                        }
                        let row = &all[r * v..(r + 1) * v];
                        if !host[r] {
                            return argmax(row).unwrap_or(ids.im_end) as i32;
                        }
                        if ended[r] {
                            return ids.pad as i32;
                        }
                        let a = &mut *actives[r];
                        let token =
                            a.sampler.pick(row, a.constraint.as_deref()).unwrap_or(ids.im_end);
                        if token == ids.eoc || ids.is_stop(token) {
                            ended[r] = true;
                        } else if let Some(c) = &mut a.constraint {
                            c.advance(token);
                        }
                        token as i32
                    })
                    .collect();
                Tensor::from_data(TensorData::new(tokens, [b, 1]), &device)
            };
            model.decode_slots(cond, &mut caches, &mut pick)
        };
        let picked = read_ids(&picked);
        let skips: Vec<usize> = forced.iter().map(Vec::len).collect();
        self.ncm_emit(rows, &picked, &skips);
    }

    /// `--speculate`: when every slot of `rows` decodes greedily, unconstrained and with no
    /// pending prompt tokens, and the model has a draft head, writes their next concepts by
    /// batched self-speculation ([`ncm_model::speculate_slots`]: one draft pass over all the
    /// slots, then verify passes over the slots still open, the decoder's cross-attention per
    /// slot and everything else batched). Returns false (nothing done) otherwise.
    fn ncm_speculate_step(&mut self, rows: &[usize]) -> bool {
        let Model::Ncm(model) = &self.model else { return false };
        if !model.has_draft_head() {
            return false;
        }
        let plain = rows.iter().all(|&i| {
            let a = self.slots[i].active.as_ref().expect("decoding");
            a.sampler.is_greedy() && a.constraint.is_none() && a.pending.is_empty()
        });
        if !plain {
            return false;
        }
        self.ncm_append_deferred(rows);
        let Model::Ncm(model) = &self.model else { unreachable!("the NCM") };
        let cond = Tensor::cat(
            rows.iter()
                .map(|&i| {
                    self.slots[i].active.as_ref().expect("decoding").out.clone().expect("cond")
                })
                .collect(),
            0,
        );
        let mut stats = ncm_model::SpecStats::default();
        let picked = {
            let (caches, _) = slot_caches_ncm(&mut self.slots, rows);
            let caches: Vec<&NcmCache> = caches.into_iter().map(|c| &*c).collect();
            ncm_model::speculate_slots(model, cond, &caches, &mut stats)
        };
        let picked: Vec<u32> = picked.into_iter().map(|t| t as u32).collect();
        self.ncm_emit(rows, &picked, &vec![0; rows.len()]);
        true
    }

    /// Appends the concepts the slots of `rows` wrote last step (those that have one) in one
    /// batched step; their conditions become the slots' `out`.
    fn ncm_append_deferred(&mut self, rows: &[usize]) {
        let appends: Vec<(usize, Vec<i32>)> = rows
            .iter()
            .filter_map(|&i| {
                let a = self.slots[i].active.as_mut().expect("decoding");
                a.unappended.take().map(|c| (i, c))
            })
            .collect();
        if appends.is_empty() {
            return;
        }
        let flat: Vec<i32> = appends.iter().flat_map(|a| a.1.iter().copied()).collect();
        let input = self.int_tensor(&flat, appends.len());
        let slots: Vec<usize> = appends.iter().map(|a| a.0).collect();
        let Model::Ncm(model) = &self.model else { unreachable!("the NCM") };
        let cond = {
            let (mut caches, _) = slot_caches_ncm(&mut self.slots, &slots);
            model.append_slots(input, &mut caches)
        };
        for (row, (i, concept)) in appends.into_iter().enumerate() {
            let a = self.slots[i].active.as_mut().expect("decoding");
            a.history.extend_from_slice(&concept);
            a.out = Some(cond.clone().narrow(0, row, 1));
        }
    }

    /// A slot set's step as one graph replay (CUDA, graphs on): when every row has a written
    /// concept to append, nothing pending or constrained (the device sampler draws every row,
    /// greedy rows by argmax). Returns the next concepts `[rows * k]`, or None to step eagerly.
    #[cfg(feature = "cuda")]
    fn ncm_graph_step(&mut self, rows: &[usize]) -> Option<Vec<u32>> {
        if !ncm_model::fused::graphs_active(self.device()) {
            return None;
        }
        // Greedy rows only: a sampled request's draws must come from one generator for the whole
        // reply, and its first concept (forced prompt tokens) and any step shared with a row
        // the graph cannot take run eagerly with the host sampler, so a sampled row on the
        // graph's device sampler would draw from two streams in a batch-dependent mix.
        let eligible = rows.iter().all(|&i| {
            let a = self.slots[i].active.as_ref().expect("decoding");
            a.unappended.is_some()
                && a.pending.is_empty()
                && a.constraint.is_none()
                && a.sampler.is_greedy()
        });
        if !eligible {
            return None;
        }
        let flat: Vec<i32> = rows
            .iter()
            .flat_map(|&i| {
                let a = self.slots[i].active.as_ref().expect("decoding");
                a.unappended.clone().expect("checked")
            })
            .collect();
        let input = self.int_tensor(&flat, rows.len());
        let settings: Vec<_> =
            rows.iter().map(|&i| self.slots[i].active.as_ref().expect("decoding").device).collect();
        let Model::Ncm(model) = &self.model else { unreachable!("the NCM") };
        let k = model.concept_size();
        let (next, cond) = {
            let (mut caches, _) = slot_caches_ncm(&mut self.slots, rows);
            self.ncm_graphs.step(model, rows, input, &mut caches, &settings)?
        };
        let picked = read_ids(&next);
        for (row, &i) in rows.iter().enumerate() {
            let a = self.slots[i].active.as_mut().expect("decoding");
            let concept = a.unappended.take().expect("checked");
            a.history.extend_from_slice(&concept);
            // A view of the graph's output buffer: copied if the request ends (`finish`).
            a.out = Some(cond.clone().narrow(0, row, 1));
            a.device.counter = a.device.counter.wrapping_add(k as u32);
        }
        Some(picked)
    }

    /// Streams the concepts `picked` (`[rows * k]`, the first `skips[r]` of row r forced prompt
    /// tokens) and keeps each continuing slot's concept to append next step.
    fn ncm_emit(&mut self, rows: &[usize], picked: &[u32], skips: &[usize]) {
        let ids = self.ids();
        let capacity = self.core.capacity;
        let Model::Ncm(model) = &self.model else { unreachable!("the NCM") };
        let k = model.concept_size();
        for (r, &i) in rows.iter().enumerate() {
            let skip = skips[r];
            let concept_ids = &picked[r * k..(r + 1) * k];
            let a = self.slots[i].active.as_mut().expect("decoding");
            let before = a.emitted;
            match emit_concept(a, concept_ids, skip, k, ids) {
                Err(finish) => self.finish(i, finish),
                Ok(concept) => {
                    a.empty_concepts = if a.emitted == before { a.empty_concepts + 1 } else { 0 };
                    if a.empty_concepts >= MAX_EMPTY_CONCEPTS {
                        self.finish(i, Finish::Stop);
                    } else if a.history.len() + k > capacity {
                        self.finish(i, Finish::Length);
                    } else {
                        a.unappended = Some(concept);
                    }
                }
            }
        }
    }
}

/// Hands `token` to the request's listener; Some(why) when the request ends with it.
fn emit(a: &mut Active, token: u32, ids: Specials) -> Option<Finish> {
    a.emitted += 1;
    if a.events.send(Event::Token(token)).is_err() || a.cancel.load(Ordering::Relaxed) {
        return Some(Finish::Stop);
    }
    if ids.is_stop(token) {
        return Some(Finish::Stop);
    }
    (a.emitted >= a.max_tokens).then_some(Finish::Length)
}

/// [`crate::engine`]'s concept emission for a slot: the concept to append (cut after an
/// end-of-concept token and padded to `k`), or why the request ends.
fn emit_concept(
    a: &mut Active,
    picked: &[u32],
    skip: usize,
    k: usize,
    ids: Specials,
) -> Result<Vec<i32>, Finish> {
    let mut concept = Vec::with_capacity(k);
    for (j, &token) in picked.iter().enumerate() {
        concept.push(token as i32);
        if j < skip {
            continue;
        }
        if token == ids.eoc {
            break;
        }
        if let Some(finish) = emit(a, token, ids) {
            return Err(finish);
        }
    }
    concept.resize(k, ids.pad as i32);
    Ok(concept)
}

/// The token-baseline caches of the slots in `feed`, in order.
fn slot_caches_tok<'a>(slots: &'a mut [Slot], feed: &[(usize, i32)]) -> Vec<&'a mut [LayerCache]> {
    let mut picked: Vec<Option<&'a mut [LayerCache]>> = slots
        .iter_mut()
        .map(|s| match &mut s.caches {
            Caches::Tok(c) => Some(c.as_mut_slice()),
            _ => None,
        })
        .collect();
    feed.iter().map(|&(i, _)| picked[i].take().expect("one row per slot")).collect()
}

/// The NCM caches and requests of slots `rows`, in order.
fn slot_caches_ncm<'a>(
    slots: &'a mut [Slot],
    rows: &[usize],
) -> (Vec<&'a mut NcmCache>, Vec<&'a mut Active>) {
    let mut picked: Vec<Option<(&'a mut NcmCache, Option<&'a mut Active>)>> = slots
        .iter_mut()
        .map(|s| match &mut s.caches {
            Caches::Ncm(c) => Some((c, s.active.as_mut())),
            _ => None,
        })
        .collect();
    rows.iter()
        .map(|&i| {
            let (c, a) = picked[i].take().expect("one row per slot");
            (c, a.expect("an active slot"))
        })
        .unzip()
}

/// The hybrid sessions of slots `key`, in order.
fn hybrid_sessions<'a>(slots: &'a [Slot], key: &[usize]) -> Vec<&'a FastSession> {
    key.iter()
        .map(|&i| match &slots[i].caches {
            Caches::Hybrid(c) => &**c,
            _ => unreachable!("slots hold caches of the hybrid"),
        })
        .collect()
}

/// Runs `f` with hooks over a request's grammar constraint (the scan over each check pass's
/// tokens, the pick of every autoregressive token, both advancing the constraint) when it has
/// one; plain hooks otherwise.
fn with_hooks<T>(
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
