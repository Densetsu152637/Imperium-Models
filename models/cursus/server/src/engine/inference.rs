use super::*;

impl Core {
    /// The NCM hybrid: the prompt restored from the longest kept point it extends (the last
    /// prompt, or the end of its reply, both kept at any offset in a block) and prefilled from
    /// there, or from scratch; then block after block on the fast path ([`FastSession::decode_block`]), each block's tokens streamed as
    /// it closes. Verified mode for constrained requests, whose grammar scans every check
    /// pass's tokens and picks every autoregressive token; `<tool_call>` switches a block to
    /// verified mode until the block in which `</tool_call>` appears ends.
    pub(super) fn generate_hybrid(
        &self,
        hybrid: &mut HybridState,
        prompt: &[u32],
        run: &mut Run<'_>,
    ) -> Result<GenStats, EngineError> {
        let HybridState { model, session, kept } = hybrid;
        let ids = run.ids;
        self.sync()?;
        let started = Instant::now();
        if run.cancel.load(Ordering::Relaxed) {
            return Ok(aborted(prompt.len()));
        }
        let stream: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let hit = if self.prefix_reuse {
            kept.iter().filter(|k| stream.starts_with(k.tokens())).max_by_key(|k| k.tokens().len())
        } else {
            None
        };
        let cached = match hit {
            Some(k) => {
                session.restore(k);
                k.tokens().len()
            }
            None => {
                session.reset(model);
                0
            }
        };
        let chunk = self.chunk.clamp(1, cursus_model::legacy::ncm::ENCODER_CHUNK);
        if !prefill_hybrid_chunks(&stream[cached..], chunk, run.cancel, |piece| {
            session.prefill(model, piece);
        }) {
            // Later positions may have been overwritten since the kept snapshots were taken.
            kept.clear();
            return Ok(aborted(prompt.len()));
        }
        let mut next = Vec::new();
        if self.prefix_reuse {
            next.push(session.snapshot());
        }
        self.sync()?;
        let prompt_s = started.elapsed().as_secs_f64();
        let params = run.params;
        let opts = hybrid_options(params, run.constraint.as_deref(), ids);
        let mut sampler = Sampler::new(params);
        let mut acceptance = HybridAcceptance::default();
        let decode_started = Instant::now();
        let finish = 'reply: loop {
            if run.cancel.load(Ordering::Relaxed) {
                break Finish::Stop;
            }
            let room = self.capacity.saturating_sub(session.tokens().len());
            let remaining = run.max_tokens.saturating_sub(run.emitted).min(room);
            if remaining == 0 {
                break Finish::Length;
            }
            let block = with_hooks(&mut run.constraint, &mut sampler, ids, |hooks| {
                session.decode_block(model, remaining, &opts, hooks)
            });
            acceptance.add(&block.stats);
            for &t in &block.tokens {
                match run.emit(t as u32) {
                    Emit::Stop => break 'reply Finish::Stop,
                    Emit::Limit => break 'reply Finish::Length,
                    Emit::Go => {}
                }
            }
            if block.stopped || block.tokens.is_empty() {
                break Finish::Length;
            }
        };
        if self.prefix_reuse && session.tokens().len() > stream.len() {
            next.push(session.snapshot());
        }
        *kept = next;
        self.sync()?;
        acceptance.graphed = cfg!(feature = "cuda")
            && cursus_model::fused::graphs_active(&self.device)
            && session.failure().is_none();
        Ok(GenStats {
            prompt_tokens: prompt.len(),
            completion_tokens: run.emitted,
            finish,
            prompt_s,
            decode_s: decode_started.elapsed().as_secs_f64(),
            decode_tokens: run.emitted,
            cached_tokens: 0,
            capture_s: 0.0,
            path: DecodePath::Hybrid(acceptance),
            queue_s: 0.0,
            mean_batch: 1.0,
            forked: false,
        })
        .map(|stats| GenStats { cached_tokens: cached, ..stats })
    }

    /// The kept state a prompt `ids` can start from: the longest one whose tokens `ids`
    /// extends (with its stored output when `ids` is exactly its tokens), as (index, whole).
    pub(super) fn pick_kept<S, O>(
        &self,
        ids: &[i32],
        kept: &[Kept<S, O>],
    ) -> Option<(usize, bool)> {
        if !self.prefix_reuse {
            return None;
        }
        kept.iter()
            .enumerate()
            .filter(|(_, k)| ids.starts_with(&k.tokens))
            .filter(|(_, k)| ids.len() > k.tokens.len() || k.out.is_some())
            .max_by_key(|(_, k)| k.tokens.len())
            .map(|(i, k)| (i, ids.len() == k.tokens.len()))
    }

    pub(super) fn generate_tok(
        &self,
        model: &TokenLm,
        caches: &mut [LayerCache],
        kept: &mut Vec<TokKept>,
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] graphs: &mut TokGraphs,
        prompt: &[u32],
        run: &mut Run<'_>,
    ) -> Result<GenStats, EngineError> {
        let ids: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        self.sync()?;
        let started = Instant::now();
        let restore = |caches: &mut [LayerCache], k: &TokKept| {
            caches.iter_mut().zip(&k.snapshot).for_each(|(c, s)| c.restore(s));
        };
        let (logits, cached) = match self.pick_kept(&ids, kept) {
            Some((i, true)) => {
                restore(caches, &kept[i]);
                (Some(kept[i].out.clone().expect("a whole hit has its output")), ids.len())
            }
            Some((i, false)) => {
                let n = kept[i].tokens.len();
                restore(caches, &kept[i]);
                (self.prefill_tok(model, &ids[n..], caches, run.cancel), n)
            }
            None => {
                caches.iter_mut().for_each(LayerCache::reset);
                (self.prefill_tok(model, &ids, caches, run.cancel), 0)
            }
        };
        let Some(logits) = logits else {
            // The listener left during the prefill: the cache holds part of the prompt, so no
            // kept state may claim it.
            kept.clear();
            return Ok(aborted(prompt.len()));
        };
        let mut next = Vec::new();
        if self.prefix_reuse {
            let snapshot = caches.iter().map(LayerCache::snapshot).collect();
            next.push(Kept { tokens: ids.clone(), snapshot, out: Some(logits.clone()) });
        }
        // The tokens in the cache: the prompt, then every token fed back.
        let mut history = ids.clone();
        #[cfg(feature = "cuda")]
        if self.graphs() && run.constraint.is_none() {
            self.sync()?;
            let prompt_s = started.elapsed().as_secs_f64();
            let stats = self.graphed_tok(model, caches, graphs, logits, &mut history, run)?;
            self.keep_reply(kept, next, history, || {
                caches.iter().map(LayerCache::snapshot).collect()
            });
            return Ok(GenStats {
                prompt_tokens: prompt.len(),
                prompt_s,
                cached_tokens: cached,
                ..stats
            });
        }
        let mut row = read_logits(&logits);
        let prompt_s = started.elapsed().as_secs_f64();
        let decode_started = Instant::now();
        let mut last = Some(logits);
        let finish = loop {
            if run.cancel.load(Ordering::Relaxed) {
                break Finish::Stop;
            }
            let token = run.choose(&row, None);
            run.advance(token);
            match run.emit(token) {
                Emit::Stop => break Finish::Stop,
                Emit::Limit => break Finish::Length,
                Emit::Go => {}
            }
            if history.len() >= self.capacity {
                break Finish::Length;
            }
            let logits = model.step(self.int_tensor(&[token as i32]), caches);
            history.push(token as i32);
            row = read_logits(&logits);
            last = Some(logits);
        };
        let decode_s = decode_started.elapsed().as_secs_f64();
        if self.prefix_reuse && history.len() > ids.len() {
            let snapshot = caches.iter().map(LayerCache::snapshot).collect();
            next.push(Kept { tokens: history, snapshot, out: last });
        }
        *kept = next;
        Ok(GenStats {
            prompt_tokens: prompt.len(),
            completion_tokens: run.emitted,
            finish,
            prompt_s,
            decode_s,
            decode_tokens: run.emitted.saturating_sub(1),
            cached_tokens: cached,
            capture_s: 0.0,
            path: DecodePath::Eager,
            queue_s: 0.0,
            mean_batch: 1.0,
            forked: false,
        })
    }

    /// Prefills the token baseline with `ids` chunk by chunk, checking `cancel` between chunks:
    /// the logits of the last position, or None when the listener left first.
    fn prefill_tok(
        &self,
        model: &TokenLm,
        ids: &[i32],
        caches: &mut [LayerCache],
        cancel: &AtomicBool,
    ) -> Option<Tensor<3>> {
        let mut last = None;
        for piece in ids.chunks(self.chunk) {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            last = model.prefill(self.int_tensor(piece), caches, self.chunk);
        }
        last
    }

    /// [`Self::prefill_tok`] for the NCM (`ids` whole concepts; chunks are whole concepts too):
    /// the next concept's condition, or None when the listener left first.
    fn prefill_ncm(
        &self,
        model: &NcmLm,
        ids: &[i32],
        cache: &mut NcmCache,
        cancel: &AtomicBool,
    ) -> Option<Tensor<3>> {
        let k = model.concept_size();
        let chunk = (self.chunk - self.chunk % k).max(k);
        let mut cond = None;
        for piece in ids.chunks(chunk) {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            cond = Some(model.prefill(self.int_tensor(piece), cache, chunk));
        }
        cond
    }

    /// Keeps the prompt's state `next` and, when the reply fed tokens back, the state at the
    /// end of the reply (`history`, without a stored output: the graphs keep it on the device).
    #[cfg(feature = "cuda")]
    fn keep_reply<S, O>(
        &self,
        kept: &mut Vec<Kept<S, O>>,
        mut next: Vec<Kept<S, O>>,
        history: Vec<i32>,
        snapshot: impl FnOnce() -> S,
    ) {
        if self.prefix_reuse && next.first().is_some_and(|k| history.len() > k.tokens.len()) {
            next.push(Kept { tokens: history, snapshot: snapshot(), out: None });
        }
        *kept = next;
    }

    fn condition_prompt(
        &self,
        model: &NcmLm,
        cache: &mut NcmCache,
        kept: &mut Vec<NcmKept>,
        head: &[i32],
        run: &Run<'_>,
    ) -> (Option<Tensor<3>>, usize, Option<usize>) {
        let whole = head.len();
        let k = model.concept_size();
        let boundary = crate::chat::stable_boundary(run.stable_prefix, whole, k);
        let mut stable = kept.iter().position(|entry| entry.tokens == head[..boundary]);
        let (mut cond, cached) = match self.pick_kept(head, kept) {
            Some((i, exact)) => {
                cache.restore(&kept[i].snapshot);
                (exact.then(|| kept[i].out.clone()).flatten(), kept[i].tokens.len())
            }
            None => {
                cache.reset();
                (None, 0)
            }
        };
        let mut start = cached;
        if self.prefix_reuse && start < boundary {
            cond = self.prefill_ncm(model, &head[start..boundary], cache, run.cancel);
            if let Some(out) = &cond {
                kept.push(Kept {
                    tokens: head[..boundary].to_vec(),
                    snapshot: cache.snapshot(),
                    out: Some(out.clone()),
                });
                stable = Some(kept.len() - 1);
            }
            start = boundary;
        }
        if start < whole {
            cond = self.prefill_ncm(model, &head[start..], cache, run.cancel);
        }
        let stable = stable.filter(|_| boundary > 0 && boundary < whole);
        (cond, cached, stable)
    }

    /// The NCM. Concepts are fixed k-token chunks from the start of the token stream, as in
    /// pretraining: the prompt's whole concepts are prefilled, and its trailing partial concept
    /// (fewer than k tokens) stays pending: it is forced as the first tokens of the first
    /// decoded concept, which the decoder then completes. A prompt shorter than one concept is
    /// left-padded to one.
    pub(super) fn generate_ncm(
        &self,
        model: &NcmLm,
        cache: &mut NcmCache,
        kept: &mut Vec<NcmKept>,
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] graphs: &mut NcmGraphs,
        prompt: &[u32],
        run: &mut Run<'_>,
    ) -> Result<GenStats, EngineError> {
        let k = model.concept_size();
        let ids = run.ids;
        let pad = k.saturating_sub(prompt.len());
        let mut stream: Vec<i32> = vec![ids.pad as i32; pad];
        stream.extend(prompt.iter().map(|&t| t as i32));
        let whole = stream.len() - stream.len() % k;
        let (head, pending) = stream.split_at(whole);
        self.sync()?;
        let started = Instant::now();
        let (cond, cached, stable) = self.condition_prompt(model, cache, kept, head, run);
        let Some(mut cond) = cond else {
            kept.clear();
            return Ok(aborted(prompt.len()));
        };
        // Prompt tokens served from the cache, padding excluded.
        let cached = cached.saturating_sub(pad);
        let mut next = Vec::new();
        if self.prefix_reuse {
            let snapshot = cache.snapshot();
            next.push(Kept { tokens: head.to_vec(), snapshot, out: Some(cond.clone()) });
            if let Some(index) = stable {
                next.push(kept.swap_remove(index));
            }
        }
        let mut history = head.to_vec();
        self.sync()?;
        let prompt_s = started.elapsed().as_secs_f64();
        #[cfg(feature = "cuda")]
        if self.graphs() && run.constraint.is_none() {
            let stats = self.graphed_ncm(model, cache, graphs, cond, pending, &mut history, run)?;
            self.keep_reply(kept, next, history, || cache.snapshot());
            return Ok(GenStats {
                prompt_tokens: prompt.len(),
                prompt_s,
                cached_tokens: cached,
                ..stats
            });
        }
        let decode_started = Instant::now();
        let finish = self.decode_eager(model, cache, &mut cond, &mut history, pending, run);
        let decode_s = decode_started.elapsed().as_secs_f64();
        if self.prefix_reuse && history.len() > whole {
            next.push(Kept { tokens: history, snapshot: cache.snapshot(), out: Some(cond) });
        }
        *kept = next;
        Ok(GenStats {
            prompt_tokens: prompt.len(),
            completion_tokens: run.emitted,
            finish,
            prompt_s,
            decode_s,
            decode_tokens: run.emitted,
            cached_tokens: cached,
            capture_s: 0.0,
            path: DecodePath::Eager,
            queue_s: 0.0,
            mean_batch: 1.0,
            forked: false,
        })
    }

    fn decode_eager(
        &self,
        model: &NcmLm,
        cache: &mut NcmCache,
        cond: &mut Tensor<3>,
        history: &mut Vec<i32>,
        pending: &[i32],
        run: &mut Run<'_>,
    ) -> Finish {
        let ids = run.ids;
        let k = model.concept_size();
        let device = self.device.clone();
        let host_sampling = !run.sampler.is_greedy() || run.constraint.is_some();
        let mut empty_concepts = 0;
        let mut forced: &[i32] = pending;
        'generate: loop {
            if run.cancel.load(Ordering::Relaxed) {
                break Finish::Stop;
            }
            // A concept's tokens: the pending prompt tokens first, then chosen on the host
            // when sampling, constrained, or completing a forced start, else by argmax on the
            // device.
            let host = host_sampling || !forced.is_empty();
            let mut ended = false;
            let (tokens, _) =
                model.decode_concept_with(cond.clone(), cache, false, &mut |j, logits| {
                    if let Some(&token) = forced.get(j) {
                        return Tensor::from_data(TensorData::new(vec![token], [1, 1]), &device);
                    }
                    if !host {
                        return cursus_model::fused::argmax_last(logits.clone()).reshape([1, 1]);
                    }
                    let limit = run.max_tokens.saturating_sub(run.emitted);
                    let token = if ended || j - forced.len() >= limit {
                        ids.pad
                    } else {
                        let token = run.choose(&read_logits(logits), Some(ids.eoc));
                        if token == ids.eoc || ids.is_stop(token) {
                            ended = true;
                        } else {
                            run.advance(token);
                        }
                        token
                    };
                    Tensor::from_data(TensorData::new(vec![token as i32], [1, 1]), &device)
                });
            let skip = forced.len();
            forced = &[];
            let picked = read_ids(&tokens);
            let before = run.emitted;
            let concept = match self.emit_concept(&picked, skip, k, run) {
                Ok(concept) => concept,
                Err(finish) => break 'generate finish,
            };
            empty_concepts = if run.emitted == before { empty_concepts + 1 } else { 0 };
            if empty_concepts >= MAX_EMPTY_CONCEPTS {
                break Finish::Stop;
            }
            if history.len() + k > self.capacity {
                break Finish::Length;
            }
            *cond = model.append_tokens(self.int_tensor(&concept), cache);
            history.extend_from_slice(&concept);
        }
    }

    /// Emits a decoded concept's tokens after its first `skip` (forced prompt tokens), up to an
    /// end-of-concept token; returns the concept to append (cut after that token and padded to
    /// `k`), or why generation ends.
    fn emit_concept(
        &self,
        picked: &[u32],
        skip: usize,
        k: usize,
        run: &mut Run<'_>,
    ) -> Result<Vec<i32>, Finish> {
        let ids = run.ids;
        let mut concept: Vec<i32> = Vec::with_capacity(k);
        for (j, &token) in picked.iter().enumerate() {
            concept.push(token as i32);
            if j < skip {
                continue;
            }
            if token == ids.eoc {
                break;
            }
            match run.emit(token) {
                Emit::Stop => return Err(Finish::Stop),
                Emit::Limit => return Err(Finish::Length),
                Emit::Go => {}
            }
        }
        concept.resize(k, ids.pad as i32);
        Ok(concept)
    }
}

fn prefill_hybrid_chunks(
    tokens: &[i32],
    chunk: usize,
    cancel: &AtomicBool,
    mut prefill: impl FnMut(&[i32]),
) -> bool {
    for piece in tokens.chunks(chunk) {
        if cancel.load(Ordering::Relaxed) {
            return false;
        }
        prefill(piece);
    }
    !cancel.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_prefill_stops_between_chunks_after_cancellation() {
        let cancel = AtomicBool::new(false);
        let mut seen = Vec::new();
        let complete = prefill_hybrid_chunks(&[1, 2, 3, 4, 5], 2, &cancel, |piece| {
            seen.extend_from_slice(piece);
            cancel.store(true, Ordering::Relaxed);
        });
        assert!(!complete);
        assert_eq!(seen, [1, 2]);
    }
}

/// The graphed decode loops (CUDA): one graph replay per step, the token or concept read back
/// to the host once per step to stream it.
#[cfg(feature = "cuda")]
impl Core {
    /// The token baseline after its prompt pass (`logits` of the last prompt position); each
    /// token fed back is appended to `history`. The caller fills in the prompt's fields.
    fn graphed_tok(
        &self,
        model: &TokenLm,
        caches: &mut [LayerCache],
        graphs: &mut TokGraphs,
        logits: Tensor<3>,
        history: &mut Vec<i32>,
        run: &mut Run<'_>,
    ) -> Result<GenStats, EngineError> {
        use cursus_model::legacy::tok::GraphedTok;
        let sampled = !run.params.is_greedy();
        let graphed = if sampled {
            let settings = device_sampling(run.params);
            let step =
                graphs.sampled.get_or_insert_with(|| GraphedTok::sampled(&self.device, settings));
            step.set_sampling(settings);
            step
        } else {
            &mut graphs.greedy
        };
        let mut token = graphed.first(logits);
        let fresh = !graphed.is_captured();
        let capture_started = Instant::now();
        graphed.prepare(model, &token, caches);
        self.sync()?;
        let capture_s = if fresh && graphed.is_captured() {
            capture_started.elapsed().as_secs_f64()
        } else {
            0.0
        };
        let decode_started = Instant::now();
        let finish = loop {
            if run.cancel.load(Ordering::Relaxed) {
                break Finish::Stop;
            }
            let id = read_ids(&token)[0];
            match run.emit(id) {
                Emit::Stop => break Finish::Stop,
                Emit::Limit => break Finish::Length,
                Emit::Go => {}
            }
            if history.len() >= self.capacity {
                break Finish::Length;
            }
            token = graphed.step(model, token, caches);
            history.push(id as i32);
        };
        Ok(GenStats {
            prompt_tokens: 0,
            completion_tokens: run.emitted,
            finish,
            prompt_s: 0.0,
            decode_s: decode_started.elapsed().as_secs_f64(),
            decode_tokens: run.emitted.saturating_sub(1),
            cached_tokens: 0,
            capture_s,
            path: if sampled { DecodePath::GraphedSampled } else { DecodePath::GraphedGreedy },
            queue_s: 0.0,
            mean_batch: 1.0,
            forked: false,
        })
    }

    /// The NCM after its prompt (`cond`; the pending prompt tokens `pending` start the first
    /// concept). Greedy requests replay [`cursus_model::legacy::ncm::GraphedStep`] (append the concept
    /// just written and decode the next one in one graph), or decode by self-speculation with
    /// `--speculate` (a first concept with pending tokens is decoded plainly, forcing them);
    /// sampled ones replay its device-sampling variant. Concepts are cut at the end-of-concept
    /// token and padded before they are appended, as on the eager path; each appended concept
    /// is added to `history`.
    #[allow(clippy::too_many_arguments)]
    fn graphed_ncm(
        &self,
        model: &NcmLm,
        cache: &mut NcmCache,
        graphs: &mut NcmGraphs,
        cond: Tensor<3>,
        pending: &[i32],
        history: &mut Vec<i32>,
        run: &mut Run<'_>,
    ) -> Result<GenStats, EngineError> {
        use cursus_model::legacy::ncm::GraphedStep;
        let k = model.concept_size();
        let sampled = !run.params.is_greedy();
        let speculate = !sampled && self.speculate && model.has_draft_head();
        let NcmGraphs { greedy, sampled: sampled_step, append, speculator } = graphs;
        let step = if sampled {
            let settings = device_sampling(run.params);
            let step =
                sampled_step.get_or_insert_with(|| GraphedStep::sampled(&self.device, settings));
            step.set_sampling(settings);
            step
        } else {
            greedy
        };
        // Decoding starts with the first concept, whose tokens count (the eager path likewise).
        let decode_started = Instant::now();
        let mut tokens = if speculate && pending.is_empty() {
            speculator.decode(model, cond, cache)
        } else {
            step.first(model, cond, cache, pending)
        };
        let mut skip = pending.len();
        let (mut capture_s, mut captured) = (0.0, false);
        let fresh = !(if speculate { append.is_captured() } else { step.is_captured() });
        let mut empty_concepts = 0;
        let finish = loop {
            if run.cancel.load(Ordering::Relaxed) {
                break Finish::Stop;
            }
            let picked = read_ids(&tokens);
            let before = run.emitted;
            let concept = match self.emit_concept(&picked, skip, k, run) {
                Ok(concept) => concept,
                Err(finish) => break finish,
            };
            skip = 0;
            empty_concepts = if run.emitted == before { empty_concepts + 1 } else { 0 };
            if empty_concepts >= MAX_EMPTY_CONCEPTS {
                break Finish::Stop;
            }
            if history.len() + k > self.capacity {
                break Finish::Length;
            }
            // Fed back as decoded unless the concept ended early (then padded).
            let unchanged = picked.iter().zip(&concept).all(|(&p, &c)| p as i32 == c);
            let input = if unchanged { tokens } else { self.int_tensor(&concept) };
            // The first step that can be graphed captures its graph (once the cross-attention
            // ring is full): timed apart from decoding.
            let failed = step.failure().is_some() || append.failure().is_some();
            if !captured && !failed {
                let capture_started = Instant::now();
                captured = if speculate {
                    append.prepare(model, &input, cache)
                } else {
                    step.prepare(model, &input, cache)
                };
                if captured && fresh {
                    self.sync()?;
                    capture_s = capture_started.elapsed().as_secs_f64();
                }
            }
            tokens = if speculate {
                let cond = append.append(model, input, cache);
                speculator.decode(model, cond, cache)
            } else {
                step.step(model, input, cache)
            };
            history.extend_from_slice(&concept);
        };
        let path = match (speculate, sampled) {
            (true, _) => DecodePath::Speculative,
            (false, true) => DecodePath::GraphedSampled,
            (false, false) => DecodePath::GraphedGreedy,
        };
        Ok(GenStats {
            prompt_tokens: 0,
            completion_tokens: run.emitted,
            finish,
            prompt_s: 0.0,
            decode_s: (decode_started.elapsed().as_secs_f64() - capture_s).max(0.0),
            decode_tokens: run.emitted,
            cached_tokens: 0,
            capture_s,
            path,
            queue_s: 0.0,
            mean_batch: 1.0,
            forked: false,
        })
    }
}
