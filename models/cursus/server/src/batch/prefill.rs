use super::*;

impl Batcher {
    // ------------------------------------------------------------------ prefill and forks

    /// One prefill chunk of every prefilling slot, round robin from the next one, up to
    /// [`PREFILL_BUDGET`] tokens in all: chunks of different lengths (each up to the chunk size
    /// and to what its prompt has left) packed into one varlen forward.
    pub(super) fn prefill_step(&mut self) -> Result<(), EngineError> {
        let n = self.slots.len();
        let prefilling = |s: &Slot| s.active.as_ref().is_some_and(|a| a.phase == Phase::Prefill);
        let k = match &self.model {
            Model::Tok(_) | Model::Hybrid(_) => 1,
            Model::Ncm(m) => m.concept_size(),
        };
        // The NCM's and the hybrid's encoders take at most ENCODER_CHUNK tokens per segment
        // (their sliding windows attend over the window plus the whole piece).
        let chunk = match &self.model {
            Model::Tok(_) => self.core.chunk,
            _ => self.core.chunk.min(cursus_model::legacy::ncm::ENCODER_CHUNK),
        };
        // The NCM's chunks are whole concepts (its streams are too).
        let chunk = (chunk - chunk % k).max(k);
        let mut rows = Vec::new();
        let mut lens = Vec::new();
        let mut budget = PREFILL_BUDGET.max(chunk);
        let mut last = None;
        for d in 0..n {
            let i = (self.next_prefill + d) % n;
            if !prefilling(&self.slots[i]) {
                continue;
            }
            let a = self.slots[i].active.as_ref().expect("prefilling");
            let end =
                if a.prefilled < a.stable_boundary { a.stable_boundary } else { a.stream.len() };
            let left = end - a.prefilled;
            let len = chunk.min(left).min(budget - budget % k);
            if len == 0 {
                break;
            }
            rows.push(i);
            lens.push(len);
            last = Some(i);
            budget -= len;
        }
        let Some(last) = last else { return Ok(()) };
        self.next_prefill = (last + 1) % n;
        let device = self.device().clone();
        if rows.len() == 1 {
            self.prefill_single(rows[0], lens[0], &device);
        } else {
            self.prefill_packed(&rows, &lens, &device);
        }
        for &i in &rows {
            let active = self.slots[i].active.as_ref().expect("prefilling");
            if active.prefilled >= active.stream.len() {
                self.slots[i].active.as_mut().expect("prefilling").phase = Phase::Decode;
                self.prompt_done(i)?;
                self.fork_from(i)?;
            }
        }
        Ok(())
    }

    /// The next `len` prompt tokens of slot `i` alone; the output once the prompt is in.
    fn prefill_single(&mut self, i: usize, len: usize, device: &Device) {
        let slot = &mut self.slots[i];
        let active = slot.active.as_mut().expect("prefilling");
        let start = active.prefilled;
        let piece = &active.stream[start..start + len];
        let t = Tensor::from_data(TensorData::new(piece.to_vec(), [1, len]), device);
        let out = match (&self.model, &mut slot.caches) {
            (Model::Tok(m), Caches::Tok(c)) => m.prefill(t, c, len),
            (Model::Ncm(m), Caches::Ncm(c)) => Some(m.prefill(t, c, len)),
            (Model::Hybrid(m), Caches::Hybrid(c)) => {
                c.prefill(m, piece);
                None
            }
            _ => unreachable!("slots hold caches of the model"),
        };
        Self::prefill_progress(slot, len, out);
    }

    /// The next `lens[r]` prompt tokens of each slot `rows[r]`, packed into one varlen forward.
    fn prefill_packed(&mut self, rows: &[usize], lens: &[usize], device: &Device) {
        let total: usize = lens.iter().sum();
        let mut ids = Vec::with_capacity(total);
        for (&i, &len) in rows.iter().zip(lens) {
            let a = self.slots[i].active.as_ref().expect("prefilling");
            ids.extend_from_slice(&a.stream[a.prefilled..a.prefilled + len]);
        }
        // The slots of `rows` in that order: their caches and requests.
        let mut picked: Vec<Option<&mut Slot>> = self.slots.iter_mut().map(Some).collect();
        let mut slots: Vec<&mut Slot> =
            rows.iter().map(|&i| picked[i].take().expect("one row per slot")).collect();
        let out = match &self.model {
            Model::Tok(m) => {
                let t = Tensor::from_data(TensorData::new(ids, [1, total]), device);
                let mut caches: Vec<&mut [LayerCache]> = slots
                    .iter_mut()
                    .map(|s| match &mut s.caches {
                        Caches::Tok(c) => c.as_mut_slice(),
                        _ => unreachable!("slots hold caches of the model"),
                    })
                    .collect();
                Some(m.prefill_packed(t, lens, &mut caches))
            }
            Model::Ncm(m) => {
                let t = Tensor::from_data(TensorData::new(ids, [1, total]), device);
                let mut caches: Vec<&mut NcmCache> = slots
                    .iter_mut()
                    .map(|s| match &mut s.caches {
                        Caches::Ncm(c) => c,
                        _ => unreachable!("slots hold caches of the model"),
                    })
                    .collect();
                Some(m.append_packed(t, lens, &mut caches))
            }
            Model::Hybrid(m) => {
                let mut at = 0;
                let pieces: Vec<&[i32]> = lens
                    .iter()
                    .map(|&len| {
                        let piece = &ids[at..at + len];
                        at += len;
                        piece
                    })
                    .collect();
                let mut sessions: Vec<&mut HybridSession> = slots
                    .iter_mut()
                    .map(|s| match &mut s.caches {
                        Caches::Hybrid(c) => &mut c.session,
                        _ => unreachable!("slots hold caches of the model"),
                    })
                    .collect();
                HybridSession::prefill_packed(m, &mut sessions, &pieces);
                None
            }
        };
        for (r, (slot, &len)) in slots.into_iter().zip(lens).enumerate() {
            Self::prefill_progress(slot, len, out.as_ref().map(|o| o.clone().narrow(0, r, 1)));
        }
    }

    fn prefill_progress(slot: &mut Slot, len: usize, out: Option<Tensor<3>>) {
        let active = slot.active.as_mut().expect("prefilling");
        active.prefilled += len;
        if active.prefilled == active.stable_boundary && active.prefilled < active.stream.len() {
            let Caches::Ncm(cache) = &slot.caches else { unreachable!("concept boundary") };
            active.stable_kept = Some(SlotKept::Ncm(Kept {
                tokens: active.stream[..active.prefilled].to_vec(),
                snapshot: cache.snapshot(),
                out: out.clone(),
            }));
        }
        if active.prefilled >= active.stream.len() {
            active.out = out;
        }
    }

    /// The prompt of slot `i` is in: keep its state (prefix reuse) and start the clock.
    pub(super) fn prompt_done(&mut self, i: usize) -> Result<(), EngineError> {
        self.core.sync()?;
        let reuse = self.core.prefix_reuse;
        let slot = &mut self.slots[i];
        let active = slot.active.as_mut().expect("active");
        active.prompt_s = active.started.elapsed().as_secs_f64();
        active.decode_started = Some(Instant::now());
        if reuse {
            let out = active.out.clone();
            let tokens = active.stream.clone();
            active.prompt_kept = Some(match &slot.caches {
                Caches::Tok(c) => SlotKept::Tok(Kept {
                    tokens,
                    snapshot: c.iter().map(LayerCache::snapshot).collect(),
                    out,
                }),
                Caches::Ncm(c) => SlotKept::Ncm(Kept { tokens, snapshot: c.snapshot(), out }),
                Caches::Hybrid(c) => SlotKept::Hybrid(Box::new(c.snapshot())),
            });
        }
        Ok(())
    }

    /// Forks every queued request whose prompt slot `leader` just prefilled onto free slots:
    /// copies of the leader's caches, decoding from the same output.
    fn fork_from(&mut self, leader: usize) -> Result<(), EngineError> {
        let interactive_waiting = self.queue.iter().any(|w| !w.job.request.background);
        let (stream, pending, out) = {
            let a = self.slots[leader].active.as_ref().expect("the leader");
            (a.stream.clone(), a.pending.clone(), a.out.clone())
        };
        let mut rest = VecDeque::new();
        while let Some(w) = self.queue.pop_front() {
            if interactive_waiting && w.job.request.background {
                rest.push_back(w);
                continue;
            }
            let (s, p, _) = self.stream_of(&w.job.request.prompt);
            let free = (0..self.slots.len())
                .filter(|&j| j != leader && self.slots[j].active.is_none())
                .min_by_key(|&j| self.slots[j].last_used);
            match free {
                Some(j) if s == stream && p == pending => {
                    // Its kept prefixes describe the old contents, which the copy replaces.
                    self.slots[j].kept.clear();
                    self.start(j, w)?;
                    let (a, b) = if j < leader {
                        let (lo, hi) = self.slots.split_at_mut(leader);
                        (&hi[0], &mut lo[j])
                    } else {
                        let (lo, hi) = self.slots.split_at_mut(j);
                        (&lo[leader], &mut hi[0])
                    };
                    match (&a.caches, &mut b.caches) {
                        (Caches::Tok(src), Caches::Tok(dst)) => {
                            dst.iter_mut().zip(src).for_each(|(d, s)| d.copy_from(s));
                        }
                        (Caches::Ncm(src), Caches::Ncm(dst)) => dst.copy_from(src),
                        (Caches::Hybrid(src), Caches::Hybrid(dst)) => dst.copy_from(src),
                        _ => unreachable!("slots hold caches of one model"),
                    }
                    let active = self.slots[j].active.as_mut().expect("just started");
                    active.prefilled = active.stream.len();
                    active.cached = active.stream.len().saturating_sub(active.pad);
                    active.out = out.clone();
                    active.phase = Phase::Decode;
                    active.forked = true;
                    self.prompt_done(j)?;
                    self.report.lock().unwrap_or_else(|p| p.into_inner()).forks += 1;
                }
                _ => rest.push_back(w),
            }
        }
        self.queue = rest;
        Ok(())
    }
}
