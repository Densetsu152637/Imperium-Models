use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use burn::tensor::Tensor;
use serde::Serialize;

use crate::halting::Route;
use crate::looped::Schedule;

use super::decoder::read_logits;
use super::{DecoderState, Error, ScoreKind, Scores, Target};

/// Maximum proposal rows examined in one branch.
pub const MAX_DRAFT: usize = 64;

/// Request-local resettable CPU random stream. Each published sample advances it once.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct RandomStream {
    /// Request seed, independent of slot order.
    pub seed: u64,
    /// Draw index, wrapping at the same u32 boundary as the device sampler.
    pub counter: u32,
}

impl RandomStream {
    fn next(&mut self) -> f64 {
        // SplitMix64 mixing of a counter indexed by this request's seed. The high 53 bits
        // form a binary fraction in [0, 1); tensor handles and scheduler order are irrelevant.
        let mut bits =
            self.seed.wrapping_add(u64::from(self.counter).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        self.counter = self.counter.wrapping_add(1);
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((bits ^ (bits >> 31)) >> 11) as f64 / 9_007_199_254_740_992.0
    }
}

/// Request decision policy. Sampled decoding always uses the serial target.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum Sampling {
    /// No random draws.
    Greedy,
    /// Serial CPU categorical sampling on all legal IDs, at unit temperature.
    Serial(RandomStream),
}

impl Sampling {
    pub(super) fn choose(&mut self, scores: &Scores<'_>) -> Result<usize, Error> {
        match self {
            Self::Greedy => Ok(scores.greedy()),
            Self::Serial(stream) => scores.sample(stream.next()),
        }
    }
}

/// Bounds and initial draw policy of one request.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct Request {
    /// Request label attached to the target's committed state.
    pub id: u64,
    /// Maximum absolute cursor, including prompt tokens and consumed EOS.
    pub max_positions: usize,
    /// Maximum proposal length in a branch, between one and [MAX_DRAFT].
    pub draft_limit: usize,
    /// Decision and random stream policy.
    pub sampling: Sampling,
}

/// Frozen legal mask, optional consumed EOS, and optional absolute stopping boundary.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Control {
    legal: Box<[bool]>,
    masks: BTreeMap<usize, Box<[bool]>>,
    /// Stop after feeding this generated token into the target once.
    pub eos: Option<usize>,
    /// Stop before decoding at this absolute position, even with capacity left.
    pub boundary: Option<usize>,
}

impl Control {
    /// Creates a request-wide legal mask, optional EOS and optional absolute boundary.
    pub fn new(legal: Box<[bool]>, eos: Option<usize>, boundary: Option<usize>) -> Self {
        Self { legal, masks: BTreeMap::new(), eos, boundary }
    }

    /// Overrides the legal set at one absolute generation position.
    pub fn set_mask(&mut self, position: usize, legal: Box<[bool]>) -> Result<(), Error> {
        if legal.len() != self.legal.len() {
            return Err(Error::Bounds);
        }
        if !legal.contains(&true) {
            return Err(Error::NoLegalToken);
        }
        self.masks.insert(position, legal);
        Ok(())
    }

    fn validate(&self, prompt: usize, limit: usize, vocab: usize) -> Result<(), Error> {
        let boundary = self.boundary.unwrap_or(limit);
        if self.legal.len() != vocab
            || self.eos.is_some_and(|eos| eos >= vocab)
            || self.masks.keys().any(|position| !(prompt..boundary).contains(position))
        {
            return Err(Error::Bounds);
        }
        if !self.legal.contains(&true) {
            return Err(Error::NoLegalToken);
        }
        Ok(())
    }

    pub(super) fn legal_at(&self, position: usize) -> &[bool] {
        self.masks.get(&position).map_or(self.legal.as_ref(), AsRef::as_ref)
    }
}

/// Limits for a pending verification.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct Verify {
    /// Maximum number of output IDs, including correction or bonus.
    pub budget: usize,
    /// Allow an extra serial token after a nonempty, fully accepted proposal.
    pub bonus: bool,
}

/// Why the candidate stopped issuing target steps.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum End {
    /// EOS was consumed, or the base had already consumed EOS.
    Eos,
    /// Absolute request capacity or the control boundary was reached.
    Boundary,
    /// The emission budget prevented considering more proposal tokens.
    Budget,
    /// The target supplied the first corrective ID.
    Rejection,
    /// The proposal was exhausted. The optional bonus may have been emitted.
    Exhausted,
    /// A single serial decision completed, including the sampled fallback.
    Serial,
}

/// Candidate output. Only a successful slot publish makes these IDs authoritative.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Batch {
    /// Accepted prefix, then at most one corrective or bonus token, in target order.
    pub tokens: Vec<usize>,
    /// Number of initial IDs accepted from the draft.
    pub accepted: usize,
    /// A correction was emitted, possibly at EOS or the hard boundary.
    pub corrected: bool,
    /// A bonus was emitted, possibly at EOS or the hard boundary.
    pub bonus: bool,
    /// Condition that ended target work.
    pub end: End,
}

/// Executed target calls for one phase. Attempted calls that fail internally have
/// no completed work trace. Their count and elapsed call time are still charged.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct StepWork {
    /// Actual target step invocations, including a call returning an error.
    pub attempted: usize,
    /// Target step invocations that returned a work trace.
    pub completed: usize,
    /// Invoked calls with incomplete internal work and no returned trace.
    pub unknown_calls: usize,
    /// Completed block applications, including provisional feedback work.
    pub block_tokens: usize,
    /// Completed target vocabulary readouts.
    pub readouts: usize,
    /// Adaptive halting gate evaluations.
    pub halting_gates: usize,
    /// Completed feedback compressions and expansions.
    pub feedback_projections: usize,
    /// Extra QKV projection rows executed by depth mixing.
    pub extra_qkv_rows: u128,
    /// Scalar operations blending the depth mix inputs.
    pub mix_blend_ops: u128,
    /// Scalar operations for the depth mix gate's mean.
    pub mix_gate_mean_ops: u128,
    /// Depth-mix gate nonlinearities.
    pub mix_gate_sigmoids: u128,
    /// Time inside target calls. Deferred device execution may finish outside this interval.
    pub elapsed: Duration,
}

impl StepWork {
    pub(super) fn record(&mut self, block_tokens: usize, readouts: usize) {
        self.completed += 1;
        self.block_tokens += block_tokens;
        self.readouts += readouts;
    }
}

/// Observed verification work, independent of which branch is published.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct VerifyWork {
    /// Proposals the verifier reached, including a token that returned an error.
    pub examined: usize,
    /// Invocations and completed work at the authoritative target.
    pub target: StepWork,
}

pub(super) struct Frame {
    pub(super) state: DecoderState,
    pub(super) row: Arc<[f32]>,
    pub(super) hidden: Tensor<3>,
    pub(super) schedule: Schedule,
    pub(super) halting: Option<Route>,
    pub(super) sampling: Sampling,
    eos: bool,
}

impl Frame {
    pub(super) fn prime(
        target: &Target<'_>,
        request: Request,
        control: &Control,
        prompt: &[usize],
        mut work: Option<&mut StepWork>,
    ) -> Result<Self, Error> {
        let (first, rest) = prompt.split_first().ok_or(Error::MissingControl)?;
        if !(1..=MAX_DRAFT).contains(&request.draft_limit)
            || prompt.len() > request.max_positions
            || control.boundary.is_some_and(|end| end < prompt.len() || end > request.max_positions)
        {
            return Err(Error::Bounds);
        }
        let mut state = target.new_state(request.id, request.max_positions)?;
        let mut trace = step(target, &mut state, *first, work.as_deref_mut())?;
        let [_, _, vocab] = trace.token.logits.dims();
        control.validate(prompt.len(), request.max_positions, vocab)?;
        for &token in rest {
            trace = step(target, &mut state, token, work.as_deref_mut())?;
        }
        Ok(Self {
            state,
            row: Arc::from(read_logits(trace.token.logits)?),
            hidden: trace.token.hidden,
            schedule: trace.token.schedule,
            halting: trace.halting,
            sampling: request.sampling,
            eos: false,
        })
    }

    pub(super) fn fork(&self) -> Self {
        Self {
            state: self.state.fork(),
            row: Arc::clone(&self.row),
            hidden: self.hidden.clone(),
            schedule: self.schedule,
            halting: self.halting,
            sampling: self.sampling,
            eos: self.eos,
        }
    }

    pub(super) fn terminal(&self, request: Request, control: &Control) -> Option<End> {
        if self.eos {
            return Some(End::Eos);
        }
        let stop = control.boundary.unwrap_or(request.max_positions);
        (self.state.position() >= stop).then_some(End::Boundary)
    }

    fn choose(&mut self, control: &Control) -> Result<usize, Error> {
        let scores =
            Scores::new(&self.row, ScoreKind::Logits, control.legal_at(self.state.position()))?;
        self.sampling.choose(&scores)
    }

    fn emit(
        &mut self,
        target: &Target<'_>,
        control: &Control,
        token: usize,
        work: Option<&mut StepWork>,
    ) -> Result<(), Error> {
        let trace = step(target, &mut self.state, token, work)?;
        self.row = Arc::from(read_logits(trace.token.logits)?);
        self.hidden = trace.token.hidden;
        self.schedule = trace.token.schedule;
        self.halting = trace.halting;
        self.eos = control.eos == Some(token);
        Ok(())
    }
}

fn step(
    target: &Target<'_>,
    state: &mut DecoderState,
    token: usize,
    work: Option<&mut StepWork>,
) -> Result<super::decoder::Readout, Error> {
    match work {
        Some(work) => target.step_metered(state, token, work),
        None => target.step(state, token),
    }
}

pub(super) struct Walk<'a, 'model> {
    pub(super) target: &'a Target<'model>,
    pub(super) control: &'a Control,
    pub(super) request: Request,
    pub(super) work: Option<&'a mut VerifyWork>,
}

impl Walk<'_, '_> {
    pub(super) fn run(
        &mut self,
        frame: &mut Frame,
        proposals: Option<&[usize]>,
        options: Verify,
    ) -> Result<Batch, Error> {
        if proposals.is_some_and(|draft| draft.len() > self.request.draft_limit) {
            return Err(Error::Bounds);
        }
        let mut batch = Batch {
            tokens: Vec::new(),
            accepted: 0,
            corrected: false,
            bonus: false,
            end: End::Exhausted,
        };
        if let Some(end) = frame.terminal(self.request, self.control) {
            batch.end = end;
        } else if options.budget == 0 {
            batch.end = End::Budget;
        } else if let (Some(draft), Sampling::Greedy) = (proposals, frame.sampling) {
            self.draft(frame, &mut batch, draft, options)?;
        } else {
            self.emit(frame, &mut batch, None)?;
            batch.end = frame.terminal(self.request, self.control).unwrap_or(End::Serial);
        }
        Ok(batch)
    }

    fn draft(
        &mut self,
        frame: &mut Frame,
        batch: &mut Batch,
        proposals: &[usize],
        options: Verify,
    ) -> Result<(), Error> {
        for &proposal in proposals.iter().take(options.budget) {
            if let Some(work) = self.work.as_deref_mut() {
                work.examined += 1;
            }
            if proposal >= frame.row.len() {
                return Err(Error::Token(proposal));
            }
            self.emit(frame, batch, Some(proposal))?;
            if let Some(end) = frame.terminal(self.request, self.control) {
                batch.end = end;
                return Ok(());
            }
            if batch.corrected {
                batch.end = End::Rejection;
                return Ok(());
            }
        }
        if batch.accepted < proposals.len() {
            batch.end = End::Budget;
        } else if options.bonus && !proposals.is_empty() && batch.tokens.len() < options.budget {
            self.emit(frame, batch, None)?;
            batch.bonus = true;
            if let Some(end) = frame.terminal(self.request, self.control) {
                batch.end = end;
            }
        }
        Ok(())
    }

    fn emit(
        &mut self,
        frame: &mut Frame,
        batch: &mut Batch,
        proposal: Option<usize>,
    ) -> Result<(), Error> {
        let token = frame.choose(self.control)?;
        let work = self.work.as_deref_mut().map(|work| &mut work.target);
        frame.emit(self.target, self.control, token, work)?;
        batch.tokens.push(token);
        if let Some(proposal) = proposal {
            if proposal == token {
                batch.accepted += 1;
            } else {
                batch.corrected = true;
            }
        }
        Ok(())
    }
}
