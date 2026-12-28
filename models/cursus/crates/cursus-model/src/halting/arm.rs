use std::sync::Arc;

use crate::looped::{LoopError, LoopLm, LoopState, MiddleWeights, Schedule, TokenTrace};

use super::policy::ProbeFeatures;
use super::{AdaptivePolicy, Decision, HaltingError, HaltingState, PredictedGains, TokenWork};

/// Execution mode, fixed for all states created by an arm.
#[derive(Clone, Debug)]
pub enum HaltingMode {
    /// Run the decoder's original full-depth schedule.
    Disabled,
    /// Read out and execute at the same fixed middle depth.
    Fixed(usize),
    /// Optionally stop at the probe depth using a frozen causal scorer.
    Adaptive(AdaptivePolicy),
}

/// Which path produced a committed token.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Route {
    /// The original full-depth schedule.
    Disabled,
    /// The configured fixed-depth schedule.
    Fixed,
    /// An adaptive decision, including bypass and fallback.
    Adaptive(Decision),
}

/// Output from a committed position, including its actual costs.
#[derive(Debug)]
pub struct HaltTrace {
    /// Original decoder trace and selected schedule.
    pub token: TokenTrace,
    /// Control path, including why a fixed fallback was used.
    pub route: Route,
    /// Valid projections computed at the probe, when one was needed and scoring succeeded.
    pub predictions: Option<PredictedGains>,
    /// Work and cache payload observed on this branch.
    pub work: TokenWork,
}

/// Immutable decoder borrowing fixed weights. Separate states admit separate requests.
pub struct HaltingArm<'a> {
    model: &'a LoopLm,
    mode: HaltingMode,
    fixed_probe: Option<AdaptivePolicy>,
    owner: Arc<()>,
}

impl<'a> HaltingArm<'a> {
    pub(super) fn model(&self) -> &LoopLm {
        self.model
    }

    /// Binds a frozen mode to a model.
    ///
    /// Adaptive execution requires shared middle weights and
    /// `1 <= probe <= fallback <= continuation <= model depth`.
    /// Untied fixed execution requires the original full depth. Invalid policies return an error.
    pub fn new(model: &'a LoopLm, mode: HaltingMode) -> Result<Self, HaltingError> {
        let config = model.config();
        let max = config.middle_passes;
        let shared = config.middle_weights == MiddleWeights::Shared;
        match &mode {
            HaltingMode::Disabled => {}
            HaltingMode::Fixed(depth) => {
                if *depth == 0 || *depth > max || (!shared && *depth != max) {
                    return Err(HaltingError::DepthBounds);
                }
            }
            HaltingMode::Adaptive(policy) => {
                Self::validate_policy(config, policy)?;
            }
        }
        Ok(Self { model, mode, fixed_probe: None, owner: Arc::new(()) })
    }

    /// Executes exactly one frozen causal score at each prescribed fixed-depth exit.
    /// The discarded prediction never changes the executed or readout depth.
    pub fn new_fixed_probe(
        model: &'a LoopLm,
        depth: usize,
        policy: AdaptivePolicy,
    ) -> Result<Self, HaltingError> {
        if depth != policy.bounds.probe || depth >= policy.bounds.continuation {
            return Err(HaltingError::DepthBounds);
        }
        Self::validate_policy(model.config(), &policy)?;
        Ok(Self {
            model,
            mode: HaltingMode::Fixed(depth),
            fixed_probe: Some(policy),
            owner: Arc::new(()),
        })
    }

    fn validate_policy(
        config: &crate::looped::LoopConfig,
        policy: &AdaptivePolicy,
    ) -> Result<(), HaltingError> {
        if config.middle_weights != MiddleWeights::Shared
            || policy.bounds.continuation > config.middle_passes
        {
            return Err(HaltingError::DepthBounds);
        }
        policy.rule.incremental_price(policy.bounds)?;
        policy.scorer.validate(config.width)
    }

    /// Starts an independent request capped at `max_positions` tokens.
    ///
    /// Returns a decoder bounds error for zero or excessive capacity.
    pub fn new_state(
        &self,
        request: u64,
        max_positions: usize,
    ) -> Result<HaltingState, HaltingError> {
        Ok(HaltingState {
            owner: Arc::clone(&self.owner),
            cache: self.model.new_segment_state(request, 0, max_positions)?,
            limit: max_positions,
        })
    }

    /// Starts an independent segment with checked reads of its retained rows.
    pub fn new_segment_state(
        &self,
        request: u64,
        segment: usize,
        max_positions: usize,
    ) -> Result<HaltingState, HaltingError> {
        Ok(HaltingState {
            owner: Arc::clone(&self.owner),
            cache: self.model.new_segment_state(request, segment, max_positions)?,
            limit: max_positions,
        })
    }

    /// Commits one token and returns its original decoder trace and its halting record.
    ///
    /// A rejected input or foreign state leaves the request intact.
    pub fn step(&self, state: &mut HaltingState, token: usize) -> Result<HaltTrace, HaltingError> {
        self.check_inputs(state, &[token])?;
        self.step_admitted(state, token)
    }

    /// Commits a token-ordered chunk. An invalid chunk leaves the entire request intact.
    ///
    /// This is also the mixed-depth training replay. The discrete decision has no gradient.
    /// Activations and K/V on the selected Burn path retain their tensor gradients.
    pub fn prefill(
        &self,
        state: &mut HaltingState,
        tokens: &[usize],
    ) -> Result<Vec<HaltTrace>, HaltingError> {
        self.check_inputs(state, tokens)?;
        let (next, traces) = self.replay(state, tokens)?;
        *state = next;
        Ok(traces)
    }

    /// Replays a ragged batch as independent serial lanes, atomically across the batch.
    ///
    /// Each slice belongs to the corresponding request. Empty slices perform no token work.
    /// Returns an error for a lane count mismatch, foreign state, invalid ID or exceeded limit.
    pub fn prefill_batch(
        &self,
        states: &mut [HaltingState],
        lanes: &[&[usize]],
    ) -> Result<Vec<Vec<HaltTrace>>, HaltingError> {
        if states.len() != lanes.len() {
            return Err(HaltingError::LaneCount);
        }
        let paired = states.iter().zip(lanes);
        for (state, tokens) in paired.clone() {
            self.check_inputs(state, tokens)?;
        }
        let staged = paired
            .map(|(state, tokens)| self.replay(state, tokens))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(states
            .iter_mut()
            .zip(staged)
            .map(|(state, (next, traces))| {
                *state = next;
                traces
            })
            .collect())
    }

    fn check_inputs(&self, state: &HaltingState, tokens: &[usize]) -> Result<(), LoopError> {
        if !Arc::ptr_eq(&state.owner, &self.owner) {
            return Err(LoopError::ForeignState);
        }
        if tokens.len() > state.limit - state.position() {
            return Err(LoopError::Bounds);
        }
        if let Some(&id) = tokens.iter().find(|&&id| id >= self.model.config().vocab) {
            return Err(LoopError::Token(id));
        }
        Ok(())
    }

    fn replay(
        &self,
        state: &HaltingState,
        tokens: &[usize],
    ) -> Result<(HaltingState, Vec<HaltTrace>), HaltingError> {
        let mut branch = state.fork();
        let traces = tokens
            .iter()
            .map(|&id| self.step_admitted(&mut branch, id))
            .collect::<Result<_, _>>()?;
        Ok((branch, traces))
    }

    fn step_admitted(
        &self,
        state: &mut HaltingState,
        token: usize,
    ) -> Result<HaltTrace, HaltingError> {
        let max = self.model.config().middle_passes;
        let (trace, route, predictions, scored_width) = match &self.mode {
            HaltingMode::Disabled => {
                let trace = self.fixed(&mut state.cache, token, max)?;
                (trace, Route::Disabled, None, 0)
            }
            HaltingMode::Fixed(depth) => {
                if let Some(policy) = &self.fixed_probe {
                    let staged = self.model.stage(&state.cache, token, *depth)?;
                    let (predictions, width) = Self::score(&staged, policy);
                    let (cache, trace) = self.model.finish(staged, *depth)?;
                    state.cache = cache;
                    (trace, Route::Fixed, predictions, width)
                } else {
                    let trace = self.fixed(&mut state.cache, token, *depth)?;
                    (trace, Route::Fixed, None, 0)
                }
            }
            HaltingMode::Adaptive(policy) if policy.bounds.probe == policy.bounds.continuation => {
                let trace = self.fixed(&mut state.cache, token, policy.bounds.continuation)?;
                (trace, Route::Adaptive(Decision::AtLimit), None, 0)
            }
            HaltingMode::Adaptive(policy) => {
                let (trace, decision, predictions, width) =
                    self.probe(&mut state.cache, token, policy)?;
                (trace, Route::Adaptive(decision), predictions, width)
            }
        };
        let probed = self.fixed_probe.is_some()
            || matches!(
                route,
                Route::Adaptive(Decision::Stop | Decision::Continue | Decision::Fallback)
            );
        let work =
            TokenWork::observe(&trace, state.cache.tokens().iter(), max, probed, scored_width);
        Ok(HaltTrace { token: trace, route, predictions, work })
    }

    fn fixed(
        &self,
        cache: &mut LoopState,
        token: usize,
        depth: usize,
    ) -> Result<TokenTrace, LoopError> {
        self.model.step(cache, token, Schedule { readout: depth, executed: depth })
    }

    fn score(
        staged: &crate::looped::DepthFork,
        policy: &AdaptivePolicy,
    ) -> (Option<PredictedGains>, usize) {
        let features = ProbeFeatures::read(staged);
        let predictions = features.as_ref().and_then(|features| policy.scorer.score(features));
        (predictions, features.as_ref().map_or(0, ProbeFeatures::width))
    }

    fn probe(
        &self,
        cache: &mut LoopState,
        token: usize,
        policy: &AdaptivePolicy,
    ) -> Result<(TokenTrace, Decision, Option<PredictedGains>, usize), HaltingError> {
        let bounds = policy.bounds;
        let staged = self.model.stage(cache, token, bounds.probe)?;
        let (predictions, scored_width) = Self::score(&staged, policy);
        let decision = policy.rule.decide(bounds, predictions)?;
        let depth = match decision {
            Decision::Stop => bounds.probe,
            Decision::Continue | Decision::AtLimit => bounds.continuation,
            Decision::Fallback => bounds.fallback,
        };
        let branch =
            if depth == bounds.probe { staged } else { self.model.advance(&staged, depth)? };
        let (committed, trace) = self.model.finish(branch, depth)?;
        *cache = committed;
        Ok((trace, decision, predictions, scored_width))
    }
}
