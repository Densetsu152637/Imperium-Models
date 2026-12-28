use std::sync::Arc;

use burn::tensor::Tensor;

use crate::halting::Route;
use crate::looped::Schedule;

use super::walk::{Frame, Walk};
use super::{
    Batch, Control, DecoderState, Error, Request, Sampling, StepWork, Target, Verify, VerifyWork,
};

/// Opaque identity of a live slot revision, invalidated by publish or reset.
#[derive(Clone, Debug)]
pub struct Revision(Arc<()>);

/// Opaque identity of a transaction, which pins no model state.
#[derive(Clone, Debug)]
pub struct Branch(Arc<()>);

struct Candidate {
    handle: Branch,
    frame: Frame,
    batches: Vec<Batch>,
    used_child: bool,
}

impl Candidate {
    fn new(frame: &Frame) -> Self {
        Self {
            handle: Branch(Arc::new(())),
            frame: frame.fork(),
            batches: Vec::new(),
            used_child: false,
        }
    }

    fn matches(&self, handle: &Branch) -> bool {
        Arc::ptr_eq(&self.handle.0, &handle.0)
    }
}

#[derive(Clone, Copy)]
enum Level {
    Parent,
    Child,
}

/// Read-only state and native readout for a live or isolated target prefix.
pub struct Prefix<'a> {
    /// Complete decoder arm state.
    pub state: &'a DecoderState,
    /// Raw target logits in vocabulary order.
    pub logits: &'a [f32],
    /// Normalized readout before the tied head.
    pub hidden: &'a Tensor<3>,
    /// The depth schedule used for the last consumed token.
    pub schedule: Schedule,
    /// The last adaptive or fixed stopping route, for halting arms.
    pub halting: Option<Route>,
    /// Legal set for the next absolute position.
    pub legal: &'a [bool],
    /// EOS or boundary if this prefix cannot emit further IDs.
    pub terminal: Option<super::End>,
}

/// One authoritative decoder frame and space for one parent and one child candidate.
///
/// Only this slot can publish its staged state and IDs. Candidates fork immutable cache
/// rows, retain bounded state, and do no history replay on reject or cancel.
pub struct Slot<'a> {
    target: Target<'a>,
    request: Request,
    control: Control,
    live: Frame,
    revision: Revision,
    parent: Option<Candidate>,
    child: Option<Candidate>,
}

impl<'a> Slot<'a> {
    /// Primes the real serial target on a nonempty prompt and captures its next-token row.
    ///
    /// Pass an explicit control even when all vocabulary IDs are legal.
    pub fn new(
        target: Target<'a>,
        request: Request,
        control: Option<Control>,
        prompt: &[usize],
    ) -> Result<Self, Error> {
        Self::initialize(target, request, control, prompt, None)
    }

    /// Primes the same target as [Self::new] and charges every attempted prompt step.
    ///
    /// The caller keeps the ledger even if initialization fails partway through prefill.
    pub fn new_metered(
        target: Target<'a>,
        request: Request,
        control: Option<Control>,
        prompt: &[usize],
        work: &mut StepWork,
    ) -> Result<Self, Error> {
        Self::initialize(target, request, control, prompt, Some(work))
    }

    fn initialize(
        target: Target<'a>,
        request: Request,
        control: Option<Control>,
        prompt: &[usize],
        work: Option<&mut StepWork>,
    ) -> Result<Self, Error> {
        let control = control.ok_or(Error::MissingControl)?;
        let live = Frame::prime(&target, request, &control, prompt, work)?;
        Ok(Self {
            target,
            request,
            control,
            live,
            revision: Revision(Arc::new(())),
            parent: None,
            child: None,
        })
    }

    /// Identity of the committed revision.
    pub fn revision(&self) -> Revision {
        self.revision.clone()
    }

    /// Request label, including for arms that do not expose it on their cache.
    pub fn request(&self) -> u64 {
        self.request.id
    }

    /// The actual committed state. Borrowing it does not pin it through slot updates.
    pub fn state(&self) -> &DecoderState {
        &self.live.state
    }

    /// The committed raw target logits for the next position.
    pub fn next_logits(&self) -> &[f32] {
        &self.live.row
    }

    /// Current draw policy and committed random counter.
    pub fn sampling(&self) -> Sampling {
        self.live.sampling
    }

    /// Borrows the native readout and control for the committed prefix.
    pub fn prefix(&self) -> Prefix<'_> {
        self.view(&self.live)
    }

    pub(crate) fn proposal_masks(
        &self,
        budget: usize,
    ) -> (impl ExactSizeIterator<Item = &[bool]> + '_, Option<usize>) {
        let start = self.live.state.position();
        let stop = if self.prefix().terminal.is_some() {
            start
        } else {
            start
                .saturating_add(budget.min(self.request.draft_limit))
                .min(self.control.boundary.unwrap_or(self.request.max_positions))
        };
        ((start..stop).map(|position| self.control.legal_at(position)), self.control.eos)
    }

    /// Borrows the native readout and control for an unpublished branch.
    pub fn pending(&self, handle: &Branch) -> Result<Prefix<'_>, Error> {
        let branch = match self.level(handle)? {
            Level::Parent => self.parent.as_ref(),
            Level::Child => self.child.as_ref(),
        };
        let frame = &branch.ok_or(Error::Stale)?.frame;
        Ok(self.view(frame))
    }

    fn view<'b>(&'b self, frame: &'b Frame) -> Prefix<'b> {
        Prefix {
            state: &frame.state,
            logits: &frame.row,
            hidden: &frame.hidden,
            schedule: frame.schedule,
            halting: frame.halting,
            legal: self.control.legal_at(frame.state.position()),
            terminal: frame.terminal(self.request, &self.control),
        }
    }

    /// Captures the current prefix and its complete decoder and sampler state.
    pub fn begin(&mut self, revision: &Revision) -> Result<Branch, Error> {
        self.check_revision(revision)?;
        if self.parent.is_some() {
            return Err(Error::Occupied);
        }
        let candidate = Candidate::new(&self.live);
        let handle = candidate.handle.clone();
        self.parent = Some(candidate);
        Ok(handle)
    }

    /// Isolates one further candidate on a verified parent, before either is published.
    pub fn begin_child(&mut self, parent: &Branch) -> Result<Branch, Error> {
        let parent = self
            .parent
            .as_mut()
            .filter(|candidate| candidate.matches(parent))
            .ok_or(Error::Stale)?;
        if parent.batches.is_empty() {
            return Err(Error::Phase);
        }
        if parent.used_child {
            return Err(Error::Occupied);
        }
        let child = Candidate::new(&parent.frame);
        let handle = child.handle.clone();
        parent.used_child = true;
        self.child = Some(child);
        Ok(handle)
    }

    /// Checks the proposal against the actual serial target. Proposals after the first
    /// rejection or boundary are ignored. An error from target execution drops this branch.
    ///
    /// In sampled mode, only one serial target draw is staged when the budget permits.
    pub fn verify(
        &mut self,
        handle: &Branch,
        proposals: &[usize],
        options: Verify,
    ) -> Result<Batch, Error> {
        self.stage(handle, Some(proposals), options, None)
    }

    /// Like [Self::verify], with work retained by the caller on error or cancellation.
    pub fn verify_metered(
        &mut self,
        handle: &Branch,
        proposals: &[usize],
        options: Verify,
        work: &mut VerifyWork,
    ) -> Result<Batch, Error> {
        self.stage(handle, Some(proposals), options, Some(work))
    }

    /// Stages at most one token using the configured serial target decision and control.
    pub fn serial(&mut self, handle: &Branch, budget: usize) -> Result<Batch, Error> {
        self.stage(handle, None, Verify { budget, bonus: false }, None)
    }

    /// Like [Self::serial], with work retained by the caller on error or cancellation.
    pub fn serial_metered(
        &mut self,
        handle: &Branch,
        budget: usize,
        work: &mut VerifyWork,
    ) -> Result<Batch, Error> {
        self.stage(handle, None, Verify { budget, bonus: false }, Some(work))
    }

    fn stage(
        &mut self,
        handle: &Branch,
        proposals: Option<&[usize]>,
        options: Verify,
        work: Option<&mut VerifyWork>,
    ) -> Result<Batch, Error> {
        let level = self.level(handle)?;
        let branch = match level {
            Level::Parent => &mut self.parent,
            Level::Child => &mut self.child,
        };
        if branch.as_ref().is_some_and(|candidate| !candidate.batches.is_empty()) {
            return Err(Error::Phase);
        }
        let mut candidate = branch.take().ok_or(Error::Stale)?;
        let mut walk =
            Walk { target: &self.target, control: &self.control, request: self.request, work };
        let batch = walk.run(&mut candidate.frame, proposals, options)?;
        candidate.batches.push(batch.clone());
        *branch = Some(candidate);
        Ok(batch)
    }

    /// Installs the child into its still-staged parent. Both old handles are retired.
    /// This does not publish any tokens or advance the live revision.
    pub fn commit_child(&mut self, handle: &Branch) -> Result<Branch, Error> {
        if !matches!(self.level(handle)?, Level::Child) {
            return Err(Error::Phase);
        }
        check_ready(self.child.as_ref())?;
        let parent = self.parent.as_mut().ok_or(Error::Stale)?;
        let child = self.child.take().ok_or(Error::Stale)?;
        parent.frame = child.frame;
        parent.batches.extend(child.batches);
        parent.handle = Branch(Arc::new(()));
        Ok(parent.handle.clone())
    }

    /// Publishes a verified parent and its batches. An unmerged child is discarded.
    pub fn commit(&mut self, handle: &Branch) -> Result<Vec<Batch>, Error> {
        if !matches!(self.level(handle)?, Level::Parent) {
            return Err(Error::Phase);
        }
        check_ready(self.parent.as_ref())?;
        let parent = self.parent.take().ok_or(Error::Stale)?;
        self.child = None;
        self.live = parent.frame;
        self.revision = Revision(Arc::new(()));
        Ok(parent.batches)
    }

    /// Cancels an unpublished branch without replay or RNG consumption. Cancelling the
    /// parent also cancels any unmerged child.
    pub fn cancel(&mut self, handle: &Branch) -> Result<(), Error> {
        if matches!(self.level(handle)?, Level::Parent) {
            self.parent = None;
        }
        self.child = None;
        Ok(())
    }

    /// Starts a fresh request, including when its external label is reused. Pending
    /// branches are discarded before priming, so reset cannot pin a fourth frame.
    /// A failed prime preserves the live frame and revision.
    pub fn reset(
        &mut self,
        revision: &Revision,
        request: Request,
        control: Option<Control>,
        prompt: &[usize],
    ) -> Result<Revision, Error> {
        self.check_revision(revision)?;
        let control = control.ok_or(Error::MissingControl)?;
        self.parent = None;
        self.child = None;
        let live = Frame::prime(&self.target, request, &control, prompt, None)?;
        self.live = live;
        self.request = request;
        self.control = control;
        self.revision = Revision(Arc::new(()));
        Ok(self.revision())
    }

    fn check_revision(&self, revision: &Revision) -> Result<(), Error> {
        if Arc::ptr_eq(&revision.0, &self.revision.0) { Ok(()) } else { Err(Error::Stale) }
    }

    fn level(&self, handle: &Branch) -> Result<Level, Error> {
        if self.parent.as_ref().is_some_and(|candidate| candidate.matches(handle)) {
            Ok(Level::Parent)
        } else if self.child.as_ref().is_some_and(|candidate| candidate.matches(handle)) {
            Ok(Level::Child)
        } else {
            Err(Error::Stale)
        }
    }
}

fn check_ready(candidate: Option<&Candidate>) -> Result<(), Error> {
    match candidate {
        Some(candidate) if !candidate.batches.is_empty() => Ok(()),
        Some(_) => Err(Error::Phase),
        None => Err(Error::Stale),
    }
}
