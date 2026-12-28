use std::sync::Arc;
use std::time::{Duration, Instant};

use super::admission::{check_manifest, supported_footprint};
use super::{
    AdmittedRoute, Approval, Input, Observation, Panel, PanelCase, Partition, Preprocess, Request,
    RouteKind, Slot, Stage, VisionError, digest,
};

/// The four predeclared paths in the matched comparison.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Arm {
    /// The native multimodal checkpoint with pixels.
    NativeImage,
    /// The same native reasoner and tokenizer with equivalent text observations.
    NativeText,
    /// Princeps with pixels projected through the local encoder and adapter.
    AdapterImage,
    /// The same adapted route's reasoner and tokenizer with equivalent text observations.
    AdapterText,
}

impl Arm {
    /// Every required arm in canonical order. A run may select any permutation.
    pub const ALL: [Self; 4] =
        [Self::NativeImage, Self::NativeText, Self::AdapterImage, Self::AdapterText];

    pub(super) fn has_image(self) -> bool {
        matches!(self, Self::NativeImage | Self::AdapterImage)
    }

    pub(super) fn route(self) -> RouteKind {
        match self {
            Self::NativeImage | Self::NativeText => RouteKind::Native,
            Self::AdapterImage | Self::AdapterText => RouteKind::Adapter,
        }
    }
}

/// An approved route declaration registered before any request or checkpoint load.
pub struct RegisteredRoute {
    identity: [u8; 32],
    kind: RouteKind,
    stage: Stage,
    preprocess: Preprocess,
    host_ceiling: usize,
    estimate: Option<usize>,
}

impl RegisteredRoute {
    /// Verifies an owner-pinned declaration and any supported footprint without artifact reads.
    pub fn open(bytes: &[u8], approval: &Approval) -> Result<Self, VisionError> {
        let manifest = check_manifest(bytes, approval)?;
        manifest.preprocess.shape()?;
        let estimate = supported_footprint(&manifest)?;
        if estimate.is_some_and(|bytes| bytes > approval.max_host_bytes) {
            return Err(VisionError::Bounds);
        }
        Ok(Self {
            identity: approval.manifest,
            kind: manifest.route,
            stage: manifest.stage,
            preprocess: manifest.preprocess,
            host_ceiling: approval.max_host_bytes,
            estimate,
        })
    }
}

/// Frozen capacity for one machine across all four arms.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PcLimits {
    /// Opaque independently assigned machine and metering configuration identity.
    pub machine: [u8; 32],
    /// Peak host capacity ceiling in bytes.
    pub host_bytes: u64,
    /// Peak accelerator capacity in bytes. Use zero for CPU-only runs.
    pub device_bytes: u64,
}

/// The reviewed comparison scope. Its receipts are valid for one registered panel and run.
pub struct Comparison {
    scope: Arc<()>,
    panel: [u8; 32],
    partition: Partition,
    native: RegisteredRoute,
    adapter: RegisteredRoute,
    limits: PcLimits,
}

impl Comparison {
    /// Freezes two distinct route identities, shared preprocessing and one single-PC budget.
    pub fn new(
        panel: &Panel,
        partition: Partition,
        native: RegisteredRoute,
        adapter: RegisteredRoute,
        limits: PcLimits,
    ) -> Result<Self, VisionError> {
        if native.kind != RouteKind::Native
            || adapter.kind != RouteKind::Adapter
            || native.identity == adapter.identity
            || native.stage != adapter.stage
            || native.preprocess != adapter.preprocess
            || native.host_ceiling as u64 != limits.host_bytes
            || adapter.host_ceiling as u64 != limits.host_bytes
            || limits.host_bytes == 0
            || panel.cases(partition).next().is_none()
        {
            return Err(VisionError::Denied("matched route registration or machine budget"));
        }
        Ok(Self {
            scope: Arc::new(()),
            panel: panel.identity(),
            partition,
            native,
            adapter,
            limits,
        })
    }

    /// The independently fixed machine and memory ceilings for every receipt.
    pub fn limits(&self) -> PcLimits {
        self.limits
    }

    /// Independently approved source stage for the comparison.
    pub fn stage(&self) -> Stage {
        self.native.stage
    }

    pub(super) fn frame(&self) -> [u32; 2] {
        [self.native.preprocess.width as u32, self.native.preprocess.height as u32]
    }

    pub(super) fn partition(&self) -> Partition {
        self.partition
    }

    pub(super) fn owns(&self, panel: &Panel, case: &PanelCase, cell: &MatchedReceipt) -> bool {
        Arc::ptr_eq(&self.scope, &cell.scope)
            && self.panel == panel.identity()
            && cell.case_id == case.id
            && case.partition == self.partition
            && cell.task == case.task_digest()
            && cell.served.is_none_or(|id| id == self.registrar(cell.arm).identity)
    }

    fn registrar(&self, arm: Arm) -> &RegisteredRoute {
        match arm.route() {
            RouteKind::Native => &self.native,
            RouteKind::Adapter => &self.adapter,
        }
    }

    fn check_route(
        &self,
        arm: Arm,
        route: Result<&AdmittedRoute, RouteFailure>,
    ) -> Result<(), VisionError> {
        let Ok(route) = route else { return Ok(()) };
        let registered = self.registrar(arm);
        if route.identity() != registered.identity
            || route.manifest().preprocess != registered.preprocess
            || route.manifest().route != registered.kind
        {
            return Err(VisionError::Denied("route differs from registered served identity"));
        }
        let admitted_bytes = route.estimated_host_bytes();
        if admitted_bytes > registered.host_ceiling
            || admitted_bytes as u64 > self.limits.host_bytes
        {
            return Err(VisionError::Bounds);
        }
        if registered.estimate != Some(admitted_bytes) {
            return Err(VisionError::Denied("admitted route footprint differs from registration"));
        }
        Ok(())
    }
}

/// Explicitly missing or failed cells retained in the attempted denominator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RouteFailure {
    /// An approved local component could not be opened, or its format has no eligible loader.
    Unavailable,
    /// The declared contract and actual input could not be used together.
    Incompatible,
    /// A grant, byte identity or isolation boundary failed.
    Denied,
    /// The local run or its enclosing admitted task timed out.
    TimedOut,
    /// A failure occurred while executing an admitted request.
    Execution,
}

impl From<&VisionError> for RouteFailure {
    fn from(error: &VisionError) -> Self {
        match error {
            VisionError::Unavailable(_) => Self::Unavailable,
            VisionError::Denied(_) => Self::Denied,
            VisionError::Incompatible(_) => Self::Incompatible,
            _ => Self::Execution,
        }
    }
}

/// One sealed request. Reviewers pin prompt segments as a JSON array of two UTF-8 strings.
pub struct MatchedRequest<'a> {
    /// Sealed task identifier.
    pub case_id: &'a str,
    /// Prompt before the ordered observations.
    pub prompt_before: &'a str,
    /// Prompt after the observations, including any original competing cue.
    pub prompt_after: &'a str,
    /// Ordered source observations in text form. Adjudication stays separate.
    pub equivalent_text: &'a str,
    /// Exact canonical RGB8 bytes, or no pixels for a no-image task.
    pub image: Option<&'a [u8]>,
}

/// Compact immutable evidence of one driver attempt. Contains no model tensors or image cache.
pub struct MatchedReceipt {
    scope: Arc<()>,
    task: [u8; 32],
    case_id: String,
    arm: Arm,
    served: Option<[u8; 32]>,
    elapsed: Duration,
    status: Result<(), RouteFailure>,
    image_tokens: usize,
    extraction: Duration,
}

impl MatchedReceipt {
    /// Exact task ID from the registered partition.
    pub fn case_id(&self) -> &str {
        &self.case_id
    }

    /// Route and modality that the driver attempted.
    pub fn arm(&self) -> Arm {
        self.arm
    }

    /// Admitted identity actually served, absent when a route failed to load.
    pub fn served(&self) -> Option<[u8; 32]> {
        self.served
    }

    /// Synchronized per-arm processing time after task-seal verification.
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }

    /// Success of local inference, or its recorded failure.
    pub fn status(&self) -> Result<(), RouteFailure> {
        self.status
    }

    /// Number of image positions observed. A failed or text-only attempt uses zero.
    pub fn image_tokens(&self) -> usize {
        self.image_tokens
    }

    /// Observed time spent extracting image rows. Zero when none were observed.
    pub fn extraction(&self) -> Duration {
        self.extraction
    }
}

/// A transient model readout paired with its compact comparison receipt.
pub struct MatchedCell {
    receipt: MatchedReceipt,
    outcome: Result<Observation, RouteFailure>,
}

impl MatchedCell {
    /// The compact receipt accompanying this readout.
    pub fn receipt(&self) -> &MatchedReceipt {
        &self.receipt
    }

    /// Read-only model tensors and feature cache, or the attempt's recorded failure.
    pub fn outcome(&self) -> Result<&Observation, RouteFailure> {
        self.outcome.as_ref().map_err(|error| *error)
    }

    /// Releases the tensors and cache, keeping the immutable evidence needed by scoring.
    pub fn into_receipt(self) -> MatchedReceipt {
        self.receipt
    }
}

/// Runs one sealed task in counterbalanced order. The observer receives each transient
/// readout before it is released. Keep derived judgements and meters across tasks.
pub fn run_matched(
    panel: &Panel,
    comparison: &Comparison,
    request: MatchedRequest<'_>,
    native: Result<&AdmittedRoute, RouteFailure>,
    adapter: Result<&AdmittedRoute, RouteFailure>,
    order: [Arm; 4],
    mut observe: impl FnMut(&MatchedCell),
) -> Result<[MatchedReceipt; 4], VisionError> {
    let mut sorted = order;
    sorted.sort_unstable();
    if sorted != Arm::ALL {
        return Err(VisionError::Denied("evaluation arm order"));
    }
    comparison.check_route(Arm::NativeImage, native)?;
    comparison.check_route(Arm::AdapterImage, adapter)?;
    if let (Ok(native), Ok(adapter)) = (native, adapter)
        && native
            .estimated_host_bytes()
            .checked_add(adapter.estimated_host_bytes())
            .is_none_or(|bytes| bytes as u64 > comparison.limits.host_bytes)
    {
        return Err(VisionError::Bounds);
    }
    let task = check_case(panel, comparison, &request)?;
    Ok(order.map(|arm| {
        let route = match arm.route() {
            RouteKind::Native => native,
            RouteKind::Adapter => adapter,
        };
        let cell = execute_cell(comparison, task, &request, arm, route);
        observe(&cell);
        cell.into_receipt()
    }))
}

/// Runs one arm when the machine can keep only one route resident. The same comparison
/// registration applies to every arm measured sequentially.
pub fn run_matched_arm(
    panel: &Panel,
    comparison: &Comparison,
    request: MatchedRequest<'_>,
    arm: Arm,
    route: Result<&AdmittedRoute, RouteFailure>,
) -> Result<MatchedCell, VisionError> {
    comparison.check_route(arm, route)?;
    let task = check_case(panel, comparison, &request)?;
    Ok(execute_cell(comparison, task, &request, arm, route))
}

fn execute_cell(
    comparison: &Comparison,
    task: [u8; 32],
    request: &MatchedRequest<'_>,
    arm: Arm,
    route: Result<&AdmittedRoute, RouteFailure>,
) -> MatchedCell {
    let began = Instant::now();
    let outcome = route.and_then(|route| {
        run_cell(route, arm, request).map_err(|error| RouteFailure::from(&error))
    });
    let receipt = MatchedReceipt {
        scope: Arc::clone(&comparison.scope),
        task,
        case_id: request.case_id.to_owned(),
        arm,
        served: route.ok().map(AdmittedRoute::identity),
        elapsed: began.elapsed(),
        status: outcome.as_ref().map(|_| ()).map_err(|error| *error),
        image_tokens: outcome.as_ref().map_or(0, |observation| observation.image_tokens),
        extraction: outcome.as_ref().map_or(Duration::ZERO, |observation| observation.extraction),
    };
    MatchedCell { receipt, outcome }
}

fn check_case(
    panel: &Panel,
    comparison: &Comparison,
    request: &MatchedRequest<'_>,
) -> Result<[u8; 32], VisionError> {
    let text_bytes = request
        .prompt_before
        .len()
        .saturating_add(request.prompt_after.len())
        .saturating_add(request.equivalent_text.len());
    if text_bytes > 4096 || request.image.is_some_and(|rgb| rgb.len() > 2048 * 2048 * 3) {
        return Err(VisionError::Bounds);
    }
    let case = panel.case(request.case_id).ok_or(VisionError::Denied("panel case"))?;
    let prompt = serde_json::to_vec(&[request.prompt_before, request.prompt_after])
        .map_err(|_| VisionError::Incompatible("case prompt"))?;
    if panel.identity() != comparison.panel
        || case.partition != comparison.partition
        || digest(&prompt) != case.prompt_sha256
        || digest(request.equivalent_text.as_bytes()) != case.text_sha256
        || request.image.map(digest) != case.image_sha256
    {
        return Err(VisionError::Denied("sealed task bytes or partition"));
    }
    Ok(case.task_digest())
}

fn run_cell(
    route: &AdmittedRoute,
    arm: Arm,
    request: &MatchedRequest<'_>,
) -> Result<Observation, VisionError> {
    let rgb = request.image.filter(|_| arm.has_image());
    let (slots, input) = if let Some(rgb) = rgb {
        let prefix = route.encode(request.prompt_before)?;
        if prefix.len() != route.manifest.layout.image_start {
            return Err(VisionError::Bounds);
        }
        let (regions, _, _) = route.manifest.preprocess.shape()?;
        let slots = prefix
            .into_iter()
            .map(Slot::Text)
            .chain((0..regions).map(Slot::Region))
            .chain(route.encode(request.prompt_after)?.into_iter().map(Slot::Text))
            .collect::<Vec<_>>();
        (slots, Input::Image { rgb, cache: None })
    } else {
        let literal =
            [request.prompt_before, request.equivalent_text, request.prompt_after].concat();
        let slots = route.encode(&literal)?.into_iter().map(Slot::Text).collect::<Vec<_>>();
        (slots, Input::Text)
    };
    let mut output = route.batch().execute(&[Request { id: 0, slots: &slots, input }])?;
    output.pop().ok_or(VisionError::Bounds)
}

#[cfg(test)]
impl RegisteredRoute {
    // Plant a stale pre-fit registration to exercise the separate execution boundary.
    pub(super) fn with_host_ceiling(mut self, host_ceiling: usize) -> Self {
        self.host_ceiling = host_ceiling;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{Fixture, logits};
    use super::*;

    #[test]
    fn text_control_preserves_native_merges_across_the_sealed_segments() {
        let route = Fixture::in_stage(RouteKind::Native, Stage::PretrainedControl).load();
        let request = MatchedRequest {
            case_id: "literal-merge-fixture",
            prompt_before: "A",
            prompt_after: "",
            equivalent_text: "B",
            image: None,
        };
        let direct = route.reasoner.forward(&[256]).unwrap();
        let expected = direct.logits.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        for arm in [Arm::NativeImage, Arm::NativeText] {
            let output = run_cell(&route, arm, &request).unwrap();
            assert_eq!(output.image_tokens, 0);
            assert_eq!(logits(&output), expected);
        }
    }
}
