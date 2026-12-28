use std::sync::Arc;
use std::time::{Duration, Instant};

use super::admission::check_manifest;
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
}

impl RegisteredRoute {
    /// Checks an owner-pinned route declaration without reading weights or media.
    pub fn open(bytes: &[u8], approval: &Approval) -> Result<Self, VisionError> {
        let manifest = check_manifest(bytes, approval)?;
        manifest.preprocess.shape()?;
        Ok(Self {
            identity: approval.manifest,
            kind: manifest.route,
            stage: manifest.stage,
            preprocess: manifest.preprocess,
            host_ceiling: approval.max_host_bytes,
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

    pub(super) fn owns(&self, panel: &Panel, case: &PanelCase, cell: &MatchedCell) -> bool {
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
        let registered = self.registrar(arm);
        if route.is_ok_and(|route| {
            route.identity() != registered.identity
                || route.manifest().preprocess != registered.preprocess
                || route.manifest().route != registered.kind
        }) {
            return Err(VisionError::Denied("route differs from registered served identity"));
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

/// An immutable driver receipt for one registered request and arm.
pub struct MatchedCell {
    scope: Arc<()>,
    task: [u8; 32],
    case_id: String,
    arm: Arm,
    served: Option<[u8; 32]>,
    elapsed: Duration,
    outcome: Result<Observation, RouteFailure>,
}

impl MatchedCell {
    /// The exact task ID from the registered partition.
    pub fn case_id(&self) -> &str {
        &self.case_id
    }

    /// The route and modality that the driver attempted.
    pub fn arm(&self) -> Arm {
        self.arm
    }

    /// The served, admitted identity, absent for an unavailable or denied load.
    pub fn served(&self) -> Option<[u8; 32]> {
        self.served
    }

    /// Synchronized per-arm processing time from the driver after task seal verification.
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }

    /// Read-only local observation or recorded failure for the attempted arm.
    pub fn outcome(&self) -> Result<&Observation, RouteFailure> {
        self.outcome.as_ref().map_err(|error| *error)
    }

    /// Observed feature-row count, zero when the driver produced no observation.
    pub fn image_tokens(&self) -> usize {
        self.outcome().map_or(0, |observation| observation.image_tokens)
    }

    /// Observed image extraction time, zero for text-only or unsuccessful attempts.
    pub fn extraction(&self) -> Duration {
        self.outcome().map_or(Duration::ZERO, |observation| observation.extraction)
    }
}

/// Runs one sealed task in caller-selected counterbalanced order. Each arm uses fresh state.
pub fn run_matched(
    panel: &Panel,
    comparison: &Comparison,
    request: MatchedRequest<'_>,
    native: Result<&AdmittedRoute, RouteFailure>,
    adapter: Result<&AdmittedRoute, RouteFailure>,
    order: [Arm; 4],
) -> Result<[MatchedCell; 4], VisionError> {
    let mut sorted = order;
    sorted.sort_unstable();
    if sorted != Arm::ALL {
        return Err(VisionError::Denied("evaluation arm order"));
    }
    comparison.check_route(Arm::NativeImage, native)?;
    comparison.check_route(Arm::AdapterImage, adapter)?;
    if let (Ok(native), Ok(adapter)) = (native, adapter)
        && native.estimated_host_bytes().saturating_add(adapter.estimated_host_bytes()) as u64
            > comparison.limits.host_bytes
    {
        return Err(VisionError::Bounds);
    }
    let task = check_case(panel, comparison, &request)?;
    Ok(order.map(|arm| {
        let route = match arm.route() {
            RouteKind::Native => native,
            RouteKind::Adapter => adapter,
        };
        execute_cell(comparison, task, &request, arm, route)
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
    MatchedCell {
        scope: Arc::clone(&comparison.scope),
        task,
        case_id: request.case_id.to_owned(),
        arm,
        served: route.ok().map(AdmittedRoute::identity),
        elapsed: began.elapsed(),
        outcome,
    }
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
    let mut slots: Vec<Slot> =
        route.encode(request.prompt_before)?.into_iter().map(Slot::Text).collect();
    let image = request.image.filter(|_| arm.has_image());
    let input = match image {
        Some(rgb) => {
            if slots.len() != route.manifest.layout.image_start {
                return Err(VisionError::Bounds);
            }
            let (regions, _, _) = route.manifest.preprocess.shape()?;
            slots.extend((0..regions).map(Slot::Region));
            Input::Image { rgb, cache: None }
        }
        None => {
            slots.extend(route.encode(request.equivalent_text)?.into_iter().map(Slot::Text));
            Input::Text
        }
    };
    slots.extend(route.encode(request.prompt_after)?.into_iter().map(Slot::Text));
    let mut output = route.batch().execute(&[Request { id: 0, slots: &slots, input }])?;
    output.pop().ok_or(VisionError::Bounds)
}
