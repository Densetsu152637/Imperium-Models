use std::time::{Duration, Instant};

use super::{
    AdmittedRoute, Input, Observation, Panel, Preprocess, Request, RouteKind, Slot, VisionError,
    digest,
};

/// The four predeclared paths in the matched comparison.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Arm {
    NativeImage,
    NativeText,
    AdapterImage,
    AdapterText,
}

impl Arm {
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

/// Explicitly missing route cells, retained in the denominator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RouteFailure {
    Unavailable,
    Incompatible,
    Denied,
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
    pub case_id: &'a str,
    pub prompt_before: &'a str,
    pub prompt_after: &'a str,
    pub equivalent_text: &'a str,
    pub image: Option<&'a [u8]>,
}

/// One independently timed path, bound to the sealed panel and served route.
pub struct MatchedCell {
    pub panel: [u8; 32],
    pub case_id: String,
    pub arm: Arm,
    pub served: Option<[u8; 32]>,
    pub estimated_host_bytes: Option<usize>,
    pub elapsed: Duration,
    pub outcome: Result<Observation, RouteFailure>,
}

/// Runs one sealed case in caller-selected counterbalanced order.
/// Unavailable routes remain missing cells. Any inference uses a fresh batch scope.
pub fn run_matched(
    panel: &Panel,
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
    for (route, expected) in [(native, RouteKind::Native), (adapter, RouteKind::Adapter)] {
        if route.is_ok_and(|route| route.manifest.route != expected) {
            return Err(VisionError::Denied("matched route kind"));
        }
    }
    if let (Ok(native), Ok(adapter)) = (native, adapter)
        && native.manifest.preprocess != adapter.manifest.preprocess
    {
        return Err(VisionError::Denied("matched preprocessing"));
    }
    check_case(panel, &request)?;
    Ok(order.map(|arm| {
        let route = match arm.route() {
            RouteKind::Native => native,
            RouteKind::Adapter => adapter,
        };
        execute_cell(panel, &request, arm, route)
    }))
}

/// Runs one arm when the machine can keep only one route resident. Independently pin the
/// same preprocessing for all arms, and retain each result under the same sealed case.
pub fn run_matched_arm(
    panel: &Panel,
    request: MatchedRequest<'_>,
    arm: Arm,
    expected_preprocess: Preprocess,
    route: Result<&AdmittedRoute, RouteFailure>,
) -> Result<MatchedCell, VisionError> {
    if route.is_ok_and(|route| {
        route.manifest.route != arm.route() || route.manifest.preprocess != expected_preprocess
    }) {
        return Err(VisionError::Denied("matched route or preprocessing"));
    }
    check_case(panel, &request)?;
    Ok(execute_cell(panel, &request, arm, route))
}

fn execute_cell(
    panel: &Panel,
    request: &MatchedRequest<'_>,
    arm: Arm,
    route: Result<&AdmittedRoute, RouteFailure>,
) -> MatchedCell {
    let began = Instant::now();
    let outcome = route.and_then(|route| {
        run_cell(route, arm, request).map_err(|error| RouteFailure::from(&error))
    });
    MatchedCell {
        panel: panel.identity(),
        case_id: request.case_id.to_owned(),
        arm,
        served: route.ok().map(AdmittedRoute::identity),
        estimated_host_bytes: route.ok().map(AdmittedRoute::estimated_host_bytes),
        elapsed: began.elapsed(),
        outcome,
    }
}

fn check_case(panel: &Panel, request: &MatchedRequest<'_>) -> Result<(), VisionError> {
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
    if digest(&prompt) != case.prompt_sha256
        || digest(request.equivalent_text.as_bytes()) != case.text_sha256
        || request.image.map(digest) != case.image_sha256
    {
        return Err(VisionError::Denied("sealed task bytes"));
    }
    Ok(())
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
