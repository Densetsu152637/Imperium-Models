"""Reconcile complete attempt trees, scored outcomes and independent audit records."""

from dataclasses import asdict, dataclass
from fractions import Fraction

from inputs import array, commitment, digest, integer, mapping, object_fields, require, string
from manifest import Manifest, STATE_COMPONENTS, Setup, Unit
from metering import Charge, Window, parse_charge, parse_window, require_billing, unique_charges

ACTIVITIES = ("model", "planning", "memory", "retrieval", "tool", "verification")
AUDIT_STATES = ("verified", "unverified", "leaked")
TERMINALS = ("solved", "answered", "refused", "failed")


@dataclass(frozen=True)
class Observation:
    """The checked final score, elapsed time and all costs for one planned unit."""

    quality: int
    success: bool
    elapsed_ms: int
    cost_usd: Fraction
    actual_usd: Fraction
    reset: str
    namespace: str
    charges: frozenset[str]


@dataclass(frozen=True)
class Activity:
    """One traced activity with its independent identity and charge associations."""

    identifier: str
    kind: str
    window: Window
    charges: tuple[Charge, ...]
    evidence: str


@dataclass(frozen=True)
class Attempt:
    """One execution attempt with its audited activity and charge inventory."""

    identifier: str
    status: str
    output: str
    window: Window
    activities: tuple[Activity, ...]
    called_checkpoint: bool
    evidence: str


@dataclass(frozen=True)
class CaptureContext:
    """Bind observed trace activity to its workload and frozen setup."""

    manifest: Manifest
    unit: Unit
    window: Window

    @property
    def setup(self) -> Setup:
        """Return the setup fixed for this system and comparison mode."""
        return self.manifest.systems[self.unit.system].setups[self.unit.mode]

    @property
    def checkpoint(self) -> str:
        """Return the system's frozen checkpoint."""
        return self.manifest.systems[self.unit.system].checkpoint


def parse_unit(value: object) -> Unit:
    """Read the observation's fixed comparison and sampling key."""
    entry = object_fields(value, "mode system task condition seed repeat", "unit")
    return Unit(
        string(entry["mode"], "mode"),
        string(entry["system"], "system"),
        string(entry["task"], "task"),
        string(entry["condition"], "condition"),
        integer(entry["seed"], "seed"),
        integer(entry["repeat"], "repeat"),
    )


def _check_activity(kind: str, actor: str, context: CaptureContext) -> bool:
    require(kind in ACTIVITIES, "unknown or concealed activity kind")
    if kind == "model":
        require(actor in (context.checkpoint, *context.setup.helper_models),
                "unapproved model in attempt tree")
        return actor == context.checkpoint
    if kind in ("tool", "retrieval", "memory"):
        require(actor in context.setup.tools, "activity used an unapproved tool")
    else:
        require(actor == "runtime", "unapproved non-model activity actor")
    return False


def _activity(
    value: object, parents: dict[str, Window], context: CaptureContext
) -> tuple[Activity, bool]:
    row = object_fields(value, "id parent kind actor start_ms end_ms charges", "activity")
    identifier = string(row["id"], "activity identifier")
    require(identifier not in parents, "duplicate activity identifier")
    parent = string(row["parent"], "activity parent")
    window = parse_window(row["start_ms"], row["end_ms"], "activity")
    require(parent in parents and parents[parent].contains(window),
            "orphaned activity or activity outside its parent interval")
    kind = string(row["kind"], "activity kind")
    actor = string(row["actor"], "activity actor")
    used_checkpoint = _check_activity(kind, actor, context)
    charges = tuple(
        parse_charge(item, context.manifest.prices, context.window)
        for item in array(row["charges"], "activity charges")
    )
    require(bool(charges), "unmetered activity")
    evidence = commitment({
        **row, "charges": sorted({charge.identifier for charge in charges}),
    })
    return Activity(identifier, kind, window, charges, evidence), used_checkpoint


def _attempt(value: object, context: CaptureContext) -> Attempt:
    entry = object_fields(
        value, "id status output start_ms end_ms activities", "attempt"
    )
    attempt_id = string(entry["id"], "attempt identifier")
    status = string(entry["status"], "attempt status")
    require(status in (*TERMINALS, "retryable"), "unrecognized attempt status")
    window = parse_window(entry["start_ms"], entry["end_ms"], "attempt")
    require(context.window.contains(window), "attempt outside workload")
    parents = {attempt_id: window}
    activities = []
    called_checkpoint = False
    for item in array(entry["activities"], "activities"):
        activity, used_checkpoint = _activity(item, parents, context)
        parents[activity.identifier] = activity.window
        activities.append(activity)
        called_checkpoint = called_checkpoint or used_checkpoint
    require(bool(activities), "attempt has no metered activity")
    output = digest(entry["output"], "attempt output")
    evidence = commitment({key: item for key, item in entry.items() if key != "activities"})
    return Attempt(attempt_id, status, output, window, tuple(activities), called_checkpoint,
                   evidence)


def _check_stopping(attempts: list[Attempt], limit: int) -> None:
    require(1 <= len(attempts) <= limit, "missing or excess attempts")
    require(all(attempt.status == "retryable" for attempt in attempts[:-1]),
            "retried a terminal attempt or reported duplicate successes")
    require(all(left.window.end <= right.window.start
                for left, right in zip(attempts, attempts[1:])),
            "retry intervals overlap or are out of order")
    require(attempts[-1].status != "retryable" or len(attempts) == limit,
            "stopped before the frozen attempt limit")


def _quality(
    value: object, context: CaptureContext, attempt: Attempt, audited_score: object
) -> tuple[int, bool]:
    entry = object_fields(value, "attempt output rubric points receipt", "scoring record")
    require(entry["attempt"] == attempt.identifier, "selected a nonfinal attempt")
    require(entry["output"] == attempt.output, "scoring used a different output")
    task = context.manifest.tasks[context.unit.task]
    rubric = context.manifest.rubrics[task.rubric]
    require(entry["rubric"] == task.rubric, "scoring rubric was substituted")
    digest(entry["receipt"], "independent scoring receipt")
    require(audited_score == commitment({
        "unit": asdict(context.unit), "task_content": task.content,
        "rubric_definition": rubric.definition, "scoring": entry,
    }), "scoring differs from independent commitment")
    points = mapping(entry["points"], "criterion points")
    require(points.keys() == rubric.criteria.keys(), "incomplete criterion scores")
    quality = 0
    for criterion, cap in rubric.criteria.items():
        awarded = integer(points[criterion], "criterion score")
        require(awarded <= cap, "criterion score exceeds its cap")
        quality += awarded
    if attempt.status not in ("answered", "solved"):
        require(quality == 0, "failure or refusal must receive zero quality")
    else:
        require(attempt.called_checkpoint, "answer did not use the frozen checkpoint")
    success = quality >= rubric.success_points
    require(success == (attempt.status == "solved"), "success contradicts frozen rubric")
    return quality, success


def _reset(value: object, context: CaptureContext, audited_reset: object) -> str:
    entry = object_fields(value, "reference before probes isolation warm_source", "reset")
    require(entry["reference"] == context.manifest.reference, "reference materials changed")
    baseline = dict(context.setup.cold_state)
    warm = context.unit.condition == "warm"
    if warm:
        baseline["cache"] = context.setup.warm_cache
    require(entry["warm_source"] == (context.manifest.reference if warm else None),
            "warm state has no matching task-independent source")
    before = object_fields(entry["before"], " ".join(STATE_COMPONENTS), "state baseline")
    probes = object_fields(entry["probes"], " ".join(STATE_COMPONENTS), "reset probes")
    check = object_fields(audited_reset, "receipt state commitment", "independent reset")
    digest(check["receipt"], "reset audit receipt")
    require(check["commitment"] == commitment(entry), "reset differs from independent commitment")
    states = (*probes.values(), entry["isolation"], check["state"])
    require(all(item in AUDIT_STATES for item in states), "unknown reset audit status")
    if before != baseline or "leaked" in states:
        return "leaked"
    return "unverified" if "unverified" in states else "verified"


def _check_inventory(attempts: list[Attempt], audit: dict) -> dict[str, Charge]:
    activities = [item for attempt in attempts for item in attempt.activities]
    all_ids = [item.identifier for item in (*attempts, *activities)]
    require(len(all_ids) == len(set(all_ids)), "duplicate attempt-tree identifier")
    charges = unique_charges([charge for activity in activities for charge in activity.charges])
    for field, items in (
        ("attempts", attempts), ("activities", activities), ("charges", charges.values()),
    ):
        observed = {item.identifier: item.evidence for item in items}
        require(audit[field] == observed, f"recorded {field} differ from independent inventory")
    for activity in activities:
        require_billing(activity.kind, activity.window, activity.charges, charges)
    return charges


def parse_observation(
    value: object, manifest: Manifest, unit: Unit, inventory: dict[str, object]
) -> Observation:
    """Validate a scored unit against its metered attempt tree and audit inventory."""
    entry = object_fields(
        value,
        "unit checkpoint harness runtime policy namespace start_ms end_ms attempts scoring reset",
        "observation",
    )
    window = parse_window(entry["start_ms"], entry["end_ms"], "workload")
    context = CaptureContext(manifest, unit, window)
    require(entry["checkpoint"] == context.checkpoint, "checkpoint was substituted")
    require(entry["harness"] == context.setup.harness, "harness was substituted")
    require(entry["runtime"] == context.setup.runtime, "runtime was substituted")
    require(entry["policy"] == context.setup.policy, "adaptive policy was substituted")
    namespace = string(entry["namespace"], "isolated namespace")
    require(namespace in inventory, "missing independent run audit")
    audit = object_fields(
        inventory[namespace], "unit workload attempts activities charges scoring reset", "audit"
    )
    require(parse_unit(audit["unit"]) == unit, "audit was recorded for a different run")
    workload = {
        key: entry[key]
        for key in ("checkpoint", "harness", "runtime", "policy", "namespace", "start_ms", "end_ms")
    }
    require(audit["workload"] == commitment(workload), "workload differs from independent audit")
    attempts = [_attempt(item, context) for item in array(entry["attempts"], "attempts")]
    _check_stopping(attempts, manifest.plan.max_attempts)
    charges = _check_inventory(attempts, audit)
    quality, success = _quality(entry["scoring"], context, attempts[-1], audit["scoring"])
    return Observation(
        quality,
        success,
        window.elapsed,
        sum((item.normalized_usd for item in charges.values()), Fraction()),
        sum((item.actual_usd for item in charges.values()), Fraction()),
        _reset(entry["reset"], context, audit["reset"]),
        namespace,
        frozenset(charges),
    )
