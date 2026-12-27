"""Parse the frozen evaluation manifest and derive the complete run plan."""

import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from itertools import product

from inputs import array, digest, integer, mapping, money, object_fields, require
from inputs import string, strings

VERSION = "princeps-scorecard/1"
PRINCEPS = "princeps"
MODES = ("primary", "shared_tools")
SUBJECTS = (
    "software",
    "maths_and_logic",
    "natural_sciences",
    "engineering",
    "medicine_and_health",
    "law_and_public_policy",
    "business_and_economics",
    "humanities_and_social_sciences",
    "language_and_creative_work",
    "everyday_planning",
)
STATE_COMPONENTS = ("cache", "tool_state", "files", "indices", "memory")
PRICE_UNITS = {
    "compute": "allocation-ms",
    "memory": "MiB-ms",
    "service": "call",
    "tool": "call",
}
MINIMUM_PARAMETERS = 500_000_000_000
MINIMUM_TASKS = 5


@dataclass(frozen=True, order=True)
class Unit:
    """Identify one predeclared outcome in either comparison mode."""

    mode: str
    system: str
    task: str
    condition: str
    seed: int
    repeat: int


@dataclass(frozen=True)
class Setup:
    """Identify the exact setup, tool access and reset baseline for a mode."""

    harness: str
    runtime: str
    policy: str
    tools: tuple[str, ...]
    helper_models: tuple[str, ...]
    cold_state: dict[str, str]
    warm_cache: str | None


@dataclass(frozen=True)
class System:
    """Hold a fixed checkpoint, eligibility evidence and supported tasks."""

    checkpoint: str
    family: str
    supports_vision: bool
    exclusions: dict[str, dict[str, str]]
    setups: dict[str, Setup]


@dataclass(frozen=True)
class Task:
    """Identify the sealed task, its scoring rubric and its coverage tags."""

    content: str
    subject: str
    language: str
    image: str | None
    rubric: str


@dataclass(frozen=True)
class Rubric:
    """Define criterion point caps and the success threshold."""

    definition: str
    criteria: dict[str, int]
    success_points: int


@dataclass(frozen=True)
class Rate:
    """Map a measured charge category and unit to USD."""

    category: str
    usd: Fraction


@dataclass(frozen=True)
class Plan:
    """Hold the fixed seeds, stopping and sampling coverage rules."""

    seeds: tuple[int, ...]
    repeats: int
    max_attempts: int
    minimum_tasks: int
    reference_language: str
    languages: dict[str, int]
    images: dict[str, int]


@dataclass(frozen=True)
class Manifest:
    """Hold the validated version 1 evaluation inputs."""

    kind: str
    reference: str
    recorder: str
    systems: dict[str, System]
    panel: tuple[str, ...]
    visual_panel: tuple[str, ...]
    tasks: dict[str, Task]
    rubrics: dict[str, Rubric]
    prices: dict[str, Rate]
    plan: Plan

    @property
    def rivals(self) -> tuple[str, ...]:
        """Return the union of both frozen rosters in declaration order."""
        return tuple(dict.fromkeys((*self.panel, *self.visual_panel)))


def _setup(value: object, shared_tools: tuple[str, ...], mode: str) -> Setup:
    entry = object_fields(
        value, "harness runtime policy tools helper_models cold_state warm_cache", "setup"
    )
    cold_state = object_fields(entry["cold_state"], " ".join(STATE_COMPONENTS), "cold state")
    tools = strings(entry["tools"], "tools")
    if mode == "shared_tools":
        require(set(tools) == set(shared_tools), "diagnostic tools differ from shared tools")
    return Setup(
        string(entry["harness"], "harness"),
        digest(entry["runtime"], "runtime"),
        digest(entry["policy"], "policy"),
        tools,
        tuple(digest(item, "helper checkpoint")
              for item in strings(entry["helper_models"], "helper models")),
        {key: digest(item, key) for key, item in cold_state.items()},
        None if entry["warm_cache"] is None else digest(entry["warm_cache"], "warm cache"),
    )


def _system(value: object, system_id: str, shared_tools: tuple[str, ...]) -> System:
    entry = object_fields(
        value,
        "checkpoint family total_parameters active_parameters license open_weights "
        "eligibility_evidence best_setup_evidence vision exclusions setups",
        "system",
    )
    total = integer(entry["total_parameters"], "total parameters", 1)
    active = integer(entry["active_parameters"], "active parameters", 1)
    require(active <= total, "active parameters exceed total")
    string(entry["license"], "license")
    digest(entry["eligibility_evidence"], "eligibility evidence")
    digest(entry["best_setup_evidence"], "best setup evidence")
    require(type(entry["vision"]) is bool, "invalid vision capability")
    require(type(entry["open_weights"]) is bool, "invalid open-weight eligibility")
    if system_id != PRINCEPS:
        require(entry["open_weights"] and total >= MINIMUM_PARAMETERS, "ineligible rival")

    setups = {
        mode: _setup(setup, shared_tools, mode)
        for mode, setup in object_fields(entry["setups"], " ".join(MODES), "setups").items()
    }
    require(not setups["shared_tools"].helper_models, "diagnostic helper models are forbidden")
    if system_id == PRINCEPS:
        require(setups["primary"].harness == "imperium_ratio", "primary Princeps requires Imperium with Ratio")
        require(not setups["primary"].helper_models, "Princeps helper models are forbidden")

    exclusions = {}
    for task, exclusion in mapping(entry["exclusions"], "exclusions").items():
        record = object_fields(exclusion, "reason evidence", "exclusion")
        exclusions[task] = {
            "reason": string(record["reason"], "exclusion reason"),
            "evidence": digest(record["evidence"], "exclusion evidence"),
        }
    return System(
        digest(entry["checkpoint"], "checkpoint"),
        _family_key(entry["family"]),
        entry["vision"],
        exclusions,
        setups,
    )


def _family_key(value: object) -> str:
    key = string(value, "model family")
    require(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", key) is not None,
            "noncanonical model family")
    return key


def _language_key(value: object) -> str:
    key = string(value, "primary language code")
    require(re.fullmatch(r"[a-z]{2}", key) is not None, "noncanonical primary language code")
    return key


def _task(value: object) -> Task:
    entry = object_fields(value, "subject language image rubric content", "task")
    require(entry["subject"] in SUBJECTS, "unknown task subject")
    image = None if entry["image"] is None else string(entry["image"], "image kind")
    return Task(
        digest(entry["content"], "sealed task content"),
        entry["subject"],
        _language_key(entry["language"]),
        image,
        string(entry["rubric"], "task rubric"),
    )


def _rubric(value: object) -> Rubric:
    entry = object_fields(value, "definition criteria success_points", "rubric")
    criteria = {
        key: integer(maximum, "criterion cap", 1)
        for key, maximum in mapping(entry["criteria"], "criteria").items()
    }
    require(sum(criteria.values()) == 100, "rubric caps must sum to 100")
    success_points = integer(entry["success_points"], "success points", 1)
    require(success_points <= 100, "success threshold exceeds 100")
    return Rubric(digest(entry["definition"], "sealed rubric definition"), criteria, success_points)


def _price(value: object) -> Rate:
    entry = object_fields(value, "category unit usd", "price")
    category = string(entry["category"], "price category")
    require(category in PRICE_UNITS, "unknown price category")
    require(entry["unit"] == PRICE_UNITS[category], "incorrect price unit")
    return Rate(category, money(entry["usd"], "normalized price"))


def _plan(value: object) -> Plan:
    entry = object_fields(
        value,
        "seeds repeats max_attempts stopping weighting minimum_tasks reference_language "
        "languages images interval",
        "plan",
    )
    require(entry["stopping"] == "first_terminal_or_limit", "unknown stopping rule")
    require(entry["weighting"] == "equal_tasks", "unknown quality weighting")
    require(entry["interval"] == "paired_student_95_v1", "unknown quality interval")
    seeds = tuple(integer(seed, "seed") for seed in array(entry["seeds"], "seeds"))
    require(bool(seeds) and len(set(seeds)) == len(seeds), "missing or duplicate seeds")
    languages = {
        _language_key(key): integer(count, "language support", 1)
        for key, count in mapping(entry["languages"], "languages").items()
    }
    images = {
        key: integer(count, "image support", 1)
        for key, count in mapping(entry["images"], "images").items()
    }
    reference_language = _language_key(entry["reference_language"])
    require(reference_language in languages and len(languages) >= 3, "insufficient languages")
    require(bool(images), "missing visual coverage")
    return Plan(
        seeds,
        integer(entry["repeats"], "repeat count", 1),
        integer(entry["max_attempts"], "attempt limit", 1),
        integer(entry["minimum_tasks"], "minimum paired tasks", MINIMUM_TASKS),
        reference_language,
        languages,
        images,
    )


def _panel(manifest: Manifest) -> None:
    rivals = manifest.rivals
    require(PRINCEPS not in rivals, "Princeps cannot be a rival")
    require(set(manifest.systems) == {PRINCEPS, *rivals}, "rival roster mismatch")
    candidate = manifest.systems[PRINCEPS]
    require(candidate.supports_vision and not candidate.exclusions, "incomplete Princeps scope")
    require(all(manifest.systems[name].supports_vision for name in manifest.visual_panel),
            "visual panel contains a rival without vision support")
    for roster in (manifest.panel, manifest.visual_panel):
        require(len({manifest.systems[name].family for name in roster}) >= 2,
                "insufficient rival diversity")
    checkpoints = {manifest.systems[name].checkpoint for name in rivals}
    require(len(checkpoints) == len(rivals) and candidate.checkpoint not in checkpoints,
            "duplicate or substituted rival checkpoint")

    image_tasks = {
        identifier for identifier, task in manifest.tasks.items() if task.image is not None
    }
    for system in manifest.systems.values():
        require(system.exclusions.keys() <= manifest.tasks.keys(), "unknown excluded task")
        if not system.supports_vision:
            require(image_tasks <= system.exclusions.keys(), "undisclosed visual exclusion")


def _coverage(manifest: Manifest) -> None:
    tasks = manifest.tasks.values()
    require(len({task.content for task in tasks}) == len(tasks), "duplicate sealed task content")
    require({task.subject for task in tasks} == set(SUBJECTS), "missing subject")
    require(all(task.rubric in manifest.rubrics for task in tasks), "unknown rubric")
    for counts, expected in (
        (Counter(task.language for task in tasks), manifest.plan.languages),
        (Counter(task.image for task in tasks if task.image is not None), manifest.plan.images),
    ):
        require(counts.keys() == expected.keys(), "undeclared coverage tag")
        require(all(counts[key] >= minimum for key, minimum in expected.items()),
                "task manifest lacks declared coverage")


def parse_manifest(value: object) -> Manifest:
    """Parse and validate the fixed roster, tasks, rubrics, prices and run rules."""
    entry = object_fields(
        value,
        "schema kind reference recorder systems panel visual_panel tasks rubrics prices plan shared_tools",
        "manifest",
    )
    require(entry["schema"] == VERSION, "unknown manifest version")
    require(entry["kind"] in ("synthetic", "sealed"), "unknown manifest kind")
    shared_tools = strings(entry["shared_tools"], "shared tools")
    manifest = Manifest(
        entry["kind"],
        digest(entry["reference"], "shared reference materials"),
        digest(entry["recorder"], "independent recorder"),
        {key: _system(item, key, shared_tools)
         for key, item in mapping(entry["systems"], "systems").items()},
        strings(entry["panel"], "primary panel"),
        strings(entry["visual_panel"], "visual panel"),
        {key: _task(item) for key, item in mapping(entry["tasks"], "tasks").items()},
        {key: _rubric(item) for key, item in mapping(entry["rubrics"], "rubrics").items()},
        {key: _price(item) for key, item in mapping(entry["prices"], "prices").items()},
        _plan(entry["plan"]),
    )
    require({rate.category for rate in manifest.prices.values()} == PRICE_UNITS.keys(),
            "missing price category")
    _panel(manifest)
    _coverage(manifest)
    return manifest


def _workload_axes(
    manifest: Manifest,
) -> Iterator[tuple[str, str, System, tuple[str, ...]]]:
    for system_id, system in manifest.systems.items():
        for mode, setup in system.setups.items():
            conditions = ("cold", "warm") if setup.warm_cache is not None else ("cold",)
            yield mode, system_id, system, conditions


def planned_units(manifest: Manifest, captured_count: int) -> set[Unit]:
    """Check capture size before expanding the exact set of supported units."""
    groups = tuple(_workload_axes(manifest))
    task_count = len(manifest.tasks)
    task_conditions = sum(
        (task_count - len(system.exclusions)) * len(conditions)
        for _, _, system, conditions in groups
    )
    expected = task_conditions * len(manifest.plan.seeds) * manifest.plan.repeats
    require(
        captured_count >= expected,
        f"missing outcome on a supported planned unit (expected {expected}, got {captured_count})",
    )
    require(captured_count == expected,
            f"too many captured outcomes (expected {expected}, got {captured_count})")
    return {
        Unit(mode, system_id, task, condition, seed, repeat)
        for mode, system_id, system, conditions in groups
        for task, condition, seed, repeat in product(
            manifest.tasks.keys() - system.exclusions.keys(),
            conditions,
            manifest.plan.seeds,
            range(manifest.plan.repeats),
        )
    }
