"""Deterministic planted records for CI. Every identifier and datum is fictional."""

import hashlib
import json
from itertools import product
from pathlib import Path

from score import scorer_fingerprint

SCHEMA = "princeps-scorecard/1"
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
COMPONENTS = ("cache", "tool_state", "files", "indices", "memory")


def marker(name: str) -> str:
    """Create a fictional fingerprint with a stable label."""
    return hashlib.sha256(name.encode("ascii")).hexdigest()


def _encode(record: dict) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha(record: dict) -> str:
    return hashlib.sha256(_encode(record)).hexdigest()


def _setup(name: str, mode: str) -> dict:
    label = f"{name}-{mode}"
    tools = ["local-search", "local-memory", "test-runner"]
    if mode == "primary":
        tools += [f"{name}-primary-tool"]
    return {
        "harness": "imperium_ratio" if name == "princeps" else f"{name}-runtime",
        "runtime": marker(f"{label}-runtime"),
        "policy": marker(f"{label}-policy"),
        "tools": tools,
        "helper_models": [],
        "cold_state": {key: marker(f"{label}-empty-{key}") for key in COMPONENTS},
        "warm_cache": None if name == "text" else marker(f"{label}-warm-cache"),
    }


def _make_manifest(seeds: tuple[int, ...], repeats: int, independent_visual: bool) -> dict:
    tasks = {}
    for subject in SUBJECTS:
        for index, language in enumerate(("en", "es", "ja", "en", "es")):
            task = f"{subject}-{index}"
            tasks[task] = {
                "subject": subject,
                "language": language,
                "image": None,
                "rubric": "standard",
                "content": marker(task),
            }
    for index, image in enumerate(("chart", "chart", "chart", "document", "document")):
        task = f"image-{index}"
        tasks[task] = {
            "subject": "software",
            "language": ("en", "es", "ja", "en", "es")[index],
            "image": image,
            "rubric": "standard",
            "content": marker(task),
        }
    general = ["text", "vision-one", "vision-two"]
    visual = ["vision-one", "visual-specialist"] if independent_visual else ["vision-one", "vision-two"]
    systems = {}
    for name in dict.fromkeys(("princeps", *general, *visual)):
        systems[name] = {
            "checkpoint": marker(f"{name}-checkpoint"),
            "family": name,
            "total_parameters": 100_000_000 if name == "princeps" else 500_000_000_000,
            "active_parameters": 100_000_000 if name == "princeps" else 20_000_000_000,
            "license": "Fictional open-weight terms",
            "open_weights": True,
            "eligibility_evidence": marker(f"{name}-eligible"),
            "best_setup_evidence": marker(f"{name}-best"),
            "vision": name != "text",
            "exclusions": {
                task: {"reason": "unsupported image input", "evidence": marker("text-only")}
                for task, entry in tasks.items()
                if name == "text" and entry["image"] is not None
            },
            "setups": {mode: _setup(name, mode) for mode in ("primary", "shared_tools")},
        }
    return {
        "schema": SCHEMA,
        "kind": "synthetic",
        "reference": marker("reference"),
        "recorder": marker("recorder"),
        "systems": systems,
        "panel": general,
        "visual_panel": visual,
        "shared_tools": ["local-search", "local-memory", "test-runner"],
        "tasks": tasks,
        "rubrics": {
            "standard": {
                "definition": marker("rubric"), "criteria": {"answer": 100}, "success_points": 50
            }
        },
        "prices": {
            "compute-s": {"category": "compute", "unit": "allocation-ms", "usd": "0.001"},
            "compute-l": {"category": "compute", "unit": "allocation-ms", "usd": "0.002"},
            "ram": {"category": "memory", "unit": "MiB-ms", "usd": "0.00001"},
            "api": {"category": "service", "unit": "call", "usd": "0.20"},
            "tool": {"category": "tool", "unit": "call", "usd": "0.05"},
            "included-tool": {"category": "tool", "unit": "call", "usd": "0"},
        },
        "plan": {
            "seeds": list(seeds), "repeats": repeats, "max_attempts": 2,
            "stopping": "first_terminal_or_limit", "weighting": "equal_tasks",
            "interval": "paired_student_95_v1", "minimum_tasks": 5,
            "reference_language": "en", "languages": {"en": 2, "es": 2, "ja": 2},
            "images": {"chart": 3, "document": 2},
        },
    }


def _score(name: str, subject: str, scenario: str) -> int:
    if name == "princeps":
        return 84
    if name == "text":
        return 86 if subject == "software" else 78
    if name == "vision-one":
        return 89 if subject == "natural_sciences" and scenario == "mixed" else 82
    return 87 if subject == "maths_and_logic" else 81


def charge(
    identifier: str, rate: str, duration: int | None, actual: str = "0.20",
    *, backed_by: str | None = None
) -> dict:
    """Create a synthetic allocation, invoice or line covered by an explicit bundle."""
    return {"id": identifier, "rate": rate, "start_ms": 0 if duration is not None else None,
            "end_ms": duration, "quantity": 1, "actual_usd": actual, "backed_by": backed_by}


def _observation(unit: dict, manifest: dict, scenario: str) -> dict:
    name, task = unit["system"], unit["task"]
    setup = manifest["systems"][name]["setups"][unit["mode"]]
    checkpoint = manifest["systems"][name]["checkpoint"]
    baseline = dict(setup["cold_state"])
    reference = manifest["reference"]
    warm = unit["condition"] == "warm"
    if warm:
        baseline["cache"] = setup["warm_cache"]
    namespace = ".".join(str(value) for value in unit.values())
    elapsed = 8000 if name == "princeps" else 12000
    rate = "compute-s" if name == "princeps" else "compute-l"
    points = _score(name, manifest["tasks"][task]["subject"], scenario)
    return {
        "unit": unit,
        "checkpoint": checkpoint,
        "harness": setup["harness"],
        "runtime": setup["runtime"],
        "policy": setup["policy"],
        "namespace": namespace,
        "start_ms": 0,
        "end_ms": elapsed,
        "attempts": [{
            "id": "attempt-1", "status": "solved", "output": marker(namespace + "-output"),
            "start_ms": 0, "end_ms": elapsed,
            "activities": [{
                "id": "main-model", "parent": "attempt-1", "kind": "model", "actor": checkpoint,
                "start_ms": 0, "end_ms": elapsed,
                "charges": [charge(f"{namespace}-gpu", rate, elapsed)],
            }],
        }],
        "scoring": {
            "attempt": "attempt-1", "rubric": "standard",
            "output": marker(namespace + "-output"),
            "points": {"answer": points}, "receipt": marker(namespace),
        },
        "reset": {
            "reference": reference,
            "before": baseline,
            "probes": dict.fromkeys(COMPONENTS, "verified"),
            "isolation": "verified",
            "warm_source": reference if warm else None,
        },
    }


class Fixture:
    """Create a synthetic mixed panel and its frozen receipts."""

    def __init__(
        self, scenario: str = "all_pass", seeds: tuple[int, ...] = (11,), repeats: int = 1,
        *, independent_visual: bool = False
    ):
        self.manifest = _make_manifest(seeds, repeats, independent_visual)
        self.freeze = {"schema": SCHEMA, "at": "2030-01-01T00:00:00Z",
                       "scorer_sha256": scorer_fingerprint(),
                       "manifest_sha256": _sha(self.manifest)}
        self.capture = {
            "schema": SCHEMA,
            "started_at": "2030-01-02T00:00:00Z",
            "finished_at": "2030-01-03T00:00:00Z",
            "manifest_sha256": self.freeze["manifest_sha256"],
            "observations": [],
        }
        self.audit = {
            "schema": SCHEMA, "at": "2030-01-04T00:00:00Z", "recorder": marker("recorder"),
            "inventory": {}, "capture_sha256": "",
        }
        for system, model in self.manifest["systems"].items():
            tasks = [task for task in self.manifest["tasks"] if task not in model["exclusions"]]
            conditions = ["cold"] if system == "text" else ["cold", "warm"]
            for mode, task, condition, seed, repeat in product(
                ["primary", "shared_tools"], tasks, conditions, seeds, range(repeats)
            ):
                unit = {"mode": mode, "system": system, "task": task, "condition": condition,
                        "seed": seed, "repeat": repeat}
                observation = _observation(unit, self.manifest, scenario)
                self.capture["observations"].append(observation)
                self.sync_inventory(observation)
        self.audit["capture_sha256"] = _sha(self.capture)

    def sync_inventory(self, observation: dict) -> None:
        """Plant the independent inventory for an intentionally changed valid trace."""
        attempts = observation["attempts"]
        activities = [item for attempt in attempts for item in attempt["activities"]]
        unit = observation["unit"]
        task = self.manifest["tasks"][unit["task"]]
        rubric = self.manifest["rubrics"][task["rubric"]]
        self.audit["inventory"][observation["namespace"]] = {
            "unit": dict(unit),
            "workload": _sha({
                key: observation[key] for key in (
                    "checkpoint", "harness", "runtime", "policy", "namespace", "start_ms", "end_ms",
                )
            }),
            "attempts": {
                item["id"]: _sha({key: value for key, value in item.items() if key != "activities"})
                for item in attempts
            },
            "activities": {
                item["id"]: _sha({**item, "charges": sorted({line["id"] for line in item["charges"]})})
                for item in activities
            },
            "charges": {line["id"]: _sha(line) for item in activities for line in item["charges"]},
            "scoring": _sha({
                "unit": unit, "task_content": task["content"],
                "rubric_definition": rubric["definition"], "scoring": observation["scoring"],
            }),
            "reset": {
                "receipt": marker("reset-" + observation["namespace"]), "state": "verified",
                "commitment": _sha(observation["reset"]),
            },
        }

    def lock_manifest(self) -> None:
        """Plant a receipt for a different plan before the synthetic start time."""
        self.freeze["manifest_sha256"] = _sha(self.manifest)
        self.capture["manifest_sha256"] = self.freeze["manifest_sha256"]

    def find(self, **fields: object) -> dict:
        """Find the first observation matching the named run dimensions."""
        return next(
            entry for entry in self.capture["observations"]
            if all(entry["unit"][name] == value for name, value in fields.items())
        )

    def write(self, directory: Path, *, seal_capture: bool = True) -> list[Path]:
        """Write synthetic input files, with an optional intentionally stale capture seal."""
        if seal_capture:
            self.audit["capture_sha256"] = _sha(self.capture)
        paths = [directory / f"{name}.json" for name in ("manifest", "freeze", "capture", "audit")]
        for path, record in zip(paths, (self.manifest, self.freeze, self.capture, self.audit)):
            path.write_bytes(_encode(record))
        return paths
