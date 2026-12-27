"""Screen sealed final-evaluation records with the scorecard N-RESEARCH pinned.

The pinned replay enforces the ten subjects, language and image support, frozen
manifest, complete task pairs and reset probes. This module adds the separation
from training, tuning and pilot material and the answer-leakage checks.
"""

import json
from pathlib import Path

import fingerprint
import isolation
import pins

pins.scorecard_path()
from manifest import SUBJECTS  # pinned scorecard source
from score import replay


class Disqualified(ValueError):
    """The records cannot support a final evaluation."""


def screen(
    paths: list[Path], *, training: set[str], tuning: set[str], pilot: set[str],
    predeclared_exclusions: str, answers: dict[str, str],
    retrieval: dict[str, str], memory: dict[str, str],
) -> dict:
    """Return an opaque receipt, or raise. Answers never enter the receipt."""
    report = replay(paths)
    manifest = json.loads(paths[0].read_bytes())
    capture = json.loads(paths[2].read_bytes())
    contents = {task["content"] for task in manifest["tasks"].values()}
    for name, used in (("training", training), ("tuning", tuning), ("pilot", pilot)):
        if contents & used:
            raise Disqualified(f"final tasks overlap {name} material")
    if exclusion_digest(manifest) != predeclared_exclusions:
        raise Disqualified("exclusions differ from the predeclared list")
    if set(answers) != set(manifest["tasks"]):
        raise Disqualified("every sealed task needs one held answer for the leakage check")
    isolation.require_no_answers(retrieval, answers)
    isolation.require_no_answers(memory, answers)
    for row in capture["observations"]:
        reset = row["reset"]
        if set(reset["probes"].values()) != {"verified"} or reset["isolation"] != "verified":
            raise Disqualified("a workload reset or isolation probe is not verified")
    return {
        "manifest": fingerprint.digest(manifest),
        "evidence_kind": report["evidence_kind"],
        "tasks": len(contents),
        "subjects": len(SUBJECTS),
        "outcomes": len(capture["observations"]),
    }


def exclusion_digest(manifest: dict) -> str:
    """Hash every system's declared exclusions."""
    return fingerprint.digest(
        {name: system["exclusions"] for name, system in manifest["systems"].items()}
    )
