"""Admit material to a training-side stage from metadata alone, before any bytes are read."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import fingerprint

TRAINING_STAGES = ("pretraining", "adaptation", "feature_learning", "tokenizer", "tuning")
RATIO_STAGES = ("workflow_confirmation", "final_evaluation")
CLEAN = frozenset({"independent_human", "independent_synthetic", "open_checkpoint"})
FORBIDDEN = frozenset({"teacher_output", "distillation_target", "model_written", "ratio"})
RATIO_ARTIFACTS = frozenset({"prompt", "profile", "program", "trace", "rendering"})


class Ineligible(ValueError):
    """The material may not enter the requested stage."""


@dataclass(frozen=True)
class Material:
    """One artifact's declared origin. `parents` lists every source and transformation input."""

    identifier: str
    category: str
    parents: tuple[str, ...] = ()
    artifact: str = "text"
    upstream_known: tuple[str, ...] = ()
    upstream_gaps: tuple[str, ...] | None = None


def ancestry(identifier: str, catalogue: dict[str, Material]) -> tuple[Material, ...]:
    """Return the material and all ancestors, rejecting gaps in the declared chain."""
    seen: dict[str, Material] = {}
    pending = [identifier]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        if current not in catalogue:
            raise Ineligible(f"missing provenance for {current}")
        seen[current] = catalogue[current]
        pending.extend(catalogue[current].parents)
    return tuple(seen.values())


def admit(identifier: str, stage: str, catalogue: dict[str, Material]) -> dict:
    """Check the whole ancestry and return the disclosure that travels with the material."""
    if stage not in TRAINING_STAGES + RATIO_STAGES:
        raise Ineligible(f"unknown stage {stage}")
    chain = ancestry(identifier, catalogue)
    gaps: set[str] = set()
    for material in chain:
        ratio = material.category == "ratio" or material.artifact in RATIO_ARTIFACTS
        if ratio and stage in RATIO_STAGES:
            continue
        if ratio or material.category in FORBIDDEN:
            raise Ineligible(f"{material.identifier} is {material.category}/{material.artifact}")
        if material.category not in CLEAN:
            raise Ineligible(f"{material.identifier} has unrecognized category {material.category}")
        if material.category == "open_checkpoint":
            if material.upstream_gaps is None or not (material.upstream_known or material.upstream_gaps):
                raise Ineligible(f"{material.identifier} does not disclose its upstream lineage")
            gaps.update(material.upstream_gaps)
    return {
        "material": identifier,
        "stage": stage,
        "ancestry": sorted(material.identifier for material in chain),
        "upstream_gaps": sorted(gaps),
    }


def screen_content(text: str, reserved: Iterable[frozenset[str]]) -> None:
    """Catch relabelled reserved material: renamed, reordered or partly copied."""
    observed = fingerprint.lines(text)
    if any(fingerprint.derived(observed, entry) for entry in reserved):
        raise Ineligible("content derives from reserved Ratio or model-written material")


def load(
    identifier: str, stage: str, catalogue: dict[str, Material],
    read: Callable[[str], str], reserved: Iterable[frozenset[str]] = (),
) -> tuple[str, dict]:
    """Call the reader only after the metadata passes, then screen what it returned."""
    disclosure = admit(identifier, stage, catalogue)
    text = read(identifier)
    if stage in TRAINING_STAGES:
        screen_content(text, reserved)
    return text, disclosure
