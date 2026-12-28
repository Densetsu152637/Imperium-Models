"""Admit material to a training-side stage from metadata alone, before any bytes are read."""

import hashlib
import json
import re
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import fingerprint

_LOADED_SOURCE = fingerprint.imported_source(
    sys._getframe().f_code, __file__, globals().get("_PINNED_SOURCE"),
)

TRAINING_STAGES = ("pretraining", "adaptation", "feature_learning", "tokenizer", "tuning")
RATIO_STAGES = ("workflow_confirmation", "final_evaluation")
MODEL_CORPUS_STAGES = {"pilot_pretraining": "training", "pilot_development": "evaluation"}
CLEAN = frozenset({"independent_human", "independent_synthetic", "open_checkpoint"})
FORBIDDEN = frozenset({"teacher_output", "distillation_target", "model_written", "ratio"})
RATIO_ARTIFACTS = frozenset({"prompt", "profile", "program", "trace", "rendering"})
OPEN_MODEL_CORPUS = "open_model_corpus"
OPEN_LICENSES = frozenset({
    "0BSD", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0", "CC0-1.0",
    "ISC", "MIT", "Unlicense",
})
SHA256 = re.compile(r"[0-9a-f]{64}")
REVISION = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


class Ineligible(ValueError):
    """The material may not enter the requested stage."""


@dataclass(frozen=True)
class ModelCorpus:
    """The collision record's material fingerprint and exact content identity."""

    fingerprint: str
    source: str
    revision: str
    licence: str
    content_sha256: str

    def identity(self) -> dict[str, str]:
        """Return the identity carried in the independently held grant."""
        return {
            "source": self.source, "revision": self.revision,
            "licence": self.licence, "content_sha256": self.content_sha256,
        }


class ModelCorpusPolicy:
    """Authorize model corpus against independently pinned, exact grant bytes."""

    def __init__(self, grants: bytes, expected_sha256: str, now_unix: int) -> None:
        if hashlib.sha256(grants).hexdigest() != expected_sha256:
            raise Ineligible("model corpus grant digest differs")
        if type(now_unix) is not int or now_unix < 0:
            raise Ineligible("model corpus approval time is invalid")
        document = json.loads(grants)
        if document.get("version") != "princeps-long-context-grants/1":
            raise Ineligible("model corpus grant version is unknown")
        self.digest = expected_sha256
        self._now = now_unix
        self._entries: dict[tuple[str, str, str], dict] = {}
        for entry in document["entries"]:
            key = entry["fingerprint"], entry["permission_use"], entry["stage"]
            if key in self._entries:
                raise Ineligible("duplicate scoped corpus grant")
            self._entries[key] = entry

    def require(self, model: ModelCorpus, stage: str) -> None:
        """Refuse stale, incorrectly scoped or incomplete model corpus evidence."""
        if not (
            _known_source(model.source)
            and REVISION.fullmatch(model.revision)
            and model.licence in OPEN_LICENSES
            and SHA256.fullmatch(model.fingerprint)
            and SHA256.fullmatch(model.content_sha256)
        ):
            raise Ineligible("incomplete open model corpus identity")
        if stage not in MODEL_CORPUS_STAGES:
            raise Ineligible("open model corpus requires a permitted pilot stage")
        self.require_exact(model.fingerprint, MODEL_CORPUS_STAGES[stage], stage, model.identity())

    def require_exact(
        self, material: str, permission_use: str, stage: str, model: dict[str, str] | None = None,
    ) -> None:
        """Check the exact scoped entry and its current expiry, including for ordinary material."""
        entry = self._entries.get((material, permission_use, stage))
        if entry is None or entry.get("model_corpus") != model:
            raise Ineligible("no matching scoped corpus grant")
        expires = entry["expires_unix"]
        if type(expires) is not int or expires <= self._now:
            raise Ineligible("expired scoped corpus grant")


def _known_source(source: str) -> bool:
    return bool(source.strip()) and source.strip().lower() not in {"unknown", "unavailable"}


@dataclass(frozen=True)
class Material:
    """One artifact's declared origin. Parents list all sources and transformation inputs."""

    identifier: str
    category: str
    parents: tuple[str, ...] = ()
    artifact: str = "text"
    upstream_known: tuple[str, ...] = ()
    upstream_gaps: tuple[str, ...] | None = None
    model_corpus: ModelCorpus | None = None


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


def admit(
    identifier: str, stage: str, catalogue: dict[str, Material],
    model_policy: ModelCorpusPolicy | None = None,
) -> dict:
    """Check the whole ancestry and return the disclosure that travels with the material."""
    if stage not in TRAINING_STAGES + RATIO_STAGES and stage not in MODEL_CORPUS_STAGES:
        raise Ineligible(f"unknown stage {stage}")
    chain = ancestry(identifier, catalogue)
    gaps: set[str] = set()
    for material in chain:
        ratio = material.category == "ratio" or material.artifact in RATIO_ARTIFACTS
        if ratio and stage in RATIO_STAGES:
            continue
        if ratio or material.category in FORBIDDEN:
            raise Ineligible(f"{material.identifier} is {material.category}/{material.artifact}")
        if material.category == OPEN_MODEL_CORPUS:
            if model_policy is None or material.model_corpus is None:
                raise Ineligible(f"{material.identifier} needs a scoped open model corpus grant")
            if chain[0].category != OPEN_MODEL_CORPUS:
                raise Ineligible(f"{identifier} conceals open model corpus ancestry")
            model_policy.require(material.model_corpus, stage)
            continue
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
    if stage in TRAINING_STAGES or stage in MODEL_CORPUS_STAGES:
        screen_content(text, reserved)
    return text, disclosure
