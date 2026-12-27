"""Frozen source documents, byte ranges and split boundaries (check 2).

The committed documents are synthetic fixtures. A real corpus uses the same file shape; its
inputs need their own provenance and authorization records before anyone reads them.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "development", "confirmation")
HELD_OUT = ("development", "confirmation")


class CorpusError(ValueError):
    pass


class LeakageError(CorpusError):
    """Held-out material reached vocabulary learning or training."""


@dataclass(frozen=True)
class Range:
    """One scored byte range. Its bytes are fixed here, whatever a tokenizer does with them."""

    id: str
    family: str
    language: str
    task: str
    raw: bytes


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def freeze_digest(documents):
    """The digest of every document's identity, bytes, split and ranges."""
    rows = [
        [d["id"], d["family"], d["language"], d["task"], d["split"],
         _sha(d["text"].encode("utf-8")), d.get("ranges", [])]
        for d in documents
    ]
    return _sha(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


class Corpus:
    def __init__(self, data):
        documents = data["documents"]
        self.digest = freeze_digest(documents)
        if self.digest != data["frozen_sha256"]:
            raise CorpusError("documents, ranges or splits differ from the frozen digest")
        if len({d["id"] for d in documents}) != len(documents):
            raise CorpusError("document ids repeat")
        self.families = {split: set() for split in SPLITS}
        self._ranges = {split: [] for split in SPLITS}
        for document in documents:
            self._add(document)
        for index, split in enumerate(SPLITS):
            for other in SPLITS[index + 1 :]:
                shared = self.families[split] & self.families[other]
                if shared:
                    raise LeakageError(f"families {sorted(shared)} are in {split} and {other}")

    def _add(self, document):
        split, raw = document["split"], document["text"].encode("utf-8")
        if split not in SPLITS:
            raise CorpusError(f"unknown split {split!r}")
        self.families[split].add(document["family"])
        end_of_last = 0
        for start, end in document.get("ranges", [[0, len(raw)]]):
            if not end_of_last <= start < end <= len(raw):
                raise CorpusError(f"{document['id']}: empty, overlapping or outside range")
            piece = raw[start:end]
            try:
                piece.decode("utf-8")
            except UnicodeDecodeError as error:
                raise CorpusError(f"{document['id']}: a range splits a character") from error
            end_of_last = end
            self._ranges[split].append(Range(
                f"{document['id']}:{start}-{end}", document["family"], document["language"],
                document["task"], piece))

    def ranges(self, split):
        if split not in SPLITS or not self._ranges[split]:
            raise CorpusError(f"split {split!r} has no bytes")
        return list(self._ranges[split])

    def scored_digest(self, split):
        """The identity of the bytes a split scores: equal for every candidate."""
        rows = [[r.id, _sha(r.raw)] for r in self.ranges(split)]
        return _sha(json.dumps(rows, separators=(",", ":")).encode("utf-8"))

    def check_vocabulary_sources(self, learned_families):
        """Refuse a vocabulary whose learning inputs are unknown or include held-out families."""
        if learned_families is None:
            raise LeakageError("the vocabulary's learning families are not declared")
        held_out = self.families["development"] | self.families["confirmation"]
        shared = held_out & set(learned_families)
        if shared:
            raise LeakageError(f"vocabulary learned held-out families {sorted(shared)}")


def load(path=HERE / "corpus.json"):
    return Corpus(json.loads(Path(path).read_text(encoding="utf-8")))
