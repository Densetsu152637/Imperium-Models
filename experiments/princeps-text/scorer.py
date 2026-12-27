"""Causal negative log likelihood on identical held-out bytes (check 3).

A run record holds, per held-out range, the target ids and the natural log probability the model
gave each one from the ids before it. `collect` builds a record from a model so that causality and
normalization hold by construction; `score` also validates records made elsewhere (N-PILOT-RUN).
Embedding and output work are counted separately: one input position per scored target, and one
`embed_dim x vocab_size` output projection per scored target.
"""

import math
import time

from compare import peak_rss_bytes
from corpus import HELD_OUT, LeakageError


class ScoreError(ValueError):
    pass


class MissingBytes(ScoreError):
    pass


class IncompatibleIds(ScoreError):
    pass


class ZeroSupport(ScoreError):
    pass


def collect(corpus, split, candidate, model, *, backbone, learned_families, tasks):
    """`model(prefix)` returns `(default, overrides)`: log probabilities of every next id.

    The model only ever sees the ids before the target.
    """
    ranges, seconds = [], 0.0
    for item in corpus.ranges(split):
        ids, logprobs = candidate.encode(item.raw), []
        for position, target in enumerate(ids):
            start = time.perf_counter()
            default, overrides = model(tuple(ids[:position]))
            seconds += time.perf_counter() - start
            total = math.fsum(map(math.exp, overrides.values()))
            total += (candidate.vocab_size - len(overrides)) * math.exp(default)
            if not math.isclose(total, 1.0, rel_tol=1e-6):
                raise ScoreError(f"the next-id distribution sums to {total}, not 1")
            logprobs.append(overrides.get(target, default))
        ranges.append({"id": item.id, "ids": ids, "logprobs": logprobs})
    return {
        "corpus_sha256": corpus.digest,
        "split": split,
        "vocabulary": candidate.identity(),
        "backbone": backbone,
        "learned_families": learned_families,
        "ranges": ranges,
        "tasks": tasks,
        "cost": {"seconds": seconds, "peak_memory_bytes": peak_rss_bytes()},
    }


def _positive(value, name):
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
        raise ScoreError(f"{name} must be a positive measurement")
    return value


def _range_nats(candidate, item, row):
    ids, logprobs = row["ids"], row["logprobs"]
    if any(not isinstance(i, int) or not 0 <= i < candidate.vocab_size for i in ids):
        raise IncompatibleIds(f"{item.id}: an id is outside the vocabulary")
    if set(ids) & set(candidate.controls.values()):
        raise IncompatibleIds(f"{item.id}: a control id is scored as text")
    if candidate.decode(ids) != item.raw:
        raise MissingBytes(f"{item.id}: the targets do not cover exactly the held-out bytes")
    if ids != candidate.encode(item.raw):
        raise IncompatibleIds(f"{item.id}: the ids are not this vocabulary's encoding")
    if len(logprobs) != len(ids):
        raise MissingBytes(f"{item.id}: {len(ids)} targets but {len(logprobs)} probabilities")
    if any(value == -math.inf for value in logprobs):
        raise ZeroSupport(f"{item.id}: a target has zero probability")
    if any(not math.isfinite(value) or value > 0 for value in logprobs):
        raise ScoreError(f"{item.id}: not a log probability")
    return -math.fsum(logprobs)


def _quality(tasks):
    if not tasks:
        raise ZeroSupport("no task outcomes")
    quality = {}
    for name, (correct, total) in tasks.items():
        if total <= 0:
            raise ZeroSupport(f"task {name} has no cases")
        if not 0 <= correct <= total:
            raise ScoreError(f"task {name}: {correct} of {total}")
        quality[name] = {"correct": correct, "total": total, "rate": correct / total}
    return quality


def score(corpus, candidate, record, *, embed_dim):
    split = record["split"]
    if split not in HELD_OUT:
        raise LeakageError(f"{split} bytes are not held out")
    corpus.check_vocabulary_sources(record["learned_families"])
    if record["corpus_sha256"] != corpus.digest:
        raise ScoreError("the record was made on a different frozen corpus")
    if record["vocabulary"] != candidate.identity():
        raise IncompatibleIds("the record was made with a different vocabulary")
    rows = {row["id"]: row for row in record["ranges"]}
    expected = corpus.ranges(split)
    if len(rows) != len(record["ranges"]) or set(rows) != {item.id for item in expected}:
        raise MissingBytes("the record's ranges are not exactly the split's ranges")
    groups, targets, size, nats = {}, 0, 0, 0.0
    for item in expected:
        value = _range_nats(candidate, item, rows[item.id])
        group = groups.setdefault(f"{item.language}/{item.task}", {"bytes": 0, "nats": 0.0})
        group["bytes"] += len(item.raw)
        group["nats"] += value
        targets += len(rows[item.id]["ids"])
        size += len(item.raw)
        nats += value
    for group in groups.values():
        group["bits_per_byte"] = group["nats"] / math.log(2) / group["bytes"]
    seconds = _positive(record["cost"]["seconds"], "seconds")
    memory = _positive(record["cost"]["peak_memory_bytes"], "peak_memory_bytes")
    return {
        "corpus_sha256": corpus.digest,
        "split": split,
        "scored_sha256": corpus.scored_digest(split),
        "vocabulary": record["vocabulary"],
        "backbone": record["backbone"],
        "nll_nats": nats,
        "bytes": size,
        "bits_per_byte": nats / math.log(2) / size,
        "groups": groups,
        "task_quality": _quality(record["tasks"]),
        "target_tokens": targets,
        "bytes_per_second": size / seconds,
        "target_tokens_per_second": targets / seconds,
        "cost": {"seconds": seconds, "peak_memory_bytes": memory},
        "embedding_work": {"lookups": targets, "scalar_reads": targets * embed_dim},
        "output_work": {"projections": targets,
                        "macs": targets * embed_dim * candidate.vocab_size},
    }


def _same_bytes(first, second):
    for key in ("corpus_sha256", "split", "scored_sha256", "bytes"):
        if first[key] != second[key]:
            raise ScoreError(f"the two scores differ in {key}: not the same held-out bytes")


def compare_scores(control, alternative):
    """Speed is judged in source bytes per second; a token rate alone proves nothing."""
    _same_bytes(control, alternative)
    by_bytes = alternative["bytes_per_second"] / control["bytes_per_second"]
    by_tokens = alternative["target_tokens_per_second"] / control["target_tokens_per_second"]
    if by_bytes > 1:
        speed = "faster"
    elif by_tokens > 1:
        speed = "rejected: more target tokens per second without more bytes per second"
    else:
        speed = "not faster"
    return {"bits_per_byte_change": alternative["bits_per_byte"] - control["bits_per_byte"],
            "byte_rate_ratio": by_bytes, "token_rate_ratio": by_tokens, "speed": speed}


def vocabulary_change_evidence(native, adapted):
    """Required before a pretrained checkpoint's tokenization changes (check 4).

    Both scores are on the same confirmation bytes with the same backbone, so only the vocabulary
    differs. It is evidence to review, not permission to change anything.
    """
    _same_bytes(native, adapted)
    if native["split"] != "confirmation":
        raise ScoreError("the evidence must be on confirmation bytes")
    if native["vocabulary"]["kind"] != "native":
        raise ScoreError("the first score must use the checkpoint's native vocabulary")
    if native["vocabulary"] == adapted["vocabulary"]:
        raise ScoreError("the vocabulary did not change")
    if native["backbone"] != adapted["backbone"]:
        raise ScoreError("backbone and vocabulary changes must be measured separately")
    return {"backbone": native["backbone"], "scored_sha256": native["scored_sha256"],
            "native": native["vocabulary"], "adapted": adapted["vocabulary"],
            **compare_scores(native, adapted)}
