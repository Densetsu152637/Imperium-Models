"""Compares candidates on identical source bytes, by language and task (checks 2 and 4)."""

import json
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import candidates
from corpus import LeakageError

CONTEXT_BUDGETS = (2048, 16384)


class ComparisonError(ValueError):
    pass


def peak_rss_bytes():
    """This process's peak resident memory."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t)
                for name in ("peak_working_set", "working_set", "a", "b", "c", "d", "e", "f")
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        query = kernel.K32GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters(cb=ctypes.sizeof(Counters))
        if not query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.peak_working_set
    status = Path("/proc/self/status")
    if status.exists():  # ru_maxrss would carry the parent's peak across exec
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _memory_of(spec, texts):
    """Peak memory of a fresh process that loads `spec` and encodes and decodes `texts`."""
    done = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        input=json.dumps({"spec": spec, "texts": texts}), capture_output=True, text=True,
        encoding="utf-8", check=True)
    return int(done.stdout)


def vocabulary_cost(vocab_size, embed_dim, tied_output):
    """Parameters that depend on the vocabulary."""
    embedding = vocab_size * embed_dim
    return {"vocab_size": vocab_size, "embed_dim": embed_dim, "embedding_params": embedding,
            "output_params": 0 if tied_output else embedding}


def _timed(action, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        action()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def _group(candidate, ranges, budgets, repeats):
    size = sum(len(r.raw) for r in ranges)
    encoded = [candidate.encode(r.raw) for r in ranges]  # checks round trip and controls
    texts = [r.raw.decode("utf-8") for r in ranges]
    coverage = {}
    for budget in budgets:
        covered = 0
        for item, ids in zip(ranges, encoded):
            prefix = candidate.decode(ids[:budget])
            if not item.raw.startswith(prefix):
                raise candidates.LossError(f"{item.id}: a context prefix is not a source prefix")
            covered += len(prefix)
        coverage[str(budget)] = covered / size
    tokens = sum(map(len, encoded))
    return {
        "ranges": len(ranges),
        "bytes": size,
        "tokens": tokens,
        "tokens_per_byte": tokens / size,
        "exact_round_trip": True,
        "context_coverage": coverage,
        "encode_seconds": _timed(lambda: [candidate._encode(t) for t in texts], repeats),
        "decode_seconds": _timed(lambda: [candidate._decode(i) for i in encoded], repeats),
    }


def _candidate_report(spec, candidate, groups, options):
    report = {"identity": candidate.identity(), "control": candidate.control, "status": "ok",
              "groups": {}}
    for name, ranges in sorted(groups.items()):
        row = _group(candidate, ranges, options["budgets"], options["repeats"])
        if options["memory"]:
            row["peak_rss_bytes"] = _memory_of(spec, [r.raw.decode("utf-8") for r in ranges])
        report["groups"][name] = row
    tokens = sum(row["tokens"] for row in report["groups"].values())
    cost = vocabulary_cost(candidate.vocab_size, options["embed_dim"], options["tied_output"])
    cost["embedding_lookups"] = tokens
    cost["output_macs"] = tokens * options["embed_dim"] * candidate.vocab_size
    report["cost"] = cost
    return report


def _require_native_control(checkpoint, specs):
    """A checkpoint with its own vocabulary is compared natively and against the 32k reference."""
    if not checkpoint or not checkpoint["own_vocabulary"]:
        return
    if not any(s["kind"] == "native" and s.get("checkpoint") == checkpoint["id"] for s in specs):
        raise ComparisonError(f"checkpoint {checkpoint['id']} has no native control")
    if not any(s["kind"] == "reference" for s in specs):
        raise ComparisonError("the 32k byte BPE reference must stay in the comparison")


def compare(corpus, specs, split, *, embed_dim, tied_output=False, budgets=CONTEXT_BUDGETS,
            repeats=3, memory=True, checkpoint=None):
    """Every spec declares `learned_families`, the corpus families its vocabulary learned from."""
    if split == "train":
        raise LeakageError("train bytes are never scored")
    _require_native_control(checkpoint, specs)
    ranges = corpus.ranges(split)
    groups = defaultdict(list)
    for item in ranges:
        groups[f"{item.language}/{item.task}"].append(item)
    options = {"embed_dim": embed_dim, "tied_output": tied_output, "budgets": budgets,
               "repeats": repeats, "memory": memory}
    reports, control = [], "withheld: no verified pinned vocabulary was supplied"
    for spec in specs:
        try:
            corpus.check_vocabulary_sources(spec.get("learned_families"))
            candidate = candidates.build(spec)
            report = _candidate_report(spec, candidate, groups, options)
            if candidate.control:
                control = candidate.name
        except (ValueError, OSError, ImportError) as error:
            report = {"identity": {"kind": spec["kind"], "name": spec.get("name", spec["kind"])},
                      "control": False, "status": "rejected",
                      "reason": f"{type(error).__name__}: {error}"}
            if spec["kind"] == "reference":
                control = f"withheld: {error}"
        reports.append(report)
    return {
        "interface": candidates.INTERFACE_VERSION,
        "corpus_sha256": corpus.digest,
        "split": split,
        "scored_sha256": corpus.scored_digest(split),
        "scored_bytes": sum(len(r.raw) for r in ranges),
        "control": control,
        "candidates": reports,
    }


def _memory_worker():
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    candidate = candidates.build(request["spec"])
    for text in request["texts"]:
        candidate.decode(candidate.encode(text.encode("utf-8")))
    print(peak_rss_bytes())


if __name__ == "__main__":
    _memory_worker()
