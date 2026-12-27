"""A hashed, opt-in pair table: nearest-code search, two synthesis paths, STE gradients.

Declared estimator: straight-through. Forward adds `g * S @ E[q(A x / g)]`; backward treats the
quantizer `q` as the identity, so the surrogate is `S A x` and its input gradient `A^T S^T c` for
a cotangent `c`. The dictionary gradient is exact for fixed labels.
"""

import hashlib
import json

import numpy as np

import pairs

VERSION = 1
KINDS = ("mean", "signed")


class TableError(ValueError):
    """An incompatible, damaged or non-finite table or input."""


class InvalidLabel(TableError):
    pass


def _finite(array, name):
    if not np.isfinite(array).all():
        raise TableError(f"{name} holds a non-finite value")
    return array


class PairTable:
    def __init__(self, kind, dictionary, gain=pairs.GAIN):
        if kind not in KINDS:
            raise TableError(f"unknown table kind {kind!r}")
        dictionary = np.array(dictionary, dtype="<f4")
        if dictionary.ndim != 2 or min(dictionary.shape) < 1:
            raise TableError("the dictionary must be codes x dim")
        if not (np.isfinite(gain) and gain > 0):
            raise TableError("the gain must be positive")
        self.kind, self.gain = kind, float(gain)
        self.dictionary = _finite(dictionary, "the dictionary")
        self.dictionary.setflags(write=False)
        self.codes, self.dim = dictionary.shape
        self.analysis, self.synthesis = pairs.analysis(kind), pairs.synthesis(kind)

    def header(self):
        return {"version": VERSION, "kind": self.kind, "gain": self.gain, "codes": self.codes,
                "dim": self.dim, "span": pairs.SPAN,
                "ambiguous_starts": list(pairs.AMBIGUOUS_STARTS)}

    @property
    def digest(self):
        head = json.dumps(self.header(), sort_keys=True).encode()
        return hashlib.sha256(head + self.dictionary.tobytes()).hexdigest()

    def _span(self, rows):
        rows = np.asarray(rows, dtype=np.float64)
        if rows.shape != (pairs.SPAN, self.dim):
            raise TableError(f"expected {pairs.SPAN} x {self.dim}, got {rows.shape}")
        return _finite(rows, "the input")

    def labels(self, residual):
        """The nearest gain-scaled code for each of the 16 pairs; ties take the lowest index."""
        query = self.analysis @ self._span(residual)
        scaled = self.gain * self.dictionary.astype(np.float64)
        distance = np.sum(scaled**2, axis=1) - 2.0 * (query @ scaled.T)
        return np.argmin(distance, axis=1)

    def check_labels(self, labels):
        labels = np.asarray(labels)
        if labels.shape != (pairs.SPAN // 2,) or not np.issubdtype(labels.dtype, np.integer):
            raise InvalidLabel("expected 16 integer labels")
        if labels.min() < 0 or labels.max() >= self.codes:
            raise InvalidLabel(f"labels must be 0 to {self.codes - 1}")
        return labels

    def _accumulate(self, out, accumulator):
        if accumulator is None:
            return out
        return self._span(accumulator) + out

    def lookup(self, labels, accumulator=None):
        """Synthesis by indexed gather, one pair at a time."""
        labels = self.check_labels(labels)
        out = np.zeros((pairs.SPAN, self.dim))
        for pair, label in enumerate(labels):
            value = self.gain * self.dictionary[label].astype(np.float64)
            signed = self.kind == "signed" and 2 * pair in pairs.AMBIGUOUS_STARTS
            out[2 * pair] = value
            out[2 * pair + 1] = -value if signed else value
        return self._accumulate(out, accumulator)

    def matrix(self, labels, accumulator=None):
        """The independent path: one-hot rows times the dictionary, then the synthesis matrix."""
        onehot = np.eye(self.codes)[self.check_labels(labels)]
        codes = onehot @ (self.gain * self.dictionary.astype(np.float64))
        return self._accumulate(self.synthesis @ codes, accumulator)

    def input_gradient(self, cotangent):
        return self.analysis.T @ (self.synthesis.T @ self._span(cotangent))

    def dictionary_gradient(self, labels, cotangent):
        per_pair = self.gain * (self.synthesis.T @ self._span(cotangent))
        gradient = np.zeros((self.codes, self.dim))
        np.add.at(gradient, self.check_labels(labels), per_pair)
        return gradient

    def to_bytes(self):
        head = {**self.header(), "sha256": self.digest, "enabled": False}
        return json.dumps(head, sort_keys=True).encode() + b"\n" + self.dictionary.tobytes()

    @classmethod
    def from_bytes(cls, data, *, kind, codes, dim, gain=pairs.GAIN):
        """Load a checkpoint that must match what the caller expects, field for field."""
        head, _, body = data.partition(b"\n")
        try:
            head = json.loads(head)
            digest = head.pop("sha256")
            enabled = head.pop("enabled")
        except (ValueError, KeyError, AttributeError) as error:
            raise TableError("not a pair table") from error
        expected = {"version": VERSION, "kind": kind, "gain": float(gain), "codes": codes,
                    "dim": dim, "span": pairs.SPAN,
                    "ambiguous_starts": list(pairs.AMBIGUOUS_STARTS)}
        if head != expected or enabled is not False:
            raise TableError("incompatible table")
        if len(body) != 4 * codes * dim:
            raise TableError("the table body has the wrong size")
        table = cls(kind, np.frombuffer(body, dtype="<f4").reshape(codes, dim), gain)
        if table.digest != digest:
            raise TableError("the table does not match its hash")
        return table
