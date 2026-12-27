"""Candidate interface, version 1: lossless encoding of literal source bytes.

Supported byte domain: any valid UTF-8 byte string (every scalar value, including NUL, other
controls, byte order marks and unassigned code points). Anything else is refused, never repaired.
Literal bytes never become control ids; only the caller's structural path (`Marker`) adds them.
"""

import codecs
from dataclasses import dataclass

import vocabulary

INTERFACE_VERSION = 1
BYTE_CONTROLS = len(vocabulary.SPECIAL_TOKENS)


class TextError(ValueError):
    pass


class DomainError(TextError):
    """The input is outside the supported byte domain."""


class LossError(TextError):
    """Decoding the ids does not give back the source bytes."""


class ControlError(TextError):
    """A control id came from literal text, or appeared where text was expected."""


@dataclass(frozen=True)
class Marker:
    """Trusted structural framing, named by a reserved token. It covers no source bytes."""

    name: str


class Candidate:
    """Subclasses set `name`, `kind`, `vocab_size`, `controls` (name to id) and `engine`."""

    name = kind = engine = ""
    vocab_size = 0
    controls = {}
    control = False  # only the verified pinned vocabulary is the control

    def _encode(self, text):
        raise NotImplementedError

    def _decode(self, ids):
        raise NotImplementedError

    def identity(self):
        return {"interface": INTERFACE_VERSION, "name": self.name, "kind": self.kind,
                "engine": self.engine, "vocab_size": self.vocab_size}

    def decode(self, ids):
        """The source bytes of text ids."""
        controls = set(self.controls.values())
        for index in ids:
            if not 0 <= index < self.vocab_size:
                raise TextError(f"id {index} is outside the vocabulary of {self.name}")
            if index in controls:
                raise ControlError(f"control id {index} is not text")
        return self._decode(ids)

    def encode(self, raw):
        """Ids of literal `raw` bytes, checked to round trip and to hold no control id."""
        try:
            text = bytes(raw).decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise DomainError(f"not valid UTF-8 at byte {error.start}") from error
        ids = self._encode(text)
        if set(ids) & set(self.controls.values()):
            raise ControlError(f"{self.name} turned literal text into a control id")
        if self.decode(ids) != bytes(raw):
            raise LossError(f"{self.name} did not round trip the source bytes")
        return ids

    def encode_framed(self, segments):
        """Encode `bytes` as literal text and each `Marker` as its reserved id."""
        ids = []
        for segment in segments:
            if isinstance(segment, Marker):
                if segment.name not in self.controls:
                    raise ControlError(f"{self.name} has no marker {segment.name!r}")
                ids.append(self.controls[segment.name])
            else:
                ids.extend(self.encode(segment))
        return ids


class ByteCandidate(Candidate):
    """One id per byte after the reserved ids: the trivial lossless comparison."""

    name, kind, engine = "raw-bytes", "bytes", "builtin"
    vocab_size = BYTE_CONTROLS + 256
    controls = {name: index for index, name in enumerate(vocabulary.SPECIAL_TOKENS)}

    def _encode(self, text):
        return [BYTE_CONTROLS + byte for byte in text.encode("utf-8")]

    def _decode(self, ids):
        return bytes(index - BYTE_CONTROLS for index in ids)


class IndependentBpe(Candidate):
    """The pinned-shape BPE through this directory's own encoder: a check, never the control."""

    kind, engine = "independent-bpe", "independent"

    def __init__(self, path, name="independent-bpe"):
        self.name = name
        self.vocabulary = vocabulary.Vocabulary(path)
        self.vocab_size = self.vocabulary.size
        self.controls = {token: index for index, token in enumerate(vocabulary.SPECIAL_TOKENS)}

    def identity(self):
        return {**super().identity(), **self.vocabulary.identity}

    def _encode(self, text):
        return self.vocabulary.encode(text)

    def _decode(self, ids):
        return b"".join(vocabulary.token_bytes(self.vocabulary.tokens[i]) for i in ids)


class LibraryCandidate(Candidate):
    """A `tokenizer.json` run by the `tokenizers` library: the reference or a checkpoint's own.

    Every added token, special or not, counts as a control: literal text that the library would
    turn into one is refused.
    """

    engine = "tokenizers"

    def __init__(self, path, name, kind):
        from tokenizers import Tokenizer, __version__

        self.name, self.kind, self.path = name, kind, str(path)
        self._tokenizer = Tokenizer.from_file(str(path))
        if self._tokenizer.truncation or self._tokenizer.padding:
            raise TextError(f"{name}: truncation or padding would change the source")
        if self._tokenizer.normalizer is not None:
            raise TextError(f"{name}: a normalizer would change the source bytes")
        self._tokenizer.encode_special_tokens = True
        self.version = __version__
        self.vocab_size = self._tokenizer.get_vocab_size(with_added_tokens=True)
        self.controls = {
            token.content: index
            for index, token in self._tokenizer.get_added_tokens_decoder().items()
        }
        self._byte_level = type(self._tokenizer.decoder).__name__ == "ByteLevel"

    def identity(self):
        return {**super().identity(), "library_version": self.version}

    def _encode(self, text):
        return self._tokenizer.encode(text, add_special_tokens=False).ids

    def _decode(self, ids):
        if self._byte_level:
            # The library's own decoder replaces a split UTF-8 sequence, so map bytes directly.
            return b"".join(
                vocabulary.token_bytes(self._tokenizer.id_to_token(i)) for i in ids
            )
        return self._tokenizer.decode(list(ids), skip_special_tokens=False).encode("utf-8")


class ReferenceControl(LibraryCandidate):
    """The pinned 32k byte BPE. Construction fails unless the file matches the pin."""

    control = True

    def __init__(self, path, pin=None):
        pin = pin or vocabulary.load_pin()
        pinned = vocabulary.Vocabulary(path)
        wrong = vocabulary.pin_mismatches(pinned.identity, pin)
        if wrong:
            raise TextError(f"not the pinned vocabulary ({', '.join(wrong)} differ)")
        super().__init__(path, pin["name"], "reference")
        self.pinned = pinned.identity

    def identity(self):
        return {**super().identity(), **self.pinned}


class StreamEncoder:
    """Buffers chunks and encodes once at the real boundary, so chunking cannot change ids."""

    def __init__(self, candidate):
        self._candidate, self._buffer = candidate, bytearray()

    def feed(self, chunk):
        self._buffer += chunk

    def finish(self):
        raw = bytes(self._buffer)
        self._buffer.clear()
        return self._candidate.encode(raw)


class StreamDecoder:
    """Turns ids into text as they arrive, holding back an unfinished UTF-8 sequence."""

    def __init__(self, candidate):
        self._candidate = candidate
        self._text = codecs.getincrementaldecoder("utf-8")("strict")

    def feed(self, ids):
        return self._step(self._candidate.decode(ids), False)

    def finish(self):
        return self._step(b"", True)

    def _step(self, raw, final):
        try:
            return self._text.decode(raw, final)
        except UnicodeDecodeError as error:
            raise DomainError("the id stream is not valid UTF-8") from error


def build(spec):
    """A candidate from its JSON spec: `{"kind": ..., "path": ..., "name": ...}`."""
    kind = spec["kind"]
    if kind == "bytes":
        return ByteCandidate()
    if kind == "reference":
        return ReferenceControl(spec["path"])
    if kind == "independent-bpe":
        return IndependentBpe(spec["path"], spec.get("name", kind))
    if kind in ("library", "native"):
        return LibraryCandidate(spec["path"], spec["name"], kind)
    raise TextError(f"unknown candidate kind {kind!r}")
