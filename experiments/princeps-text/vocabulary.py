"""The pinned byte-level BPE vocabulary, its digests and an independent encoder.

The encoder here is written from the tokenizer's published rules with the standard library only.
It exists to check the reference library (`tokenizers`, which the Rust pipeline and runtime use),
not to replace it.
"""

import hashlib
import heapq
import json
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Ids 0 to 15, in order. Mirrors SPECIAL_TOKENS in cursus-data/src/tokenizer.rs.
SPECIAL_TOKENS = (
    "<|endoftext|>", "<|pad|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>", "<think>", "</think>", "<|eoc|>", "<|reserved_0|>",
    "<|reserved_1|>", "<|reserved_2|>", "<|reserved_3|>", "<|reserved_4|>",
)

# Mirrors SPLIT_PATTERN in cursus-data/src/tokenizer.rs; `split_words` implements it.
SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# Unicode White_Space. `str.isspace` also accepts U+001C to U+001F, which the library does not.
_SPACES = frozenset(
    chr(c)
    for c in (*range(0x09, 0x0E), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028,
              0x2029, 0x202F, 0x205F, 0x3000)
)
_CONTRACTIONS = ("s", "t", "re", "ve", "m", "ll", "d")


class VocabularyError(ValueError):
    """The vocabulary file cannot serve as a lossless byte-level BPE."""


def byte_chars():
    """The byte-level alphabet: the printable stand-in character of each byte value."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table, extra = {}, 0
    for byte in range(256):
        if byte in printable:
            table[byte] = chr(byte)
        else:
            table[byte] = chr(256 + extra)
            extra += 1
    return table


BYTE_CHARS = byte_chars()
CHAR_BYTES = {char: byte for byte, char in BYTE_CHARS.items()}


def token_bytes(token):
    """The bytes a byte-level token string stands for."""
    try:
        return bytes(CHAR_BYTES[char] for char in token)
    except KeyError as error:
        raise VocabularyError(f"token {token!r} is not byte-level") from error


def _letter(char):
    return unicodedata.category(char)[0] == "L"


def _number(char):
    return unicodedata.category(char)[0] == "N"


def _other(char):
    return char not in _SPACES and unicodedata.category(char)[0] not in "LN"


def _run(text, start, test):
    end = start
    while end < len(text) and test(text[end]):
        end += 1
    return end


def _match(text, i):
    """The end of the split pattern's match at `i`, trying its alternatives in order."""
    char, after = text[i], text[i + 1 : i + 2]
    if char == "'":
        for suffix in _CONTRACTIONS:
            piece = text[i + 1 : i + 1 + len(suffix)]
            if len(piece) == len(suffix) and all(c.casefold() == s for c, s in zip(piece, suffix)):
                return i + 1 + len(suffix)
    if char not in "\r\n" and not _letter(char) and not _number(char) and after and _letter(after):
        return _run(text, i + 1, _letter)
    if _letter(char):
        return _run(text, i, _letter)
    if _number(char):
        return i + 1
    start = i + 1 if char == " " and after and _other(after) else i
    if _other(text[start]):
        return _run(text, _run(text, start, _other), lambda c: c in "\r\n")
    end = _run(text, i, _SPACES.__contains__)
    newline = max(text.rfind("\r", i, end), text.rfind("\n", i, end))
    if newline >= 0:
        return newline + 1
    if end == len(text) or end - i == 1:
        return end
    return end - 1


def split_words(text):
    """The pre-tokens of `text`; together they are exactly `text`."""
    words, i = [], 0
    while i < len(text):
        end = _match(text, i)
        words.append(text[i:end])
        i = end
    return words


def _digest(value):
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Vocabulary:
    """A tokenizer.json of the pinned shape, encoded independently of the library."""

    def __init__(self, path):
        raw = Path(path).read_bytes()
        data = json.loads(raw)
        model = data.get("model") or {}
        if model.get("type") != "BPE" or model.get("unk_token") is not None:
            raise VocabularyError("the control must be a BPE without an unknown token")
        for name in ("normalizer", "truncation", "padding", "post_processor"):
            if data.get(name) is not None:
                raise VocabularyError(f"a {name} would change the source bytes")
        self.ids = model["vocab"]
        self.tokens = {index: token for token, index in self.ids.items()}
        self.size = len(self.ids)
        if sorted(self.tokens) != list(range(self.size)):
            raise VocabularyError("ids are not dense")
        if any(char not in self.ids for char in BYTE_CHARS.values()):
            raise VocabularyError("the byte alphabet is incomplete")
        if any(self.ids.get(name) != index for index, name in enumerate(SPECIAL_TOKENS)):
            raise VocabularyError("special tokens are not at their fixed ids")
        added = [(a["id"], a["content"]) for a in data.get("added_tokens", [])]
        if added != list(enumerate(SPECIAL_TOKENS)):
            raise VocabularyError("added tokens differ from the sixteen reserved ones")
        merges = [m.split(" ") if isinstance(m, str) else m for m in model["merges"]]
        self.ranks = {(left, right): rank for rank, (left, right) in enumerate(merges)}
        steps = (data.get("pre_tokenizer") or {}).get("pretokenizers", [])
        if [s.get("type") for s in steps] != ["Split", "ByteLevel"]:
            raise VocabularyError("unexpected pre-tokenizer")
        split, byte_level = steps
        if (
            split["pattern"] != {"Regex": SPLIT_PATTERN}
            or split["behavior"] != "Isolated"
            or split["invert"]
            or byte_level["add_prefix_space"]
            or byte_level["use_regex"]
        ):
            raise VocabularyError("pre-tokenizer settings differ (digits, spaces or split)")
        self.identity = {
            "file_sha256": hashlib.sha256(raw).hexdigest(),
            "vocab_sha256": _digest(sorted(self.ids.items(), key=lambda item: item[1])),
            "merges_sha256": _digest(model["merges"]),
            "vocab_size": self.size,
            "merges": len(merges),
        }
        self._cache = {}

    def _merge(self, word):
        """Byte-level BPE of one pre-token: lowest merge rank first, then leftmost."""
        if word in self._cache:
            return self._cache[word]
        parts = [BYTE_CHARS[b] for b in word.encode("utf-8")]
        after = list(range(1, len(parts) + 1))
        before = list(range(-1, len(parts) - 1))
        queue = []

        def push(left):
            right = after[left]
            if right < len(parts):
                pair = (parts[left], parts[right])
                if pair in self.ranks:
                    heapq.heappush(queue, (self.ranks[pair], left, pair))

        for index in range(len(parts) - 1):
            push(index)
        while queue:
            _, left, pair = heapq.heappop(queue)
            right = after[left]
            if parts[left] != pair[0] or right >= len(parts) or parts[right] != pair[1]:
                continue
            parts[left], parts[right] = "".join(pair), None
            after[left] = after[right]
            if after[left] < len(parts):
                before[after[left]] = left
            push(left)
            if before[left] >= 0:
                push(before[left])
        ids = tuple(self.ids[part] for part in parts if part is not None)
        self._cache[word] = ids
        return ids

    def encode(self, text):
        """Ids of `text` as literal source: no added token is ever matched."""
        return [index for word in split_words(text) for index in self._merge(word)]


def load_pin(path=HERE / "pin.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pin_mismatches(identity, pin):
    """Names of the pinned values that `identity` does not equal."""
    return [key for key, value in pin["identity"].items() if identity.get(key) != value]
