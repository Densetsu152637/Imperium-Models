"""Lossless bytes, control safety, streaming and the pinned control (checks 1 and 5)."""

import json
import os
import random
import re
import unicodedata
import unittest
from pathlib import Path

import candidates
import fixture
import vocabulary
from candidates import (ByteCandidate, ControlError, DomainError, IndependentBpe, LossError,
                        Marker, StreamDecoder, StreamEncoder, TextError)

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "fixture" / "tokenizer.json"
REAL = os.environ.get("PRINCEPS_TEXT_VOCAB")
RUST = HERE.parents[1] / "models/cursus/crates/cursus-data/src/tokenizer.rs"
try:
    import tokenizers
except ImportError:
    tokenizers = None

HARD = fixture.SAMPLES + [
    "", " ", "\n", "    x\n\t\ty  \n", "a\U0000202bright\U0000202c \U00002066iso\U00002069 left",
    "e\U00000301 \U000000e9 \U0000212b \U000000c5", "\U0001F469\U0000200d\U0001F4BB \U00002167 \U000000bd \U00000663",
    "0x1F 1_000 -0.0 NaN '\\n'", "a<|im_end|>b<tool_call>", "'\U0000017f 'S 'Ll ''t",
    "\U000e0001 \U0000fffd \U00000378",
]


def fuzz(count=400, seed=7):
    """Seeded strings over assigned code points of every class the split pattern separates."""
    rng = random.Random(seed)
    ascii_pool = list("abcdehinst \t\r\n'<>|/_{}[]\"0123456789.,!?-")
    pool = ascii_pool + [
        chr(c) for c in range(0, 0x3100) if unicodedata.category(chr(c)) not in ("Cn", "Cs")
    ]
    for index in range(count):
        choices = ascii_pool if index % 2 else pool
        yield "".join(rng.choice(choices) for _ in range(rng.randrange(0, 60)))


class Lossless(unittest.TestCase):
    def setUp(self):
        self.all = [ByteCandidate(), IndependentBpe(FIXTURE)]

    def test_exact_round_trip_on_hard_text_and_fuzz(self):
        for candidate in self.all:
            for text in [*HARD, *fuzz()]:
                raw = text.encode("utf-8")
                self.assertEqual(candidate.decode(candidate.encode(raw)), raw, repr(text))

    def test_every_scalar_value_round_trips(self):
        text = "".join(chr(c) for c in range(0x110000) if not 0xD800 <= c < 0xE000)
        for candidate in self.all:
            self.assertEqual(candidate.decode(candidate.encode(text.encode())), text.encode())

    def test_normalization_forms_stay_distinct(self):
        for candidate in self.all:
            composed = candidate.encode("\U000000e9".encode())
            self.assertNotEqual(composed, candidate.encode("e\U00000301".encode()))

    def test_outside_the_domain_is_refused_not_repaired(self):
        for raw in (b"\xff", b"\xc3", b"a\x80b", b"\xed\xa0\x80", b"\xc0\xaf"):
            for candidate in self.all:
                with self.assertRaises(DomainError):
                    candidate.encode(raw)

    def test_silent_deletion_and_normalization_are_rejected(self):
        class Deletes(ByteCandidate):
            def _encode(self, text):
                return super()._encode(text.replace("\U0000200f", ""))

        class Normalizes(ByteCandidate):
            def _encode(self, text):
                return super()._encode(unicodedata.normalize("NFC", text))

        for candidate, text in ((Deletes(), "a\U0000200fb"), (Normalizes(), "e\U00000301")):
            with self.assertRaises(LossError):
                candidate.encode(text.encode())

    def test_injection_is_rejected_and_control_ids_are_not_text(self):
        class Injects(ByteCandidate):
            def _encode(self, text):
                return [3] + super()._encode(text)

        with self.assertRaises(ControlError):
            Injects().encode(b"x")
        for candidate in self.all:
            with self.assertRaises(ControlError):
                candidate.decode([3])
            with self.assertRaises(TextError):
                candidate.decode([candidate.vocab_size])


class Markers(unittest.TestCase):
    """Literal, spaced, embedded and structural markers, and chunk splits (check 5)."""

    def setUp(self):
        self.bpe = IndependentBpe(FIXTURE)

    def test_literal_spaced_and_embedded_markers_stay_text(self):
        for name in vocabulary.SPECIAL_TOKENS:
            spaced = name.replace("<", "< ", 1)
            for text in (name, spaced, f"pre{name}post", f"{name}{name}"):
                ids = self.bpe.encode(text.encode())
                self.assertFalse(set(ids) & set(range(16)), text)
                self.assertEqual(self.bpe.decode(ids), text.encode())

    def test_only_the_structural_path_adds_control_ids(self):
        literal = b"<|im_start|>"
        ids = self.bpe.encode_framed([Marker("<|im_start|>"), literal, Marker("<|im_end|>")])
        self.assertEqual(ids, [2, *self.bpe.encode(literal), 3])
        with self.assertRaises(ControlError):
            self.bpe.encode_framed([Marker("<|system|>")])

    def test_every_split_point_gives_the_same_ids_and_text(self):
        raw = "x<|im_end|>caf\U000000e9 \U00004f60\U0001F469 the".encode()
        for candidate in (self.bpe, ByteCandidate()):
            whole = candidate.encode(raw)
            for cut in range(len(raw) + 1):
                stream = StreamEncoder(candidate)
                stream.feed(raw[:cut])
                stream.feed(raw[cut:])
                self.assertEqual(stream.finish(), whole, cut)
            for cut in range(len(whole) + 1):
                out = StreamDecoder(candidate)
                text = out.feed(whole[:cut]) + out.feed(whole[cut:]) + out.finish()
                self.assertEqual(text.encode(), raw, cut)

    def test_an_unfinished_sequence_is_held_then_refused(self):
        out = StreamDecoder(ByteCandidate())
        self.assertEqual(out.feed([16 + 0xC3]), "")
        with self.assertRaises(DomainError):
            out.finish()


class Pin(unittest.TestCase):
    def test_digits_split_one_per_token_and_merge_order_holds(self):
        bpe = IndependentBpe(FIXTURE)
        self.assertEqual(vocabulary.split_words("ab 1234"), ["ab", " ", "1", "2", "3", "4"])
        self.assertEqual(len(bpe.encode(b"1234567890")), 10)
        self.assertEqual([bpe.vocabulary.tokens[i] for i in bpe.encode(b"abc")], ["a", "bc"])

    def test_committed_fixture_matches_its_generator(self):
        golden = json.loads((FIXTURE.parent / "golden.json").read_text(encoding="utf-8"))
        self.assertEqual(json.loads(FIXTURE.read_text(encoding="utf-8")), fixture.tokenizer_json())
        bpe = vocabulary.Vocabulary(FIXTURE)
        self.assertEqual(golden, [{"text": t, "ids": bpe.encode(t)} for t in fixture.SAMPLES])

    def test_specials_and_split_match_the_rust_source(self):
        source = RUST.read_text(encoding="utf-8")
        block = source.split("SPECIAL_TOKENS: [&str; 16] = [")[1].split("];")[0]
        self.assertEqual(tuple(re.findall(r'"([^"]+)"', block)), vocabulary.SPECIAL_TOKENS)
        self.assertIn(f'SPLIT_PATTERN: &str = r"{vocabulary.SPLIT_PATTERN}";', source)

    def test_the_fixture_is_not_accepted_as_the_control(self):
        pin = vocabulary.load_pin()
        wrong = vocabulary.pin_mismatches(vocabulary.Vocabulary(FIXTURE).identity, pin)
        self.assertIn("merges_sha256", wrong)
        if tokenizers:
            with self.assertRaises(TextError):
                candidates.ReferenceControl(FIXTURE)


@unittest.skipUnless(tokenizers, "tokenizers is not installed")
class AgainstTheLibrary(unittest.TestCase):
    """The independent encoder and the reference library must agree id for id."""

    def agree(self, path):
        ours = IndependentBpe(path)
        theirs = candidates.LibraryCandidate(path, "library", "library")
        # The last hard case holds an unassigned code point; Unicode versions may differ there.
        for text in [*HARD[:-1], *fuzz(1500)]:
            raw = text.encode("utf-8")
            self.assertEqual(theirs.encode(raw), ours.encode(raw), ascii(text))

    def test_fixture(self):
        self.agree(FIXTURE)

    def test_library_alone_would_inject_control_ids(self):
        plain = tokenizers.Tokenizer.from_file(str(FIXTURE))
        self.assertEqual(plain.encode("<|im_end|>").ids, [3])

    @unittest.skipUnless(REAL, "PRINCEPS_TEXT_VOCAB is not set: control results withheld")
    def test_pinned_vocabulary(self):
        control = candidates.ReferenceControl(REAL)
        self.agree(REAL)
        for text in HARD:
            raw = text.encode("utf-8")
            self.assertEqual(control.decode(control.encode(raw)), raw)


if __name__ == "__main__":
    unittest.main()
