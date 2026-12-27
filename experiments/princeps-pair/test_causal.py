"""Order, collisions, total error, causality and the text round trip (checks 1, 2, 3 and 5)."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

import evaluate  # puts princeps-text on the path
import candidates
import causal
import pairs
from pair_table import PairTable

SHAPE = {"dim": 16, "codes": 64}
VOCAB = 300


def model(kind="signed"):
    dictionary = 0.4 * np.random.default_rng(2).normal(size=(SHAPE["codes"], SHAPE["dim"]))
    return causal.Model(PairTable(kind, dictionary), VOCAB, seed=4)


def ids(count, seed=8):
    return [int(i) for i in np.random.default_rng(seed).integers(16, VOCAB, count)]


class Offline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blocks = evaluate.development_blocks(1234, 8)
        embed, cls.dictionary = evaluate.vectors(1234, **SHAPE)
        cls.embed = staticmethod(embed)
        cls.report = evaluate.compare_pairs(cls.blocks, cls.embed, cls.dictionary)

    def test_means_and_omission_are_blind_to_every_ambiguous_swap(self):
        for arm in ("omission", "mean", "sham"):
            row = self.report[arm]
            self.assertEqual((row["changed_swaps"], row["collisions"]), (0, row["unequal_swaps"]))
        signed = self.report["signed"]
        self.assertGreater(signed["changed_swaps"], 0)
        self.assertEqual(signed["changed_swaps"] + signed["collisions"], signed["unequal_swaps"])
        self.assertEqual(signed["spill_sse"], 0)

    def test_equal_id_swaps_change_nothing_and_each_pair_is_swapped(self):
        row = self.report["signed"]
        self.assertEqual(row["unequal_swaps"] + row["equal_id_swaps"], 8 * len(self.blocks))
        same = [tuple([20] * pairs.SPAN)]
        report = evaluate.compare_pairs(same, self.embed, self.dictionary)
        self.assertEqual((report["signed"]["equal_id_swaps"],
                          report["signed"]["equal_id_changes"]), (8, 0))

    def test_the_sham_matches_omission_in_output(self):
        self.assertEqual(self.report["sham"]["total_sse"], self.report["omission"]["total_sse"])

    def test_a_signed_permutation_of_features_changes_no_code(self):
        turn = pairs.signed_permutation(SHAPE["dim"], 11)
        turned = evaluate.compare_pairs(self.blocks, self.embed, self.dictionary, turn)
        for arm, row in self.report.items():
            self.assertEqual(turned[arm]["codes"], row["codes"])
            self.assertAlmostEqual(turned[arm]["total_sse"], row["total_sse"], delta=1e-3)

    def test_cues_order_sensitivity_and_collisions(self):
        cues = evaluate.compare_cues(self.blocks, self.embed)
        self.assertEqual(cues["signed"]["collisions"], 0)
        self.assertEqual(cues["signed"]["spill_sensitivity"], 0)
        for arm in ("omission", "mean", "signed_halves", "sham"):
            self.assertEqual(cues[arm]["collisions"], cues[arm]["unequal_swaps"], arm)
        self.assertGreater(cues["signed_halves"]["reversal_sensitivity"], 0)
        self.assertLess(cues["mean"]["reversal_sensitivity"], 1e-9)

    def test_a_gain_that_destroys_other_content_is_refused(self):
        good = {"mean": {"swap_sse": 10, "total_sse": 100, "spill_sse": 0},
                "omission": {"total_sse": 110},
                "signed": {"swap_sse": 5, "total_sse": 99, "spill_sse": 0, "equal_id_changes": 0}}
        self.assertEqual(evaluate.decide(good), [])
        for key, value in (("total_sse", 101), ("total_sse", 120), ("spill_sse", 1),
                           ("swap_sse", 10), ("equal_id_changes", 1)):
            bad = copy.deepcopy(good)
            bad["signed"][key] = value
            self.assertTrue(evaluate.decide(bad), key)

    def test_disposition_emits_a_disabled_table_or_none(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "signed.table"
            refused = evaluate.evaluate(
                **SHAPE, blocks=4, seeds=[1234], max_total_increase=-0.9, out=out)
            self.assertEqual((refused["disposition"], refused["table_sha256"]), ("negative", None))
            self.assertTrue(refused["reasons"])
            self.assertFalse(out.exists())
            result = evaluate.evaluate(**SHAPE, blocks=4, seeds=[1234, 1235], out=out)
            self.assertEqual(result["disposition"], "candidate, disabled until N-PILOT-RUN")
            self.assertEqual(result["reasons"], [])
            table = PairTable.from_bytes(out.read_bytes(), kind="signed", **SHAPE)
            self.assertEqual(table.digest, result["table_sha256"])


class Development(unittest.TestCase):
    def test_blocks_are_disjoint_across_fresh_seeds(self):
        first = evaluate.development_blocks(1234, 8)
        second = evaluate.development_blocks(1235, 8, set(first))
        self.assertFalse(set(first) & set(second))
        self.assertTrue(all(len(block) == pairs.SPAN for block in first + second))

    def test_the_admitted_shape_runs(self):
        result = evaluate.evaluate(dim=evaluate.ADMITTED["dim"], codes=evaluate.ADMITTED["codes"],
                                   blocks=2, seeds=[1236])
        self.assertEqual(result["shape"], evaluate.ADMITTED)

    def test_a_scaling_claim_needs_the_deployment_shape(self):
        def at(dim, codes):
            return {"disposition": "candidate", "shape": {"dim": dim, "codes": codes}}

        admitted, larger = at(256, 4096), at(512, 4096)
        claim = evaluate.scaling_claim(admitted, larger)
        self.assertEqual(claim["deployment"], larger["shape"])
        evaluate.scaling_claim(admitted, at(256, 8192))
        for first, second in ((admitted, None), (admitted, admitted),
                              (admitted, at(128, 4096)), (admitted, at(512, 2048)),
                              (admitted, {**larger, "disposition": "negative"}),
                              ({**admitted, "disposition": "negative"}, larger)):
            with self.assertRaises(evaluate.Disposition):
                evaluate.scaling_claim(first, second)


class Causal(unittest.TestCase):
    """Bit-for-bit: later or uncommitted material never reaches earlier features or logits."""

    def setUp(self):
        self.model = model()

    def run_one(self, state):
        return self.model.features(state), self.model.logits([state])[0]

    def assert_same(self, first, second, count=None):
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a[:count], b[:count])

    def test_partial_tails_and_span_boundaries(self):
        for count, nonzero in ((0, []), (31, []), (32, [31]), (33, [31, 32]), (63, range(31, 63)),
                               (64, range(31, 64))):
            features = self.model.features(causal.SpanState(ids(count)))
            self.assertEqual(list(np.flatnonzero(np.any(features != 0, axis=1))), list(nonzero))

    def test_the_feature_changes_logits_only_after_the_span_closes(self):
        state = causal.SpanState(ids(40))
        plain = self.model.embedding[state.ids] @ self.model.output
        logits = self.model.logits([state])[0]
        np.testing.assert_allclose(logits[:31], plain[:31])
        self.assertFalse(np.allclose(logits[31:], plain[31:]))

    def test_later_and_unfinished_ids_leave_earlier_logits_unchanged(self):
        base = ids(80)
        for position in (32, 63, 64, 70, 79):
            changed = list(base)
            changed[position] = 16 + (changed[position] - 15) % (VOCAB - 16)
            self.assert_same(self.run_one(causal.SpanState(base)),
                             self.run_one(causal.SpanState(changed)), position)

    def test_uncommitted_bytes_are_invisible(self):
        def session(tail):
            encoder = evaluate.tokenizer()
            model_ids = causal.CommittedText(candidates.StreamEncoder(encoder))
            model_ids.feed(b"the river is under the field again. " * 2)
            model_ids.commit()
            model_ids.feed(tail)
            return model_ids

        self.model = causal.Model(model().table, evaluate.tokenizer().vocab_size, seed=4)
        first, second = session(b"left node 1234 " * 3), session(b"right total 98 " * 5)
        self.assertGreater(len(first.state.ids), pairs.SPAN)
        self.assertEqual(first.state.ids, second.state.ids)
        self.assert_same(self.run_one(first.state), self.run_one(second.state))
        # The same tails do matter once committed, so the comparison above can fail.
        first.commit()
        second.commit()
        self.assertNotEqual(first.state.ids, second.state.ids)

    def test_rejected_drafts_edits_resets_and_restores(self):
        state = causal.SpanState(ids(31))
        before = self.run_one(state)
        draft = state.fork()
        draft.commit(ids(40, seed=9))
        self.assertEqual(len(draft.spans()), 2)
        self.assert_same(before, self.run_one(state))
        state.commit(ids(40, seed=10))
        state.truncate(31)
        self.assert_same(before, self.run_one(state))
        self.assertEqual(state.spans(), [])
        full = causal.SpanState(ids(70))
        self.assert_same(self.run_one(full), self.run_one(causal.SpanState(full.save())))
        chunked = causal.SpanState()
        for start in range(0, 70, 7):
            chunked.commit(ids(70)[start : start + 7])
        self.assertEqual(chunked.save(), full.save())
        full.reset()
        self.assertEqual((full.spans(), len(self.model.features(full))), ([], 0))

    def test_another_batch_member_changes_nothing(self):
        one = causal.SpanState(ids(48))
        first = self.model.logits([one, causal.SpanState(ids(48, seed=1))])[0]
        second = self.model.logits([one, causal.SpanState(ids(60, seed=2))])[0]
        np.testing.assert_array_equal(first, second)

    def test_framing_ids_do_not_count_toward_a_span(self):
        state = causal.SpanState([2, *ids(31), 3])
        self.assertEqual((len(state.ids), state.spans()), (31, []))

    def test_permuted_spans_change_signed_features_and_not_mean_features(self):
        span = ids(32)
        swapped = [int(i) for i in pairs.swap(span, 0)]
        signed, mean = model("signed"), model("mean")
        self.assertFalse(np.array_equal(signed.span_feature(span), signed.span_feature(swapped)))
        np.testing.assert_allclose(mean.span_feature(span), mean.span_feature(swapped))


class Text(unittest.TestCase):
    def test_the_feature_path_keeps_the_text_round_trip_byte_exact(self):
        encoder = evaluate.tokenizer()
        runner = causal.Model(model().table, encoder.vocab_size, seed=4)
        for text in ("def f(x):\n\treturn  x\n\n", "  \t \r\n  ", '{"a": [1, "\\n"]}',
                     "caf\xe9 cafe\U00000301 \U00004f60\U0000597d \U0001F469" * 3):
            raw = text.encode("utf-8")
            tokens = encoder.encode(raw)
            state = causal.SpanState(tokens)
            runner.logits([state])
            self.assertEqual(state.ids, tokens)
            self.assertEqual(encoder.decode(state.ids), raw)


if __name__ == "__main__":
    unittest.main()
