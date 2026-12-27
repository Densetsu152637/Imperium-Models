import copy
import unittest

import isolation
from isolation import CHANNELS, Contamination


class Canary(unittest.TestCase):
    def test_an_independent_case_sees_no_canary_in_any_channel(self):
        isolation.require_isolated(lambda previous: isolation.fresh_state(), "canary-7f3a")

    def test_a_runner_that_carries_any_one_channel_is_caught(self):
        for channel in CHANNELS:
            with self.subTest(channel):
                def carry(previous, kept=channel):
                    return {**isolation.fresh_state(), kept: copy.copy(previous[kept])}

                self.assertEqual(isolation.canary_leaks(carry, "canary-7f3a"), (channel,))
                with self.assertRaisesRegex(Contamination, channel):
                    isolation.require_isolated(carry, "canary-7f3a")

    def test_a_runner_that_drops_a_channel_from_its_account_is_refused(self):
        with self.assertRaises(Contamination):
            isolation.canary_leaks(lambda previous: {"files": []}, "canary-7f3a")


class References(unittest.TestCase):
    def test_the_evaluation_index_is_frozen(self):
        documents = {"atlas": "The north pier faces the harbour."}
        index, frozen = isolation.freeze_index(documents)
        isolation.require_frozen(index, frozen)
        with self.assertRaises(TypeError):
            index["extra"] = "added during evaluation"
        with self.assertRaises(Contamination):
            isolation.require_frozen({**documents, "extra": "added"}, frozen)

    def test_shared_reference_material_may_not_hold_an_answer(self):
        answers = {"task-1": "Forty-seven crates"}
        isolation.require_no_answers({"atlas": "The orchard grows pears."}, answers)
        with self.assertRaises(Contamination):
            isolation.require_no_answers({"note": "Total: FORTY-SEVEN  crates."}, answers)
        with self.assertRaisesRegex(Contamination, "empty answer key"):
            isolation.require_no_answers({"note": "anything"}, {"task-1": " "})

    def test_the_million_token_case_uses_no_external_memory(self):
        case = {
            "input_tokens": 1_000_000, "reply_allowance": 4096, "evidence_offsets": [12, 999_000],
            "external": dict.fromkeys(isolation.EXTERNAL_MEMORY, False),
        }
        isolation.require_long_context_case(case)
        broken = [
            {**case, "input_tokens": 999_999},
            {**case, "reply_allowance": 0},
            {**case, "evidence_offsets": [1_000_000]},
            {**case, "external": {}},
            *({**case, "external": {**case["external"], path: True}}
              for path in isolation.EXTERNAL_MEMORY),
        ]
        for item in broken:
            with self.assertRaises(Contamination):
                isolation.require_long_context_case(item)


if __name__ == "__main__":
    unittest.main()
