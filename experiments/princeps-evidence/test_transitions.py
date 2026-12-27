import unittest

import cases
import scorer
from transitions import Pair, active_sets, cohorts, transitions


def pairs(codes="11 11 10 01 00 00"):
    return [Pair(f"s{i}", code[0] == "1", code[1] == "1") for i, code in enumerate(codes.split())]


class Transitions(unittest.TestCase):
    def test_both_endpoints_three_of_six_with_one_spoiled_and_one_repaired(self):
        result = transitions(pairs())
        self.assertEqual((result["before"], result["after"]), ([3, 6], [3, 6]))
        self.assertEqual((result["spoiled"], result["repaired"]), (1, 1))
        self.assertEqual(result["retained_given_right"], [2, 3])
        self.assertEqual(result["repaired_given_wrong"], [1, 3])
        self.assertEqual((result["common"], result["net_gain"]), (6, 0.0))

    def test_empty_support_is_undefined(self):
        result = transitions([])
        self.assertIsNone(result["net_gain"])
        self.assertIsNone(result["retained_given_right"])
        self.assertIsNone(result["repaired_given_wrong"])
        self.assertIsNone(transitions([Pair("a", None, True)])["net_gain"])

    def test_offer_nonuse_earns_nothing(self):
        result = transitions([Pair("a", False, False, used=False), Pair("b", True, True, used=True)])
        self.assertEqual((result["offer_unused"], result["repaired"]), (1, 0))

    def test_a_hypothetical_continuation_is_never_credited(self):
        # An exit keeps the verified state even if a better answer is asserted afterwards.
        result = transitions([Pair("a", False, True, verified_exit=True)])
        self.assertEqual((result["after"], result["repaired"], result["verified_exits"]),
                         ([0, 1], 0, 1))

    def test_missed_deadline_fails_and_absent_receipt_is_missing(self):
        late = transitions([Pair("a", True, True, deadline_met=False)])
        self.assertEqual((late["after"], late["spoiled"], late["missed_deadlines"]), ([0, 1], 1, 1))
        lost = transitions([Pair("a", True, True, receipt=False), Pair("b", True, True)])
        self.assertEqual((lost["after"], lost["common"], lost["absent_receipts"]), (None, 1, 1))

    def test_shrinking_active_sets_are_never_imputed(self):
        steps = [{"a": True, "b": True, "c": False}, {"b": True, "c": True}, {"c": None}, {}]
        exits = {"a": 1, "b": 2, "c": 3}
        self.assertEqual(active_sets(steps, exits), [[2, 3], [2, 2], None, [0, 0]])
        with self.assertRaises(ValueError):
            active_sets([{"a": True}, {"a": True}], {"a": 1})

    def test_joint_starts_differ_from_arm_specific_starts(self):
        found = cohorts({"a": True, "b": True, "c": False}, {"a": False, "b": True, "c": True})
        self.assertEqual(found, {"left": ["a", "b"], "right": ["b", "c"], "joint": ["b"]})


class Authority(unittest.TestCase):
    """Replace a record with the same value, then withdraw the replacement."""

    EVENTS = (
        {"id": "e1", "actor": "register", "change": "replace", "target": "a", "bit": 0},
        {"id": "e2", "actor": "register", "change": "withdraw", "target": "e1"},
    )

    def states(self, initial):
        world = {"initial": initial, "grants": cases.GRANTS, "events": self.EVENTS}
        return [(state.answer, state.sources) for state in scorer.resolve(world)]

    def test_copied_backup_loses_support_and_independent_backup_survives(self):
        # As in the pinned model, a copy adds no support, so only "a" backs the copied case.
        copied = self.states({"a": 0})
        independent = self.states({"a": 0, "b": 0})
        self.assertEqual(copied, [("0", ("a",)), ("0", ("e1",)), ("empty", ())])
        self.assertEqual(independent, [("0", ("a", "b")), ("0", ("b", "e1")), ("0", ("b",))])


if __name__ == "__main__":
    unittest.main()
