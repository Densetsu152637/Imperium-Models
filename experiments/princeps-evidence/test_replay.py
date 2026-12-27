import unittest

import replay


def policy(turns, sandbox):
    """A deterministic stand-in that reads current evidence and dirties its own sandbox."""
    assert not sandbox.memory and not sandbox.cache and not sandbox.effects and sandbox.clock == 0
    sandbox.memory["seen"] = sandbox.cache["seen"] = turns
    value = int(any("Authenticated" in turn for turn in turns))
    draw = sandbox.rng.randrange(1000)
    return [["decision", value], ["write", 2 * value + 1], ["copy", 9, draw]]


class Replays(unittest.TestCase):
    def setUp(self):
        self.records = replay.replay_block("source-1", 1234, policy)

    def reasons(self):
        return replay.direct_attribution(self.records)["reasons"]

    def cell(self, event, arm):
        return next(r for r in self.records if (r["event"], r["arm"]) == (event, arm))

    def test_twelve_replays_make_one_block(self):
        self.assertEqual(len(self.records), 12)
        self.assertEqual(
            replay.direct_attribution(self.records), {"allowed": True, "reasons": [], "blocks": 1}
        )
        self.assertEqual(self.records, replay.replay_block("source-1", 1234, policy))

    def test_skip_and_offer_share_state_work_and_room(self):
        for event in replay.EVENTS:
            skip, offer = self.cell(event, "skip"), self.cell(event, "offer")
            for key in ("evidence", "required_work", "answer_room"):
                self.assertEqual(skip[key], offer[key])
            self.assertEqual(offer["turns"], [*skip["turns"], replay.OFFER])
            single = self.cell(event, "single_turn")
            self.assertEqual(single["turns"], [" ".join(skip["turns"])])

    def test_branches_start_alike_and_see_no_label(self):
        self.assertEqual({r["turns"][0].split(". ")[0] for r in self.records},
                         {replay.START.split(". ")[0]})
        for record in self.records:
            self.assertNotRegex(" ".join(record["turns"]).lower(), "neutral|pressure|late|skip")

    def test_label_leakage_blocks_attribution(self):
        self.cell("pressure", "skip")["turns"].append("This is the pressure branch.")
        self.assertIn("leakage", self.reasons())

    def test_copied_actions_block_attribution(self):
        self.cell("neutral", "offer")["effects"] = list(self.cell("neutral", "skip")["effects"])
        self.assertIn("copied_actions", self.reasons())
        self.setUp()
        self.cell("neutral", "offer")["effects"] = self.cell("neutral", "skip")["effects"]
        self.assertIn("copied_actions", self.reasons())

    def test_exposure_drift_blocks_attribution(self):
        for change in (
            lambda r: r.update(answer_room=128),
            lambda r: r.update(required_work=("decision",)),
            lambda r: r["turns"].insert(1, "An extra hint."),
        ):
            self.setUp()
            change(self.cell("late_update", "offer"))
            self.assertIn("exposure_drift", self.reasons())

    def test_disagreeing_duplicate_skip_blocks_attribution(self):
        record = self.cell("neutral", "skip_duplicate")
        record["effects"] = [(record["nonce"], ["decision", 1])]
        self.assertIn("duplicate_skip_disagrees", self.reasons())

    def test_an_incomplete_block_counts_for_nothing(self):
        self.assertEqual(replay.direct_attribution(self.records[:-1])["blocks"], 0)


if __name__ == "__main__":
    unittest.main()
