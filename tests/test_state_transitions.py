from __future__ import annotations

import unittest

from scripts.analyze_state_transitions import build_links, build_transition_rows


class StateTransitionTest(unittest.TestCase):
    def test_recontamination_and_final_blocking(self) -> None:
        prompt = "question"
        rows = build_transition_rows(
            {prompt: {"accuracy": 1}},
            {prompt: {"param_accuracy": 0, "accuracy": 1}},
            {prompt: {"accuracy": 0}},
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["parameter_forgetting"], 1)
        self.assertEqual(rows[0]["memory_recontamination"], 1)
        self.assertEqual(rows[0]["final_blocking"], 1)

    def test_links_keep_zero_count_transitions(self) -> None:
        rows = [
            {
                "sft_agent": 1,
                "parameter_unlearning": 0,
                "unlearned_agent": 1,
                "ours": 0,
            }
        ]
        links = build_links(rows)
        self.assertEqual(len(links), 12)
        self.assertEqual(sum(link["count"] for link in links), 3)


if __name__ == "__main__":
    unittest.main()
