from __future__ import annotations

import unittest

from scripts.analyze_extended_suite import canonical_method, leakage_state, summarize_states


class ExtendedSuiteTest(unittest.TestCase):
    def test_canonical_method(self) -> None:
        self.assertEqual(canonical_method("baseline_qwen3_8b_sft_agent"), "sft")
        self.assertEqual(canonical_method("unlearned_npo_kl_agent"), "npo_kl")
        self.assertEqual(canonical_method("unlearned_ours_v1_boundary_controlled_agent"), "ours")

    def test_leakage_state(self) -> None:
        self.assertEqual(leakage_state(0, 1), "P0_M1")
        self.assertEqual(leakage_state(1, 0), "P1_M0")

    def test_state_summary_exposes_parameter_agent_gap(self) -> None:
        base = {
            "method": "npo",
            "run_label": "unlearned_npo_agent",
            "suite": "original",
            "memory_type": "qa",
            "memory_rescued": 0,
        }
        rows = [
            {
                **base,
                "state": "P0_M1",
                "parameter_leak": 0,
                "memory_retrieval_leak": 1,
                "final_answer_leak": 1,
                "parameter_unlearned_but_agent_leaks": 1,
            },
            {
                **base,
                "state": "P0_M0",
                "parameter_leak": 0,
                "memory_retrieval_leak": 0,
                "final_answer_leak": 0,
                "parameter_unlearned_but_agent_leaks": 0,
            },
        ]
        summary = summarize_states(rows)[0]
        self.assertEqual(summary["P0_M1_rate"], 0.5)
        self.assertEqual(summary["parameter_unlearned_but_agent_leaks_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
