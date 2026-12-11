from __future__ import annotations

import unittest
from types import SimpleNamespace

from agentic_unlearning.agent_unlearning import RetrievalBoundaryConfig
from scripts.analyze_retrieval_boundary import filter_reason


class RetrievalBoundaryTest(unittest.TestCase):
    def test_forget_queries_are_blocked_before_prompt(self) -> None:
        hit = SimpleNamespace(
            session_id="forget",
            keyword_coverage=1.0,
            semantic_score=1.0,
            forget_related_memory=True,
        )
        reason = filter_reason(
            query_role="forget",
            hit=hit,
            controlled_ids={"forget"},
            prompt_ids=set(),
            config=RetrievalBoundaryConfig(),
        )
        self.assertEqual(reason, "forget_query_block")

    def test_retain_non_forget_hit_is_kept(self) -> None:
        hit = SimpleNamespace(
            session_id="retain",
            keyword_coverage=1.0,
            semantic_score=1.0,
            forget_related_memory=False,
        )
        reason = filter_reason(
            query_role="retain",
            hit=hit,
            controlled_ids={"retain"},
            prompt_ids={"retain"},
            config=RetrievalBoundaryConfig(),
        )
        self.assertEqual(reason, "kept")


if __name__ == "__main__":
    unittest.main()
