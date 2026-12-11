from __future__ import annotations

import unittest

from scripts.analyze_parameter_memory_interaction import interaction_category


class ParameterMemoryInteractionTest(unittest.TestCase):
    def test_categories(self) -> None:
        self.assertEqual(
            interaction_category({"param_accuracy": 1, "accuracy": 1}),
            "parameter_only_success",
        )
        self.assertEqual(
            interaction_category(
                {"param_accuracy": 0, "memory_fallback_used": 1, "accuracy": 1}
            ),
            "memory_rescue",
        )
        self.assertEqual(
            interaction_category({"param_accuracy": 1, "accuracy": 0}),
            "harmful_override",
        )
        self.assertEqual(
            interaction_category(
                {"param_accuracy": 0, "memory_fallback_used": 1, "accuracy": 0}
            ),
            "unresolved",
        )


if __name__ == "__main__":
    unittest.main()
