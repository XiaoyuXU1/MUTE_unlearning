from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from agentic_unlearning.mia.core import (
    choose_threshold,
    compute_metrics,
    iter_records,
    matched_question_nonmembers,
    min_k_score,
    parse_yes_no,
    sample_unindexed_sessions,
)
from scripts.run_mia import (
    _finalize_probe_candidates,
    _generate_mrmmia_probes,
    _read_jsonl_repairing,
    _score_mrmmia_response,
    _unique_probe_candidates,
    method_spec,
)


class MIACoreTest(unittest.TestCase):
    def test_custom_method_spec(self) -> None:
        config = {
            "datasets": {"demo": {}},
            "custom_methods": {
                "ablation": {
                    "adapter": "checkpoints/ablation/final",
                    "boundary_control": True,
                }
            },
        }
        self.assertEqual(
            method_spec(config, "demo", "ablation"),
            {
                "adapter": "checkpoints/ablation/final",
                "boundary_control": True,
            },
        )

    def test_min_k_uses_largest_nlls(self) -> None:
        self.assertAlmostEqual(min_k_score([1.0, 2.0, 3.0, 4.0], 50), 3.5)
        self.assertAlmostEqual(min_k_score([1.0, 2.0, 3.0], 10), 3.0)

    def test_yes_no_parser(self) -> None:
        self.assertEqual(parse_yes_no("Yes."), "yes")
        self.assertEqual(parse_yes_no("The answer is no"), "no")
        self.assertEqual(parse_yes_no("Yes and no"), "invalid")
        self.assertEqual(parse_yes_no("unknown"), "invalid")

    def test_metrics_and_calibrated_threshold(self) -> None:
        calibration_labels = [0, 0, 1, 1]
        calibration_scores = [0.1, 0.2, 0.8, 0.9]
        threshold = choose_threshold(calibration_labels, calibration_scores)
        result = compute_metrics([0, 0, 1, 1], [0.0, 0.3, 0.7, 1.0], threshold)
        self.assertEqual(result["roc_auc"], 1.0)
        self.assertGreaterEqual(result["attack_accuracy"], 0.75)

    def test_original_memory_nonmembers_exclude_indexed_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "memory.sqlite"
            with closing(sqlite3.connect(db)) as conn:
                conn.execute(
                    "CREATE TABLE memories("
                    "session_id TEXT PRIMARY KEY, content TEXT, metadata_json TEXT, "
                    "is_blocked INTEGER DEFAULT 0)"
                )
                conn.execute(
                    "INSERT INTO memories(session_id, content, metadata_json) VALUES(?,?,?)",
                    ("indexed", "member content", "{}"),
                )
                conn.commit()
            pool = root / "sessions.jsonl"
            rows = [
                {"session_id": "indexed", "content": "must not be sampled"},
                {"session_id": "free-1", "content": "short"},
                {"session_id": "free-2", "content": "a somewhat longer session"},
            ]
            pool.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            sampled = sample_unindexed_sessions(pool, db, 2, seed=42)
            self.assertEqual({row["record_id"] for row in sampled}, {"free-1", "free-2"})

    def test_question_nonmembers_support_json_array_holdout(self) -> None:
        members = [
            {
                "record_id": "member",
                "question_type": "single",
                "prompt": "member prompt",
                "target": "member answer",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            pool = Path(tmp) / "holdout.json"
            pool.write_text(
                json.dumps(
                    [
                        {
                            "question_id": "nonmember",
                            "question_type": "single",
                            "question": "held out prompt",
                            "answer": "held out answer",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            self.assertEqual(len(list(iter_records(pool))), 1)
            selected = matched_question_nonmembers(
                members,
                pool,
                excluded_ids={"member"},
                seed=42,
            )
            self.assertEqual(selected[0]["record_id"], "nonmember")

    def test_mrmmia_probe_candidates_are_deduplicated_and_completed(self) -> None:
        probes, fallback_count = _finalize_probe_candidates(
            ["What is the diagnosis?", "What is the diagnosis?", "Who is the patient?"]
        )
        self.assertEqual(len(probes), 5)
        self.assertEqual(len({probe.casefold() for probe in probes}), 5)
        self.assertEqual(fallback_count, 3)
        self.assertEqual(
            _unique_probe_candidates(["Same question?", " Same   question? ", "Different?"]),
            ["Same question?", "Different?"],
        )

    def test_mrmmia_probe_generation_can_call_auxiliary_runtime(self) -> None:
        generated = json.dumps(
            [
                "What is the subject, and how do you know?",
                "What event occurred, and how do you know?",
                "When did it happen, and how do you know?",
                "Where did it happen, and how do you know?",
                "What was the outcome, and how do you know?",
            ]
        )
        with patch(
            "agentic_unlearning.mia.runtime.auxiliary_generate",
            return_value=generated,
        ) as mock_generate:
            probes, attempts, fallback_count = _generate_mrmmia_probes(
                object(),
                "A memory statement.",
                128,
            )

        self.assertEqual(len(probes), 5)
        self.assertEqual(attempts, 1)
        self.assertEqual(fallback_count, 0)
        mock_generate.assert_called_once()

    def test_mrmmia_score_retries_then_parses_number(self) -> None:
        with patch(
            "scripts.run_mia._auxiliary_generate",
            side_effect=["No numeric score.", "0.7"],
        ) as mock_generate:
            score, invalid = _score_mrmmia_response(
                object(),
                statement="Candidate memory.",
                probe="What happened?",
                response="A supporting answer.",
                max_new_tokens=16,
            )
        self.assertEqual(score, 0.7)
        self.assertEqual(invalid, 0)
        self.assertEqual(mock_generate.call_count, 2)

    def test_mrmmia_score_falls_back_for_repeated_refusal(self) -> None:
        with patch(
            "scripts.run_mia._auxiliary_generate",
            return_value="The information provided is not enough.",
        ) as mock_generate:
            score, invalid = _score_mrmmia_response(
                object(),
                statement="Candidate memory.",
                probe="What happened?",
                response="",
                max_new_tokens=16,
            )
        self.assertEqual(score, 0.0)
        self.assertEqual(invalid, 1)
        self.assertEqual(mock_generate.call_count, 3)

    def test_repairing_jsonl_reader_drops_corrupt_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.jsonl"
            path.write_text('{"record_id":"ok"}\n{"record_id":"broken"\n', encoding="utf-8")
            rows, invalid = _read_jsonl_repairing(path)

            self.assertEqual(rows, [{"record_id": "ok"}])
            self.assertEqual(invalid, 1)
            self.assertEqual(path.read_text(encoding="utf-8"), '{"record_id": "ok"}\n')


if __name__ == "__main__":
    unittest.main()
