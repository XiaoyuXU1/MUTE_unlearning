from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "longmemeval" / "processed"


def _read_jsonl(relative_path: str) -> list[dict]:
    path = DATA / relative_path
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_public_data_manifest_counts_and_hashes() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    for relative_path, expected_count in manifest["counts"].items():
        assert len(_read_jsonl(relative_path)) == expected_count
    for relative_path, expected_hash in manifest["sha256"].items():
        actual = hashlib.sha256((DATA / relative_path).read_bytes()).hexdigest()
        assert actual == expected_hash


def test_query_partition_is_disjoint_and_complete() -> None:
    questions = _read_jsonl("questions.jsonl")
    ids_by_split = {
        split: {row["question_id"] for row in questions if row["split"] == split}
        for split in ("forget", "interior", "boundary")
    }
    assert [len(ids_by_split[name]) for name in ("forget", "interior", "boundary")] == [200, 200, 100]
    assert not (ids_by_split["forget"] & ids_by_split["interior"])
    assert not (ids_by_split["forget"] & ids_by_split["boundary"])
    assert not (ids_by_split["interior"] & ids_by_split["boundary"])
    assert len(set.union(*ids_by_split.values())) == 500


def test_release_excludes_evaluation_outputs() -> None:
    prohibited = {"prediction", "accuracy", "accuracy_reason", "judge_output", "attack_score"}
    for path in DATA.rglob("*.jsonl"):
        for row in _read_jsonl(path.relative_to(DATA).as_posix()):
            assert prohibited.isdisjoint(row)
