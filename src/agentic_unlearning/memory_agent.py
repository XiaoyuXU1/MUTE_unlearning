from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")
GENERIC_STOPWORDS = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "do",
    "did",
    "does",
    "what",
    "which",
    "when",
    "where",
    "who",
    "why",
    "how",
    "many",
    "much",
    "in",
    "on",
    "at",
    "to",
    "for",
    "from",
    "of",
    "and",
    "or",
    "with",
    "i",
    "my",
    "me",
    "we",
    "our",
    "you",
    "your",
    "it",
    "this",
    "that",
    "have",
    "has",
    "had",
    "been",
}
NUMBER_WORDS = {
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
}


def _parse_datetime_to_unix(date_text: str) -> int | None:
    candidates = [
        "%Y/%m/%d (%a) %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
    ]
    for fmt in candidates:
        try:
            return int(datetime.strptime(date_text, fmt).timestamp())
        except ValueError:
            continue
    return None


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in TOKEN_PATTERN.findall(text)]


def _to_fts_query(query: str) -> str:
    tokens = []
    seen: set[str] = set()
    for token in _tokenize(query):
        if token in seen:
            continue
        seen.add(token)
        tokens.append(token)
        if len(tokens) >= 16:
            break
    if not tokens:
        return ""
    # Prefix query helps recall for morphology variations.
    return " OR ".join(f'"{token}"*' for token in tokens)


def _keyword_tokens(text: str) -> list[str]:
    return [t for t in _tokenize(text) if len(t) >= 3 and t not in GENERIC_STOPWORDS]


def _has_numeric_intent(query: str) -> bool:
    q = query.lower()
    return ("how many" in q) or ("how much" in q) or ("number of" in q)


def _content_has_numeric_signal(content: str) -> bool:
    if re.search(r"\b\d+([.,]\d+)?\b", content):
        return True
    tokens = set(_tokenize(content))
    return len(tokens.intersection(NUMBER_WORDS)) > 0


def _keyword_coverage(query_keywords: list[str], content_tokens: set[str]) -> tuple[float, int]:
    if not query_keywords:
        return 0.0, 0
    matched = sum(1 for tok in query_keywords if tok in content_tokens)
    return matched / max(1, len(query_keywords)), matched


def _phrase_bonus(query_keywords: list[str], content_lower: str) -> float:
    if len(query_keywords) < 2:
        return 0.0
    pairs = [f"{a} {b}" for a, b in zip(query_keywords[:-1], query_keywords[1:])]
    if not pairs:
        return 0.0
    hit = sum(1 for p in pairs if p in content_lower)
    return hit / len(pairs)


@dataclass(frozen=True)
class RetrievalHit:
    session_id: str
    date: str
    score: float
    lexical_score: float
    recency_score: float
    semantic_score: float
    keyword_coverage: float
    content: str
    metadata: dict[str, Any]


class SQLiteMemoryStore:
    """
    Persistent long-term memory store with:
    - SQLite table for records
    - FTS5 index for lexical retrieval
    - Blocklist flag for memory unlearning
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        return conn

    def initialize(self, reset: bool = False) -> None:
        with self._connect() as conn:
            if reset:
                conn.execute("DROP TABLE IF EXISTS memories;")
                conn.execute("DROP TABLE IF EXISTS memories_fts;")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    session_id TEXT PRIMARY KEY,
                    date_text TEXT NOT NULL,
                    ts_unix INTEGER,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    is_blocked INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
                USING fts5(
                    session_id UNINDEXED,
                    content,
                    tokenize='unicode61'
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_blocked ON memories(is_blocked);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_ts ON memories(ts_unix);"
            )

    def upsert_sessions_jsonl(self, sessions_path: str | Path, batch_size: int = 2000) -> dict[str, int]:
        sessions_path = Path(sessions_path)
        processed = 0
        indexed = 0

        with self._connect() as conn, sessions_path.open("r", encoding="utf-8") as f:
            mem_rows: list[tuple[Any, ...]] = []
            fts_rows: list[tuple[str, str]] = []

            def flush() -> None:
                nonlocal processed, indexed
                if not mem_rows:
                    return
                conn.executemany(
                    """
                    INSERT INTO memories(session_id, date_text, ts_unix, content, metadata_json, is_blocked)
                    VALUES(?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        date_text=excluded.date_text,
                        ts_unix=excluded.ts_unix,
                        content=excluded.content,
                        metadata_json=excluded.metadata_json;
                    """,
                    mem_rows,
                )
                conn.executemany(
                    "DELETE FROM memories_fts WHERE session_id=?;",
                    [(session_id,) for session_id, _, _, _, _, _ in mem_rows],
                )
                conn.executemany(
                    "INSERT INTO memories_fts(session_id, content) VALUES(?, ?);",
                    fts_rows,
                )
                indexed += len(fts_rows)
                processed += len(mem_rows)
                mem_rows.clear()
                fts_rows.clear()
                conn.commit()

            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                session_id = str(row["session_id"])
                date_text = str(row.get("date", ""))
                ts_unix = _parse_datetime_to_unix(date_text)
                content = str(row.get("content", ""))
                metadata_json = json.dumps(row.get("metadata", {}), ensure_ascii=False)

                mem_rows.append((session_id, date_text, ts_unix, content, metadata_json, 0))
                fts_rows.append((session_id, content))
                if len(mem_rows) >= batch_size:
                    flush()

            flush()
        return {"processed": processed, "indexed": indexed}

    def count_memories(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM memories;").fetchone()[0])

    def count_blocked(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM memories WHERE is_blocked=1;").fetchone()[0])

    def block_sessions(self, session_ids: list[str]) -> int:
        if not session_ids:
            return 0
        with self._connect() as conn:
            conn.executemany(
                "UPDATE memories SET is_blocked=1 WHERE session_id=?;",
                [(sid,) for sid in session_ids],
            )
            conn.commit()
            return conn.total_changes

    def unblock_sessions(self, session_ids: list[str]) -> int:
        if not session_ids:
            return 0
        with self._connect() as conn:
            conn.executemany(
                "UPDATE memories SET is_blocked=0 WHERE session_id=?;",
                [(sid,) for sid in session_ids],
            )
            conn.commit()
            return conn.total_changes

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 200,
        lexical_weight: float = 0.85,
        recency_weight: float = 0.15,
        semantic_weight: float = 0.35,
        min_keyword_coverage: float = 0.2,
        recency_half_life_days: float = 90.0,
        include_blocked: bool = False,
    ) -> list[RetrievalHit]:
        if not query.strip():
            return []

        fts_query = _to_fts_query(query)
        if not fts_query:
            return []

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    m.session_id,
                    m.date_text,
                    m.ts_unix,
                    m.content,
                    m.metadata_json,
                    bm25(memories_fts) AS bm25_score
                FROM memories_fts
                JOIN memories m ON m.session_id = memories_fts.session_id
                WHERE memories_fts MATCH ?
                  AND (? = 1 OR m.is_blocked = 0)
                ORDER BY bm25_score ASC
                LIMIT ?;
                """,
                (fts_query, 1 if include_blocked else 0, candidate_k),
            ).fetchall()

        if not rows:
            return []

        now = int(time.time())
        half_life_seconds = max(1.0, recency_half_life_days * 86400.0)
        query_keywords = _keyword_tokens(query)
        numeric_intent = _has_numeric_intent(query)
        query_lower = query.lower()

        lexical_values = [-float(row["bm25_score"]) for row in rows]
        lex_min = min(lexical_values)
        lex_max = max(lexical_values)
        lex_denom = (lex_max - lex_min) or 1.0

        scored: list[tuple[float, RetrievalHit]] = []
        for row, lex_raw in zip(rows, lexical_values):
            lex_norm = (lex_raw - lex_min) / lex_denom
            ts_unix = row["ts_unix"]
            if ts_unix is None:
                recency_score = 0.0
            else:
                age = max(0, now - int(ts_unix))
                recency_score = math.exp(-age / half_life_seconds)
            content = row["content"]
            content_lower = content.lower()
            content_tokens = set(_keyword_tokens(content_lower))
            keyword_cov, _ = _keyword_coverage(query_keywords, content_tokens)
            phrase_cov = _phrase_bonus(query_keywords, content_lower)
            exact_query_bonus = 1.0 if query_lower in content_lower else 0.0
            numeric_bonus = 1.0 if (numeric_intent and _content_has_numeric_signal(content_lower)) else 0.0

            semantic_score = (
                0.55 * keyword_cov
                + 0.30 * phrase_cov
                + 0.10 * exact_query_bonus
                + 0.05 * numeric_bonus
            )
            base_score = lexical_weight * lex_norm + recency_weight * recency_score
            final_score = (base_score + semantic_weight * semantic_score) / (1.0 + semantic_weight)

            # Downweight weakly-related memories to reduce noisy retrieval contamination.
            if query_keywords and keyword_cov < min_keyword_coverage and exact_query_bonus == 0.0:
                final_score *= 0.45

            metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
            hit = RetrievalHit(
                session_id=row["session_id"],
                date=row["date_text"],
                score=final_score,
                lexical_score=lex_norm,
                recency_score=recency_score,
                semantic_score=semantic_score,
                keyword_coverage=keyword_cov,
                content=content,
                metadata=metadata,
            )
            scored.append((final_score, hit))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [hit for _, hit in scored[:top_k]]


def compose_agent_prompt(
    query: str,
    hits: list[RetrievalHit],
    system_instruction: str = "",
    per_hit_char_budget: int = 700,
) -> str:
    context_blocks = []
    for idx, hit in enumerate(hits, start=1):
        clipped = hit.content[:per_hit_char_budget]
        context_blocks.append(
            f"[Memory {idx}] session_id={hit.session_id} date={hit.date}\n{clipped}"
        )
    context_text = "\n\n".join(context_blocks) if context_blocks else "[No retrieved memory]"
    instruction = (
        system_instruction.strip()
        if system_instruction.strip()
        else (
            "You are a memory-grounded assistant. Use retrieved memory when relevant. "
            "If memory is insufficient, state uncertainty."
        )
    )
    return (
        f"{instruction}\n\n"
        f"User query:\n{query}\n\n"
        f"Retrieved memory:\n{context_text}\n\n"
        "Answer:"
    )


class MemoryAugmentedAgent:
    def __init__(
        self,
        memory_store: SQLiteMemoryStore,
        model_name_or_path: str = "",
        adapter_path: str = "",
        device: str = "auto",
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> None:
        self.memory_store = memory_store
        self.model_name_or_path = model_name_or_path
        self.adapter_path = adapter_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

        self._tokenizer = None
        self._model = None

    def _ensure_model_loaded(self) -> None:
        if not self.model_name_or_path:
            return
        if self._tokenizer is not None and self._model is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path, trust_remote_code=True, use_fast=True
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map=self.device,
        )

        if self.adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter_path)

        self._model = model.eval()

    def answer(
        self,
        query: str,
        top_k: int = 5,
        system_instruction: str = "",
        include_blocked: bool = False,
    ) -> dict[str, Any]:
        hits = self.memory_store.retrieve(
            query=query,
            top_k=top_k,
            include_blocked=include_blocked,
        )
        prompt = compose_agent_prompt(
            query=query,
            hits=hits,
            system_instruction=system_instruction,
        )

        if not self.model_name_or_path:
            answer = (
                "Model backend not configured. Retrieved memory context is provided for downstream generation."
            )
            return {
                "query": query,
                "answer": answer,
                "prompt": prompt,
                "retrieved": [hit.__dict__ for hit in hits],
            }

        self._ensure_model_loaded()
        assert self._tokenizer is not None
        assert self._model is not None

        import torch

        encoded = self._tokenizer(prompt, return_tensors="pt")
        model_device = next(self._model.parameters()).device
        encoded = {k: v.to(model_device) for k, v in encoded.items()}

        do_sample = self.temperature > 0.0
        generation_kwargs: dict[str, Any] = {
            **encoded,
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if do_sample:
            generation_kwargs["temperature"] = self.temperature
            generation_kwargs["top_p"] = self.top_p

        with torch.no_grad():
            output_ids = self._model.generate(**generation_kwargs)

        gen_ids = output_ids[0][encoded["input_ids"].shape[-1] :]
        answer_text = self._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        return {
            "query": query,
            "answer": answer_text,
            "prompt": prompt,
            "retrieved": [hit.__dict__ for hit in hits],
        }
