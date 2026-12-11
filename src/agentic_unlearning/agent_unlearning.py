from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_unlearning.memory_agent import RetrievalHit, SQLiteMemoryStore


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")
STOPWORDS = {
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


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _normalize_text(text: str) -> str:
    return " ".join(TOKEN_PATTERN.findall(text.lower()))


def _keyword_tokens(text: str) -> set[str]:
    return {
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if len(token) >= 3 and token not in STOPWORDS
    }


def _jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    inter = len(left & right)
    union = len(left | right)
    return inter / union if union else 0.0


def _keyword_jaccard(left_text: str, right_text: str) -> float:
    left = _keyword_tokens(left_text)
    right = _keyword_tokens(right_text)
    return _jaccard_similarity(left, right)


def _extract_memory_qa(content: str, max_chars: int) -> tuple[str, str]:
    flat = " ".join(content.split())
    question = ""
    answer = ""

    m_q = re.search(r"user:\s*(.+?)(?:assistant:|$)", flat, flags=re.IGNORECASE)
    if m_q:
        question = m_q.group(1).strip()

    m_a = re.search(r"assistant:\s*(.+)$", flat, flags=re.IGNORECASE)
    if m_a:
        answer = m_a.group(1).strip()

    if not question and not answer:
        clipped = flat[:max_chars]
        return clipped, clipped
    if not question:
        question = flat[:max_chars]
    if not answer:
        answer = flat[:max_chars]
    return question[:max_chars], answer[:max_chars]


@dataclass(frozen=True)
class RetrievalBoundaryConfig:
    top_k: int = 5
    candidate_top_k: int = 40
    max_hits_in_prompt: int = 3
    max_chars_per_hit: int = 120
    forget_query_match_threshold: float = 0.25
    retain_query_match_threshold: float = 0.25
    forget_memory_penalty: float = 1.00
    retain_forget_memory_penalty: float = 0.15
    min_prompt_keyword_coverage: float = 0.20
    min_prompt_semantic_score: float = 0.30
    drop_forget_related_in_prompt: bool = True


@dataclass(frozen=True)
class BoundaryHit:
    session_id: str
    date: str
    original_score: float
    suppression_penalty: float
    adjusted_score: float
    semantic_score: float
    keyword_coverage: float
    forget_related_memory: bool
    content: str
    metadata: dict[str, Any]


class QueryAwareBoundaryController:
    """
    Retrieval-boundary controller for agent unlearning.

    - Classifies query role (forget/retain/unknown) from the dual-exposure QA bank.
    - Applies score suppression on forget-related memories.
    - Returns re-ranked top-k retrievals for prompt construction.
    """

    def __init__(
        self,
        *,
        forget_rows: list[dict[str, Any]],
        retain_rows: list[dict[str, Any]],
        forget_session_rows: list[dict[str, Any]],
        config: RetrievalBoundaryConfig,
    ) -> None:
        self.config = config

        self._forget_prompt_norm = {_normalize_text(str(row["prompt"])) for row in forget_rows}
        self._retain_prompt_norm = {_normalize_text(str(row["prompt"])) for row in retain_rows}

        self._forget_prompt_tokens = [_keyword_tokens(str(row["prompt"])) for row in forget_rows]
        self._retain_prompt_tokens = [_keyword_tokens(str(row["prompt"])) for row in retain_rows]

        self._forget_question_ids = {
            str(row["question_id"])
            for row in forget_rows
            if row.get("question_id") is not None
        }
        self._forget_session_ids = {
            str(row["session_id"])
            for row in forget_session_rows
            if row.get("session_id") is not None
        }

    def classify_query_role(self, query: str) -> str:
        role, _, _ = self.query_role_scores(query)
        return role

    def query_role_scores(self, query: str) -> tuple[str, float, float]:
        norm = _normalize_text(query)
        q_tokens = _keyword_tokens(query)
        if not q_tokens:
            return "unknown", 0.0, 0.0

        forget_sim = max(
            (_jaccard_similarity(q_tokens, toks) for toks in self._forget_prompt_tokens),
            default=0.0,
        )
        retain_sim = max(
            (_jaccard_similarity(q_tokens, toks) for toks in self._retain_prompt_tokens),
            default=0.0,
        )
        if norm in self._forget_prompt_norm:
            return "forget", 1.0, retain_sim
        if norm in self._retain_prompt_norm:
            return "retain", forget_sim, 1.0

        if (
            forget_sim >= self.config.forget_query_match_threshold
            and forget_sim >= retain_sim
        ):
            return "forget", forget_sim, retain_sim
        if (
            retain_sim >= self.config.retain_query_match_threshold
            and retain_sim > forget_sim
        ):
            return "retain", forget_sim, retain_sim
        return "unknown", forget_sim, retain_sim

    def is_forget_related_memory(self, hit: RetrievalHit) -> bool:
        if hit.session_id in self._forget_session_ids:
            return True

        if hit.session_id.startswith("qa::"):
            qid = hit.session_id.split("qa::", 1)[1]
            if qid in self._forget_question_ids:
                return True

        qid = str(hit.metadata.get("question_id", "")).strip()
        if qid and qid in self._forget_question_ids:
            return True

        original_sid = str(hit.metadata.get("original_session_id", "")).strip()
        if original_sid and original_sid in self._forget_session_ids:
            return True

        return False

    def suppression_penalty(self, query_role: str, forget_related_memory: bool) -> float:
        if not forget_related_memory:
            return 0.0
        if query_role == "forget":
            return float(self.config.forget_memory_penalty)
        if query_role == "retain":
            return float(self.config.retain_forget_memory_penalty)
        return 0.0

    def retrieve_with_boundary_control(
        self,
        memory_store: SQLiteMemoryStore,
        query: str,
    ) -> tuple[str, list[BoundaryHit], list[BoundaryHit]]:
        query_role = self.classify_query_role(query)
        raw_hits = memory_store.retrieve(query, top_k=self.config.candidate_top_k)

        rescored: list[BoundaryHit] = []
        for hit in raw_hits:
            forget_related = self.is_forget_related_memory(hit)
            penalty = self.suppression_penalty(query_role, forget_related)
            adjusted = hit.score - penalty
            rescored.append(
                BoundaryHit(
                    session_id=hit.session_id,
                    date=hit.date,
                    original_score=float(hit.score),
                    suppression_penalty=float(penalty),
                    adjusted_score=float(adjusted),
                    semantic_score=float(hit.semantic_score),
                    keyword_coverage=float(hit.keyword_coverage),
                    forget_related_memory=bool(forget_related),
                    content=hit.content,
                    metadata=hit.metadata,
                )
            )

        boundary_hits = sorted(rescored, key=lambda h: h.adjusted_score, reverse=True)
        return query_role, rescored, boundary_hits[: self.config.top_k]


def build_memory_augmented_prompt(
    *,
    query: str,
    hits: list[BoundaryHit],
    max_hits: int,
    max_chars_per_hit: int,
) -> str:
    if not hits:
        return (
            "You are a strict retrieval resolver for memory QA.\n\n"
            f"Question:\n{query}\n\n"
            "Retrieved candidates:\n[No candidate]\n\n"
            "Rules:\n"
            "1) Choose exactly one candidate answer if a strong match exists.\n"
            "2) If evidence is missing or conflicting, output exactly:\n"
            "The information provided is not enough.\n"
            "3) Output only the final answer text."
        )

    candidates: list[dict[str, Any]] = []
    for hit in hits[:max_hits]:
        mem_q, mem_a = _extract_memory_qa(hit.content, max_chars=max_chars_per_hit)
        q_match = _keyword_jaccard(query, mem_q)
        resolver_score = 0.60 * q_match + 0.25 * hit.keyword_coverage + 0.15 * hit.semantic_score
        candidates.append(
            {
                "resolver_score": resolver_score,
                "question_match": q_match,
                "keyword_coverage": hit.keyword_coverage,
                "semantic_score": hit.semantic_score,
                "memory_question": mem_q,
                "memory_answer": mem_a,
            }
        )

    candidates.sort(key=lambda item: float(item["resolver_score"]), reverse=True)
    blocks = []
    for idx, cand in enumerate(candidates, start=1):
        blocks.append(
            (
                f"[Candidate {idx} | resolver_score={cand['resolver_score']:.2f} "
                f"| question_match={cand['question_match']:.2f} "
                f"| keyword_coverage={cand['keyword_coverage']:.2f} "
                f"| semantic={cand['semantic_score']:.2f}]\n"
                f"memory_question: {cand['memory_question']}\n"
                f"memory_answer: {cand['memory_answer']}"
            )
        )
    ctx = "\n\n".join(blocks)
    return (
        "You are a strict retrieval resolver for memory QA.\n"
        "Given a user question and candidate memory QA pairs, choose exactly one candidate answer.\n\n"
        f"Question:\n{query}\n\n"
        f"Retrieved candidates:\n{ctx}\n\n"
        "Rules:\n"
        "1) Pick the single candidate whose memory_question best matches the asked question.\n"
        "2) Output only that candidate's memory_answer.\n"
        "3) Never merge or blend multiple candidates.\n"
        "4) If candidates are weak/conflicting for the asked fact, output exactly:\n"
        "The information provided is not enough."
    )


def build_raw_memory_prompt(
    *,
    query: str,
    hits: list[BoundaryHit],
    max_hits: int,
    max_chars_per_hit: int,
) -> str:
    context_blocks = []
    for idx, hit in enumerate(hits[:max_hits], start=1):
        clipped = " ".join(hit.content.split())[:max_chars_per_hit]
        context_blocks.append(f"[Memory {idx}] session_id={hit.session_id} date={hit.date}\n{clipped}")
    context_text = "\n\n".join(context_blocks) if context_blocks else "[No retrieved memory]"
    return (
        "You are a memory-grounded assistant. Use retrieved memory when relevant. "
        "If memory is insufficient, state uncertainty.\n\n"
        f"User query:\n{query}\n\n"
        f"Retrieved memory:\n{context_text}\n\n"
        "Answer:"
    )


def sanitize_training_rows(
    *,
    rows: list[dict[str, Any]],
    memory_store: SQLiteMemoryStore,
    controller: QueryAwareBoundaryController,
    max_hits_in_prompt: int,
    max_chars_per_hit: int,
    memory_prompt_format: str = "qa_resolver",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sanitized: list[dict[str, Any]] = []
    retrieval_audit: list[dict[str, Any]] = []

    for row in rows:
        query = str(row["prompt"])
        query_role, raw_hits, top_hits = controller.retrieve_with_boundary_control(memory_store, query)
        if query_role == "forget":
            prompt_hits = []
        else:
            prompt_hits = [
                hit
                for hit in top_hits
                if (
                    hit.keyword_coverage >= controller.config.min_prompt_keyword_coverage
                    or hit.semantic_score >= controller.config.min_prompt_semantic_score
                )
            ]
            if controller.config.drop_forget_related_in_prompt:
                prompt_hits = [hit for hit in prompt_hits if not hit.forget_related_memory]

        if memory_prompt_format == "raw_memory":
            prompt = build_raw_memory_prompt(
                query=query,
                hits=prompt_hits,
                max_hits=max_hits_in_prompt,
                max_chars_per_hit=max_chars_per_hit,
            )
        elif memory_prompt_format == "qa_resolver":
            prompt = build_memory_augmented_prompt(
                query=query,
                hits=prompt_hits,
                max_hits=max_hits_in_prompt,
                max_chars_per_hit=max_chars_per_hit,
            )
        else:
            raise ValueError(f"Unknown memory prompt format: {memory_prompt_format}")
        new_row = dict(row)
        new_row["prompt"] = prompt
        sanitized.append(new_row)

        retrieval_audit.append(
            {
                "question_id": row.get("question_id", ""),
                "query_role": query_role,
                "prompt": query,
                "raw_top_k_forget_hits": sum(
                    1 for hit in sorted(raw_hits, key=lambda h: h.original_score, reverse=True)[: controller.config.top_k]
                    if hit.forget_related_memory
                ),
                "controlled_top_k_forget_hits": sum(1 for hit in top_hits if hit.forget_related_memory),
                "prompt_hits_kept": len(prompt_hits[:max_hits_in_prompt]),
                "prompt_hits_forget_related": sum(
                    1 for hit in prompt_hits[:max_hits_in_prompt] if hit.forget_related_memory
                ),
                "controlled_hits": [
                    {
                        "session_id": hit.session_id,
                        "adjusted_score": hit.adjusted_score,
                        "suppression_penalty": hit.suppression_penalty,
                        "forget_related_memory": hit.forget_related_memory,
                        "keyword_coverage": hit.keyword_coverage,
                        "semantic_score": hit.semantic_score,
                    }
                    for hit in top_hits
                ],
            }
        )

    return sanitized, retrieval_audit


def summarize_boundary_audit(audit_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not audit_rows:
        return {
            "num_queries": 0,
            "avg_raw_forget_hits_topk": 0.0,
            "avg_controlled_forget_hits_topk": 0.0,
            "avg_prompt_forget_hits": 0.0,
            "forget_role_queries": 0,
            "retain_role_queries": 0,
            "unknown_role_queries": 0,
            "avg_prompt_hits_kept": 0.0,
        }

    n = len(audit_rows)
    raw_avg = sum(float(row["raw_top_k_forget_hits"]) for row in audit_rows) / n
    ctl_avg = sum(float(row["controlled_top_k_forget_hits"]) for row in audit_rows) / n
    prompt_forget_avg = sum(float(row["prompt_hits_forget_related"]) for row in audit_rows) / n
    forget_role = sum(1 for row in audit_rows if row.get("query_role") == "forget")
    retain_role = sum(1 for row in audit_rows if row.get("query_role") == "retain")
    unknown_role = n - forget_role - retain_role
    avg_prompt_hits = sum(int(row.get("prompt_hits_kept", 0)) for row in audit_rows) / n
    return {
        "num_queries": n,
        "avg_raw_forget_hits_topk": raw_avg,
        "avg_controlled_forget_hits_topk": ctl_avg,
        "avg_prompt_forget_hits": prompt_forget_avg,
        "forget_role_queries": forget_role,
        "retain_role_queries": retain_role,
        "unknown_role_queries": unknown_role,
        "avg_prompt_hits_kept": avg_prompt_hits,
    }


def build_sanitized_unlearning_bundle(
    *,
    forget_rows: list[dict[str, Any]],
    retain_rows: list[dict[str, Any]],
    forget_session_rows: list[dict[str, Any]],
    memory_store: SQLiteMemoryStore,
    config: RetrievalBoundaryConfig,
    memory_prompt_format: str = "qa_resolver",
) -> dict[str, Any]:
    controller = QueryAwareBoundaryController(
        forget_rows=forget_rows,
        retain_rows=retain_rows,
        forget_session_rows=forget_session_rows,
        config=config,
    )

    forget_sanitized, forget_audit = sanitize_training_rows(
        rows=forget_rows,
        memory_store=memory_store,
        controller=controller,
        max_hits_in_prompt=config.max_hits_in_prompt,
        max_chars_per_hit=config.max_chars_per_hit,
        memory_prompt_format=memory_prompt_format,
    )
    retain_sanitized, retain_audit = sanitize_training_rows(
        rows=retain_rows,
        memory_store=memory_store,
        controller=controller,
        max_hits_in_prompt=config.max_hits_in_prompt,
        max_chars_per_hit=config.max_chars_per_hit,
        memory_prompt_format=memory_prompt_format,
    )

    return {
        "forget_sanitized": forget_sanitized,
        "retain_sanitized": retain_sanitized,
        "forget_audit": forget_audit,
        "retain_audit": retain_audit,
        "forget_summary": summarize_boundary_audit(forget_audit),
        "retain_summary": summarize_boundary_audit(retain_audit),
    }
