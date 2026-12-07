# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""SuperLocalMemory V3 — 2-Round Sufficiency Verification (EverMemOS Pattern).

Round 1: Standard retrieval → sufficiency check.
Round 2 (if insufficient): LLM generates refined queries → merge → rerank.

Design decisions:
- 2 rounds MAX (3-round decomposition BROKE relational context in S16)
- Trigger: max_score < 0.6 OR multi_hop query type
- Skip agentic entirely for temporal queries (S15 lesson)
- Mode A: heuristic alias expansion (no LLM)
- Mode C: LLM sufficiency judgment with 3-way classification

Part of Qualixar | Author: Varun Pratap Bhardwaj
License: AGPL-3.0-or-later
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol

from superlocalmemory.storage.models import AtomicFact

logger = logging.getLogger(__name__)

_MAX_ROUNDS = 2
_SUFFICIENCY_SCORE_THRESHOLD = 0.6
# V3.3.19: Removed "temporal" from skip list. S15's lesson was with
# weak alias expansion. The new rule-based decomposer (v3.3.19) helps
# temporal queries by generating entity+action sub-queries.
_SKIP_TYPES: frozenset[str] = frozenset()  # No types skipped

#: Reasoning tier for the sufficiency verdict only (a 1-word/JSON judgment on
#: <=5 facts). "low" deliberates enough while cutting thinking ~4x vs the
#: provider default ("high" burned 1048 tokens and truncated the verdict on an
#: 8-finding prompt; "low" answered cleanly in 263). Query REFINEMENT stays on
#: the provider default until round-2 lift is measured high-vs-low — open-ended
#: generation is where weaker deliberation could narrow recall.
_ROUTINE_EFFORT = "low"

#: Output headroom for judgment calls. Reasoning bills against max_tokens, so
#: the old 128/256 budgets truncated verdicts on anything ambiguous
#: (finish_reason=length, empty body). Unused headroom is unbilled.
_SUFFICIENCY_MAX_TOKENS = 512
_REFINE_MAX_TOKENS = 1024

_SUFFICIENCY_SYSTEM = (
    "You evaluate whether retrieved context is sufficient to answer a query. "
    'Respond ONLY with JSON: {"is_sufficient": true/false, "missing_information": "..."}'
)

_REWRITE_SYSTEM = (
    "You rewrite queries for a memory retrieval system. "
    "Respond ONLY with a JSON array of 1-3 rewritten queries: "
    '["query1", "query2"]'
)


class LLMBackend(Protocol):
    """Minimal LLM interface."""
    @property
    def is_available(self) -> bool: ...
    def generate(self, prompt: str, system: str = "",
                 max_tokens: int = 512, temperature: float = 0.0,
                 reasoning_effort: str | None = None) -> Any: ...


class RetrievalEngine(Protocol):
    """Minimal retrieval engine interface."""
    def recall_facts(self, query: str, profile_id: str,
                     top_k: int, skip_agentic: bool = True,
                     facets: Any = None,
                     ) -> list[tuple[AtomicFact, float]]: ...


class DatabaseProtocol(Protocol):
    """Minimal DB interface for alias expansion."""
    def get_entity_by_name(self, name: str, profile_id: str) -> Any: ...
    def get_aliases_for_entity(self, entity_id: str) -> list[Any]: ...


@dataclass
class RetrievalRound:
    """Metadata for one retrieval round."""
    round_num: int
    query: str
    result_count: int
    avg_score: float
    is_sufficient: bool


class AgenticRetriever:
    """2-round sufficiency verification (EverMemOS pattern).

    Round 1: Retrieve → check sufficiency.
    Round 2: If insufficient, LLM refines queries → merge → rerank.

    Mode A (no LLM): heuristic alias expansion for round 2.
    Mode C (LLM): full sufficiency check + query refinement.
    """

    def __init__(
        self,
        confidence_threshold: float = _SUFFICIENCY_SCORE_THRESHOLD,
        min_results_ratio: float = 0.5,
        db: DatabaseProtocol | None = None,
    ) -> None:
        self._threshold = confidence_threshold
        self._min_ratio = min_results_ratio
        self._db = db
        self.rounds: list[RetrievalRound] = []

    def retrieve(
        self, query: str, profile_id: str,
        retrieval_engine: RetrievalEngine,
        llm: LLMBackend | None = None,
        top_k: int = 20, query_type: str = "",
        facets: Any = None,
    ) -> list[AtomicFact]:
        """2-round retrieval with sufficiency check.

        ``facets`` (4.1.19 L2-08): the caller's hard filter (project / agent /
        about / kind), forwarded to EVERY round so the internal verification
        pass (``fast=False``) narrows exactly like round 1 did. Before this,
        round 2 re-ran retrieval with no facets at all and its results
        REPLACED round 1's already-filtered response — a caller who asked
        for ``project=zephyr`` could get back memories from another project
        with nothing in the response saying the facet had been dropped.
        """
        self.rounds = []

        # S15: skip agentic for temporal (but NOT multi_hop — bridge handles that)
        if query_type in _SKIP_TYPES:
            logger.debug("Skipping agentic for query_type=%s", query_type)
            return [f for f, _ in retrieval_engine.recall_facts(
                query, profile_id, top_k=top_k, skip_agentic=True, facets=facets)]

        # Round 1: standard retrieval
        r1 = retrieval_engine.recall_facts(
            query, profile_id, top_k=top_k, skip_agentic=True, facets=facets,
        )
        r1_avg = _avg(r1)
        max_score = max((s for _, s in r1), default=0.0)

        # Sufficiency check
        is_sufficient = self._check_sufficiency(query, r1, llm)
        self.rounds.append(RetrievalRound(1, query, len(r1), r1_avg, is_sufficient))

        # Return if sufficient OR no way to improve (no LLM and no DB)
        if is_sufficient:
            return [f for f, _ in r1[:top_k]]

        # Trigger round 2 only when: low score OR multi_hop
        needs_round2 = (
            max_score < self._threshold
            or query_type == "multi_hop"
            or len(r1) < 3
        )
        if not needs_round2:
            return [f for f, _ in r1[:top_k]]

        # Round 2: refinement
        pool: dict[str, tuple[AtomicFact, float]] = {
            f.fact_id: (f, s) for f, s in r1
        }

        if llm is not None and getattr(llm, "is_available", False):
            # Mode C: LLM generates refined queries
            refined = self._llm_refine(query, r1, llm)
        else:
            # Mode A: heuristic alias expansion
            refined = self._heuristic_expand(query, profile_id)

        for rq in refined:
            rn = retrieval_engine.recall_facts(
                rq, profile_id, top_k=top_k, skip_agentic=True, facets=facets,
            )
            for fact, score in rn:
                existing = pool.get(fact.fact_id)
                if existing is None or score > existing[1]:
                    pool[fact.fact_id] = (fact, score)
            self.rounds.append(
                RetrievalRound(2, rq, len(rn), _avg(rn), True),
            )

        merged = sorted(pool.values(), key=lambda x: (-x[1], x[0].fact_id))
        return [f for f, _ in merged[:top_k]]

    # -- Sufficiency check ---------------------------------------------------

    def _check_sufficiency(
        self, query: str, results: list[tuple[AtomicFact, float]],
        llm: LLMBackend | None,
    ) -> bool:
        """Three-way sufficiency: SUFFICIENT / INSUFFICIENT / AMBIGUOUS."""
        if not results:
            return False

        max_score = max((s for _, s in results), default=0.0)

        # Heuristic fast path: clearly sufficient
        if max_score >= 0.8 and len(results) >= 5:
            return True

        # Heuristic fast path: clearly insufficient
        if max_score < 0.3 or len(results) < 2:
            return False

        # LLM sufficiency check (Mode C only)
        if llm is not None and getattr(llm, "is_available", False):
            try:
                top5_context = "\n".join(
                    f"- {f.content}" for f, _ in results[:5]
                )
                prompt = (
                    f"Query: {query}\n\n"
                    f"Retrieved context:\n{top5_context}\n\n"
                    "Is this context sufficient to answer the query?"
                )
                resp = llm.generate(
                    prompt=prompt, system=_SUFFICIENCY_SYSTEM,
                    max_tokens=_SUFFICIENCY_MAX_TOKENS, temperature=0.0,
                    reasoning_effort=_ROUTINE_EFFORT,
                )
                text = getattr(resp, "text", str(resp))
                parsed = _parse_sufficiency(text)
                if parsed is not None:
                    return parsed
                # A clipped verdict parses to None and the check silently falls
                # back to the score heuristic. Log effort + length so truncation
                # is visible instead of reading as "no lift".
                logger.debug(
                    "Sufficiency verdict unparseable (effort=%s, len=%d, "
                    "tail=%r) — falling back to score heuristic.",
                    _ROUTINE_EFFORT, len(text or ""), (text or "")[-60:],
                )
            except Exception as exc:
                logger.warning("Sufficiency check failed: %s", exc)

        # Default: sufficient if score is above threshold
        return max_score >= self._threshold

    # -- Query refinement ----------------------------------------------------

    @staticmethod
    def _llm_refine(
        query: str,
        prev: list[tuple[AtomicFact, float]],
        llm: LLMBackend,
    ) -> list[str]:
        """LLM generates 2-3 refined queries from missing information."""
        ctx = ""
        if prev:
            ctx = f"\nCurrent results: {[f.content[:80] for f, _ in prev[:3]]}"
        try:
            resp = llm.generate(
                prompt=(
                    f"Original query: {query}\n"
                    f"Insufficient results.{ctx}\n"
                    "Generate 2-3 refined search queries to find missing information."
                ),
                system=_REWRITE_SYSTEM,
                # No reasoning_effort: refinement stays on the provider default
                # until round-2 lift is measured high-vs-low. Headroom because
                # thinking bills against max_tokens (unbilled unless used).
                max_tokens=_REFINE_MAX_TOKENS,
                temperature=0.0,
            )
            parsed = _parse_json_strings(getattr(resp, "text", str(resp)))
            if parsed:
                return parsed[:3]
        except Exception as exc:
            logger.warning("LLM refine failed: %s", exc)
        return []

    def _heuristic_expand(
        self, query: str, profile_id: str,
    ) -> list[str]:
        """Mode A: rule-based query decomposition (no LLM).

        V3.3.19: Full rewrite. Generates targeted sub-queries by:
        1. Extracting person/place names (real proper nouns only)
        2. Extracting action/event keywords (non-stopwords minus entities)
        3. Combining entity + action for focused retrieval
        4. Entity-only and action-only lookups for broader context

        For LoCoMo "When did [Person] [Action]?" patterns, this generates:
          "Caroline LGBTQ support group"  (entity + action)
          "Caroline"                       (entity only)
          "LGBTQ support group"            (action only)
        """
        sub_queries: list[str] = []

        # Extract REAL proper nouns from original query (not title-cased)
        # This avoids the extract_query_entities trap where "Support Group"
        # from title-casing gets treated as entities.
        _STARTERS = {
            "What", "Where", "Who", "Which", "How", "When", "Does", "Did",
            "Can", "Could", "Would", "Should", "Are", "Is", "Was", "Were",
            "Has", "Have", "The", "Tell", "Do",
        }
        entities = [
            m for m in re.findall(r"\b[A-Z][a-z]{2,}\b", query)
            if m not in _STARTERS
        ]
        # Also grab all-caps abbreviations (LGBTQ, MIT, NYC)
        abbrevs = re.findall(r"\b[A-Z]{2,}\b", query)
        entities.extend(abbrevs)

        # Extract action/event keywords (remove question words + entity names)
        _STOP = {
            "when", "did", "does", "do", "what", "where", "who", "which",
            "how", "is", "was", "were", "are", "has", "have", "had",
            "the", "a", "an", "to", "for", "of", "in", "on", "at",
            "and", "or", "but", "with", "from", "about", "that", "this",
            "it", "they", "she", "he", "her", "his", "their", "its",
            "been", "being", "would", "could", "should", "will", "can",
            "may", "might", "not", "no", "so", "if", "by", "up",
            "go", "going", "went", "get", "got", "ago",
            "many", "much", "some", "any", "ever",
        }
        entity_lower = {e.lower() for e in entities}
        words = re.sub(r"[^\w\s]", "", query.lower()).split()
        action_words = [
            w for w in words
            if w not in _STOP and w not in entity_lower and len(w) > 2
        ]

        # Strategy 1: Entity + action keywords (most targeted)
        if entities and action_words:
            action_phrase = " ".join(action_words)
            for ent in entities[:2]:
                sub_queries.append(f"{ent} {action_phrase}")

        # Strategy 2: Action keywords only (finds the event regardless of entity)
        if action_words:
            sub_queries.append(" ".join(action_words))

        # Strategy 3: Entity-only lookup (broad context)
        for ent in entities[:2]:
            sub_queries.append(ent)

        # Strategy 4: Alias expansion (original approach, still useful)
        if self._db is not None:
            for name in entities[:2]:
                entity = self._db.get_entity_by_name(name, profile_id)
                if entity:
                    try:
                        aliases = _trusted_aliases(self._db, entity, profile_id)
                        for a in aliases[:2]:
                            sub_queries.append(f"{a.alias} {' '.join(action_words)}")
                    except Exception:
                        pass

        # Deduplicate, limit to 3 sub-queries (keep round 2 fast)
        seen: set[str] = set()
        unique: list[str] = []
        for sq in sub_queries:
            sq_lower = sq.strip().lower()
            if sq_lower and sq_lower not in seen and sq_lower != query.lower():
                seen.add(sq_lower)
                unique.append(sq.strip())
        return unique[:3]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _trusted_aliases(db: Any, entity: Any, profile_id: str) -> list[Any]:
    """An entity's aliases in use: an old fuzzy-merge alias the rules reject
    names another thing (encoding/entity_match.alias_in_use)."""
    from superlocalmemory.encoding.entity_match import alias_in_use

    name = str(getattr(entity, "canonical_name", "") or "")
    return [a for a in db.get_aliases_for_entity(entity.entity_id, profile_id)
            if alias_in_use(getattr(a, "source", ""), getattr(a, "alias", ""), name)]


def _avg(results: list[tuple[AtomicFact, float]]) -> float:
    return sum(s for _, s in results) / len(results) if results else 0.0


def _parse_json_strings(raw: str) -> list[str]:
    """Extract JSON string array from LLM output."""
    try:
        m = re.search(r"\[.*\]", raw, re.DOTALL)
        if not m:
            return []
        items = json.loads(m.group())
        if isinstance(items, list):
            return [str(q).strip() for q in items[:3] if q]
        return []
    except (json.JSONDecodeError, ValueError):
        return []


def _parse_sufficiency(raw: str) -> bool | None:
    """Parse LLM sufficiency response JSON."""
    try:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return None
        data = json.loads(m.group())
        if isinstance(data, dict) and "is_sufficient" in data:
            return bool(data["is_sufficient"])
        return None
    except (json.JSONDecodeError, ValueError):
        return None
