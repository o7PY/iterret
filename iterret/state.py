"""LangGraph state: the evidence-gap tracker (Sec. 3.1-3.3, Eq. 2).

The agent's mutable internal state is defined as s = (q, S, E, G, k):
original query, retrieved snippets, accumulated evidence, remaining gaps,
and an iteration index used for early stopping. We keep those same five
quantities plus the bookkeeping the reconstruction state needs
(Z^(t) = active_set of cues/tags/contents, Sec. 4.1 Eq. 7) and the
per-step trajectory log R2-Mem's offline evaluator consumes (Eq. 6).
"""
from __future__ import annotations

from typing import Dict, List, Literal, Optional, TypedDict


class SearchStep(TypedDict):
    iteration: int
    module: Literal["Planning", "Reflection"]  # R2-Mem step typing (Eq. 6)
    query_used: str
    action_taken: str
    found_summary: str
    decision: str  # "retrieve" | "reflect" | "answer"


class IterRetState(TypedDict, total=False):
    original_query: str  # q
    current_refined_query: str  # q^ret_k = q (+) delta_q_k  (Eq. 5)
    accumulated_evidence: List[str]  # E_k / H^(t)
    information_gaps: List[str]  # G_k
    active_set: Dict[str, List[str]]  # Z^(t): {"cues": [...], "tags": [...], "contents": [...]}
    visited_content_ids: List[str]  # masked retrieval, Eq. 5: M \ M_ret_{k-1}
    search_trajectory: List[SearchStep]
    iteration_count: int
    max_iterations: int  # n_max
    consecutive_stuck_reflects: int  # toward n_cap
    _scratch_new_retrieval: List[str]  # content ids retrieved this round, awaiting Reflect's f_route
    final_answer: Optional[str]


DEFAULT_MAX_ITERATIONS = 5  # n_max, main config default
DEFAULT_MAX_STUCK_REFLECTS = 2  # n_cap


def new_state(original_query: str, *, max_iterations: int = DEFAULT_MAX_ITERATIONS) -> IterRetState:
    return IterRetState(
        original_query=original_query,
        current_refined_query=original_query,
        accumulated_evidence=[],
        information_gaps=["initial: no evidence gathered yet"],
        active_set={"cues": [], "tags": [], "contents": []},
        visited_content_ids=[],
        search_trajectory=[],
        iteration_count=0,
        max_iterations=max_iterations,
        consecutive_stuck_reflects=0,
        _scratch_new_retrieval=[],
        final_answer=None,
    )
