"""Maximal Marginal Relevance (MMR) selector.

Iteratively selects passages that maximise *relevance* to the query while
minimising *redundancy* with already-selected context.

    score(p) = λ · relevance(p) − (1 − λ) · max_sim(p, selected)

- **Relevance** — normalised Cross-Encoder score (falls back to inverse rank
  when CE is disabled).
- **Similarity** — Jaccard similarity over entity sets (fast, no embeddings).
- **λ** — trade-off parameter, default 0.5.  Exposed via ``--mmr_lambda``.

Reference: Carbonell & Goldstein, "The Use of MMR, Diversity-Based Reranking
           for Reordering Documents and Producing Summaries", SIGIR 1998.
"""

import logging
from typing import List, Set

import numpy as np

from .base_selector import BaseSelector

logger = logging.getLogger(__name__)


class MMRSelector(BaseSelector):
    """Diversity-aware selector based on Maximal Marginal Relevance."""

    # ------------------------------------------------------------------
    def _entity_jaccard(self, ents_a: Set[str], ents_b: Set[str]) -> float:
        """Jaccard similarity between two entity sets."""
        if not ents_a or not ents_b:
            return 0.0
        intersection = len(ents_a & ents_b)
        union = len(ents_a | ents_b)
        return intersection / union if union > 0 else 0.0

    # ------------------------------------------------------------------
    def select_context(
        self, query: str, candidate_passages: List[str],
    ) -> List[str]:
        target_size = getattr(self.config, "filtering_target_size", 14)
        min_safety = getattr(self.config, "min_safety_passages", 5)
        mmr_lambda = getattr(self.config, "mmr_lambda", 0.5)
        n = len(candidate_passages)

        if n <= target_size:
            self._log_recall(query, n, target_size)
            return candidate_passages

        # ------ Relevance scores (normalised to [0, 1]) ------
        ce_raw = self.compute_ce_scores(query, candidate_passages)
        # If CE is disabled, fall back to inverse-rank relevance
        if np.all(ce_raw == 0):
            relevance = np.array([(n - i) / n for i in range(n)])
        else:
            r_min, r_max = ce_raw.min(), ce_raw.max()
            if r_max - r_min > 1e-8:
                relevance = (ce_raw - r_min) / (r_max - r_min)
            else:
                relevance = np.full(n, 0.5)

        # ------ Pre-compute entity sets ------
        ent_sets = [self.get_passage_entities(p) for p in candidate_passages]

        # ------ Safety net: always include top-k PPR passages ------
        selected_idx: List[int] = list(range(min(min_safety, n)))
        remaining = set(range(n)) - set(selected_idx)

        # Accumulated entity coverage from selected passages
        selected_entities: Set[str] = set()
        for i in selected_idx:
            selected_entities |= ent_sets[i]

        # ------ Iterative MMR selection ------
        while len(selected_idx) < target_size and remaining:
            best_idx = -1
            best_score = -float("inf")

            for i in remaining:
                # Max Jaccard similarity to any already-selected passage
                max_sim = max(
                    (self._entity_jaccard(ent_sets[i], ent_sets[j])
                     for j in selected_idx),
                    default=0.0,
                )
                score = mmr_lambda * relevance[i] - (1.0 - mmr_lambda) * max_sim
                if score > best_score:
                    best_score = score
                    best_idx = i

            if best_idx < 0:
                break

            selected_idx.append(best_idx)
            remaining.discard(best_idx)
            selected_entities |= ent_sets[best_idx]

        selected_idx.sort()  # Preserve reading order

        scores = np.array([relevance[i] for i in range(n)])
        self._log_selection(query, candidate_passages, selected_idx, scores)
        self._log_recall(query, len(selected_idx), target_size)
        return [candidate_passages[i] for i in selected_idx]
