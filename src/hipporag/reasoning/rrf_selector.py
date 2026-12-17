"""Reciprocal Rank Fusion (RRF) selector.

Fuses three independent ranking signals without learnable weights:

1. **PPR rank** — position in the HippoRAG retrieval output (input order).
2. **CE rank** — position after sorting by Cross-Encoder relevance score.
3. **Entity-Overlap rank** — position after sorting by Jaccard overlap
   between passage entities and query entities.

Formula:  score(p) = Σ  1 / (k + rank_signal(p))     with k = 60 (default).

Reference: Cormack, Clarke & Buettcher, "Reciprocal Rank Fusion outperforms
           Condorcet and individual Rank Learning Methods", SIGIR 2009.
"""

import logging
from typing import List

import numpy as np

from .base_selector import BaseSelector, tokenize

logger = logging.getLogger(__name__)


class RRFSelector(BaseSelector):
    """Rank-fusion selector — no weights to tune."""

    # k = 60 is the universally accepted default from the original paper.
    RRF_K: int = 60

    # ------------------------------------------------------------------
    def select_context(
        self, query: str, candidate_passages: List[str],
    ) -> List[str]:
        target_size = getattr(self.config, "filtering_target_size", 14)
        min_safety = getattr(self.config, "min_safety_passages", 5)
        n = len(candidate_passages)

        if n <= target_size:
            self._log_recall(query, n, target_size)
            return candidate_passages

        k = self.RRF_K

        # ------ Signal 1: PPR rank (input order = rank) ------
        ppr_rank = np.arange(n)  # 0-indexed: best passage has rank 0

        # ------ Signal 2: CE rank ------
        ce_raw = self.compute_ce_scores(query, candidate_passages)
        # Higher CE score → lower (better) rank
        ce_rank = np.argsort(-ce_raw).argsort()

        # ------ Signal 3: Entity-Overlap rank (Jaccard) ------
        query_ents = self.extract_query_entities(query, candidate_passages)
        overlap_scores = np.zeros(n)
        if query_ents:
            for i, p in enumerate(candidate_passages):
                p_ents = self.get_passage_entities(p)
                if not p_ents:
                    continue
                intersection = len(p_ents & query_ents)
                union = len(p_ents | query_ents)
                overlap_scores[i] = intersection / union if union > 0 else 0.0
        # Higher Jaccard → lower (better) rank
        overlap_rank = np.argsort(-overlap_scores).argsort()

        # ------ RRF fusion ------
        if self.config.use_structural_constraint:
            # Fuse all 3 signals
            rrf_scores = (
                1.0 / (k + ppr_rank)
                + 1.0 / (k + ce_rank)
                + 1.0 / (k + overlap_rank)
            )
        else:
            # Fuse only PPR and CE
            rrf_scores = (
                1.0 / (k + ppr_rank)
                + 1.0 / (k + ce_rank)
            )

        # ------ Selection with safety net ------
        safety = set(range(min(min_safety, n)))
        rest = [(i, rrf_scores[i]) for i in range(n) if i not in safety]
        rest.sort(key=lambda x: x[1], reverse=True)

        selected = sorted(safety)
        for idx, _ in rest:
            if len(selected) >= target_size:
                break
            selected.append(idx)
        selected.sort()

        self._log_selection(query, candidate_passages, selected, rrf_scores)
        self._log_recall(query, len(selected), target_size)
        return [candidate_passages[i] for i in selected]
