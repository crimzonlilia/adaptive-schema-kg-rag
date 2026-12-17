"""Dynamic Entity Bridging selector.

Builds a *reasoning chain* by iteratively expanding an "active entity set":

1. Start with entities extracted from the query.
2. Greedily select the candidate passage whose entity set has the largest
   intersection with the active set (weighted by CE relevance).
3. After selection, merge that passage's entities into the active set.
4. Repeat until ``target_size`` passages are selected.

This directly addresses multi-hop reasoning: passage B may share no tokens
with the query, but it shares entities with passage A — which *does* match
the query.  The greedy loop discovers this A → B bridge automatically.

NOTE: This selector is most effective when the knowledge graph is
sufficiently dense (≥ 80 k triples).  On sparse graphs the bridging signal
is weak and the selector degrades gracefully to rank-based selection.
"""

import logging
from typing import List, Set

import numpy as np

from .base_selector import BaseSelector

logger = logging.getLogger(__name__)

# Hard ceiling on greedy iterations to prevent runaway loops.
_MAX_ITERATIONS: int = 200


class BridgingSelector(BaseSelector):
    """Reasoning-chain selector via iterative entity expansion."""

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

        # ------ CE relevance (normalised to [0, 1]) ------
        ce_raw = self.compute_ce_scores(query, candidate_passages)
        if np.all(ce_raw == 0):
            relevance = np.array([(n - i) / n for i in range(n)])
        else:
            r_min, r_max = ce_raw.min(), ce_raw.max()
            if r_max - r_min > 1e-8:
                relevance = (ce_raw - r_min) / (r_max - r_min)
            else:
                relevance = np.full(n, 0.5)

        # ------ Pre-compute entity sets ------
        ent_sets: List[Set[str]] = [
            self.get_passage_entities(p) for p in candidate_passages
        ]

        # ------ Seed: safety-net passages + query entities ------
        selected_idx: List[int] = list(range(min(min_safety, n)))
        remaining = set(range(n)) - set(selected_idx)

        # Active entity set — the "frontier" of our reasoning chain
        active_entities: Set[str] = set()
        # Seed from query
        active_entities |= self.extract_query_entities(
            query, candidate_passages,
        )
        # Seed from safety-net passages
        for i in selected_idx:
            active_entities |= ent_sets[i]

        logger.debug(
            "Bridging init: %d seed entities from query + %d safety passages.",
            len(active_entities), len(selected_idx),
        )

        # ------ Greedy expansion loop ------
        iterations = 0
        while (
            len(selected_idx) < target_size
            and remaining
            and iterations < _MAX_ITERATIONS
        ):
            iterations += 1
            best_idx = -1
            best_score = -float("inf")

            for i in remaining:
                p_ents = ent_sets[i]
                if not p_ents:
                    # Passages with no entities score by pure relevance
                    bridge_score = 0.0
                else:
                    # Number of entities that bridge to our active set
                    bridge_count = len(p_ents & active_entities)
                    # Normalise by passage entity count to avoid favouring
                    # passages that are simply entity-dense
                    bridge_score = bridge_count / len(p_ents)

                # Combined: bridge_weight * bridging + relevance_weight * CE
                # Using 0.6/0.4 split to strongly favour bridging while
                # keeping CE as a tie-breaker (not a tunable hyperparameter —
                # this is an architectural choice reflecting the priority
                # BRIDGING > RELEVANCE for multi-hop).
                score = 0.6 * bridge_score + 0.4 * relevance[i]

                if score > best_score:
                    best_score = score
                    best_idx = i

            if best_idx < 0:
                break

            selected_idx.append(best_idx)
            remaining.discard(best_idx)

            # Expand the active entity set with the newly selected passage
            new_ents = ent_sets[best_idx] - active_entities
            active_entities |= new_ents

            if new_ents:
                logger.debug(
                    "Bridging step %d: passage [%d] added %d new entities "
                    "(active set: %d).",
                    iterations, best_idx, len(new_ents), len(active_entities),
                )

        selected_idx.sort()  # Preserve reading order

        logger.info(
            "Bridging complete: %d iterations, %d passages selected, "
            "%d entities in active set.",
            iterations, len(selected_idx), len(active_entities),
        )

        scores = np.array([relevance[i] for i in range(n)])
        self._log_selection(query, candidate_passages, selected_idx, scores)
        self._log_recall(query, len(selected_idx), target_size)
        return [candidate_passages[i] for i in selected_idx]
