"""Graph-Path Guided Context Selector.

Selects context passages by leveraging the knowledge graph's topology:
passages whose entities lie on short reasoning paths to query entities
are prioritised.

This selector supports:
1. Standard BFS (unweighted hops).
2. Dijkstra Routing (edge-weight aware costs).
"""

import logging
import os
from collections import deque
from typing import Dict, List, Set, Tuple, Optional

import numpy as np

from .base_selector import BaseSelector
from ..utils.misc_utils import text_processing, compute_mdhash_id

logger = logging.getLogger(__name__)


class GraphPathSelector(BaseSelector):
    """Select passages whose entities are graph-reachable from query entities.

    Supports both BFS (unweighted) and Dijkstra (weighted) path routing.
    CE score is used as a tiebreaker.
    """

    def _get_graph(self):
        """Return the igraph.Graph from HippoRAG, or None."""
        g = getattr(self.hipporag, "graph", None)
        if g is not None and g.vcount() > 0:
            return g
        return None

    def _get_name_to_idx(self) -> Dict[str, int]:
        """Return node-name → vertex-index mapping."""
        return getattr(self.hipporag, "node_name_to_vertex_idx", {})

    def _entity_to_node_idx(self, ent: str, name_to_idx: Dict[str, int]) -> Optional[int]:
        """Map a raw string entity to its graph node index."""
        processed = text_processing(ent)
        hash_id = compute_mdhash_id(processed, prefix="entity-")
        return name_to_idx.get(hash_id)

    @staticmethod
    def _multi_source_bfs(
        graph, source_idxs: List[int], max_hops: int,
    ) -> Dict[int, int]:
        """Run BFS from all sources simultaneously.

        Returns {vertex_idx: min_hops} for vertices reachable within max_hops.
        """
        dist: Dict[int, int] = {}
        queue = deque()
        for s in source_idxs:
            if s not in dist:
                dist[s] = 0
                queue.append(s)

        while queue:
            v = queue.popleft()
            d = dist[v]
            if d >= max_hops:
                continue
            for nb in graph.neighbors(v):
                if nb not in dist:
                    dist[nb] = d + 1
                    queue.append(nb)
        return dist

    def select_context(
        self, query: str, candidate_passages: List[str],
    ) -> List[str]:
        target_size = getattr(self.config, "filtering_target_size", 14)
        min_safety = getattr(self.config, "min_safety_passages", 5)
        n = len(candidate_passages)

        if n <= target_size:
            self._log_recall(query, n, target_size)
            return candidate_passages

        graph = self._get_graph()
        name_to_idx = self._get_name_to_idx()

        # ------ Compute CE scores (used as tiebreaker) ------
        ce_raw = self.compute_ce_scores(query, candidate_passages)

        # ------ Compute graph-path scores ------
        path_scores = np.zeros(n)

        if graph is not None and name_to_idx:
            # 1. Get query entities and map them to graph vertex indices
            query_ents = self.extract_query_entities(query, candidate_passages)
            source_idxs = [
                idx for ent in query_ents
                if (idx := self._entity_to_node_idx(ent, name_to_idx)) is not None
            ]

            if source_idxs:
                # 2. Path routing & distance mapping
                max_hops = getattr(self.config, "max_hops", 3)
                
                # Check environment variables
                use_dijkstra = os.environ.get('USE_DIJKSTRA', 'False').lower() in ('true', '1')
                # gamma = 1.0 -> flat reachability score (paper setting); < 1.0 discounts distant entities
                gamma = float(os.environ.get('BFS_GAMMA', '1.0'))

                if use_dijkstra:
                    # Convert edge weights w to costs: cost = 1 / w
                    if "weight" in graph.es.attributes():
                        costs = [1.0 / w if w > 0 else 1.0 for w in graph.es["weight"]]
                    else:
                        costs = [1.0] * graph.ecount()
                    
                    # Compute shortest path distances using C-optimized Dijkstra in igraph
                    dist_matrix = np.array(graph.distances(source=source_idxs, weights=costs))
                    
                    # Find min distance for each node across all query sources
                    min_dists = np.min(dist_matrix, axis=0)
                    
                    # Only map nodes within max_hops cost limit
                    valid_idxs = np.where(min_dists <= max_hops)[0]
                    dist_map = {int(v_idx): float(min_dists[v_idx]) for v_idx in valid_idxs}
                else:
                    dist_map = self._multi_source_bfs(graph, source_idxs, max_hops)

                # 3. Score each passage
                for i, p in enumerate(candidate_passages):
                    p_ents = self.get_passage_entities(p)
                    if not p_ents:
                        continue

                    path_weight = 0.0
                    total = 0
                    for ent in p_ents:
                        idx = self._entity_to_node_idx(ent, name_to_idx)
                        if idx is None:
                            continue
                        total += 1
                        if idx in dist_map:
                            path_weight += (gamma ** dist_map[idx])

                    if total > 0:
                        path_scores[i] = path_weight / total

                routing_type = "Dijkstra" if use_dijkstra else "BFS"
                logger.info(
                    "Graph-path scoring (%s): %d query entities, %d source vertices, "
                    "reached %d vertices within %d limit. Using BFS_GAMMA = %.2f",
                    routing_type, len(query_ents), len(source_idxs),
                    len(dist_map), max_hops, gamma
                )
            else:
                logger.warning("No query entities mapped to graph vertices. Falling back to CE-only ranking.")
        else:
            logger.warning("Graph not available for path scoring. Falling back to CE-only ranking.")

        # ------ Ranking: path_score primary, CE secondary (no weights) ------
        # Normalise CE to [0, 1] for tiebreaking
        ce_min, ce_max = ce_raw.min(), ce_raw.max()
        if ce_max - ce_min > 1e-8:
            ce_norm = (ce_raw - ce_min) / (ce_max - ce_min)
        else:
            ce_norm = np.full(n, 0.5)

        # Combined key: path_score is primary (higher is better), ce_norm is tiebreaker
        sort_key = path_scores * 100.0 + ce_norm

        # ------ Selection with safety net ------
        safety = set(range(min(min_safety, n)))
        rest = [(i, sort_key[i]) for i in range(n) if i not in safety]
        rest.sort(key=lambda x: x[1], reverse=True)

        selected = sorted(safety)
        for idx, _ in rest:
            if len(selected) >= target_size:
                break
            selected.append(idx)
        selected.sort()

        logger.info(
            "GraphPath selection for '%s…': kept %d/%d (path_scores: min=%.2f, max=%.2f, mean=%.2f)",
            query[:30], len(selected), n,
            path_scores.min(), path_scores.max(), path_scores.mean(),
        )

        self._log_recall(query, len(selected), target_size)
        return [candidate_passages[i] for i in selected]
