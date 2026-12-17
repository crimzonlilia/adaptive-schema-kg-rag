"""Base selector — shared infrastructure for all reasoning selectors.

Provides:
- Entity loading from OpenIE JSON
- Token-based entity matching
- Cross-Encoder model management
- The original weighted-sum selection as the default ``select_context``
"""

import json
import logging
import os
import re
from typing import Dict, FrozenSet, List, Set

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------
_STOPWORDS: frozenset = frozenset({
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "is", "are",
    "was", "were", "and", "or", "but", "with", "by", "from", "as", "it",
    "its", "this", "that", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "shall", "should", "may",
    "might", "can", "could", "no", "not", "so", "if", "then", "than",
    "when", "where", "who", "whom", "which", "what", "how",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> Set[str]:
    """Lowercase tokenisation, dropping stopwords and single-char tokens."""
    return {
        t for t in _TOKEN_RE.findall(text.lower())
        if len(t) > 1 and t not in _STOPWORDS
    }


# ---------------------------------------------------------------------------
# Base Selector
# ---------------------------------------------------------------------------
class BaseSelector:
    """Original weighted-sum selector (rank + CE + structural overlap).

    This is the *safe default* — it reproduces the behaviour of the legacy
    ``ReasoningContextSelector`` so that ``--selector_type base`` does not
    change any existing results.
    """

    # Class-level recall tracking (shared across all instances)
    _recall_sum: float = 0.0
    _recall_count: int = 0

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    def __init__(self, hipporag):
        self.hipporag = hipporag
        self.config = hipporag.global_config
        self.ce_model = None
        self.last_loaded_path = None

        # Load Cross-Encoder if required by *any* selector
        if self.config.use_context_filtering and self.config.use_cross_encoder:
            self._load_cross_encoder()

        # passage → raw entity strings (lowered)
        self.passage_to_entities: Dict[str, Set[str]] = {}
        # passage → set of entity *token-sets* (for fast overlap)
        self.passage_to_entity_tokens: Dict[str, Set[FrozenSet[str]]] = {}

        if self.config.use_context_filtering:
            # Try initial load, but we will lazy-check later in case
            # main_gliner.py overrides hipporag.openie_results_path after init
            path = getattr(hipporag, "openie_results_path", None)
            if path:
                self._load_entity_index(path)
                # Only mark as loaded if we actually got data
                if self.passage_to_entities:
                    self.last_loaded_path = path

    def _load_cross_encoder(self):
        try:
            from sentence_transformers import CrossEncoder
            logger.info("Loading Cross-Encoder: %s", self.config.rerank_model_name)
            self.ce_model = CrossEncoder(self.config.rerank_model_name)
        except ImportError:
            logger.error("sentence_transformers not installed — CrossEncoder disabled.")

    def _load_entity_index(self, openie_path: str):
        """Build passage → entity maps from an OpenIE JSON file."""
        if not openie_path or not os.path.exists(openie_path):
            logger.warning("Entity index path missing or invalid: %s", openie_path)
            return

        try:
            logger.info("Loading entity index from: %s", openie_path)
            with open(openie_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            
            # Clear existing data if we are reloading
            self.passage_to_entities.clear()
            self.passage_to_entity_tokens.clear()

            for doc in data.get("docs", []):
                passage = doc["passage"]
                raw_ents = {e.lower() for e in doc.get("extracted_entities", [])}
                self.passage_to_entities[passage] = raw_ents
                self.passage_to_entity_tokens[passage] = {
                    frozenset(tokenize(e)) for e in raw_ents if tokenize(e)
                }
            logger.info("Entity index loaded: %d passages.", len(self.passage_to_entities))
        except Exception as exc:
            logger.error("Failed to load entity index: %s", exc)

    def _ensure_entities_loaded(self):
        """Lazy check: reload entities if hipporag.openie_results_path changed."""
        current_path = getattr(self.hipporag, "openie_results_path", None)
        if not current_path:
            return

        # Normalise to absolute for reliable comparison
        try:
            current_abs = os.path.abspath(current_path)
        except (TypeError, ValueError):
            return

        last_abs = os.path.abspath(self.last_loaded_path) if self.last_loaded_path else None

        if current_abs != last_abs:
            logger.info("Entity path changed: %s → %s. Reloading.", last_abs, current_abs)
            self._load_entity_index(current_abs)
            if self.passage_to_entities:
                self.last_loaded_path = current_abs
            else:
                logger.warning("Reload produced 0 passages — keeping old data.")

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------
    def get_passage_entities(self, passage: str) -> Set[str]:
        """Return the raw (lowered) entity set for a passage."""
        self._ensure_entities_loaded()
        return self.passage_to_entities.get(passage, set())

    def get_passage_entity_tokens(self, passage: str) -> Set[FrozenSet[str]]:
        """Return the tokenised entity set for a passage."""
        self._ensure_entities_loaded()
        return self.passage_to_entity_tokens.get(passage, set())

    def extract_query_entities(
        self, query: str, candidate_passages: List[str],
    ) -> Set[str]:
        """Token-overlap matching: find passage entities that share ≥1 token
        with the query."""
        self._ensure_entities_loaded()
        query_tokens = tokenize(query)
        matched: Set[str] = set()
        for p in candidate_passages:
            for ent in self.passage_to_entities.get(p, set()):
                if tokenize(ent) & query_tokens:
                    matched.add(ent)
        return matched

    def compute_ce_scores(
        self, query: str, passages: List[str],
    ) -> np.ndarray:
        """Return z-score normalised Cross-Encoder scores (or zeros)."""
        n = len(passages)
        if not (self.config.use_cross_encoder and self.ce_model):
            return np.zeros(n)
        pairs = [[query, p] for p in passages]
        raw = np.array(self.ce_model.predict(pairs), dtype=float)
        std = raw.std()
        if std > 1e-8:
            return (raw - raw.mean()) / std
        return np.zeros(n)

    # ------------------------------------------------------------------
    # Default selection (weighted sum — legacy behaviour)
    # ------------------------------------------------------------------
    def select_context(
        self, query: str, candidate_passages: List[str],
    ) -> List[str]:
        """Score → sort → top-k.  Reproduces the original selector exactly."""
        target_size = getattr(self.config, "filtering_target_size", 14)
        min_safety = getattr(self.config, "min_safety_passages", 5)
        w_rank = getattr(self.config, "w_rank", 0.5)
        w_ce = getattr(self.config, "w_ce", 0.4)
        w_struct = getattr(self.config, "w_struct", 0.1)

        if getattr(self.config, "safe_mode_reasoning", False):
            target_size = max(target_size, 16)
            min_safety = max(min_safety, 5)
            w_struct = 0.0

        n = len(candidate_passages)
        if n <= target_size:
            self._log_recall(query, n, target_size)
            return candidate_passages

        # --- rank scores ---
        rank_scores = np.array([(n - i) / n for i in range(n)])

        # --- CE scores ---
        ce_scores = self.compute_ce_scores(query, candidate_passages)

        # --- structural overlap ---
        struct_scores = np.zeros(n)
        if self.config.use_structural_constraint:
            query_ents = self.extract_query_entities(query, candidate_passages)
            query_ent_tokens = {
                frozenset(tokenize(e)) for e in query_ents if tokenize(e)
            }
            for i, p in enumerate(candidate_passages):
                p_tokens = self.get_passage_entity_tokens(p)
                if not p_tokens:
                    continue
                struct_scores[i] = sum(
                    1 for pet in p_tokens
                    if any(pet & qet for qet in query_ent_tokens)
                )
            s_max = struct_scores.max()
            if s_max > 0:
                struct_scores /= s_max

        final = w_rank * rank_scores + w_ce * ce_scores + w_struct * struct_scores

        # --- selection with safety net ---
        safety = set(range(min(min_safety, n)))
        rest = [(i, final[i]) for i in range(n) if i not in safety]
        rest.sort(key=lambda x: x[1], reverse=True)

        selected = sorted(safety)
        for idx, _ in rest:
            if len(selected) >= target_size:
                break
            selected.append(idx)
        selected.sort()

        self._log_selection(query, candidate_passages, selected, final)
        self._log_recall(query, len(selected), target_size)
        return [candidate_passages[i] for i in selected]

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    def _log_selection(
        self,
        query: str,
        passages: List[str],
        selected_idx: List[int],
        scores: np.ndarray,
    ):
        logger.debug("Context selection for '%s…': kept %d/%d",
                      query[:40], len(selected_idx), len(passages))
        for i in selected_idx[:5]:
            logger.debug("  [%3d] score=%.3f  '%s…'",
                          i, scores[i], passages[i][:50])

    def _log_recall(self, query: str, selected: int, target: int):
        recall = selected / max(target, 1)
        self.__class__._recall_sum += recall
        self.__class__._recall_count += 1
        avg = self.__class__._recall_sum / self.__class__._recall_count
        logger.info("Context recall '%s…': %.3f (avg %.3f)", query[:30], recall, avg)

    @classmethod
    def get_average_recall(cls) -> float:
        return cls._recall_sum / cls._recall_count if cls._recall_count else 1.0
