"""
schema_expander.py — Adaptive schema expansion via relation clustering.

The adaptive schema works as follows:
1. After initial extraction with seed schema, analyze passages for
   entity pairs that co-occur but have NO relation extracted.
2. Extract contextual phrases between those entity pairs.
3. Embed those phrases with SentenceTransformer.
4. Cluster with AgglomerativeClustering to discover new canonical relation types.
5. Save expanded schema for re-extraction.

Usage:
    expander = SchemaExpander()
    new_relations = expander.expand_from_corpus(extraction_results)
"""

import logging
import re
from typing import Dict, List, Set, Tuple, Optional
from collections import Counter, defaultdict
from src.gliner_pipeline.relation_cleaner import RelationCleaner
import numpy as np

# ---------------------------------------------------------------------------
# Symmetric / Inverse relation table
# Keys ending with _of / _by / _in  ->  their logical inverse.
# SYMMETRIC means the inverse uses the SAME relation name.
# ---------------------------------------------------------------------------
_INVERSE_RELATION_MAP: Dict[str, str] = {
    # Parent-child
    "son_of":           "parent_of",
    "daughter_of":      "parent_of",
    "child_of":         "parent_of",
    "children_of":      "parent_of",
    "father_of":        "child_of",
    "mother_of":        "child_of",
    "parent_of":        "child_of",
    # Grand-
    "grandson_of":      "grandparent_of",
    "granddaughter_of": "grandparent_of",
    "grandchild_of":    "grandparent_of",
    "grandfather_of":   "grandchild_of",
    "grandmother_of":   "grandchild_of",
    "grandparent_of":   "grandchild_of",
    # Siblings
    "brother_of":       "sibling_of",
    "sister_of":        "sibling_of",
    "sibling_of":       "sibling_of",   # symmetric
    # Spouse
    "husband_of":       "wife_of",
    "wife_of":          "husband_of",
    "spouse_of":        "spouse_of",    # symmetric
    "married_to":       "married_to",  # symmetric
    # In-laws
    "son_in":           "parent_of",    # son-in-law pattern
    "daughter_in":      "parent_of",
    "father_in":        "child_of",
    "mother_in":        "child_of",
    # Ruler / territory  (asymmetric — no automatic inverse)
    # birth / death (no inverse needed)
}


def _get_inverse_relation(rel_name: str) -> Optional[str]:
    """Return the inverse relation name for a given relation, or None."""
    return _INVERSE_RELATION_MAP.get(rel_name, None)

logger = logging.getLogger(__name__)


def _extract_context_between_entities(
    text: str, entity_a: str, entity_b: str, max_len: int = 80
) -> Optional[str]:
    """
    Extract shortest valid context between ANY occurrence of two entities.
    """

    text_lower = text.lower()
    a_l, b_l = entity_a.lower(), entity_b.lower()

    # find ALL positions
    def find_all(s, sub):
        start = 0
        res = []
        while True:
            idx = s.find(sub, start)
            if idx == -1:
                break
            res.append(idx)
            start = idx + 1
        return res

    pos_a_list = find_all(text_lower, a_l)
    pos_b_list = find_all(text_lower, b_l)

    if not pos_a_list or not pos_b_list:
        return None

    best = None
    best_len = 9999

    for pa in pos_a_list:
        for pb in pos_b_list:
            if pa > pb:
                pa, pb = pb, pa
                a_l, b_l = b_l, a_l

            start = pa + len(a_l)
            end = pb
            between = text[start:end].strip()

            if 2 <= len(between) <= max_len:
                if len(between) < best_len:
                    best = between
                    best_len = len(between)

    if not best:
        return None

    best = re.sub(r'\s+', ' ', best).strip(" ,;:")

    if best.lower() in {"and", "or", "the", "a", "an", "is", "are"}:
        return None

    return best

class SchemaExpander:
    """
    Discovers new relation types from the corpus by analyzing context
    between co-occurring entities, then clustering those contexts
    using SentenceTransformer + AgglomerativeClustering.
    """

    def __init__(
        self,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        distance_threshold: float = 0.35,
        min_cluster_size: int = 5,
        min_context_freq: int = 3,
        max_contexts_per_doc: int = 20,
    ):
        """
        Args:
            embedding_model_name: SentenceTransformer model for encoding context phrases.
            distance_threshold: Distance threshold for AgglomerativeClustering.
                Lower = more strict (fewer, tighter clusters).
            min_cluster_size: Minimum contexts in a cluster to become a new relation.
            min_context_freq: Minimum times a context pattern must appear.
            max_contexts_per_doc: Max entity-pair contexts to extract per document.
        """
        self.embedding_model_name = embedding_model_name
        self.distance_threshold = distance_threshold
        self.min_cluster_size = min_cluster_size
        self.min_context_freq = min_context_freq
        self.max_contexts_per_doc = max_contexts_per_doc
        self._model = None

    def _load_model(self):
        """Lazy load the SentenceTransformer model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading SentenceTransformer: {self.embedding_model_name}")
            self._model = SentenceTransformer(self.embedding_model_name)
        return self._model

    def _find_uncovered_entity_pairs(
        self,
        entities: List[str],
        triples: List[List[str]],
        text: str,
        max_char_distance: int = 150,
        max_pairs: int = 40,
    ) -> List[Tuple[str, str]]:
        """
        Find entity pairs that co-occur in a passage but have NO
        relation extracted between them, with a distance constraint.
        """
        # Covered pairs (already have a triple)
        covered_pairs = set()
        for t in triples:
            if len(t) >= 3:
                covered_pairs.add((t[0].lower(), t[2].lower()))
                covered_pairs.add((t[2].lower(), t[0].lower()))

        # Precompute positions of all occurrences
        positions = {}
        text_lower = text.lower()
        for ent in entities:
            ent_l = ent.lower()
            positions[ent] = []
            start = 0
            while True:
                idx = text_lower.find(ent_l, start)
                if idx == -1:
                    break
                positions[ent].append(idx)
                start = idx + 1

        uncovered = []

        for i, ent_a in enumerate(entities):
            for j, ent_b in enumerate(entities):
                if i >= j:
                    continue

                pair = (ent_a.lower(), ent_b.lower())
                if pair in covered_pairs:
                    continue

                # Distance filter: are any occurrences close enough?
                close_enough = False
                for pa in positions.get(ent_a, []):
                    for pb in positions.get(ent_b, []):
                        if abs(pa - pb) <= max_char_distance:
                            close_enough = True
                            break
                    if close_enough:
                        break

                if close_enough:
                    uncovered.append((ent_a, ent_b))

                if len(uncovered) >= max_pairs:
                    return uncovered

        return uncovered

    def _extract_contexts_from_results(
        self,
        extraction_results: List[Dict],
    ) -> List[Dict]:
        """
        Extract contextual phrases between uncovered entity pairs
        from all extraction results.
        """
        from tqdm import tqdm
        all_contexts = []

        for doc in tqdm(extraction_results, desc="Extracting contexts"):
            passage = doc.get("passage", "")
            entities = doc.get("extracted_entities", [])
            triples = doc.get("extracted_triples", [])

            if len(entities) < 2:
                continue

            # Find entity pairs not covered by existing triples
            uncovered = self._find_uncovered_entity_pairs(
                entities, triples, passage
            )

            # Extract context between uncovered pairs
            doc_contexts_count = 0
            for ent_a, ent_b in uncovered:
                if doc_contexts_count >= self.max_contexts_per_doc:
                    break

                context = _extract_context_between_entities(
                    passage, ent_a, ent_b
                )

                if context:
                    all_contexts.append({
                        "context": context,
                        "entity_a": ent_a,
                        "entity_b": ent_b,
                    })
                    doc_contexts_count += 1

        return all_contexts
        
    def _normalize_relation_name(self, context: str) -> Optional[str]:
        words = context.lower().split()

        # Remove trivial stopwords
        stopwords = {"the", "a", "an", "and", "or"}
        words = [w for w in words if w not in stopwords]

        if not words:
            return None

        # Limit length
        words = words[:3]
        name = "_".join(words)

        # Clean characters
        name = re.sub(r'[^a-z0-9_]', '', name).strip('_')

        if not name:
            return None

        #  HARD FILTERS (core fix)

        # 1. Too short / meaningless
        if name in {"is", "was", "are", "be"}:
            return None

        # 2. Single token → almost always garbage
        if "_" not in name:
            return None

        # 3. Contains number → drop
        if any(c.isdigit() for c in name):
            return None

        # 4. Sentence-like pattern
        if name.startswith(("he_", "she_", "it_", "they_", "the_")):
            return None

        # 5. Too long (over-specific)
        if len(name.split("_")) > 3:
            return None

        # 6. ONLY KEEP VALID RELATION PATTERNS
        valid_suffix = ("_by", "_of", "_in", "_at", "_from", "_with")
        if not name.endswith(valid_suffix):
            return None

        return name

    def expand_from_corpus(
        self,
        extraction_results: List[Dict],
        existing_relations: Dict[str, str],
    ) -> Dict[str, str]:
        """
        Analyze the corpus extraction results and discover new relation types
        by clustering contextual phrases between uncovered entity pairs.

        Args:
            extraction_results: List of HippoRAG-format extraction dicts
                (with passage, extracted_entities, extracted_triples).
            existing_relations: Current relation label dict {name: description}.

        Returns:
            Dict of newly discovered relation labels {name: description}.
        """
        logger.info("Step 1: Extracting contexts between uncovered entity pairs...")
        contexts = self._extract_contexts_from_results(extraction_results)

        if not contexts:
            logger.info("No uncovered entity pair contexts found.")
            return {}

        logger.info(f"Found {len(contexts)} context phrases from uncovered pairs.")

        # Count context frequencies
        context_counts = Counter(c["context"].lower() for c in contexts)

        # Filter by minimum frequency
        frequent_contexts = [
            c for c in contexts
            if context_counts[c["context"].lower()] >= self.min_context_freq
        ]

        # Deduplicate contexts for clustering (keep unique strings)
        unique_context_strings = list(set(
            c["context"] for c in frequent_contexts
        ))

        if len(unique_context_strings) < 2:
            logger.info(
                f"Only {len(unique_context_strings)} unique frequent contexts. "
                "Not enough for clustering."
            )
            return {}

        logger.info(
            f"Step 2: Clustering {len(unique_context_strings)} unique context phrases..."
        )

        # Embed context strings
        model = self._load_model()
        embeddings = model.encode(unique_context_strings, show_progress_bar=True)

        # Cluster
        from sklearn.cluster import AgglomerativeClustering

        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=self.distance_threshold,
            metric="cosine",
            linkage="average",
        )
        labels = clustering.fit_predict(embeddings)

        # Build clusters
        clusters: Dict[int, List[Tuple[str, int]]] = {}
        for ctx, label in zip(unique_context_strings, labels):
            if label not in clusters:
                clusters[label] = []
            count = context_counts.get(ctx.lower(), 1)
            clusters[label].append((ctx, count))

        # Filter clusters by minimum size
        valid_clusters = {
            cid: members
            for cid, members in clusters.items()
            if sum(m[1] for m in members) >= self.min_cluster_size
        }

        logger.info(
            f"Found {len(valid_clusters)} valid clusters "
            f"(from {len(clusters)} total clusters)."
        )

        # Convert clusters to relation labels
        new_relations: Dict[str, str] = {}
        existing_names = set(existing_relations.keys())

        for cluster_id, members in valid_clusters.items():
            # Sort by frequency
            members.sort(key=lambda x: x[1], reverse=True)
            canonical_context = members[0][0]
            total_count = sum(m[1] for m in members)

            # Generate relation name
            rel_name = self._normalize_relation_name(canonical_context)

            if not rel_name:
                continue

            if rel_name in existing_names or rel_name in new_relations:
                continue

            # Skip if already exists
            if rel_name in existing_names or rel_name in new_relations:
                # Try with suffix
                rel_name = f"{rel_name}_v2"
                if rel_name in existing_names or rel_name in new_relations:
                    continue

            # Create description from cluster members
            member_examples = [m[0] for m in members[:5]]
            description = (
                f"Discovered relation (count={total_count}). "
                f"Example contexts: {'; '.join(member_examples)}"
            )

            new_relations[rel_name] = description

        logger.info(
            f"Step 3: Discovered {len(new_relations)} new relation types: "
            f"{list(new_relations.keys())[:10]}"
        )

        return new_relations

    def expand_and_inject(
        self,
        extraction_results: List[Dict],
        existing_relations: Dict[str, str],
        min_cluster_size: Optional[int] = None,
    ) -> Tuple[Dict[str, str], int]:
        """
        Single-pass adaptive schema expansion with post-hoc triple injection.

        Instead of discovering new relations and requiring a second GLiNER pass,
        this method:
        1. Finds uncovered entity pairs (same as expand_from_corpus)
        2. Extracts context between them
        3. Clusters contexts to discover new relation types
        4. DIRECTLY INJECTS new triples into extraction_results (in-place)

        This works because:
        - Entities are already found by GLiNER (high quality)
        - The context between entity pairs IS the evidence for the relation
        - Clustering validates the relation (must appear >= min_cluster_size times)

        Args:
            extraction_results: List of extraction dicts (MODIFIED IN-PLACE).
            existing_relations: Current relation label dict.

        Returns:
            Tuple of (new_relations dict, total_injected_triples count).
        """
        logger.info("=" * 60)
        logger.info("POST-HOC TRIPLE INJECTION (Single-Pass Adaptive)")
        logger.info("=" * 60)

        # --- Phase 1: Collect ALL uncovered contexts WITH doc index ---
        logger.info("Phase 1: Finding uncovered entity pairs across corpus...")
        from tqdm import tqdm

        all_contexts_with_source = []  # List of {context, entity_a, entity_b, doc_idx}

        for doc_idx, doc in enumerate(tqdm(extraction_results, desc="Scanning for gaps")):
            passage = doc.get("passage", "")
            entities = doc.get("extracted_entities", [])
            triples = doc.get("extracted_triples", [])

            if len(entities) < 2:
                continue

            uncovered = self._find_uncovered_entity_pairs(
                entities, triples, passage
            )

            doc_count = 0
            for ent_a, ent_b in uncovered:
                if doc_count >= self.max_contexts_per_doc:
                    break

                context = _extract_context_between_entities(
                    passage, ent_a, ent_b
                )

                if context:
                    all_contexts_with_source.append({
                        "context": context,
                        "entity_a": ent_a,
                        "entity_b": ent_b,
                        "doc_idx": doc_idx,
                    })
                    doc_count += 1

        if not all_contexts_with_source:
            logger.info("No uncovered entity pair contexts found. Nothing to inject.")
            return {}, 0

        logger.info(f"Found {len(all_contexts_with_source)} context phrases from uncovered pairs.")

        # --- Phase 2: Cluster contexts to discover relation types ---
        context_counts = Counter(c["context"].lower() for c in all_contexts_with_source)

        frequent_contexts = [
            c for c in all_contexts_with_source
            if context_counts[c["context"].lower()] >= self.min_context_freq
        ]

        unique_context_strings = list(set(c["context"] for c in frequent_contexts))

        if len(unique_context_strings) < 2:
            logger.info(
                f"Only {len(unique_context_strings)} unique frequent contexts. "
                "Not enough for clustering."
            )
            return {}, 0

        logger.info(f"Phase 2: Clustering {len(unique_context_strings)} unique context phrases...")

        model = self._load_model()
        embeddings = model.encode(unique_context_strings, show_progress_bar=True)

        from sklearn.cluster import AgglomerativeClustering

        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=self.distance_threshold,
            metric="cosine",
            linkage="average",
        )
        labels = clustering.fit_predict(embeddings)

        # Build context -> cluster_label mapping
        context_to_cluster = {}
        for ctx, label in zip(unique_context_strings, labels):
            context_to_cluster[ctx] = label

        # Build clusters with member info
        clusters: Dict[int, List[Tuple[str, int]]] = {}
        for ctx, label in zip(unique_context_strings, labels):
            if label not in clusters:
                clusters[label] = []
            count = context_counts.get(ctx.lower(), 1)
            clusters[label].append((ctx, count))

        target_min_size = min_cluster_size if min_cluster_size is not None else self.min_cluster_size
        valid_clusters = {
            cid: members
            for cid, members in clusters.items()
            if sum(m[1] for m in members) >= target_min_size
        }

        logger.info(
            f"Found {len(valid_clusters)} valid clusters "
            f"(from {len(clusters)} total clusters)."
        )

        # --- Phase 3: Generate relation names for valid clusters ---
        new_relations: Dict[str, str] = {}
        existing_names = set(existing_relations.keys())
        cluster_to_relation: Dict[int, str] = {}  # cluster_id -> relation_name

        for cluster_id, members in valid_clusters.items():
            members.sort(key=lambda x: x[1], reverse=True)
            canonical_context = members[0][0]
            total_count = sum(m[1] for m in members)

            rel_name = self._normalize_relation_name(canonical_context)
            if not rel_name:
                continue

            if rel_name in existing_names or rel_name in new_relations:
                continue

            member_examples = [m[0] for m in members[:5]]
            description = (
                f"Discovered relation (count={total_count}). "
                f"Example contexts: {'; '.join(member_examples)}"
            )

            new_relations[rel_name] = description
            cluster_to_relation[cluster_id] = rel_name

        logger.info(
            f"Phase 3: Named {len(new_relations)} new relation types: "
            f"{list(new_relations.keys())[:10]}"
        )

        if not new_relations:
            logger.info("No valid new relations after filtering. Nothing to inject.")
            return {}, 0

        # --- Phase 4: Inject triples back into extraction_results ---
        logger.info("Phase 4: Injecting discovered triples into extraction results...")

        # Helper: normalize text the same way HippoRAG does (lowercase, strip non-alnum)
        import re as _re
        def _norm(s: str) -> str:
            return _re.sub('[^A-Za-z0-9 ]', ' ', s.lower()).strip()

        # Build set of valid cluster IDs (those that got a relation name)
        valid_cluster_ids = set(cluster_to_relation.keys())

        # Pre-build global triple set (normalized) for cross-doc dedup
        global_triple_set: set = set()
        for doc in extraction_results:
            for t in doc.get("extracted_triples", []):
                if len(t) >= 3:
                    global_triple_set.add((_norm(t[0]), _norm(t[1]), _norm(t[2])))

        logger.info(f"  Global unique triples before injection: {len(global_triple_set)}")

        # For each context entry that belongs to a valid cluster, create a triple
        total_injected = 0
        skipped_entity_pair = 0
        skipped_global_dup = 0
        injected_per_doc: Dict[int, int] = defaultdict(int)

        for ctx_entry in frequent_contexts:
            context_str = ctx_entry["context"]
            doc_idx = ctx_entry["doc_idx"]
            ent_a = ctx_entry["entity_a"]
            ent_b = ctx_entry["entity_b"]

            cluster_id = context_to_cluster.get(context_str)
            if cluster_id is None or cluster_id not in valid_cluster_ids:
                continue

            rel_name = cluster_to_relation[cluster_id]

            doc = extraction_results[doc_idx]

            # Check 1: Skip if this entity pair already has ANY relation in this doc
            existing_pairs = set()
            for t in doc.get("extracted_triples", []):
                if len(t) >= 3:
                    pair = (t[0].lower(), t[2].lower())
                    pair_rev = (t[2].lower(), t[0].lower())
                    existing_pairs.add(pair)
                    existing_pairs.add(pair_rev)

            candidate_pair = (ent_a.lower(), ent_b.lower())
            if candidate_pair in existing_pairs:
                skipped_entity_pair += 1
                continue

            # Check 2: Skip if the normalized triple already exists globally
            norm_triple = (_norm(ent_a), _norm(rel_name), _norm(ent_b))
            norm_triple_rev = (_norm(ent_b), _norm(rel_name), _norm(ent_a))
            if norm_triple in global_triple_set or norm_triple_rev in global_triple_set:
                skipped_global_dup += 1
                continue

            # Inject the new triple
            doc["extracted_triples"].append([ent_a, rel_name, ent_b])
            global_triple_set.add(norm_triple)  # Track for subsequent dedup
            total_injected += 1
            injected_per_doc[doc_idx] += 1

            # ---------------------------------------------------------------
            # Symmetric / Inverse injection
            # If a known inverse exists, also inject [B, inverse_rel, A]
            # so that PPR can traverse the edge in BOTH directions.
            # ---------------------------------------------------------------
            inv_rel = _get_inverse_relation(rel_name)
            if inv_rel is not None:
                norm_inv = (_norm(ent_b), _norm(inv_rel), _norm(ent_a))
                norm_inv_rev = (_norm(ent_a), _norm(inv_rel), _norm(ent_b))
                if norm_inv not in global_triple_set and norm_inv_rev not in global_triple_set:
                    doc["extracted_triples"].append([ent_b, inv_rel, ent_a])
                    global_triple_set.add(norm_inv)
                    total_injected += 1
                    injected_per_doc[doc_idx] += 1

        # Log summary
        docs_with_injection = len(injected_per_doc)
        logger.info("=" * 60)
        logger.info("POST-HOC INJECTION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"New relation types discovered:  {len(new_relations)}")
        logger.info(f"Total triples injected:         {total_injected}")
        logger.info(f"Skipped (entity pair covered):  {skipped_entity_pair}")
        logger.info(f"Skipped (global duplicate):     {skipped_global_dup}")
        logger.info(f"Global unique triples after:    {len(global_triple_set)}")
        logger.info(f"Documents affected:             {docs_with_injection}")
        if docs_with_injection > 0:
            avg_per_doc = total_injected / docs_with_injection
            logger.info(f"Avg injected/affected doc:      {avg_per_doc:.1f}")
        logger.info(f"New relations: {list(new_relations.keys())}")
        logger.info("=" * 60)

        return new_relations, total_injected

    def expand_from_triples(
        self,
        all_triples: List[List[str]],
        existing_relations: Dict[str, str],
    ) -> Dict[str, str]:
        """
        Legacy method: cluster predicates directly from triples.

        Note: With schema-driven models like GLiNER2, all predicates will
        be from the seed schema, so this method won't find novel relations.
        Use expand_from_corpus() instead for true adaptive expansion.

        Args:
            all_triples: List of [subject, predicate, object] triples.
            existing_relations: Current relation label dict.

        Returns:
            Dict of newly discovered relation labels.
        """
        predicates = [t[1] for t in all_triples if len(t) == 3]
        existing_names = set(existing_relations.keys())

        # Filter out relations already in schema
        novel_predicates = [p for p in predicates if p not in existing_names]

        if not novel_predicates:
            logger.info(
                "No novel predicates found outside existing schema. "
                "This is expected with schema-driven models like GLiNER2. "
                "Use expand_from_corpus() for context-based expansion."
            )
            return {}

        pred_counts = Counter(novel_predicates)
        frequent_preds = [
            p for p, count in pred_counts.items()
            if count >= self.min_cluster_size
        ]

        if not frequent_preds:
            logger.info(f"No novel predicates with >= {self.min_cluster_size} occurrences.")
            return {}

        logger.info(f"Found {len(frequent_preds)} novel predicate types. Clustering...")

        model = self._load_model()
        embeddings = model.encode(frequent_preds, show_progress_bar=True)

        from sklearn.cluster import AgglomerativeClustering

        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=self.distance_threshold,
            metric="cosine",
            linkage="average",
        )
        labels = clustering.fit_predict(embeddings)

        clusters: Dict[int, List[Tuple[str, int]]] = {}
        for pred, label in zip(frequent_preds, labels):
            if label not in clusters:
                clusters[label] = []
            clusters[label].append((pred, pred_counts[pred]))

        new_relations: Dict[str, str] = {}
        for cluster_id, members in clusters.items():
            members.sort(key=lambda x: x[1], reverse=True)
            canonical = members[0][0]
            member_names = [m[0] for m in members[:5]]
            if len(members) > 1:
                description = f"Relation cluster including: {', '.join(member_names)}"
            else:
                description = f"Discovered relation: {canonical}"

            canonical_key = canonical.lower().replace(" ", "_").replace("-", "_")
            new_relations[canonical_key] = description

        logger.info(f"Discovered {len(new_relations)} new relation clusters.")
        return new_relations

if __name__ == "__main__":
    import sys
    import os
    import json
    import logging
    from datetime import datetime
    from .schema import get_all_relation_labels, save_schema

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    if len(sys.argv) < 2:
        print("\nUsage: python -m src.gliner_pipeline.schema_expander <file> [output] [--clean]")
        print("  --clean   Clean an existing expanded_schema.json (filter + cluster)")
        print("  (default) Generate new relations from extraction results JSON")
        print("\nExamples:")
        print("  python -m src.gliner_pipeline.schema_expander --clean outputs/musique/expanded_schema.json")
        print("  python -m src.gliner_pipeline.schema_expander outputs/musique/openie_results.json\n")
        sys.exit(1)

    clean_mode = "--clean" in sys.argv
    positional = [a for a in sys.argv[1:] if not a.startswith("--")]
    input_file = positional[0] if positional else None
    output_file = positional[1] if len(positional) > 1 else None

    if not input_file or not os.path.exists(input_file):
        print(f"Error: File not found: {input_file}")
        sys.exit(1)

    base_rels = get_all_relation_labels()

    if clean_mode:
        # === Clean an existing expanded schema ===
        output_file = output_file or input_file.replace(".json", "_cleaned.json")
        print(f"Cleaning expanded schema: {input_file}")

        with open(input_file, "r", encoding="utf-8") as f:
            schema_data = json.load(f)

        all_rels = schema_data.get("relation_labels", {})
        expanded_only = {k: v for k, v in all_rels.items() if k not in base_rels}
        print(f"Found {len(expanded_only)} expanded relations (excluding {len(base_rels)} seed)")

        cleaner = RelationCleaner()
        cleaned, stats = cleaner.clean(expanded_only)

        final_rels = {**base_rels, **cleaned}
        save_schema({
            "entity_labels": schema_data.get("entity_labels", {}),
            "relation_labels": final_rels,
        }, output_file)

        print(f"\n{'='*60}")
        print(f"Schema Cleaning Summary")
        print(f"{'='*60}")
        print(f"  Expanded relations:  {stats['original']}")
        print(f"  After noise filter:  {stats['cleaned']}")
        print(f"  Final (seed+clean):  {len(final_rels)}")
        print(f"  Final (seed+clean):  {len(final_rels)}")
        print(f"\nSaved to: {output_file}")

        # Append stats to worklog.md
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"\n### {ts} — Schema Cleaning\n"
        entry += f"- **Relations before filter:** {stats['original']}\n"
        entry += f"- **After noise filter:** {stats['cleaned']}\n"
        entry += f"- **Relations kept:** {stats['cleaned']}\n"
        try:
            with open("worklog.md", "a") as f:
                f.write(entry)
            print("Appended stats to worklog.md")
        except Exception as e:
            print(f"Warning: Could not write worklog: {e}")

    else:
        # === Expand mode (discover + auto-clean) ===
        output_file = output_file or "expanded_schema_new.json"
        print(f"Reading extraction results from: {input_file}")

        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        results = data.get("docs", [])
        if not results:
            print("Error: No documents found in the provided JSON.")
            sys.exit(1)

        print(f"Loaded {len(results)} extraction results.")
        expander = SchemaExpander()
        new_rels = expander.expand_from_corpus(results, base_rels)

        if new_rels:
            cleaner = RelationCleaner()
            cleaned, stats = cleaner.clean(new_rels)

            print(f"\nDiscovered {len(new_rels)} → Cleaned to {len(cleaned)} relations")

            save_schema({"relation_labels": cleaned}, output_file)

            print(f"Saved to: {output_file}")
        else:
            print("\nNo new relations discovered.")
