"""
extractor.py — GLiNER2-based entity and relation extraction.

Replaces HippoRAG's LLM-based OpenIE with GLiNER2's schema-driven
multi-task extraction. Produces output compatible with HippoRAG's
openie_results_ner_*.json format.
"""

import logging
from typing import Dict, List, Optional, Any
from hashlib import md5

from tqdm import tqdm

logger = logging.getLogger(__name__)

# Entity strings to always filter out (too generic or meaningless)
ENTITY_BLACKLIST = {
    "it", "he", "she", "they", "we", "you", "i", "me", "us",
    "this", "that", "these", "those", "which", "who", "whom",
    "his", "her", "its", "their", "our", "my", "your",
}


def post_process(
    entities: List[str],
    triples: List[List[str]],
    min_entity_len: int = 2,
    filter_numeric: bool = True,
) -> Dict[str, Any]:
    """
    Clean extraction results by removing noise.

    Filters applied:
    1. Remove entities that are too short (≤ min_entity_len chars)
    2. Remove purely numeric entities (e.g., '36', '5')
    3. Remove entities in the blacklist (pronouns, etc.)
    4. Remove self-loop triples (head == tail)
    5. Remove duplicate triples within the same document
    6. Remove triples referencing filtered-out entities

    Args:
        entities: List of extracted entity strings.
        triples: List of [subject, predicate, object] triples.
        min_entity_len: Minimum character length for an entity.
        filter_numeric: Whether to filter purely numeric entities.

    Returns:
        Dict with cleaned 'extracted_entities' and 'extracted_triples'.
    """
    # --- Step 1: Filter entities ---
    clean_entities = []
    removed_entities = set()

    for ent in entities:
        ent_stripped = ent.strip()

        # Skip empty
        if not ent_stripped:
            removed_entities.add(ent)
            continue

        # Skip too short
        if len(ent_stripped) <= min_entity_len:
            removed_entities.add(ent.lower())
            continue

        # Skip purely numeric
        if filter_numeric and ent_stripped.replace(".", "").replace(",", "").isdigit():
            removed_entities.add(ent.lower())
            continue

        # Skip blacklisted (pronouns, etc.)
        if ent_stripped.lower() in ENTITY_BLACKLIST:
            removed_entities.add(ent.lower())
            continue

        clean_entities.append(ent_stripped)

    # Deduplicate entities (case-insensitive, keep first occurrence)
    seen_lower = set()
    deduped_entities = []
    for ent in clean_entities:
        key = ent.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            deduped_entities.append(ent)

    # --- Step 2: Filter triples ---
    clean_triples = []
    seen_triples = set()

    for triple in triples:
        if len(triple) < 3:
            continue

        head = triple[0].strip()
        rel = triple[1].strip()
        tail = triple[2].strip()

        # Skip if head or tail is empty
        if not head or not tail:
            continue

        # Skip self-loops
        if head.lower() == tail.lower():
            continue

        # Skip triples with filtered-out entities
        if head.lower() in removed_entities or tail.lower() in removed_entities:
            continue

        # Skip duplicate triples (within the same doc)
        triple_key = (head.lower(), rel.lower(), tail.lower())
        if triple_key in seen_triples:
            continue
        seen_triples.add(triple_key)

        clean_triples.append([head, rel, tail])

    return {
        "extracted_entities": deduped_entities,
        "extracted_triples": clean_triples,
    }



def compute_mdhash_id(content: str, prefix: str = "") -> str:
    """
    Compute MD5 hash ID matching HippoRAG's compute_mdhash_id.

    Args:
        content: The input string to hash.
        prefix: Prefix to prepend (e.g., "chunk-").

    Returns:
        Prefixed MD5 hex digest string.
    """
    return prefix + md5(content.encode()).hexdigest()


class GLiNER2Extractor:
    """
    Wraps GLiNER2 model for entity + relation extraction that produces
    output compatible with HippoRAG's OpenIE JSON format.
    """

    def __init__(
        self,
        model_name: str = "fastino/gliner2-base-v1",
        device: str = "cuda",
        quantize: bool = True,
    ):
        """
        Args:
            model_name: HuggingFace model ID for GLiNER2.
            device: "cuda" or "cpu".
            quantize: Enable fp16 quantization (only on cuda).
        """
        self.model_name = model_name
        self.device = device
        self.quantize = quantize if device == "cuda" else False
        self._extractor = None

    def _load_model(self):
        """Lazy load the GLiNER2 model."""
        if self._extractor is None:
            from gliner2 import GLiNER2

            logger.info(
                f"Loading GLiNER2 model: {self.model_name} "
                f"(device={self.device}, quantize={self.quantize})"
            )
            self._extractor = GLiNER2.from_pretrained(
                self.model_name,
                map_location=self.device,
                quantize=self.quantize,
            )
            logger.info("GLiNER2 model loaded successfully.")
        return self._extractor

    def extract_single(
        self,
        passage: str,
        entity_labels: Dict[str, str],
        relation_labels: Dict[str, str],
    ) -> Dict[str, Any]:
        """
        Extract entities and relations from a single passage.

        Args:
            passage: Text passage (title\\ntext format).
            entity_labels: Dict of {entity_type: description}.
            relation_labels: Dict of {relation_name: description}.

        Returns:
            {
                "extracted_entities": ["entity1", "entity2", ...],
                "extracted_triples": [["subj", "pred", "obj"], ...]
            }
        """
        extractor = self._load_model()

        try:
            # Use combined schema for single-pass extraction
            schema = (
                extractor.create_schema()
                .entities(entity_labels)
                .relations(relation_labels)
            )
            result = extractor.extract(passage, schema)
        except Exception as e:
            logger.warning(f"Extraction error: {e}")
            return {"extracted_entities": [], "extracted_triples": []}

        # --- Convert GLiNER2 output to HippoRAG format ---

        # Entities: flatten {type: [text, ...]} → [text, ...]
        entities = []
        for ent_type, ent_list in result.get("entities", {}).items():
            if isinstance(ent_list, list):
                for ent in ent_list:
                    if isinstance(ent, dict):
                        entities.append(ent.get("text", str(ent)))
                    else:
                        entities.append(str(ent))
        # Deduplicate while preserving order
        entities = list(dict.fromkeys(entities))

        # Relations: convert {rel_name: [(head, tail), ...]} → [[head, rel, tail], ...]
        triples = []
        for rel_name, pairs in result.get("relation_extraction", {}).items():
            if isinstance(pairs, list):
                for pair in pairs:
                    if isinstance(pair, (tuple, list)) and len(pair) >= 2:
                        head = pair[0]
                        tail = pair[1]
                    elif isinstance(pair, dict):
                        head = pair.get("head", pair.get("head_text", ""))
                        tail = pair.get("tail", pair.get("tail_text", ""))
                        if isinstance(head, dict):
                            head = head.get("text", str(head))
                        if isinstance(tail, dict):
                            tail = tail.get("text", str(tail))
                    else:
                        continue

                    head_str = str(head).strip()
                    tail_str = str(tail).strip()

                    if head_str and tail_str:
                        triples.append([head_str, rel_name, tail_str])

        # Apply post-processing filters
        cleaned = post_process(entities, triples)
        return cleaned

    def extract_corpus(
        self,
        corpus: List[Dict],
        entity_labels: Dict[str, str],
        relation_labels: Dict[str, str],
        batch_size: int = 8,
    ) -> List[Dict]:
        """
        Extract entities and relations from the entire corpus.

        Args:
            corpus: List of dicts with 'title' and 'text' keys.
            entity_labels: Entity type dict.
            relation_labels: Relation label dict.
            batch_size: Not used for combined schema (processed one by one
                        due to schema composition). Kept for API consistency.

        Returns:
            List of dicts in HippoRAG openie_results format, one per doc.
        """
        _ = self._load_model()  # Ensure model is loaded before loop

        results = []
        for doc in tqdm(corpus, desc="GLiNER2 Extraction", unit="doc"):
            title = doc.get("title", "")
            text = doc.get("text", "")
            passage = f"{title}\n{text}"

            # Compute chunk ID matching HippoRAG's hashing
            chunk_id = compute_mdhash_id(passage, prefix="chunk-")

            # Extract and post-process
            extraction = self.extract_single(passage, entity_labels, relation_labels)

            results.append({
                "idx": chunk_id,
                "title": title,
                "text": text,
                "passage": passage,
                "extracted_entities": extraction["extracted_entities"],
                "extracted_triples": extraction["extracted_triples"],
            })

        return results

    def extract_corpus_batch(
        self,
        corpus: List[Dict],
        entity_labels: Dict[str, str],
        relation_labels: Dict[str, str],
        batch_size: int = 8,
    ) -> List[Dict]:
        """
        Extract using GLiNER2's batch APIs for better throughput.

        Falls back to single extraction for combined schema since GLiNER2's
        batch APIs (batch_extract_entities, batch_extract_relations) handle
        one task at a time. We do NER in batches, then RE in batches.

        Args:
            corpus: List of dicts with 'title' and 'text' keys.
            entity_labels: Entity type dict.
            relation_labels: Relation label dict.
            batch_size: Batch size for processing.

        Returns:
            List of dicts in HippoRAG openie_results format.
        """
        extractor = self._load_model()

        # Prepare passages
        passages = []
        metadata = []
        for doc in corpus:
            title = doc.get("title", "")
            text = doc.get("text", "")
            passage = f"{title}\n{text}"
            chunk_id = compute_mdhash_id(passage, prefix="chunk-")
            passages.append(passage)
            metadata.append({
                "idx": chunk_id,
                "title": title,
                "text": text,
                "passage": passage,
            })

        # --- Batch NER ---
        logger.info(f"Running batch NER on {len(passages)} passages...")
        entity_label_list = list(entity_labels.keys())
        all_ner_results = []

        for i in tqdm(range(0, len(passages), batch_size), desc="Batch NER"):
            batch_texts = passages[i : i + batch_size]
            try:
                batch_results = extractor.batch_extract_entities(
                    batch_texts,
                    entity_labels,
                    batch_size=batch_size,
                )
                all_ner_results.extend(batch_results)
            except Exception as e:
                logger.warning(f"Batch NER error at batch {i}: {e}")
                # Fallback: empty results for this batch
                all_ner_results.extend([{"entities": {}}] * len(batch_texts))

        # --- Batch RE ---
        logger.info(f"Running batch RE on {len(passages)} passages...")
        relation_label_list = list(relation_labels.keys())
        all_re_results = []

        for i in tqdm(range(0, len(passages), batch_size), desc="Batch RE"):
            batch_texts = passages[i : i + batch_size]
            try:
                batch_results = extractor.batch_extract_relations(
                    batch_texts,
                    relation_labels,
                    batch_size=batch_size,
                )
                all_re_results.extend(batch_results)
            except Exception as e:
                logger.warning(f"Batch RE error at batch {i}: {e}")
                all_re_results.extend([{"relation_extraction": {}}] * len(batch_texts))

        # --- Merge results ---
        results = []
        for idx, (meta, ner_res, re_res) in enumerate(
            zip(metadata, all_ner_results, all_re_results)
        ):
            # Flatten entities
            entities = []
            ner_entities = ner_res if isinstance(ner_res, dict) else {}
            for ent_type, ent_list in ner_entities.get("entities", ner_entities).items():
                if ent_type == "entities":
                    # Nested case
                    for sub_type, sub_list in ent_list.items():
                        if isinstance(sub_list, list):
                            for e in sub_list:
                                entities.append(str(e) if not isinstance(e, dict) else e.get("text", str(e)))
                    continue
                if isinstance(ent_list, list):
                    for e in ent_list:
                        entities.append(str(e) if not isinstance(e, dict) else e.get("text", str(e)))
            entities = list(dict.fromkeys(entities))

            # Flatten relations
            triples = []
            re_rels = re_res if isinstance(re_res, dict) else {}
            for rel_name, pairs in re_rels.get("relation_extraction", re_rels).items():
                if rel_name == "relation_extraction":
                    for sub_rel, sub_pairs in pairs.items():
                        if isinstance(sub_pairs, list):
                            for pair in sub_pairs:
                                h, t = self._parse_pair(pair)
                                if h and t:
                                    triples.append([h, sub_rel, t])
                    continue
                if isinstance(pairs, list):
                    for pair in pairs:
                        h, t = self._parse_pair(pair)
                        if h and t:
                            triples.append([h, rel_name, t])

            # Apply post-processing filters
            cleaned = post_process(entities, triples)

            results.append({
                **meta,
                "extracted_entities": cleaned["extracted_entities"],
                "extracted_triples": cleaned["extracted_triples"],
            })

        return results

    @staticmethod
    def _parse_pair(pair) -> tuple:
        """Parse a relation pair from various GLiNER2 output formats."""
        if isinstance(pair, (tuple, list)) and len(pair) >= 2:
            return str(pair[0]).strip(), str(pair[1]).strip()
        elif isinstance(pair, dict):
            head = pair.get("head", pair.get("head_text", ""))
            tail = pair.get("tail", pair.get("tail_text", ""))
            if isinstance(head, dict):
                head = head.get("text", str(head))
            if isinstance(tail, dict):
                tail = tail.get("text", str(tail))
            return str(head).strip(), str(tail).strip()
        return "", ""
