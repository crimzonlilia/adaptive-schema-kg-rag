"""
run_extraction.py — CLI entry point for GLiNER2 + Adaptive Schema extraction.

Reads the HippoRAG corpus, runs GLiNER2 extraction, and saves results
in the openie_results_ner_*.json format that HippoRAG can consume.

Usage:
    python -m src.gliner_pipeline.run_extraction \
        --dataset musique \
        --output_dir outputs/musique \
        --model_name fastino/gliner2-base-v1 \
        --batch_size 8 \
        --device cuda
"""

import argparse
import json
import logging
import os
import time
from typing import Dict, List

from .schema import build_full_schema, save_schema
from .extractor import GLiNER2Extractor
from .schema_expander import SchemaExpander

logger = logging.getLogger(__name__)


def compute_stats(docs: List[Dict]) -> Dict:
    """Compute avg_ent_chars and avg_ent_words statistics."""
    sum_chars = sum(
        len(e) for doc in docs for e in doc.get("extracted_entities", [])
    )
    sum_words = sum(
        len(e.split()) for doc in docs for e in doc.get("extracted_entities", [])
    )
    num_phrases = sum(
        len(doc.get("extracted_entities", [])) for doc in docs
    )

    if num_phrases > 0:
        avg_ent_chars = round(sum_chars / num_phrases, 4)
        avg_ent_words = round(sum_words / num_phrases, 4)
    else:
        avg_ent_chars = 0
        avg_ent_words = 0

    return {
        "avg_ent_chars": avg_ent_chars,
        "avg_ent_words": avg_ent_words,
    }


def main():
    parser = argparse.ArgumentParser(
        description="GLiNER2 + Adaptive Schema extraction for HippoRAG"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="musique",
        help="Dataset name (musique, hotpotqa, 2wikimultihopqa, sample)",
    )
    parser.add_argument(
        "--corpus_path",
        type=str,
        default=None,
        help="Path to corpus JSON. Defaults to reproduce/dataset/{dataset}_corpus.json",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory. Defaults to outputs/{dataset}",
    )
    parser.add_argument(
        "--output_filename",
        type=str,
        default=None,
        help="Output filename (defaults to openie_results_ner_gliner_{dataset}.json)",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="fastino/gliner2-base-v1",
        help="GLiNER2 model name from HuggingFace",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for inference",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        default=True,
        help="Enable fp16 quantization (GPU only)",
    )
    parser.add_argument(
        "--no_quantize",
        action="store_true",
        help="Disable fp16 quantization",
    )
    parser.add_argument(
        "--batch_mode",
        action="store_true",
        help="Use batch NER + batch RE instead of combined schema (may be faster)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for processing",
    )
    parser.add_argument(
        "--use_dynamic",
        type=str,
        default="false",
        choices=["true", "false"],
        help="Enable adaptive schema expansion via clustering",
    )
    parser.add_argument(
        "--expanded_schema_path",
        type=str,
        default=None,
        help="Path to load/save expanded schema JSON",
    )
    parser.add_argument(
        "--max_docs",
        type=int,
        default=None,
        help="Process only first N docs (for testing)",
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Resume from a partial results JSON file",
    )
    parser.add_argument(
        "--min_cluster_size",
        type=int,
        default=5,
        help="Minimum cluster size for adaptive schema discovery",
    )
    parser.add_argument(
        "--inject_inverse",
        action="store_true",
        help="Also inject inverse triples for known inverse relations (off in the paper)",
    )
    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Resolve paths
    if args.corpus_path is None:
        args.corpus_path = f"reproduce/dataset/{args.dataset}_corpus.json"
    if args.output_dir is None:
        args.output_dir = f"outputs/{args.dataset}"
    if args.expanded_schema_path is None:
        args.expanded_schema_path = os.path.join(
            args.output_dir, "expanded_schema.json"
        )

    quantize = args.quantize and not args.no_quantize

    if args.output_filename is None:
        args.output_filename = f"openie_results_ner_gliner_{args.dataset}.json"

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, args.output_filename)

    # --- Step 1: Load corpus ---
    logger.info(f"Loading corpus from {args.corpus_path}")
    with open(args.corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    logger.info(f"Loaded {len(corpus)} documents")

    if args.max_docs:
        corpus = corpus[: args.max_docs]
        logger.info(f"Limiting to first {args.max_docs} documents")

    # --- Step 2: Build schema ---
    use_dynamic = args.use_dynamic.lower() == "true"
    expanded_path = args.expanded_schema_path if use_dynamic else None

    schema = build_full_schema(expanded_path=expanded_path)
    entity_labels = schema["entity_labels"]
    relation_labels = schema["relation_labels"]

    logger.info(
        f"Schema: {len(entity_labels)} entity types, "
        f"{len(relation_labels)} relation types"
    )

    # --- Step 3: Handle resume ---
    existing_results = []
    processed_ids = set()

    if args.resume_from and os.path.isfile(args.resume_from):
        logger.info(f"Resuming from {args.resume_from}")
        with open(args.resume_from, "r", encoding="utf-8") as f:
            existing_data = json.load(f)
        existing_results = existing_data.get("docs", [])
        processed_ids = {doc["idx"] for doc in existing_results}
        logger.info(f"Found {len(existing_results)} already processed documents")

    # Filter corpus to only unprocessed docs
    if processed_ids:
        from .extractor import compute_mdhash_id

        remaining_corpus = []
        for doc in corpus:
            passage = f"{doc.get('title', '')}\n{doc.get('text', '')}"
            chunk_id = compute_mdhash_id(passage, prefix="chunk-")
            if chunk_id not in processed_ids:
                remaining_corpus.append(doc)
        logger.info(
            f"Remaining to process: {len(remaining_corpus)} / {len(corpus)} documents"
        )
        corpus_to_process = remaining_corpus
    else:
        corpus_to_process = corpus

    # --- Step 4: Run extraction ---
    if len(corpus_to_process) > 0:
        extractor = GLiNER2Extractor(
            model_name=args.model_name,
            device=args.device,
            quantize=quantize,
        )

        start_time = time.time()

        if args.batch_mode:
            logger.info("Using batch mode (separate NER + RE passes)")
            new_results = extractor.extract_corpus_batch(
                corpus=corpus_to_process,
                entity_labels=entity_labels,
                relation_labels=relation_labels,
                batch_size=args.batch_size,
            )
        else:
            logger.info("Using combined schema mode (single pass per doc)")
            new_results = extractor.extract_corpus(
                corpus=corpus_to_process,
                entity_labels=entity_labels,
                relation_labels=relation_labels,
                batch_size=args.batch_size,
            )

        elapsed = time.time() - start_time
        logger.info(
            f"Extraction completed in {elapsed:.1f}s "
            f"({elapsed / len(corpus_to_process):.2f}s per doc)"
        )

        # Merge with existing results
        all_results = existing_results + new_results
    else:
        all_results = existing_results
        logger.info("All documents already processed.")

    # --- Step 5: Adaptive schema expansion with POST-HOC INJECTION ---
    # GLiNER2 is schema-driven, so all predicates come from seed schema.
    # To discover NEW relations, we analyze text context between entity pairs
    # that have NO relation extracted (uncovered pairs).
    #
    # SINGLE-PASS APPROACH: Instead of saving an expanded schema and requiring
    # a second extraction run, we directly inject discovered triples into
    # the results. This works because:
    #   - Entities are already found by GLiNER (independent of relation schema)
    #   - The context between uncovered entity pairs IS the evidence
    #   - Clustering validates patterns (must appear >= min_cluster_size times)
    if use_dynamic and len(all_results) > 0:
        logger.info("Running adaptive schema expansion with post-hoc injection...")

        expander = SchemaExpander()
        new_relations, total_injected = expander.expand_and_inject(
            extraction_results=all_results,
            existing_relations=relation_labels,
            min_cluster_size=args.min_cluster_size,
            inject_inverse=args.inject_inverse,
        )

        if new_relations:
            # Save expanded schema for reference and reproducibility
            expanded_schema = {
                "entity_labels": entity_labels,
                "relation_labels": {**relation_labels, **new_relations},
            }
            save_schema(expanded_schema, args.expanded_schema_path)
            logger.info(f"Expanded schema saved to {args.expanded_schema_path} (for reference)")
            logger.info(
                f"Post-hoc injection complete: {total_injected} new triples "
                f"from {len(new_relations)} discovered relations. "
                "No re-extraction needed!"
            )
        else:
            logger.info("No new relations discovered from corpus.")

    # --- Step 6: Save output ---
    stats = compute_stats(all_results)

    output_data = {
        "docs": all_results,
        **stats,
    }

    logger.info(f"Saving results to {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False)

    # --- Summary ---
    total_entities = sum(
        len(doc["extracted_entities"]) for doc in all_results
    )
    total_triples = sum(
        len(doc["extracted_triples"]) for doc in all_results
    )
    docs_with_triples = sum(
        1 for doc in all_results if len(doc["extracted_triples"]) > 0
    )

    logger.info("=" * 60)
    logger.info("EXTRACTION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total documents:        {len(all_results)}")
    logger.info(f"Total entities:         {total_entities}")
    logger.info(f"Total triples:          {total_triples}")
    logger.info(f"Docs with triples:      {docs_with_triples} / {len(all_results)}")
    logger.info(f"Avg entities/doc:       {total_entities / len(all_results):.1f}")
    logger.info(f"Avg triples/doc:        {total_triples / len(all_results):.1f}")
    logger.info(f"Avg entity chars:       {stats['avg_ent_chars']}")
    logger.info(f"Avg entity words:       {stats['avg_ent_words']}")
    logger.info(f"Output saved to:        {output_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
