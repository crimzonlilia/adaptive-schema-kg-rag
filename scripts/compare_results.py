"""
compare_results.py — Compare GLiNER2 vs GPT-4o-mini OpenIE results.

Prints side-by-side statistics:
- Number of entities / triples
- Avg entities per doc
- Avg triples per doc
- Graph statistics (if available)

Usage:
    python scripts/compare_results.py --dataset musique
"""

import json
import argparse
import os


def load_openie(path):
    """Load an openie results file."""
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_stats(data):
    """Compute extraction statistics from openie data."""
    docs = data.get("docs", [])
    total_entities = sum(len(d.get("extracted_entities", [])) for d in docs)
    total_triples = sum(len(d.get("extracted_triples", [])) for d in docs)
    docs_with_triples = sum(
        1 for d in docs if len(d.get("extracted_triples", [])) > 0
    )

    # Unique entities across corpus
    all_entities = set()
    for d in docs:
        all_entities.update(d.get("extracted_entities", []))

    # Unique relations across corpus
    all_relations = set()
    for d in docs:
        for t in d.get("extracted_triples", []):
            if len(t) >= 3:
                all_relations.add(t[1])

    n = len(docs) if len(docs) > 0 else 1

    return {
        "num_docs": len(docs),
        "total_entities": total_entities,
        "total_triples": total_triples,
        "docs_with_triples": docs_with_triples,
        "avg_entities_per_doc": round(total_entities / n, 2),
        "avg_triples_per_doc": round(total_triples / n, 2),
        "unique_entities": len(all_entities),
        "unique_relations": len(all_relations),
        "avg_ent_chars": data.get("avg_ent_chars", "N/A"),
        "avg_ent_words": data.get("avg_ent_words", "N/A"),
    }


def print_comparison(name_a, stats_a, name_b, stats_b):
    """Print a side-by-side comparison table."""
    header = f"{'Metric':<30} {'|':>1} {name_a:>20} {'|':>1} {name_b:>20}"
    separator = "-" * len(header)

    print()
    print(separator)
    print(header)
    print(separator)

    keys = [
        ("num_docs", "Documents"),
        ("total_entities", "Total Entities"),
        ("total_triples", "Total Triples"),
        ("docs_with_triples", "Docs with Triples"),
        ("avg_entities_per_doc", "Avg Entities/Doc"),
        ("avg_triples_per_doc", "Avg Triples/Doc"),
        ("unique_entities", "Unique Entities"),
        ("unique_relations", "Unique Relation Types"),
        ("avg_ent_chars", "Avg Entity Chars"),
        ("avg_ent_words", "Avg Entity Words"),
    ]

    for key, label in keys:
        val_a = stats_a.get(key, "N/A") if stats_a else "N/A"
        val_b = stats_b.get(key, "N/A") if stats_b else "N/A"
        print(f"{label:<30} | {str(val_a):>20} | {str(val_b):>20}")

    print(separator)
    print()


def print_sample_triples(data, name, n=3):
    """Print sample triples from first N documents."""
    docs = data.get("docs", [])[:n]
    print(f"\n--- Sample Triples from {name} ---")
    for doc in docs:
        title = doc.get("title", "Unknown")
        triples = doc.get("extracted_triples", [])[:5]
        entities = doc.get("extracted_entities", [])
        print(f"\n  [{title}]")
        print(f"  Entities ({len(entities)}): {entities[:8]}...")
        print(f"  Triples ({len(doc.get('extracted_triples', []))}):")
        for t in triples:
            if len(t) >= 3:
                print(f"    {t[0]} --[{t[1]}]--> {t[2]}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Compare OpenIE results")
    parser.add_argument(
        "--dataset", type=str, default="musique", help="Dataset name"
    )
    parser.add_argument(
        "--output_dir", type=str, default=None, help="Output directory"
    )
    parser.add_argument(
        "--show_samples",
        action="store_true",
        help="Show sample triples from each method",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=3,
        help="Number of sample docs to show",
    )
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = f"outputs/{args.dataset}"

    # Load results
    gpt_path = os.path.join(args.output_dir, "openie_results_ner_gpt-4o-mini.json")
    gliner_path = os.path.join(args.output_dir, "openie_results_ner_gliner.json")
    
    # Try alternative GLiNER names if not found
    if not os.path.exists(gliner_path):
        alt_names = [
            "openie_with_injection.json",
            f"openie_results_ner_gliner_{args.dataset}_1.json",
            f"openie_results_ner_gliner_{args.dataset}_2.json",
            f"openie_results_ner_gliner_{args.dataset}-31k.json",
            f"openie_results_ner_gliner_{args.dataset}.json",
            "openie_no_adaptive.json",
            "openie_aggressive_injection.json"
        ]
        for name in alt_names:
            path = os.path.join(args.output_dir, name)
            if os.path.exists(path):
                gliner_path = path
                print(f"  [INFO] Using GLiNER2 file: {name}")
                break

    llama_path = os.path.join(
        args.output_dir,
        "openie_results_ner_meta-llama_Llama-3.3-70B-Instruct.json",
    )

    print(f"\n{'='*60}")
    print(f"  OpenIE Comparison — {args.dataset}")
    print(f"{'='*60}")

    gpt_data = load_openie(gpt_path)
    gliner_data = load_openie(gliner_path)
    llama_data = load_openie(llama_path)

    if gpt_data is None and gliner_data is None and llama_data is None:
        print(f"No OpenIE results found in {args.output_dir}")
        return

    # Compute stats
    gpt_stats = compute_stats(gpt_data) if gpt_data else None
    gliner_stats = compute_stats(gliner_data) if gliner_data else None
    llama_stats = compute_stats(llama_data) if llama_data else None

    if gpt_stats and gliner_stats:
        print_comparison("GPT-4o-mini", gpt_stats, "GLiNER2", gliner_stats)

    if llama_stats and gliner_stats:
        print_comparison("Llama-3.3-70B", llama_stats, "GLiNER2", gliner_stats)

    if gpt_stats and not gliner_stats:
        print("\nGLiNER2 results not found. Only GPT-4o-mini stats available:")
        for k, v in gpt_stats.items():
            print(f"  {k}: {v}")

    if gliner_stats and not gpt_stats:
        print("\nGPT-4o-mini results not found. Only GLiNER2 stats available:")
        for k, v in gliner_stats.items():
            print(f"  {k}: {v}")

    # Show samples
    if args.show_samples:
        if gpt_data:
            print_sample_triples(gpt_data, "GPT-4o-mini", args.num_samples)
        if gliner_data:
            print_sample_triples(gliner_data, "GLiNER2", args.num_samples)


if __name__ == "__main__":
    main()
