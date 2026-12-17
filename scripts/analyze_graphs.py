"""
analyze_graphs.py — Compare GPT vs GLiNER2 Knowledge Graph statistics for thesis.

Graphs:
  GPT    (baseline): outputs/20260418_1317_musique_llm/gpt-4o-mini_Transformers_BAAI_bge-base-en-v1.5/graph.pickle
  GLiNER2 (ours):   outputs/20260607_1444_musique_cross-encoder/gpt-4o-mini_Transformers_BAAI_bge-base-en-v1.5/graph.pickle

OpenIE files:
  GPT:     outputs/musique/openie_results_ner_gpt-4o-mini.json
  GLiNER2: outputs/musique/openie_with_injection.json
"""

import igraph as ig
import json
import numpy as np
import pickle
from pathlib import Path
from collections import Counter

# ─── Paths ────────────────────────────────────────────────────────────────────
GRAPH_GPT    = "outputs/20260418_1317_musique_llm/gpt-4o-mini_Transformers_BAAI_bge-base-en-v1.5/graph.pickle"
GRAPH_GLINER = "outputs/20260607_1444_musique_cross-encoder/gpt-4o-mini_Transformers_BAAI_bge-base-en-v1.5/graph.pickle"
OPENIE_GPT    = "outputs/musique/openie_results_ner_gpt-4o-mini.json"
OPENIE_GLINER = "outputs/musique/openie_with_injection.json"

# ─── Helpers ──────────────────────────────────────────────────────────────────
def load_graph(path):
    print(f"  Loading: {path}")
    return ig.Graph.Read_Pickle(path)

def load_openie(path):
    print(f"  Loading: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def graph_stats(g, name):
    """Compute comprehensive graph statistics."""
    print(f"\n{'='*60}")
    print(f"  GRAPH: {name}")
    print(f"{'='*60}")

    n_nodes = g.vcount()
    n_edges = g.ecount()

    # Node type split: entity nodes have prefix "entity-", passage nodes have no prefix
    node_names = g.vs["name"] if "name" in g.vs.attribute_names() else []
    entity_nodes  = [n for n in node_names if n.startswith("entity-")]
    passage_nodes = [n for n in node_names if not n.startswith("entity-")]

    print(f"\n[1] Basic Statistics")
    print(f"    Total nodes          : {n_nodes:,}")
    print(f"    ├─ Entity nodes      : {len(entity_nodes):,}  ({len(entity_nodes)/n_nodes*100:.1f}%)")
    print(f"    └─ Passage nodes     : {len(passage_nodes):,}  ({len(passage_nodes)/n_nodes*100:.1f}%)")
    print(f"    Total edges          : {n_edges:,}")
    density = g.density()
    print(f"    Graph density        : {density:.6f}")

    print(f"\n[2] Degree Statistics")
    degrees = g.degree()
    print(f"    Average degree       : {np.mean(degrees):.2f}")
    print(f"    Median degree        : {np.median(degrees):.2f}")
    print(f"    Max degree           : {max(degrees):,}")
    print(f"    Min degree           : {min(degrees):,}")
    print(f"    Std dev degree       : {np.std(degrees):.2f}")

    # Hub nodes (top-10 highest degree)
    sorted_idx = sorted(range(n_nodes), key=lambda i: degrees[i], reverse=True)
    print(f"\n[3] Top-10 Hub Nodes (highest degree)")
    for rank, idx in enumerate(sorted_idx[:10], 1):
        nname = node_names[idx] if node_names else str(idx)
        ntype = "entity" if nname.startswith("entity-") else "passage"
        print(f"    {rank:2d}. deg={degrees[idx]:4d}  [{ntype}]  id={nname[:60]}")

    print(f"\n[4] Connectivity")
    components = g.clusters(mode="weak")
    print(f"    Connected components : {len(components):,}")
    comp_sizes = sorted(components.sizes(), reverse=True)
    print(f"    Largest component    : {comp_sizes[0]:,} nodes  ({comp_sizes[0]/n_nodes*100:.1f}% of graph)")
    print(f"    2nd largest          : {comp_sizes[1]:,} nodes" if len(comp_sizes) > 1 else "    (only 1 component)")
    singleton_count = sum(1 for s in comp_sizes if s == 1)
    print(f"    Singleton nodes      : {singleton_count:,}  ({singleton_count/n_nodes*100:.1f}%)")

    print(f"\n[5] Degree Distribution Buckets")
    thresholds = [1, 5, 10, 50, 100]
    for t in thresholds:
        cnt = sum(1 for d in degrees if d > t)
        print(f"    Nodes with degree > {t:3d}: {cnt:,}  ({cnt/n_nodes*100:.1f}%)")

    return {
        "name": name,
        "n_nodes": n_nodes,
        "n_entity_nodes": len(entity_nodes),
        "n_passage_nodes": len(passage_nodes),
        "n_edges": n_edges,
        "density": density,
        "avg_degree": np.mean(degrees),
        "max_degree": max(degrees),
        "n_components": len(components),
        "largest_component": comp_sizes[0],
        "singleton_count": singleton_count,
    }

def openie_stats(data, name):
    """Compute statistics from OpenIE extraction JSON.
    Handles both list format [{...}] and dict format {chunk_id: {...}}.
    """
    print(f"\n{'='*60}")
    print(f"  OpenIE: {name}")
    print(f"{'='*60}")

    # Normalize to list of dicts with "extracted_triples" key
    # Format GPT:     {"docs": [{idx, extracted_triples, ...}, ...]}
    # Format GLiNER2: [{idx, extracted_triples, ...}, ...]
    # Format B:       {chunk_id: [[s,p,o], ...], ...}
    # Format C:       {chunk_id: {extracted_triples: [...], ...}, ...}
    if isinstance(data, list):
        docs = data
    elif isinstance(data, dict):
        if "docs" in data and isinstance(data["docs"], list):
            # GPT format: wrapper dict with "docs" key
            docs = data["docs"]
        else:
            first_val = next(iter(data.values()))
            if isinstance(first_val, list):
                # Format B: values are raw triple lists
                docs = [{"extracted_triples": v} for v in data.values()]
            else:
                # Format C: values are dicts
                docs = list(data.values())

    def get_triples(doc):
        return doc.get("extracted_triples", []) if isinstance(doc, dict) else []

    n_passages = len(docs)

    all_triples = []
    all_entities = []
    passages_with_no_triples = 0

    for doc in docs:
        triples = get_triples(doc)
        if not triples:
            passages_with_no_triples += 1
        all_triples.extend(triples)
        for t in triples:
            if isinstance(t, (list, tuple)) and len(t) >= 3:
                all_entities.extend([t[0], t[2]])
            elif isinstance(t, dict):
                all_entities.extend([t.get("subject", ""), t.get("object", "")])

    n_triples = len(all_triples)
    unique_entities = set(str(e).strip().lower() for e in all_entities if e)
    unique_triples  = set(
        (str(t[0]).strip().lower(), str(t[1]).strip().lower(), str(t[2]).strip().lower())
        for t in all_triples
        if isinstance(t, (list, tuple)) and len(t) >= 3
    )

    # Triples per passage distribution
    triple_counts = [len(get_triples(doc)) for doc in docs]

    print(f"\n[1] Extraction Coverage")
    print(f"    Passages processed   : {n_passages:,}")
    print(f"    Passages with triples: {n_passages - passages_with_no_triples:,}  ({(n_passages-passages_with_no_triples)/n_passages*100:.1f}%)")
    print(f"    Passages with NO triples: {passages_with_no_triples:,}  ({passages_with_no_triples/n_passages*100:.1f}%)")

    print(f"\n[2] Triple Statistics")
    print(f"    Total triples        : {n_triples:,}")
    print(f"    Unique triples       : {len(unique_triples):,}")
    print(f"    Avg triples/passage  : {np.mean(triple_counts):.2f}")
    print(f"    Median triples/pass  : {np.median(triple_counts):.2f}")
    print(f"    Max triples/passage  : {max(triple_counts):,}")

    print(f"\n[3] Entity Statistics")
    print(f"    Total entity mentions: {len(all_entities):,}")
    print(f"    Unique entities      : {len(unique_entities):,}")
    print(f"    Avg entities/passage : {len(all_entities)/n_passages:.2f}")

    return {
        "name": name,
        "n_passages": n_passages,
        "passages_with_triples_pct": (n_passages-passages_with_no_triples)/n_passages*100,
        "n_triples": n_triples,
        "n_unique_triples": len(unique_triples),
        "avg_triples_per_passage": np.mean(triple_counts),
        "n_unique_entities": len(unique_entities),
    }

def print_comparison_table(g_gpt, g_gli, o_gpt, o_gli):
    print(f"\n{'='*60}")
    print(f"  SIDE-BY-SIDE COMPARISON TABLE")
    print(f"{'='*60}")
    print(f"{'Metric':<35} {'GPT (baseline)':>15} {'GLiNER2 (ours)':>15}")
    print(f"{'-'*65}")

    rows = [
        ("=== GRAPH STRUCTURE ===", None, None),
        ("Total nodes", f"{g_gpt['n_nodes']:,}", f"{g_gli['n_nodes']:,}"),
        ("  Entity nodes", f"{g_gpt['n_entity_nodes']:,}", f"{g_gli['n_entity_nodes']:,}"),
        ("  Passage nodes", f"{g_gpt['n_passage_nodes']:,}", f"{g_gli['n_passage_nodes']:,}"),
        ("Total edges", f"{g_gpt['n_edges']:,}", f"{g_gli['n_edges']:,}"),
        ("Graph density", f"{g_gpt['density']:.6f}", f"{g_gli['density']:.6f}"),
        ("Avg node degree", f"{g_gpt['avg_degree']:.2f}", f"{g_gli['avg_degree']:.2f}"),
        ("Max node degree", f"{g_gpt['max_degree']:,}", f"{g_gli['max_degree']:,}"),
        ("Connected components", f"{g_gpt['n_components']:,}", f"{g_gli['n_components']:,}"),
        ("Largest component size", f"{g_gpt['largest_component']:,}", f"{g_gli['largest_component']:,}"),
        ("Singleton nodes", f"{g_gpt['singleton_count']:,}", f"{g_gli['singleton_count']:,}"),
        ("=== OPENIE EXTRACTION ===", None, None),
        ("Passages processed", f"{o_gpt['n_passages']:,}", f"{o_gli['n_passages']:,}"),
        ("Coverage (w/ triples)", f"{o_gpt['passages_with_triples_pct']:.1f}%", f"{o_gli['passages_with_triples_pct']:.1f}%"),
        ("Total triples", f"{o_gpt['n_triples']:,}", f"{o_gli['n_triples']:,}"),
        ("Unique triples", f"{o_gpt['n_unique_triples']:,}", f"{o_gli['n_unique_triples']:,}"),
        ("Avg triples / passage", f"{o_gpt['avg_triples_per_passage']:.2f}", f"{o_gli['avg_triples_per_passage']:.2f}"),
        ("Unique entities", f"{o_gpt['n_unique_entities']:,}", f"{o_gli['n_unique_entities']:,}"),
    ]
    for row in rows:
        label, v_gpt, v_gli = row
        if v_gpt is None:
            print(f"\n  {label}")
        else:
            print(f"  {label:<33} {v_gpt:>15} {v_gli:>15}")

def build_entity_maps(openie_data, name):
    """Build hash→text and text→hash maps from openie JSON.
    Returns: (hash_to_text dict, set of normalized entity strings)
    """
    import hashlib
    def mdhash(text, prefix="entity-"):
        return prefix + hashlib.md5(text.encode()).hexdigest()

    # Normalize docs
    if isinstance(openie_data, list):
        docs = openie_data
    elif isinstance(openie_data, dict):
        if "docs" in openie_data:
            docs = openie_data["docs"]
        else:
            first_val = next(iter(openie_data.values()))
            docs = list(openie_data.values()) if isinstance(first_val, dict) else \
                   [{"extracted_triples": v} for v in openie_data.values()]

    hash_to_text = {}
    entity_strings = set()
    for doc in docs:
        triples = doc.get("extracted_triples", []) if isinstance(doc, dict) else []
        for t in triples:
            if isinstance(t, (list, tuple)) and len(t) >= 3:
                for ent in [str(t[0]).strip(), str(t[2]).strip()]:
                    if ent:
                        h = mdhash(ent.lower())
                        hash_to_text[h] = ent
                        entity_strings.add(ent.lower())
    print(f"  [{name}] Built entity map: {len(hash_to_text):,} hashes, {len(entity_strings):,} unique strings")
    return hash_to_text, entity_strings


def analyze_hub_nodes(g, hash_to_text, name, top_n=15):
    """Resolve top hub node hashes to actual entity names."""
    print(f"\n{'='*60}")
    print(f"  [1] Hub Node Resolution — {name}")
    print(f"{'='*60}")

    node_names = g.vs["name"] if "name" in g.vs.attribute_names() else []
    degrees = g.degree()
    sorted_idx = sorted(range(g.vcount()), key=lambda i: degrees[i], reverse=True)

    print(f"\n  Top-{top_n} Hub Entities (highest degree):")
    results = []
    for rank, idx in enumerate(sorted_idx[:top_n * 3], 1):  # over-fetch to skip passage nodes
        nname = node_names[idx]
        if nname.startswith("entity-"):
            text = hash_to_text.get(nname, f"[unresolved: {nname[:20]}...]")
            print(f"  {len(results)+1:2d}. deg={degrees[idx]:4d}  \"{text}\"")
            results.append((degrees[idx], text))
            if len(results) >= top_n:
                break
    return results


def analyze_predicates(openie_data, name, top_n=20):
    """Distribution of relation predicates."""
    print(f"\n{'='*60}")
    print(f"  [2] Predicate Distribution — {name}")
    print(f"{'='*60}")

    if isinstance(openie_data, list):
        docs = openie_data
    elif isinstance(openie_data, dict):
        docs = openie_data.get("docs", list(openie_data.values()))

    predicate_counts = Counter()
    for doc in docs:
        triples = doc.get("extracted_triples", []) if isinstance(doc, dict) else []
        for t in triples:
            if isinstance(t, (list, tuple)) and len(t) >= 3:
                pred = str(t[1]).strip().lower()
                if pred:
                    predicate_counts[pred] += 1

    print(f"\n  Top-{top_n} most frequent predicates:")
    print(f"  {'Rank':<5} {'Count':>7}  Predicate")
    print(f"  {'-'*45}")
    for rank, (pred, cnt) in enumerate(predicate_counts.most_common(top_n), 1):
        print(f"  {rank:<5} {cnt:>7,}  {pred}")
    return predicate_counts


def analyze_entity_overlap(ents_gpt, ents_gli):
    """Compare entity sets between GPT and GLiNER2."""
    print(f"\n{'='*60}")
    print(f"  [3] Entity Set Overlap: GPT ↔ GLiNER2")
    print(f"{'='*60}")

    intersection = ents_gpt & ents_gli
    union = ents_gpt | ents_gli
    jaccard = len(intersection) / len(union) if union else 0

    gpt_only = ents_gpt - ents_gli
    gli_only = ents_gli - ents_gpt

    print(f"\n  GPT unique entities      : {len(ents_gpt):,}")
    print(f"  GLiNER2 unique entities  : {len(ents_gli):,}")
    print(f"  Shared entities          : {len(intersection):,}")
    print(f"  GPT-only (not in GLiNER2): {len(gpt_only):,}  ({len(gpt_only)/len(ents_gpt)*100:.1f}% of GPT)")
    print(f"  GLiNER2-only (not in GPT): {len(gli_only):,}  ({len(gli_only)/len(ents_gli)*100:.1f}% of GLiNER2)")
    print(f"  Jaccard similarity       : {jaccard:.4f}  ({jaccard*100:.2f}%)")
    print(f"  GLiNER2 recall vs GPT    : {len(intersection)/len(ents_gpt)*100:.2f}%  (% of GPT entities covered)")
    return {"intersection": len(intersection), "jaccard": jaccard,
            "gpt_recall_in_gli": len(intersection)/len(ents_gpt)*100}


def analyze_passage_connectivity(g, name):
    """For each passage node, count how many entity neighbors it has."""
    print(f"\n{'='*60}")
    print(f"  [4] Passage Connectivity — {name}")
    print(f"{'='*60}")

    node_names = g.vs["name"] if "name" in g.vs.attribute_names() else []
    degrees = g.degree()
    passage_degrees = [degrees[i] for i, n in enumerate(node_names) if not n.startswith("entity-")]

    if not passage_degrees:
        print("  No passage nodes found.")
        return {}

    print(f"\n  Passage nodes: {len(passage_degrees):,}")
    print(f"  Avg entity neighbors / passage : {np.mean(passage_degrees):.2f}")
    print(f"  Median                         : {np.median(passage_degrees):.2f}")
    print(f"  Max                            : {max(passage_degrees):,}")
    print(f"  Min                            : {min(passage_degrees):,}")
    print(f"  Std dev                        : {np.std(passage_degrees):.2f}")

    thresholds = [0, 1, 5, 10, 20]
    print(f"\n  Distribution:")
    for t in thresholds:
        cnt = sum(1 for d in passage_degrees if d <= t)
        print(f"    Passages with ≤ {t:2d} entity neighbors: {cnt:,}  ({cnt/len(passage_degrees)*100:.1f}%)")

    return {"avg": np.mean(passage_degrees), "median": np.median(passage_degrees)}


def analyze_entity_linking_rate(questions_path, ents_gpt, ents_gli, sample=500):
    """Estimate entity linking rate: % of questions with ≥1 entity found in graph."""
    print(f"\n{'='*60}")
    print(f"  [5] Entity Linking Rate (from {questions_path})")
    print(f"{'='*60}")

    try:
        with open(questions_path, "r", encoding="utf-8") as f:
            questions = json.load(f)
    except FileNotFoundError:
        print(f"  [!] File not found: {questions_path}. Skipping.")
        return {}

    if sample and len(questions) > sample:
        questions = questions[:sample]

    linked_gpt = linked_gli = linked_both = linked_none = 0

    for q in questions:
        text = q.get("question", "").lower()
        words = set(text.replace("?", "").replace(",", "").split())

        # Simple entity linking: check if any entity string is a substring of question
        found_gpt = any(e in text for e in ents_gpt if len(e) > 3)
        found_gli = any(e in text for e in ents_gli if len(e) > 3)

        if found_gpt: linked_gpt += 1
        if found_gli: linked_gli += 1
        if found_gpt and found_gli: linked_both += 1
        if not found_gpt and not found_gli: linked_none += 1

    n = len(questions)
    print(f"\n  Questions sampled: {n:,}")
    print(f"  Linked to GPT graph    : {linked_gpt:,}  ({linked_gpt/n*100:.1f}%)")
    print(f"  Linked to GLiNER2 graph: {linked_gli:,}  ({linked_gli/n*100:.1f}%)")
    print(f"  Linked to BOTH         : {linked_both:,}  ({linked_both/n*100:.1f}%)")
    print(f"  Linked to NEITHER      : {linked_none:,}  ({linked_none/n*100:.1f}%)")
    return {"gpt_link_rate": linked_gpt/n*100, "gli_link_rate": linked_gli/n*100}


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n>>> Loading graphs...")
    g_gpt   = load_graph(GRAPH_GPT)
    g_gli   = load_graph(GRAPH_GLINER)

    print("\n>>> Loading OpenIE files...")
    o_gpt   = load_openie(OPENIE_GPT)
    o_gli   = load_openie(OPENIE_GLINER)

    print("\n>>> [Phase 1] Basic graph & extraction stats...")
    stats_g_gpt = graph_stats(g_gpt, "GPT-4o-mini OpenIE (HippoRAG baseline)")
    stats_g_gli = graph_stats(g_gli, "GLiNER2 + Adaptive Schema (ours)")
    stats_o_gpt = openie_stats(o_gpt, "GPT-4o-mini OpenIE")
    stats_o_gli = openie_stats(o_gli, "GLiNER2 + Adaptive Schema")
    print_comparison_table(stats_g_gpt, stats_g_gli, stats_o_gpt, stats_o_gli)

    print("\n\n>>> [Phase 2] Building entity hash maps...")
    hash_gpt, ents_gpt = build_entity_maps(o_gpt, "GPT")
    hash_gli, ents_gli = build_entity_maps(o_gli, "GLiNER2")

    print("\n>>> [Analysis 1] Hub node resolution...")
    analyze_hub_nodes(g_gpt, hash_gpt, "GPT graph")
    analyze_hub_nodes(g_gli, hash_gli, "GLiNER2 graph")

    print("\n>>> [Analysis 2] Predicate distribution...")
    pred_gpt = analyze_predicates(o_gpt, "GPT OpenIE")
    pred_gli = analyze_predicates(o_gli, "GLiNER2 OpenIE")

    print("\n>>> [Analysis 3] Entity overlap...")
    analyze_entity_overlap(ents_gpt, ents_gli)

    print("\n>>> [Analysis 4] Passage connectivity...")
    analyze_passage_connectivity(g_gpt, "GPT graph")
    analyze_passage_connectivity(g_gli, "GLiNER2 graph")

    print("\n>>> [Analysis 5] Entity linking rate...")
    analyze_entity_linking_rate("reproduce/dataset/musique.json", ents_gpt, ents_gli, sample=1000)

    print("\n\nAll analyses complete!\n")

