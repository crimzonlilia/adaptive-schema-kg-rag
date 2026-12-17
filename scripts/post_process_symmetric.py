"""
post_process_symmetric.py

Post-process an existing injection file to add symmetric/inverse triples
for already-injected directional relations (e.g. son_of → parent_of).

This is the correct way to test symmetric injection on top of TN11 results,
since the expanded schema already "consumed" the family relations.

Usage:
    python scripts/post_process_symmetric.py \
        --input  outputs/2wikimultihopqa/openie_with_injection_2wiki.json \
        --output outputs/2wikimultihopqa/openie_with_sym_injection_v2_2wiki.json
"""
import json
import re
import argparse
from collections import defaultdict

# ── Inverse relation table (same as schema_expander.py) ──────────────────────
INVERSE_RELATION_MAP = {
    "son_of":           "parent_of",
    "daughter_of":      "parent_of",
    "child_of":         "parent_of",
    "children_of":      "parent_of",
    "father_of":        "child_of",
    "mother_of":        "child_of",
    "parent_of":        "child_of",
    "grandson_of":      "grandparent_of",
    "granddaughter_of": "grandparent_of",
    "grandchild_of":    "grandparent_of",
    "grandfather_of":   "grandchild_of",
    "grandmother_of":   "grandchild_of",
    "grandparent_of":   "grandchild_of",
    "brother_of":       "sibling_of",
    "sister_of":        "sibling_of",
    "sibling_of":       "sibling_of",
    "husband_of":       "wife_of",
    "wife_of":          "husband_of",
    "spouse_of":        "spouse_of",
    "married_to":       "married_to",
    "son_in":           "parent_of",
    "daughter_in":      "parent_of",
    "father_in":        "child_of",
    "mother_in":        "child_of",
}


def _norm(s: str) -> str:
    return re.sub('[^A-Za-z0-9 ]', ' ', s.lower()).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True, help="Input JSON file (e.g. openie_with_injection_2wiki.json)")
    parser.add_argument("--output", required=True, help="Output JSON file")
    args = parser.parse_args()

    print(f"Loading: {args.input}")
    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    docs = data.get("docs", [])
    print(f"Loaded {len(docs)} documents")

    # Build global triple set for dedup
    global_triple_set = set()
    for doc in docs:
        for t in doc.get("extracted_triples", []):
            if len(t) >= 3:
                global_triple_set.add((_norm(t[0]), _norm(t[1]), _norm(t[2])))

    print(f"Global unique triples before: {len(global_triple_set)}")

    total_added = 0
    sym_added_by_rel = defaultdict(int)

    for doc in docs:
        new_triples = []
        for t in doc.get("extracted_triples", []):
            if len(t) < 3:
                continue
            subj, rel, obj = t[0], t[1], t[2]

            inv_rel = INVERSE_RELATION_MAP.get(rel)
            if inv_rel is None:
                continue

            # Check if inverse already exists
            norm_inv     = (_norm(obj), _norm(inv_rel), _norm(subj))
            norm_inv_rev = (_norm(subj), _norm(inv_rel), _norm(obj))

            if norm_inv not in global_triple_set and norm_inv_rev not in global_triple_set:
                new_triples.append([obj, inv_rel, subj])
                global_triple_set.add(norm_inv)
                total_added += 1
                sym_added_by_rel[f"{rel} → {inv_rel}"] += 1

        doc["extracted_triples"].extend(new_triples)

    print(f"\n{'='*60}")
    print("SYMMETRIC POST-PROCESSING SUMMARY")
    print(f"{'='*60}")
    print(f"Inverse triples added:  {total_added}")
    print(f"Global unique triples after: {len(global_triple_set)}")
    print("\nBreakdown by relation pair:")
    for pair, count in sorted(sym_added_by_rel.items(), key=lambda x: -x[1]):
        print(f"  {pair}: {count}")
    print(f"{'='*60}")

    print(f"\nSaving to: {args.output}")
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print("Done!")


if __name__ == "__main__":
    main()
