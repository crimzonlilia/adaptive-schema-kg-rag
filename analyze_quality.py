"""Quick quality analysis of GLiNER2 extraction results."""
import json

with open("outputs/musique/openie_results_ner_gliner.json", "r", encoding="utf-8") as f:
    data = json.load(f)

docs = data["docs"]
all_triples = [t for doc in docs for t in doc["extracted_triples"]]

# 1. Self-loops (subject == object)
self_loops = [t for t in all_triples if t[0].lower() == t[2].lower()]
print(f"Self-loops: {len(self_loops)} / {len(all_triples)} ({100*len(self_loops)/len(all_triples):.1f}%)")
print("Examples:", self_loops[:5])

# 2. Semantic errors - check for obviously wrong relations
wrong_patterns = {
    "spouse_of": [],
    "parent_of": [],
    "sibling_of": [],
}
for t in all_triples:
    if t[1] in wrong_patterns:
        wrong_patterns[t[1]].append(t)

print("\n--- Potentially noisy family relations ---")
for rel, items in wrong_patterns.items():
    print(f"{rel}: {len(items)} triples")
    for x in items[:3]:
        print(f"  {x}")

# 3. Duplicate triples
from collections import Counter
triple_strs = [f"{t[0]}|{t[1]}|{t[2]}" for t in all_triples]
dupes = sum(1 for c in Counter(triple_strs).values() if c > 1)
print(f"\nDuplicate triples (across docs): {dupes}")

# 4. Very short entities (1-2 chars)
all_entities = [e for doc in docs for e in doc["extracted_entities"]]
short_ents = [e for e in all_entities if len(e) <= 2]
print(f"\nVery short entities (<=2 chars): {len(short_ents)} / {len(all_entities)}")
print("Examples:", short_ents[:20])

# 5. Docs with 0 triples
zero_docs = [doc for doc in docs if len(doc["extracted_triples"]) == 0]
print(f"\nDocs with 0 triples: {len(zero_docs)}")
for doc in zero_docs[:3]:
    print(f"  Title: {doc['title']}")
    print(f"  Entities: {doc['extracted_entities'][:5]}")
    print(f"  Text preview: {doc['text'][:100]}...")
    print()
