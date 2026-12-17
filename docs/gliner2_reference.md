# GLiNER2 — Unified Schema-Based Information Extraction

> Source: https://github.com/fastino-ai/GLiNER2
> Version: v1.3.0 (Apr 8, 2026)
> License: Apache-2.0
> Citation: Zaratiana et al., EMNLP 2025 System Demonstrations

Extract entities, classify text, parse structured data, and extract relations—all in one efficient model.
GLiNER2 unifies Named Entity Recognition, Text Classification, Structured Data Extraction, and Relation Extraction into a single 205M parameter model. It provides efficient CPU-based inference without requiring complex pipelines or external API dependencies.

## ✨ Why GLiNER2?
- 🎯 One Model, Four Tasks: Entities, classification, structured data, and relations in a single forward pass
- 💻 CPU First: Lightning-fast inference on standard hardware—no GPU required
- 🛡️ Privacy: 100% local processing, zero external dependencies

## 🚀 Installation & Quick Start

```bash
pip install gliner2
```

```python
from gliner2 import GLiNER2

# Load model once, use everywhere
extractor = GLiNER2.from_pretrained("fastino/gliner2-base-v1")

# Extract entities in one line
text = "Apple CEO Tim Cook announced iPhone 15 in Cupertino yesterday."
result = extractor.extract_entities(text, ["company", "person", "product", "location"])
print(result)
# {'entities': {'company': ['Apple'], 'person': ['Tim Cook'], 'product': ['iPhone 15'], 'location': ['Cupertino']}}
```

### Quantization and Compilation

Enable fp16 and/or torch.compile for faster inference — no extra dependencies required.

```python
# fp16
model = GLiNER2.from_pretrained("fastino/gliner2-base-v1", map_location="cuda", quantize=True)

# torch.compile (fused GPU kernels, first call triggers tracing)
model = GLiNER2.from_pretrained("fastino/gliner2-base-v1", map_location="cuda", compile=True)

# Both
model = GLiNER2.from_pretrained("fastino/gliner2-base-v1", map_location="cuda", quantize=True, compile=True)

# Or after loading
model.quantize()
model.compile()
```

## 📦 Available Models

- `fastino/gliner2-base-v1` — 205M params
- `fastino/gliner2-large-v1` — larger variant

Models available on [Hugging Face](https://huggingface.co/collections/fastino/gliner2-family).

---

## 📚 Core Features

### 1. Entity Extraction

```python
# Basic entity extraction
entities = extractor.extract_entities(
    "Patient received 400mg ibuprofen for severe headache at 2 PM.",
    ["medication", "dosage", "symptom", "time"]
)
# Output: {'entities': {'medication': ['ibuprofen'], 'dosage': ['400mg'], 'symptom': ['severe headache'], 'time': ['2 PM']}}

# Enhanced with descriptions for better accuracy
entities = extractor.extract_entities(
    "Patient received 400mg ibuprofen for severe headache at 2 PM.",
    {
        "medication": "Names of drugs, medications, or pharmaceutical substances",
        "dosage": "Specific amounts like '400mg', '2 tablets', or '5ml'",
        "symptom": "Medical symptoms, conditions, or patient complaints",
        "time": "Time references like '2 PM', 'morning', or 'after lunch'"
    }
)

# With confidence scores
entities = extractor.extract_entities(
    "Apple Inc. CEO Tim Cook announced iPhone 15 in Cupertino.",
    ["company", "person", "product", "location"],
    include_confidence=True
)
# Output: {
#   'entities': {
#     'company': [{'text': 'Apple Inc.', 'confidence': 0.95}],
#     'person': [{'text': 'Tim Cook', 'confidence': 0.92}],
#     ...
#   }
# }

# With character positions (spans)
entities = extractor.extract_entities(
    "Apple Inc. CEO Tim Cook announced iPhone 15 in Cupertino.",
    ["company", "person", "product"],
    include_spans=True
)
# Output: {
#   'entities': {
#     'company': [{'text': 'Apple Inc.', 'start': 0, 'end': 9}],
#     ...
#   }
# }
```

### 2. Text Classification

```python
# Sentiment analysis
result = extractor.classify_text(
    "This laptop has amazing performance but terrible battery life!",
    {"sentiment": ["positive", "negative", "neutral"]}
)
# Output: {'sentiment': 'negative'}

# Multi-aspect classification
result = extractor.classify_text(
    "Great camera quality, decent performance, but poor battery life.",
    {
        "aspects": {
            "labels": ["camera", "performance", "battery", "display", "price"],
            "multi_label": True,
            "cls_threshold": 0.4
        }
    }
)
# Output: {'aspects': ['camera', 'performance', 'battery']}
```

### 3. Structured Data Extraction

```python
text = "iPhone 15 Pro Max with 256GB storage, A17 Pro chip, priced at $1199."
result = extractor.extract_json(
    text,
    {
        "product": [
            "name::str::Full product name and model",
            "storage::str::Storage capacity like 256GB or 1TB",
            "processor::str::Chip or processor information",
            "price::str::Product price with currency",
            "colors::list::Available color options"
        ]
    }
)
# Output: {
#   'product': [{
#     'name': 'iPhone 15 Pro Max',
#     'storage': '256GB',
#     'processor': 'A17 Pro chip',
#     'price': '$1199',
#     'colors': ['titanium', 'black']
#   }]
# }
```

### 4. Relation Extraction

```python
# Basic relation extraction
text = "John works for Apple Inc. and lives in San Francisco. Apple Inc. is located in Cupertino."
result = extractor.extract_relations(
    text,
    ["works_for", "lives_in", "located_in"]
)
# Output: {
#   'relation_extraction': {
#     'works_for': [('John', 'Apple Inc.')],
#     'lives_in': [('John', 'San Francisco')],
#     'located_in': [('Apple Inc.', 'Cupertino')]
#   }
# }

# With descriptions for better accuracy
schema = extractor.create_schema().relations({
    "works_for": "Employment relationship where person works at organization",
    "founded": "Founding relationship where person created organization",
    "acquired": "Acquisition where company bought another company",
    "located_in": "Geographic relationship where entity is in a location"
})
text = "Elon Musk founded SpaceX in 2002. SpaceX is located in Hawthorne, California."
results = extractor.extract(text, schema)
# Output: {
#   'relation_extraction': {
#     'founded': [('Elon Musk', 'SpaceX')],
#     'located_in': [('SpaceX', 'Hawthorne, California')]
#   }
# }

# With confidence scores
results = extractor.extract_relations(
    "John works for Apple Inc. and lives in San Francisco.",
    ["works_for", "lives_in"],
    include_confidence=True
)
# Output: {
#   'relation_extraction': {
#     'works_for': [{
#       'head': {'text': 'John', 'confidence': 0.95},
#       'tail': {'text': 'Apple Inc.', 'confidence': 0.92}
#     }],
#     ...
#   }
# }
```

### 5. Multi-Task Schema Composition

```python
schema = (extractor.create_schema()
    .entities({
        "person": "Names of people, executives, or individuals",
        "company": "Organization, corporation, or business names",
        "product": "Products, services, or offerings mentioned"
    })
    .classification("sentiment", ["positive", "negative", "neutral"])
    .classification("category", ["technology", "business", "finance", "healthcare"])
    .relations(["works_for", "founded", "located_in"])
    .structure("product_info")
        .field("name", dtype="str")
        .field("price", dtype="str")
        .field("features", dtype="list")
        .field("availability", dtype="str", choices=["in_stock", "pre_order", "sold_out"])
)

text = "Apple CEO Tim Cook unveiled the revolutionary iPhone 15 Pro for $999."
results = extractor.extract(text, schema)
# Returns entities, classifications, relations, and structured data in one pass
```

### Knowledge Graph Construction Example

```python
text = """
Elon Musk founded SpaceX in 2002. SpaceX is located in Hawthorne, California.
SpaceX acquired Swarm Technologies in 2021. Many engineers work for SpaceX.
"""

schema = (extractor.create_schema()
    .entities(["person", "organization", "location", "date"])
    .relations({
        "founded": "Founding relationship where person created organization",
        "acquired": "Acquisition relationship where company bought another company",
        "located_in": "Geographic relationship where entity is in a location",
        "works_for": "Employment relationship where person works at organization"
    })
)

results = extractor.extract(text, schema)
# Output: {
#   'entities': {
#     'person': ['Elon Musk', 'engineers'],
#     'organization': ['SpaceX', 'Swarm Technologies'],
#     'location': ['Hawthorne, California'],
#     'date': ['2002', '2021']
#   },
#   'relation_extraction': {
#     'founded': [('Elon Musk', 'SpaceX')],
#     'acquired': [('SpaceX', 'Swarm Technologies')],
#     'located_in': [('SpaceX', 'Hawthorne, California')],
#     'works_for': [('engineers', 'SpaceX')]
#   }
# }
```

---

## 📦 Batch Processing

```python
# Batch entity extraction
texts = [
    "Google's Sundar Pichai unveiled Gemini AI in Mountain View.",
    "Microsoft CEO Satya Nadella announced Copilot at Build 2023.",
    "Amazon's Andy Jassy revealed new AWS services in Seattle."
]
results = extractor.batch_extract_entities(
    texts,
    ["company", "person", "product", "location"],
    batch_size=8
)
# Returns list of results, one per input text

# Batch relation extraction
texts = [
    "John works for Microsoft and lives in Seattle.",
    "Sarah founded TechStartup in 2020.",
    "Bob reports to Alice at Google."
]
results = extractor.batch_extract_relations(
    texts,
    ["works_for", "founded", "reports_to", "lives_in"],
    batch_size=8
)
# Returns list of relation extraction results for each text
```

---

## FlashDeberta (Optional GPU Acceleration)

```bash
pip install flashdeberta
```

```python
import os
os.environ["USE_FLASHDEBERTA"] = "1"
from gliner2 import GLiNER2

extractor = GLiNER2.from_pretrained("fastino/gliner2-base-v1")
# Prints: "Using FlashDeberta backend."
```

---

## 📄 License
Apache License 2.0

## 📚 Citation
```bibtex
@inproceedings{zaratiana-etal-2025-gliner2,
    title = "{GL}i{NER}2: Schema-Driven Multi-Task Learning for Structured Information Extraction",
    author = "Zaratiana, Urchade and Pasternak, Gil and Boyd, Oliver and Hurn-Maloney, George and Lewis, Ash",
    booktitle = "Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing: System Demonstrations",
    month = nov,
    year = "2025",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.emnlp-demos.10/",
    pages = "130--140",
}
```
