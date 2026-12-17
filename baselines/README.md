# 📊 RAG Baseline Suite

This directory contains standard RAG retrieval baselines implemented natively and optimized for local execution. They allow direct comparison against HippoRAG on multi-hop QA datasets.

## 🛠️ Implemented Models

1. **BM25** (`bm25.py`)
   * A pure Python and NumPy implementation of the BM25 lexical retrieval algorithm (Lucene formula).
   * Fully self-contained, zero external package dependencies, and extremely fast tokenization and scoring.

2. **Contriever** (via `StandardRAG`)
   * Dense passage retrieval using Facebook's pre-trained `facebook/contriever` model.
   * Leverages `StandardRAG`'s database and query embedding infrastructure.

3. **ColBERTv2** (`colbert.py`)
   * Late-interaction multi-vector retriever using pre-trained weights from `colbert-ir/colbertv2.0` (using standard PyTorch and Hugging Face `transformers`).
   * Automatically projects BERT token embeddings to 128-dimensions and performs fast batch MaxSim calculations.
   * **Compute Saving:** Automatically caches pre-computed document token embeddings to disk so that retrieval runs are instant after the first indexing.

4. **RAPTOR** (`raptor.py`)
   * A simplified, lightweight version of Recursive Abstractive Processing Tree Retrieval.
   * Clusters passage embeddings using KMeans, uses the project LLM to summarize each cluster, embeds cluster summaries, and propagates summary relevance scores to boost their constituent leaf passage retrieval scores.
   * **Compute Saving:** Summaries are cached as JSON files on disk to prevent redundant LLM API calls on subsequent runs.

---

## 📦 Requirements

To run the **RAPTOR** baseline, make sure `scikit-learn` is installed in your python environment:
```bash
pip install scikit-learn
```

---

## 🚀 Execution Commands

All baselines are executed using a single unified entry point `baselines/run_baselines.py` from the project root directory.

### 1. BM25 (Lexical Baseline)
Runs standard lexical RAG. Uses `gpt-4o-mini` for QA:
```bash
python baselines/run_baselines.py \
  --dataset musique \
  --model bm25 \
  --qa_top_k 5 \
  --test_samples 100
```

### 2. Contriever (Standard Dense Baseline)
Runs standard bi-encoder dense RAG:
```bash
python baselines/run_baselines.py \
  --dataset musique \
  --model contriever \
  --qa_top_k 5 \
  --test_samples 100
```

### 3. ColBERTv2 (Late-Interaction Baseline)
Runs multi-vector late interaction RAG:
```bash
python baselines/run_baselines.py \
  --dataset musique \
  --model colbertv2 \
  --device cuda \
  --qa_top_k 5 \
  --test_samples 100
```

### 4. RAPTOR (Tree-Based Clustering Baseline)
Runs recursive summary-boosted RAG:
```bash
python baselines/run_baselines.py \
  --dataset musique \
  --model raptor \
  --raptor_clusters 50 \
  --qa_top_k 5 \
  --test_samples 100
```

### 5. Run All Baselines Together
To run and evaluate all models sequentially:
```bash
python baselines/run_baselines.py \
  --dataset musique \
  --model all \
  --qa_top_k 5 \
  --test_samples 100
```

---

## 📈 Outputs and Metrics

All metrics and predictions are saved under:
`outputs/{dataset}_baselines/metrics_{model}.json`

This output contains the standard retrieval recall metrics (Recall@1, Recall@2, Recall@5, etc.) and QA metrics (Exact Match, F1-Score) identical to HippoRAG's format.
