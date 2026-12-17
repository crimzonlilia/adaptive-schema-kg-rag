# Adaptive-Schema Knowledge Graphs for Retrieval-Augmented Multi-Hop QA

Research code for the paper *Integrating Adaptive-Schema Knowledge Graphs into Retrieval-Augmented Multi-Hop Question Answering* (under review).

The code builds on [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) (MIT License). It replaces LLM-based OpenIE with local, schema-guided extraction and adds a topology-aware context selector:

| Component | Where |
|---|---|
| GLiNER2 schema-guided entity/relation extraction (seed schema + post-processing) | `src/gliner_pipeline/extractor.py`, `schema.py`, `relation_cleaner.py` |
| Adaptive schema discovery with post-hoc triple injection | `src/gliner_pipeline/schema_expander.py` |
| Local cross-encoder fact filter (replaces the DSPy LLM filter in `rerank.py`, applied before PPR) | `src/hipporag/cross_encoder_filter.py` |
| Graph-Path context selection (bounded multi-source BFS) | `src/hipporag/reasoning/graph_path_selector.py` |
| Alternative selectors (RRF, bridging, MMR) | `src/hipporag/reasoning/` |
| Retrieval baselines (BM25, Contriever, ColBERTv2, RAPTOR) | `baselines/` |

The rest of `src/hipporag/` is adapted from the upstream repository, with some files modified to integrate the components above.

Only the final reader (GPT-4o-mini) calls an external API. Extraction, graph construction, retrieval and reranking run locally; the paper's experiments used a single 6 GB consumer GPU.

## Setup

```bash
conda create -n askg python=3.10 -y
conda activate askg
pip install -r requirements.txt
export OPENAI_API_KEY=<your key>   # used only by the QA reader
```

### Data

The evaluation subsets (1,000 questions each) are the ones released with HippoRAG 2 on the [Hugging Face hub](https://huggingface.co/datasets/osunlp/HippoRAG_2). Place them in `reproduce/dataset/`:

```
reproduce/dataset/musique.json
reproduce/dataset/musique_corpus.json
reproduce/dataset/2wikimultihopqa.json
reproduce/dataset/2wikimultihopqa_corpus.json
reproduce/dataset/hotpotqa.json
reproduce/dataset/hotpotqa_corpus.json
```

A tiny `sample` dataset is included for smoke tests.

## Running the pipeline

All commands are run from the repository root.

### 1. Graph construction (GLiNER2 + adaptive schema)

Seed-schema extraction only:

```bash
python -m src.gliner_pipeline.run_extraction --dataset musique --device cuda
```

Extraction with adaptive schema discovery and post-hoc injection (single pass):

```bash
python -m src.gliner_pipeline.run_extraction --dataset musique --device cuda \
    --use_dynamic true \
    --expanded_schema_path outputs/musique/expanded_schema.json \
    --output_filename openie_with_injection.json
```

`--inject_inverse` additionally injects inverse triples for a small hand-written inverse map. It is **off** by default and was not used in the paper.

### 2. Retrieval + QA (paper configuration)

```bash
python main_gliner.py --dataset musique --skip_extraction \
    --openie_file outputs/musique/openie_with_injection.json \
    --rerank_type cross-encoder \
    --use_context_filtering --use_cross_encoder \
    --selector_type graph_path --max_hops 4 --bfs_gamma 1.0 \
    --filtering_target_size 14 --min_safety_passages 5 \
    --force_index_from_scratch true
```

Each run writes `config.json`, `metrics.json`, `predictions.json` and a log to a timestamped folder under `outputs/`.

Useful variations:

- `--selector_type {base,rrf,bridging,mmr,graph_path}`: context selector.
- `--max_hops H`: BFS radius for Graph-Path.
- `--bfs_gamma g`: distance decay. 1.0 gives the flat reachability score used in the paper; values below 1 discount distant entities.
- `--skip_qa`: retrieval only (Recall@k).
- `--test_samples N`: quick run on the first N questions.

### 3. Baselines

```bash
# Original HippoRAG 2 pipeline (LLM OpenIE + LLM fact filter), with BGE embeddings as in the paper
python main.py --dataset musique --embedding_name Transformers/BAAI/bge-base-en-v1.5

# Conventional retrievers
python baselines/run_baselines.py --dataset musique --model all
```

See `baselines/README.md` for details.

### 4. Analysis and demo

- `scripts/`: graph statistics, result comparison, error analysis and visualisation. Scripts that import `src` should be run as modules, e.g. `python -m scripts.visualize_retrieval`.
- `demo/app_gradio.py`: interactive demo over a built index (`python -m demo.app_gradio`).

## Notes

- Recall@k is computed on the PPR ranking **before** context selection, so it is identical for all selectors on the same graph.
- With `--use_context_filtering`, the selector picks `--filtering_target_size` passages (the first `--min_safety_passages` retrieval passages are always kept) and returns them in retrieval order to the reader.

## License and attribution

This repository is a modified fork of HippoRAG 2 by the OSU NLP Group and is distributed under the MIT License (see `LICENSE`). If you use the HippoRAG components, please also cite:

```bibtex
@article{gutierrez2025hipporag2,
  title   = {From {RAG} to Memory: Non-Parametric Continual Learning for Large Language Models},
  author  = {Guti{\'e}rrez, Bernal Jim{\'e}nez and Shu, Yiheng and Qi, Weijian and Zhou, Sizhe and Su, Yu},
  journal = {arXiv preprint arXiv:2502.14802},
  year    = {2025}
}
```

GLiNER2 (`fastino/gliner2-base-v1`) is used under its own license (Apache-2.0); see `docs/gliner2_reference.md`.
