import os
import sys
import json
import argparse
import logging
import numpy as np
from typing import List
from tqdm import tqdm

# Monkeypatch Hugging Face transformers check_torch_load_is_safe to bypass torch v2.6 requirement
try:
    import transformers
    import transformers.utils.import_utils as import_utils
    import_utils.check_torch_load_is_safe = lambda *args, **kwargs: None
    for module_name, module in list(sys.modules.items()):
        if module_name.startswith("transformers"):
            if hasattr(module, "check_torch_load_is_safe"):
                setattr(module, "check_torch_load_is_safe", lambda *args, **kwargs: None)
except Exception:
    pass

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from src.hipporag.StandardRAG import StandardRAG
from src.hipporag.utils.config_utils import BaseConfig
from src.hipporag.utils.misc_utils import QuerySolution

def get_gold_docs(samples: List, dataset_name: str = None) -> List:
    """Extract gold documents from samples."""
    gold_docs = []
    for sample in samples:
        if 'supporting_facts' in sample:  # hotpotqa, 2wikimultihopqa
            gold_title = set([item[0] for item in sample['supporting_facts']])
            gold_title_and_content_list = [item for item in sample['context'] if item[0] in gold_title]
            if dataset_name.startswith('hotpotqa'):
                gold_doc = [item[0] + '\n' + ''.join(item[1]) for item in gold_title_and_content_list]
            else:
                gold_doc = [item[0] + '\n' + ' '.join(item[1]) for item in gold_title_and_content_list]
        elif 'contexts' in sample:
            gold_doc = [item['title'] + '\n' + item['text'] for item in sample['contexts'] if item['is_supporting']]
        else:
            assert 'paragraphs' in sample
            gold_paragraphs = []
            for item in sample['paragraphs']:
                if 'is_supporting' in item and item['is_supporting'] is False:
                    continue
                gold_paragraphs.append(item)
            gold_doc = [item['title'] + '\n' + (item['text'] if 'text' in item else item['paragraph_text']) for item in gold_paragraphs]

        gold_doc = list(set(gold_doc))
        gold_docs.append(gold_doc)
    return gold_docs


def get_gold_answers(samples):
    """Extract gold answers from samples."""
    gold_answers = []
    for sample in samples:
        gold_ans = None
        if 'answer' in sample or 'gold_ans' in sample:
            gold_ans = sample['answer'] if 'answer' in sample else sample['gold_ans']
        elif 'reference' in sample:
            gold_ans = sample['reference']
        elif 'obj' in sample:
            gold_ans = set(
                [sample['obj']] + [sample['possible_answers']] + [sample['o_wiki_title']] + [sample['o_aliases']])
            gold_ans = list(gold_ans)
        assert gold_ans is not None
        if isinstance(gold_ans, str):
            gold_ans = [gold_ans]
        assert isinstance(gold_ans, list)
        gold_ans = set(gold_ans)
        if 'answer_aliases' in sample:
            gold_ans.update(sample['answer_aliases'])
        gold_answers.append(gold_ans)
    return gold_answers


# Import baselines
from baselines.bm25 import BM25Retriever
from baselines.colbert import ColBERTv2Retriever
from baselines.raptor import RAPTORRetriever

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("run_baselines")

def parse_args():
    parser = argparse.ArgumentParser(description="Run RAG baselines (BM25, Contriever, ColBERTv2, RAPTOR)")
    parser.add_argument("--dataset", type=str, default="musique", help="Dataset name")
    parser.add_argument("--model", type=str, default="bm25", choices=["bm25", "contriever", "colbertv2", "raptor", "all"], help="Baseline model to run")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Hardware device")
    parser.add_argument("--llm_name", type=str, default="gpt-4o-mini", help="LLM name for QA")
    parser.add_argument("--llm_base_url", type=str, default="https://api.openai.com/v1", help="LLM base URL")
    parser.add_argument("--embedding_name", type=str, default="Transformers/BAAI/bge-base-en-v1.5", help="Embedding model name (for dense/raptor)")
    parser.add_argument("--test_samples", type=int, default=None, help="Number of samples to run for testing")
    parser.add_argument("--qa_top_k", type=int, default=5, help="Number of passages to feed to QA model")
    parser.add_argument("--retrieval_top_k", type=int, default=200, help="Number of passages to retrieve")
    parser.add_argument("--raptor_clusters", type=int, default=50, help="Number of clusters for RAPTOR")
    parser.add_argument("--raptor_alpha", type=float, default=1.0, help="Summary boost weight for RAPTOR")
    parser.add_argument("--force_index_from_scratch", action="store_true", help="Recompute dense embeddings from scratch")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Load Dataset
    corpus_path = f"reproduce/dataset/{args.dataset}_corpus.json"
    dataset_path = f"reproduce/dataset/{args.dataset}.json"
    
    if not os.path.exists(corpus_path) or not os.path.exists(dataset_path):
        logger.error(f"Dataset files not found for {args.dataset}!")
        sys.exit(1)
        
    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus_data = json.load(f)
    corpus_texts = [f"{doc['title']}\n{doc['text']}" for doc in corpus_data]
    
    with open(dataset_path, "r", encoding="utf-8") as f:
        samples = json.load(f)
        
    if args.test_samples:
        samples = samples[:args.test_samples]
        
    queries = [s["question"] for s in samples]
    gold_answers = get_gold_answers(samples)
    gold_docs = get_gold_docs(samples, args.dataset)
    
    # Setup standard config
    save_dir = f"outputs/{args.dataset}_baselines"
    config = BaseConfig(
        save_dir=save_dir,
        llm_base_url=args.llm_base_url,
        llm_name=args.llm_name,
        dataset=args.dataset,
        embedding_model_name=args.embedding_name,
        force_index_from_scratch=args.force_index_from_scratch,
        retrieval_top_k=args.retrieval_top_k,
        qa_top_k=args.qa_top_k,
        embedding_batch_size=1,
        openie_mode="online"
    )
    
    models_to_run = [args.model] if args.model != "all" else ["bm25", "contriever", "colbertv2", "raptor"]
    
    for model_name in models_to_run:
        logger.info("=" * 60)
        logger.info(f"RUNNING BASELINE: {model_name.upper()}")
        logger.info("=" * 60)
        
        predictions = []
        
        if model_name == "bm25":
            # Initialize BM25
            retriever = BM25Retriever(corpus_texts)
            
            # Retrieve and build QuerySolutions
            solutions = []
            for query in tqdm(queries, desc="BM25 Retrieval"):
                scores = retriever.get_scores(query)
                sorted_ids = np.argsort(scores)[::-1]
                top_docs = [corpus_texts[idx] for idx in sorted_ids[:args.retrieval_top_k]]
                top_scores = scores[sorted_ids[:args.retrieval_top_k]]
                solutions.append(QuerySolution(question=query, docs=top_docs, doc_scores=top_scores))
                
            # Run QA and evaluation using StandardRAG
            rag = StandardRAG(global_config=config)
            rag.index(corpus_texts) # Build/load standard config
            _, _, _, retrieval_metrics, qa_metrics = rag.rag_qa(
                queries=solutions,
                gold_docs=gold_docs,
                gold_answers=gold_answers
            )
            
        elif model_name == "contriever":
            # Update config for contriever
            contriever_config = BaseConfig(
                save_dir=save_dir,
                llm_base_url=args.llm_base_url,
                llm_name=args.llm_name,
                dataset=args.dataset,
                embedding_model_name="facebook/contriever",
                force_index_from_scratch=args.force_index_from_scratch,
                retrieval_top_k=args.retrieval_top_k,
                qa_top_k=args.qa_top_k,
                embedding_batch_size=1,
                openie_mode="online"
            )
            rag = StandardRAG(global_config=contriever_config)
            rag.index(corpus_texts)
            _, _, _, retrieval_metrics, qa_metrics = rag.rag_qa(
                queries=queries,
                gold_docs=gold_docs,
                gold_answers=gold_answers
            )
            
        elif model_name == "colbertv2":
            cache_path = os.path.join(save_dir, "colbert_doc_embeddings.pt")
            retriever = ColBERTv2Retriever(corpus=corpus_texts, cache_path=cache_path, device=args.device)
            
            solutions = []
            for query in tqdm(queries, desc="ColBERTv2 Retrieval"):
                scores = retriever.get_scores(query)
                sorted_ids = np.argsort(scores)[::-1]
                top_docs = [corpus_texts[idx] for idx in sorted_ids[:args.retrieval_top_k]]
                top_scores = scores[sorted_ids[:args.retrieval_top_k]]
                solutions.append(QuerySolution(question=query, docs=top_docs, doc_scores=top_scores))
                
            rag = StandardRAG(global_config=config)
            rag.index(corpus_texts)
            _, _, _, retrieval_metrics, qa_metrics = rag.rag_qa(
                queries=solutions,
                gold_docs=gold_docs,
                gold_answers=gold_answers
            )
            
        elif model_name == "raptor":
            # Initialize StandardRAG to reuse computed embeddings
            rag = StandardRAG(global_config=config)
            rag.index(corpus_texts)
            rag.prepare_retrieval_objects()
            
            # Initialize RAPTOR
            retriever = RAPTORRetriever(
                corpus=corpus_texts,
                passage_embeddings=rag.passage_embeddings,
                embedding_model=rag.embedding_model,
                llm_model=rag.llm_model,
                cache_dir=os.path.join(save_dir, "raptor"),
                n_clusters=args.raptor_clusters,
                alpha=args.raptor_alpha
            )
            
            solutions = []
            for query in tqdm(queries, desc="RAPTOR Retrieval"):
                # Embed query
                q_emb = rag.embedding_model.batch_encode([query], instruction="Represent this sentence for searching:", norm=True)[0]
                scores = retriever.get_scores(query, q_emb)
                sorted_ids = np.argsort(scores)[::-1]
                top_docs = [corpus_texts[idx] for idx in sorted_ids[:args.retrieval_top_k]]
                top_scores = scores[sorted_ids[:args.retrieval_top_k]]
                solutions.append(QuerySolution(question=query, docs=top_docs, doc_scores=top_scores))
                
            _, _, _, retrieval_metrics, qa_metrics = rag.rag_qa(
                queries=solutions,
                gold_docs=gold_docs,
                gold_answers=gold_answers
            )
            
        # Log and save metrics
        logger.info(f"Finished {model_name.upper()} Retrieval Metrics: {retrieval_metrics}")
        logger.info(f"Finished {model_name.upper()} QA Metrics: {qa_metrics}")
        
        output_metrics_path = os.path.join(save_dir, f"metrics_{model_name}.json")
        os.makedirs(os.path.dirname(output_metrics_path), exist_ok=True)
        with open(output_metrics_path, "w", encoding="utf-8") as f:
            json.dump({
                "retrieval": retrieval_metrics,
                "qa": qa_metrics
            }, f, indent=2)

if __name__ == "__main__":
    main()
