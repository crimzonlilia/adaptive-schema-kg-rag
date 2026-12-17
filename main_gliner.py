"""
main_gliner.py — Run HippoRAG with GLiNER2-extracted OpenIE results.

This script:
1. (Optionally) runs GLiNER2 extraction if the output file doesn't exist
2. Runs HippoRAG's standard pipeline reading from openie_results_ner_gliner.json
3. Evaluates Recall@2, Recall@5 on the specified dataset

Usage:
    python main_gliner.py --dataset musique --device cuda
    python main_gliner.py --dataset musique --skip_extraction  # if extraction already done
"""

import os
import json
import argparse
import subprocess
import sys
import logging

from src.hipporag.HippoRAG import HippoRAG
from src.hipporag.utils.misc_utils import string_to_bool
from src.hipporag.utils.config_utils import BaseConfig

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from typing import List, Set


def get_gold_docs(samples: List, dataset_name: str = None) -> List:
    """Same as main.py — extract gold documents from samples."""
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
    """Same as main.py — extract gold answers from samples."""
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


def main():
    parser = argparse.ArgumentParser(
        description="HippoRAG with GLiNER2 extraction"
    )
    parser.add_argument(
        "--dataset", type=str, default="musique", help="Dataset name"
    )
    parser.add_argument(
        "--llm_base_url",
        type=str,
        default="https://api.openai.com/v1",
        help="LLM base URL (for QA step)",
    )
    parser.add_argument(
        "--llm_name",
        type=str,
        default="gpt-4o-mini",
        help="LLM name (for QA step)",
    )
    parser.add_argument(
        "--embedding_name",
        type=str,
        default="Transformers/BAAI/bge-base-en-v1.5",
        help="Embedding model name (BGE-base is faster and fits in 6GB VRAM)",
    )
    parser.add_argument(
        "--save_dir", type=str, default=None, help="Save directory"
    )
    parser.add_argument(
        "--skip_extraction",
        action="store_true",
        help="Skip GLiNER2 extraction (use existing file)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for GLiNER2",
    )
    parser.add_argument(
        "--gliner_model",
        type=str,
        default="fastino/gliner2-base-v1",
        help="GLiNER2 model name",
    )
    parser.add_argument(
        "--batch_size", type=int, default=8, help="Batch size for extraction"
    )
    parser.add_argument(
        "--max_docs",
        type=int,
        default=None,
        help="Limit corpus docs (for testing)",
    )
    parser.add_argument(
        "--force_index_from_scratch",
        type=str,
        default="false",
        help="Rebuild graph from scratch",
    )
    parser.add_argument(
        "--openie_file",
        type=str,
        default=None,
        help="Manual path to OpenIE results JSON (overrides default gliner path)",
    )
    parser.add_argument(
        "--rerank_type",
        type=str,
        default="cross-encoder",
        choices=["llm", "cross-encoder"],
        help="Type of reranker to use during retrieval",
    )
    parser.add_argument(
        "--rerank_model",
        type=str,
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        help="Cross-encoder model for reranking",
    )
    # Context Filtering Flags
    parser.add_argument(
        "--use_context_filtering",
        action="store_true",
        help="Enable Reasoning-Aware Context Filtering",
    )
    parser.add_argument(
        "--use_cross_encoder",
        action="store_true",
        help="Use Cross-Encoder score in filter",
    )
    parser.add_argument(
        "--use_structural_constraint",
        action="store_true",
        help="Use robust bridging connectivity structure",
    )
    parser.add_argument(
        "--use_lookahead",
        action="store_true",
        help="Use Lookahead connectivity scoring",
    )
    parser.add_argument(
        "--filtering_target_size",
        type=int,
        default=14,
        help="Number of passages to keep after filtering (14-16 for multi-hop)",
    )
    parser.add_argument(
        "--min_safety_passages",
        type=int,
        default=5,
        help="Minimum top passages always kept (safety net)",
    )
    parser.add_argument(
        "--safe_mode_reasoning",
        action="store_true",
        help="Safe mode: disable structural penalty, maximise recall",
    )
    parser.add_argument(
        "--w_rank",
        type=float,
        default=0.5,
        help="Weight for rank-based score in context selection",
    )
    parser.add_argument(
        "--w_ce",
        type=float,
        default=0.4,
        help="Weight for cross-encoder score in context selection",
    )
    parser.add_argument(
        "--w_struct",
        type=float,
        default=0.1,
        help="Weight for structural entity-overlap score in context selection",
    )
    parser.add_argument(
        "--selector_type",
        type=str,
        default="base",
        choices=["base", "rrf", "mmr", "bridging", "graph_path"],
        help="Context selector strategy (base=weighted-sum, rrf=rank-fusion, mmr=diversity, bridging=chain, graph_path=graph-path-guided)",
    )
    parser.add_argument(
        "--mmr_lambda",
        type=float,
        default=0.5,
        help="MMR trade-off: 0=pure diversity, 1=pure relevance",
    )
    parser.add_argument(
        "--max_hops",
        type=int,
        default=3,
        help="Maximum BFS depth for Graph-Path Guided Selection (default: 3)",
    )

    parser.add_argument(
        "--qa_top_k",
        type=int,
        default=5,
        help="Number of passages to feed into the QA model",
    )
    parser.add_argument(
        "--skip_qa",
        action="store_true",
        help="Skip QA step and only evaluate retrieval (Recall)",
    )
    parser.add_argument(
        "--test_samples",
        type=int,
        default=None,
        help="Number of samples to run for quick testing",
    )
    args = parser.parse_args()

    dataset_name = args.dataset
    
    # Initialize Experiment Tracker
    from src.hipporag.utils.experiment_logger import ExperimentLogger
    logger_sys = ExperimentLogger(base_dir="outputs", dataset=dataset_name, rerank_type=args.rerank_type, exp_dir=args.save_dir)
    save_dir = logger_sys.get_save_dir()


    # --- Step 1: GLiNER2 Extraction ---
    if args.openie_file:
        openie_path = args.openie_file
        logging.info(f"Using MANUALLY PROVIDED OpenIE results at {openie_path}")
    else:
        # POINT TO THE DATASET ROOT OUTPUTS INSTEAD OF EXPERIMENT SUBDIR
        openie_filename = f"openie_results_ner_gliner_{dataset_name}.json"
        openie_path = os.path.join("outputs", dataset_name, openie_filename)

    if not args.openie_file and not args.skip_extraction and not os.path.isfile(openie_path):
        logging.info("=" * 60)
        logging.info("STEP 1: Running GLiNER2 extraction")
        logging.info("=" * 60)

        extract_cmd = [
            sys.executable,
            "-m",
            "src.gliner_pipeline.run_extraction",
            "--dataset", dataset_name,
            "--device", args.device,
            "--batch_size", str(args.batch_size),
        ]
        if args.max_docs:
            extract_cmd.extend(["--max_docs", str(args.max_docs)])

        logging.info(f"Running: {' '.join(extract_cmd)}")
        result = subprocess.run(extract_cmd)
        if result.returncode != 0:
            logging.error("GLiNER2 extraction failed!")
            sys.exit(1)
    else:
        if os.path.isfile(openie_path):
            logging.info(f"Found existing extraction at {openie_path}")
        else:
            logging.warning(f"Expected extraction file NOT FOUND at {openie_path}")

    # --- Step 2: Run HippoRAG pipeline ---
    logging.info("=" * 60)
    logging.info("STEP 2: Running HippoRAG pipeline")
    logging.info("=" * 60)

    corpus_path = f"reproduce/dataset/{dataset_name}_corpus.json"
    with open(corpus_path, "r") as f:
        corpus = json.load(f)

    # Re-format docs precisely for hashing consistency (Title\nText)
    docs = [f"{doc['title']}\n{doc['text']}" for doc in corpus]

    force_index_from_scratch = string_to_bool(args.force_index_from_scratch)

    # Prepare datasets and evaluation
    samples = json.load(open(f"reproduce/dataset/{dataset_name}.json", "r"))
    if args.test_samples:
        samples = samples[:args.test_samples]
        logging.info(f"TRUNCATED TO {args.test_samples} SAMPLES FOR TESTING.")
        
    all_queries = [s['question'] for s in samples]

    gold_answers = get_gold_answers(samples)
    try:
        gold_docs = get_gold_docs(samples, dataset_name)
        assert len(all_queries) == len(gold_docs) == len(gold_answers)
    except:
        gold_docs = None

    # Key: Use the real LLM name for QA, but we will override the path to use GLiNER results
    config = BaseConfig(
        dataset=dataset_name,
        llm_base_url=args.llm_base_url,
        llm_name=args.llm_name,
        embedding_model_name=args.embedding_name,
        save_dir=save_dir,
        force_index_from_scratch=force_index_from_scratch,
        force_openie_from_scratch=False,  # Always use pre-generated file
        save_openie=False,               # Don't overwrite the cleaner source file
        openie_mode="online",            # Online mode but bypassed via path override
        rerank_model_type=args.rerank_type,
        rerank_model_name=args.rerank_model,
        use_context_filtering=args.use_context_filtering,
        use_cross_encoder=args.use_cross_encoder,
        use_structural_constraint=args.use_structural_constraint,
        use_lookahead=args.use_lookahead,
        filtering_target_size=args.filtering_target_size,
        min_safety_passages=args.min_safety_passages,
        safe_mode_reasoning=args.safe_mode_reasoning,
        w_rank=args.w_rank,
        w_ce=args.w_ce,
        w_struct=args.w_struct,
        selector_type=args.selector_type,
        mmr_lambda=args.mmr_lambda,
        max_hops=args.max_hops,
        rerank_dspy_file_path="src/hipporag/prompts/dspy_prompts/filter_llama3.3-70B-Instruct.json",
        retrieval_top_k=200,
        linking_top_k=5,
        max_qa_steps=3,
        qa_top_k=20 if args.use_context_filtering else args.qa_top_k, 
        graph_type="facts_and_sim_passage_node_unidirectional",
        embedding_batch_size=8,
        max_new_tokens=None,
        corpus_len=len(corpus),
    )

    hipporag = HippoRAG(global_config=config)
    # MANUALLY OVERRIDE the path to use our GLiNER results
    # Use absolute path to be absolutely sure
    hipporag.openie_results_path = os.path.abspath(openie_path)
    logging.info(f"Forcing HippoRAG to use OpenIE results from: {hipporag.openie_results_path}")

    # Save the fully loaded config dict
    logger_sys.save_config(args, config)
    
    hipporag.index(docs)

    # Retrieval and QA
    from datetime import datetime
    
    if args.skip_qa:
        logging.info("SKIPPING QA STEP as requested (--skip_qa). Running Retrieval only.")
        results = hipporag.retrieve(
            queries=all_queries,
            gold_docs=gold_docs
        )
        # In retrieval-only mode, results is either retrieval_results or (retrieval_results, overall_retrieval_result)
        if isinstance(results, tuple):
            queries_solutions, overall_retrieval_result = results
        else:
            queries_solutions = results
            overall_retrieval_result = {}
        overall_qa_results = {}
    else:
        results = hipporag.rag_qa(
            queries=all_queries,
            gold_docs=gold_docs,
            gold_answers=gold_answers,
        )

    if (not args.skip_qa and len(results) == 5) or (args.skip_qa and overall_retrieval_result):
        if not args.skip_qa:
            queries_solutions, all_response_message, all_metadata, overall_retrieval_result, overall_qa_results = results
        
        # Prepare metrics summary
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        metrics_payload = {
            "dataset": dataset_name,
            "timestamp": timestamp,
            "llm": args.llm_name,
            "embedding": args.embedding_name,
            "retrieval_metrics": overall_retrieval_result,
            "qa_metrics": overall_qa_results
        }
        
        # Save metrics
        logger_sys.save_metrics(metrics_payload)
        
        # Save detailed predictions
        predictions_payload = []
        for q in queries_solutions:
            predictions_payload.append({
                "question": q.question,
                "answer": getattr(q, 'answer', None),
                "gold_answers": list(q.gold_answers) if getattr(q, 'gold_answers', None) else [],
                "retrieved_docs": q.docs[:5] # top 5 docs
            })
        
        logger_sys.save_predictions(predictions_payload)
        
        # Save to global summary CSV
        logger_sys.save_summary_row(args, config, metrics_payload)
        
        # Append to worklog.md 
        if args.use_context_filtering:
            mode = "Full Reasoning" if args.use_structural_constraint else ("Relevance-Only" if args.use_cross_encoder else "Baseline/Random")
            
            avg_before = 0
            avg_after = 0
            for q in queries_solutions:
                if 'context_selection' in q.metadata:
                    avg_before += q.metadata['context_selection']['before_len']
                    avg_after += q.metadata['context_selection']['after_len']
                    
            if len(queries_solutions) > 0:
                avg_before /= len(queries_solutions)
                avg_after /= len(queries_solutions)
                
            worklog_entry = f"\n### {timestamp} — {'Retrieval-Only' if args.skip_qa else 'Context Filtering'} Experiment\n"
            worklog_entry += f"- **Mode:** {mode}\n"
            worklog_entry += f"- **Top-k:** {avg_before:.1f} → {avg_after:.1f}\n"
            if not args.skip_qa:
                worklog_entry += f"- **EM:** {overall_qa_results.get('ExactMatch', 0)}\n"
                worklog_entry += f"- **F1:** {overall_qa_results.get('F1 Score', overall_qa_results.get('F1', 0))}\n"
            else:
                worklog_entry += f"- **Recall@2:** {overall_retrieval_result.get('Recall@2', 0)}\n"
                worklog_entry += f"- **Recall@5:** {overall_retrieval_result.get('Recall@5', 0)}\n"
            worklog_entry += f"- **Notes:** --use_cross_encoder={args.use_cross_encoder}, --use_structural_constraint={args.use_structural_constraint}, --use_lookahead={args.use_lookahead}\n"
            
            with open("worklog.md", "a") as f:
                f.write(worklog_entry)
            logging.info("Appended experiment results to worklog.md")
            
    else:
        logging.warning("QA results were not returned as expected (perhaps gold_answers were missing?). Skipping file save.")


if __name__ == "__main__":
    main()
