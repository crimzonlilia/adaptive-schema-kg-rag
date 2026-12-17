import os
import json
import csv
import logging
from typing import List

logger = logging.getLogger(__name__)

def save_failed_cases(queries_solutions, save_dir: str, max_cases: int = None):
    """
    Filters failed cases from queries_solutions and saves them in CSV and JSON formats.
    A failure is identified by F1 score = 0 or EM score = 0.
    """
    if not save_dir:
        logger.warning("No save directory provided, skipping failed case collection.")
        return

    os.makedirs(save_dir, exist_ok=True)

    # Filter failed cases
    failed_cases = []
    for q in queries_solutions:
        em = q.metadata.get('em', 0.0)
        f1 = q.metadata.get('f1', 0.0)
        if em == 0.0 or f1 == 0.0:
            failed_cases.append(q)

    # If we have very few absolute failures, relax criteria to capture partial failures
    if len(failed_cases) < 50:
        additional = [
            q for q in queries_solutions 
            if q not in failed_cases and q.metadata.get('f1', 0.0) < 0.5
        ]
        failed_cases.extend(additional)

    # Limit to max_cases (None = no limit, take all)
    if max_cases is not None:
        failed_cases = failed_cases[:max_cases]

    if not failed_cases:
        logger.info("No failed cases detected based on metrics.")
        return

    logger.info(f"Collected {len(failed_cases)} failed/partially-failed cases for analysis.")

    # Save to JSON
    json_path = os.path.join(save_dir, "failed_cases.json")
    json_payload = []
    for q in failed_cases:
        json_payload.append({
            "query": q.question,
            "gold_answers": list(q.gold_answers) if q.gold_answers else [],
            "predicted_answer": getattr(q, 'answer', None),
            "em": q.metadata.get('em', 0.0),
            "f1": q.metadata.get('f1', 0.0),
            "retrieved_docs": q.docs[:5],
            "top_facts": q.metadata.get('top_facts', []),
            "ce_rerank_info": q.metadata.get('ce_scores', q.metadata.get('rerank_log', {}))
        })

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=4, ensure_ascii=False)
    logger.info(f"Saved failed cases JSON to {json_path}")

    # Save to CSV for manual labeling
    csv_path = os.path.join(save_dir, "failed_cases.csv")
    csv_headers = [
        "Query", "Error Type", "Notes", "Gold Answers", "Predicted Answer", 
        "EM", "F1", "Retrieved Docs", "Top Facts", "CE Rerank Info"
    ]

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers)
        for q in failed_cases:
            gold_str = "; ".join(list(q.gold_answers)) if q.gold_answers else ""
            pred_str = getattr(q, 'answer', None) or ""
            em_val = q.metadata.get('em', 0.0)
            f1_val = q.metadata.get('f1', 0.0)

            # Format retrieved docs
            formatted_docs = []
            for idx, doc in enumerate(q.docs[:5]):
                formatted_docs.append(f"[{idx+1}] {doc}")
            docs_str = "\n\n".join(formatted_docs)

            # Format top facts
            facts_list = q.metadata.get('top_facts', [])
            facts_str = "\n".join([str(fact) for fact in facts_list])

            # Format CE info
            ce_info = q.metadata.get('ce_scores', None)
            if ce_info is not None:
                ce_str = str(ce_info)
            else:
                ce_str = str(q.metadata.get('rerank_log', {}))

            writer.writerow([
                q.question,
                "", # Error Type (Blank for manual taxonomy labeling)
                "", # Notes (Blank for manual labeling)
                gold_str,
                pred_str,
                em_val,
                f1_val,
                docs_str,
                facts_str,
                ce_str
            ])
    logger.info(f"Saved failed cases CSV (ready for manual labeling) to {csv_path}")
