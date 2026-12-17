import os
import json
import re
import csv
import argparse

# Normalize helper for string matching
def clean_str(text):
    if not text:
        return ""
    return "".join(c.lower() for c in text if c.isalnum())

def get_gold_docs(sample, dataset_name):
    gold_docs = []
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

    return list(set(gold_doc))

def get_dataset_name_from_run(run_dir):
    run_lower = run_dir.lower()
    if 'hotpotqa' in run_lower:
        return 'hotpotqa'
    elif '2wiki' in run_lower:
        return '2wikimultihopqa'
    elif 'musique' in run_lower:
        return 'musique'
    return 'musique'  # Default fallback

def clean_answer(ans):
    if isinstance(ans, list):
        return [clean_answer(a) for a in ans]
    return str(ans).strip().lower()

def is_exact_match(gold, pred):
    gold_clean = clean_answer(gold)
    pred_clean = clean_answer(pred)
    if isinstance(gold_clean, list):
        return pred_clean in gold_clean
    return pred_clean == gold_clean

def compute_f1(gold, pred):
    gold_clean = clean_answer(gold)
    pred_clean = clean_answer(pred)
    
    # Simple F1 calculation
    def get_tokens(text):
        return re.sub(r'[^\w\s]', '', text).split()
    
    pred_tokens = get_tokens(pred_clean)
    
    if isinstance(gold_clean, list):
        best_f1 = 0.0
        for g in gold_clean:
            g_tokens = get_tokens(g)
            common = set(pred_tokens) & set(g_tokens)
            if not common:
                f1 = 0.0
            else:
                precision = len(common) / len(pred_tokens)
                recall = len(common) / len(g_tokens)
                f1 = 2 * precision * recall / (precision + recall)
            if f1 > best_f1:
                best_f1 = f1
        return best_f1
    else:
        g_tokens = get_tokens(gold_clean)
        common = set(pred_tokens) & set(g_tokens)
        if not common:
            return 0.0
        precision = len(common) / len(pred_tokens)
        recall = len(common) / len(g_tokens)
        return 2 * precision * recall / (precision + recall)

def main():
    target_runs = [
        "outputs/20260518_1521_hotpotqa_cross-encoder",
        "outputs/20260518_1314_2wikimultihopqa_cross-encoder",
        "outputs/20260607_1444_musique_cross-encoder",
        "outputs/20260607_1348_musique_cross-encoder",
        "outputs/20260523_1317_musique_cross-encoder",
        "outputs/musique_final_test_musique",
        "outputs/musique"
    ]

    print("=" * 110)
    print("                     DETAILED RETRIEVAL & READER ERROR ANALYSIS FOR THESIS RUNS")
    print("=" * 110)
    print(f"{'Run Directory':<45} | {'Dataset':<15} | {'Total':<6} | {'Failed':<6} | {'Type A (0%)':<12} | {'Type B (0-100%)':<16} | {'Type D (100%)':<12}")
    print("-" * 110)

    for run_dir in target_runs:
        if not os.path.exists(run_dir):
            continue
        
        pred_file = os.path.join(run_dir, "predictions.json")
        if not os.path.exists(pred_file):
            continue
            
        dataset_name = get_dataset_name_from_run(run_dir)
        dataset_path = f"reproduce/dataset/{dataset_name}.json"
        
        if not os.path.exists(dataset_path):
            continue
            
        with open(pred_file, "r", encoding="utf-8") as f:
            predictions = json.load(f)
            
        with open(dataset_path, "r", encoding="utf-8") as f:
            dataset_samples = json.load(f)
            
        # Align prediction entries with dataset samples using question matching
        # Build index of dataset samples by normalized question
        ds_index = {}
        for s in dataset_samples:
            q_clean = clean_str(s.get("question", ""))
            ds_index[q_clean] = s
            
        total_samples = len(predictions)
        failed_count = 0
        type_a = 0  # 0% recall of gold docs
        type_b = 0  # 0 < recall < 100%
        type_d = 0  # 100% recall of gold docs
        
        fine_labeled_cases = []
        
        for idx, pred in enumerate(predictions):
            question = pred.get("question", "")
            gold_answers = pred.get("gold_answers", [])
            prediction = pred.get("answer", "")
            retrieved_docs = pred.get("retrieved_docs", [])
            
            # Check metrics
            em = 1.0 if is_exact_match(gold_answers, prediction) else 0.0
            f1 = compute_f1(gold_answers, prediction)
            
            if em == 1.0 or f1 >= 1.0:
                continue  # Success
                
            failed_count += 1
            
            # Find matching dataset sample
            q_clean = clean_str(question)
            sample = ds_index.get(q_clean)
            if not sample:
                # Fallback to index-based alignment if question matching fails
                if idx < len(dataset_samples):
                    sample = dataset_samples[idx]
                else:
                    continue
                    
            gold_paragraphs = get_gold_docs(sample, dataset_name)
            
            # Count retrieved gold paragraphs
            retrieved_gold_count = 0
            for gp in gold_paragraphs:
                gp_clean = clean_str(gp)
                matched = False
                for rd in retrieved_docs:
                    rd_clean = clean_str(rd)
                    if gp_clean in rd_clean or rd_clean in gp_clean:
                        matched = True
                        break
                if matched:
                    retrieved_gold_count += 1
            
            # Classify error type
            if len(gold_paragraphs) == 0:
                # Fallback to simple answer match if no gold paragraphs found
                answer_in_context = False
                for ga in gold_answers:
                    ga_clean = clean_str(ga)
                    for rd in retrieved_docs:
                        if ga_clean in clean_str(rd):
                            answer_in_context = True
                            break
                if answer_in_context:
                    error_type = "Type D"
                    type_d += 1
                else:
                    error_type = "Type A"
                    type_a += 1
            else:
                recall = retrieved_gold_count / len(gold_paragraphs)
                if recall >= 1.0:
                    error_type = "Type D"
                    type_d += 1
                elif recall > 0.0:
                    error_type = "Type B"
                    type_b += 1
                else:
                    error_type = "Type A"
                    type_a += 1
            
            fine_labeled_cases.append({
                "Question": question,
                "Gold Answers": str(gold_answers),
                "Prediction": prediction,
                "Gold Docs Count": len(gold_paragraphs),
                "Retrieved Gold Docs": retrieved_gold_count,
                "Fine Error Type": error_type,
                "EM": em,
                "F1": f1
            })
            
        # Write to run folder
        csv_out_path = os.path.join(run_dir, "failed_cases_fine_labeled.csv")
        with open(csv_out_path, "w", newline="", encoding="utf-8") as fcsv:
            writer = csv.DictWriter(fcsv, fieldnames=["Question", "Gold Answers", "Prediction", "Gold Docs Count", "Retrieved Gold Docs", "Fine Error Type", "EM", "F1"])
            writer.writeheader()
            writer.writerows(fine_labeled_cases)
            
        # Print results
        pct_a = f"({type_a/failed_count*100:.1f}%)" if failed_count else "(0.0%)"
        pct_b = f"({type_b/failed_count*100:.1f}%)" if failed_count else "(0.0%)"
        pct_d = f"({type_d/failed_count*100:.1f}%)" if failed_count else "(0.0%)"
        
        print(f"{run_dir:<45} | {dataset_name:<15} | {total_samples:<6} | {failed_count:<6} | {type_a:<4} {pct_a:<7} | {type_b:<4} {pct_b:<11} | {type_d:<4} {pct_d:<7}")

    print("=" * 110)
    print("Definitions:")
    print("  * Type A: Complete Retrieval Failure (0 gold documents retrieved)")
    print("  * Type B: Partial Retrieval / Graph Routing Failure (Some but not all gold documents retrieved)")
    print("  * Type D: Full Retrieval but Reader / QA Failure (All gold documents retrieved but LLM failed to answer)")
    print("=" * 110)

if __name__ == "__main__":
    main()
