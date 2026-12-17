#!/usr/bin/env python3
"""
analyze_errors_auto.py
----------------------
Tự động phân tích các lượt chạy (runs) và phân loại lỗi sơ bộ (Type D vs Type A/B/C).
Đồng thời đọc config.json của từng lượt chạy để báo cáo tham số chi tiết.

Cách hoạt động:
1. Quét toàn bộ thư mục outputs/ tìm predictions.json và config.json.
2. Với mỗi run:
   - Đọc config.json để biết các tham số cấu hình (selector, reranker, hops, context filtering...).
   - Tính toán QA F1/EM cho từng câu hỏi.
   - Phân loại tự động:
     * Type D (Reader / QA Failure): Gold answer xuất hiện trong top-5 retrieved_docs nhưng LLM trả lời sai (F1 < 1.0 hoặc EM = 0).
     * Type A/B/C (Retrieval Failure): Gold answer KHÔNG xuất hiện trong bất cứ retrieved_docs nào.
3. Xuất báo cáo tổng hợp ra bảng terminal và lưu file báo cáo tổng quan.
"""

import argparse
import collections
import json
import string
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Helper functions for normalization and containment check
# ---------------------------------------------------------------------------

def _clean_text(text: str) -> str:
    """Chuyển về chữ thường, loại bỏ khoảng trắng dư thừa và dấu câu."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())

def is_answer_in_docs(gold_answers: list[str], retrieved_docs: list[str]) -> bool:
    """Kiểm tra xem câu trả lời vàng có nằm trong tài liệu truy xuất hay không."""
    cleaned_docs = [_clean_text(doc) for doc in retrieved_docs]
    for gold in gold_answers:
        cleaned_gold = _clean_text(gold)
        if not cleaned_gold:
            continue
        # Check containment
        for doc in cleaned_docs:
            if cleaned_gold in doc:
                return True
    return False

def _normalize(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    stop = {"a", "an", "the"}
    tokens = [t for t in tokens if t not in stop]
    return " ".join(tokens)

def _token_counter(text: str) -> collections.Counter:
    return collections.Counter(_normalize(text).split())

def compute_f1(prediction: str, gold_answers: list[str]) -> float:
    pred_tokens = _token_counter(prediction)
    best = 0.0
    for gold in gold_answers:
        gold_tokens = _token_counter(gold)
        common = sum((pred_tokens & gold_tokens).values())
        if common == 0:
            continue
        precision = common / sum(pred_tokens.values())
        recall = common / sum(gold_tokens.values())
        f1 = 2 * precision * recall / (precision + recall)
        best = max(best, f1)
    return best

def compute_em(prediction: str, gold_answers: list[str]) -> float:
    norm_pred = _normalize(prediction)
    for gold in gold_answers:
        if norm_pred == _normalize(gold):
            return 1.0
    return 0.0

# ---------------------------------------------------------------------------
# Main Scan & Analysis
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Tự động phân nhóm lỗi RAG Rerank.")
    parser.add_argument("--outputs_root", type=Path, default=Path("outputs"), help="Thư mục outputs/")
    parser.add_argument("--min_samples", type=int, default=10, help="Chỉ phân tích các run có số lượng sample tối thiểu này (mặc định: 10 để bỏ qua sample nhỏ).")
    args = parser.parse_args()

    if not args.outputs_root.is_dir():
        print(f"[ERROR] Directory {args.outputs_root} not found.", file=sys.stderr)
        sys.exit(1)

    print("==========================================================================================")
    print("                      AUTO ERROR CLASSIFICATION FOR THESIS RUNS                           ")
    print("==========================================================================================")

    run_reports = []

    for run_dir in sorted(args.outputs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        
        pred_file = run_dir / "predictions.json"
        config_file = run_dir / "config.json"
        
        if not pred_file.exists():
            continue
            
        # Đọc dữ liệu predictions
        try:
            with open(pred_file, encoding="utf-8") as f:
                predictions = json.load(f)
        except Exception as e:
            print(f"[WARN] Error reading predictions in {run_dir.name}: {e}")
            continue
            
        total_samples = len(predictions)
        if total_samples < args.min_samples:
            # Bỏ qua các lượt test mẫu nhỏ
            continue

        # Đọc cấu hình run
        config_info = {
            "selector": "unknown",
            "cross_encoder": False,
            "context_filtering": False,
            "max_hops": "-",
            "dataset": "-"
        }
        
        if config_file.exists():
            try:
                with open(config_file, encoding="utf-8") as f:
                    cfg = json.load(f)
                
                # Check cli_args or runtime_config
                cli = cfg.get("cli_args", {})
                runtime = cfg.get("runtime_config", {})
                
                config_info["dataset"] = cli.get("dataset") or runtime.get("dataset") or "-"
                config_info["selector"] = cli.get("selector_type") or runtime.get("selector_type") or "unknown"
                config_info["cross_encoder"] = cli.get("use_cross_encoder") or runtime.get("use_cross_encoder") or False
                config_info["context_filtering"] = cli.get("use_context_filtering") or runtime.get("use_context_filtering") or False
                config_info["max_hops"] = cli.get("max_hops") or runtime.get("max_hops") or "-"
            except Exception:
                pass

        # Thực hiện phân loại lỗi
        total_failed = 0
        type_d_count = 0  # Gold answer inside context but prediction incorrect
        type_abc_count = 0 # Gold answer NOT in context (retrieval error)

        for entry in predictions:
            answer = entry.get("answer", "") or ""
            gold_answers = entry.get("gold_answers", [])
            retrieved_docs = entry.get("retrieved_docs", [])

            em = compute_em(answer, gold_answers)
            f1 = compute_f1(answer, gold_answers)

            # Lỗi được tính khi EM = 0 hoặc F1 = 0 (hoặc F1 < 1.0)
            if em == 0.0 or f1 < 1.0:
                total_failed += 1
                if is_answer_in_docs(gold_answers, retrieved_docs):
                    type_d_count += 1
                else:
                    type_abc_count += 1

        run_reports.append({
            "name": run_dir.name,
            "dataset": config_info["dataset"],
            "config": f"{config_info['selector']} | CE={config_info['cross_encoder']} | Filter={config_info['context_filtering']} | Hops={config_info['max_hops']}",
            "total": total_samples,
            "failed": total_failed,
            "type_d": type_d_count,
            "type_abc": type_abc_count
        })

    # In kết quả dạng bảng
    template_header = "{:<40} | {:<8} | {:<45} | {:>5} | {:>6} | {:>7} | {:>7}"
    template_row    = "{:<40} | {:<8} | {:<45} | {:>5} | {:>6} | {:>7} ({}%) | {:>7} ({}%)"
    
    print(template_header.format(
        "Run Directory", "Dataset", "Configuration Parameter Details", "Total", "Failed", "Type D", "Type ABC"
    ))
    print("-" * 140)

    for r in run_reports:
        d_pct = round((r["type_d"] / r["failed"] * 100), 1) if r["failed"] > 0 else 0.0
        abc_pct = round((r["type_abc"] / r["failed"] * 100), 1) if r["failed"] > 0 else 0.0
        
        print(template_row.format(
            r["name"][:40],
            str(r["dataset"]),
            r["config"][:45],
            r["total"],
            r["failed"],
            r["type_d"],
            d_pct,
            r["type_abc"],
            abc_pct
        ))
    
    print("-" * 140)
    print("\n* Type D = Reader / QA Failure (Gold answer is in context but LLM failed).")
    print("* Type ABC = Retrieval Failure (Gold answer is NOT in context).")
    print("==========================================================================================")


if __name__ == "__main__":
    main()
