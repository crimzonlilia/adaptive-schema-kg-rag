#!/usr/bin/env python3
"""
regenerate_failed_cases.py
--------------------------
Tái tạo failed_cases.csv và failed_cases.json từ predictions.json
có sẵn trong một (hoặc nhiều) thư mục output cũ.

Không cần chạy lại pipeline — chỉ đọc predictions.json, tính lại
EM/F1 theo cùng logic với HippoRAG, rồi xuất toàn bộ các câu thất bại.

Cách dùng:
    # Một thư mục
    python scripts/regenerate_failed_cases.py \
        --run_dir outputs/20260607_1348_musique_cross-encoder

    # Nhiều thư mục
    python scripts/regenerate_failed_cases.py \
        --run_dir outputs/20260511_1039_musique_cross-encoder \
                  outputs/20260523_1317_musique_cross-encoder

    # Toàn bộ thư mục outputs/ (tự quét)
    python scripts/regenerate_failed_cases.py --scan_all

    # Chỉ lấy câu F1 < ngưỡng (mặc định 1.0 = lấy hết câu không hoàn toàn đúng)
    python scripts/regenerate_failed_cases.py \
        --run_dir outputs/20260607_1348_musique_cross-encoder \
        --f1_threshold 0.5
"""

import argparse
import collections
import csv
import json
import os
import re
import string
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# EM / F1 helpers (giống logic của datasets MuSiQue / HotpotQA)
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    """Chuyển về chữ thường, bỏ dấu câu và mạo từ."""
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
# Xuất CSV
# ---------------------------------------------------------------------------

CSV_HEADERS = [
    "Query", "Error Type", "Notes",
    "Gold Answers", "Predicted Answer", "EM", "F1",
    "Retrieved Docs (top-5)", "Run Dir",
]


def _write_csv(cases: list[dict], out_path: Path) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADERS)
        for c in cases:
            docs_str = "\n\n".join(
                f"[{i+1}] {d}" for i, d in enumerate(c["retrieved_docs"][:5])
            )
            writer.writerow([
                c["question"],
                "",            # Error Type — để trống cho gán nhãn thủ công
                "",            # Notes
                "; ".join(c["gold_answers"]),
                c["answer"],
                c["em"],
                round(c["f1"], 4),
                docs_str,
                c["run_dir"],
            ])
    print(f"  [CSV]  -> {out_path}  ({len(cases)} rows)")


def _write_json(cases: list[dict], out_path: Path) -> None:
    payload = [
        {
            "query":          c["question"],
            "gold_answers":   c["gold_answers"],
            "predicted_answer": c["answer"],
            "em":             c["em"],
            "f1":             round(c["f1"], 4),
            "retrieved_docs": c["retrieved_docs"][:5],
            "run_dir":        c["run_dir"],
        }
        for c in cases
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"  [JSON] -> {out_path}  ({len(payload)} entries)")


# ---------------------------------------------------------------------------
# Xử lý một thư mục run
# ---------------------------------------------------------------------------

def process_run(run_dir: Path, f1_threshold: float, include_partial: bool) -> list[dict]:
    pred_file = run_dir / "predictions.json"
    if not pred_file.exists():
        print(f"  [WARN] predictions.json not found in {run_dir}, skipping.")
        return []

    with open(pred_file, encoding="utf-8") as f:
        predictions = json.load(f)

    failed = []
    total = len(predictions)
    for entry in predictions:
        question    = entry.get("question", "")
        answer      = entry.get("answer", "") or ""
        gold_answers = entry.get("gold_answers", [])

        em = compute_em(answer, gold_answers)
        f1 = compute_f1(answer, gold_answers)

        # Điều kiện lọc:
        #   - Mặc định: lấy những câu có EM = 0 hoặc F1 = 0 (thất bại hoàn toàn)
        #   - include_partial=True: lấy thêm câu F1 < f1_threshold
        is_failed = (em == 0.0) or (f1 == 0.0)
        is_partial = include_partial and (f1 < f1_threshold)

        if is_failed or is_partial:
            failed.append({
                "question":      question,
                "answer":        answer,
                "gold_answers":  gold_answers,
                "em":            em,
                "f1":            f1,
                "retrieved_docs": entry.get("retrieved_docs", []),
                "run_dir":       str(run_dir),
            })

    print(f"  -> {run_dir.name}: {total} samples, {len(failed)} failures")
    return failed


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Tái tạo failed_cases.csv/.json từ predictions.json cũ."
    )
    parser.add_argument(
        "--run_dir", nargs="+", type=Path, default=[],
        help="Một hoặc nhiều thư mục output chứa predictions.json.",
    )
    parser.add_argument(
        "--scan_all", action="store_true",
        help="Tự quét toàn bộ thư mục con trong outputs/ có chứa predictions.json.",
    )
    parser.add_argument(
        "--outputs_root", type=Path, default=Path("outputs"),
        help="Thư mục gốc để quét khi dùng --scan_all (mặc định: outputs/).",
    )
    parser.add_argument(
        "--f1_threshold", type=float, default=1.0,
        help=(
            "Ngưỡng F1: các câu có F1 < ngưỡng này sẽ được lấy thêm "
            "(nếu --include_partial). Mặc định 1.0 = không lấy thêm câu bộ phận đúng."
        ),
    )
    parser.add_argument(
        "--include_partial", action="store_true",
        help="Lấy thêm các câu có F1 < f1_threshold (không chỉ câu hoàn toàn sai).",
    )
    parser.add_argument(
        "--out_prefix", type=str, default="failed_cases",
        help="Tiền tố tên file output (mặc định: failed_cases).",
    )
    args = parser.parse_args()

    # Thu thập danh sách thư mục cần xử lý
    run_dirs: list[Path] = list(args.run_dir)
    if args.scan_all:
        if not args.outputs_root.is_dir():
            print(f"Output directory {args.outputs_root} not found. Stopping.", file=sys.stderr)
            sys.exit(1)
        for sub in sorted(args.outputs_root.iterdir()):
            if sub.is_dir() and (sub / "predictions.json").exists():
                if sub not in run_dirs:
                    run_dirs.append(sub)

    if not run_dirs:
        print(
            "Không có thư mục nào để xử lý.\n"
            "Dùng --run_dir <thư mục> hoặc --scan_all.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Xử lý từng thư mục
    all_failed: list[dict] = []
    per_run_results: dict[Path, list[dict]] = {}

    for rd in run_dirs:
        print(f"\nProcessing: {rd}")
        cases = process_run(rd, args.f1_threshold, args.include_partial)
        per_run_results[rd] = cases
        all_failed.extend(cases)

        # Xuất file ngay trong từng thư mục run
        if cases:
            _write_csv(cases, rd / f"{args.out_prefix}.csv")
            _write_json(cases, rd / f"{args.out_prefix}.json")

    # Nếu có nhiều hơn 1 thư mục → xuất thêm file gộp vào outputs_root
    if len(run_dirs) > 1 and all_failed:
        root = args.outputs_root if args.outputs_root.is_dir() else run_dirs[0].parent
        merged_csv  = root / f"{args.out_prefix}_merged.csv"
        merged_json = root / f"{args.out_prefix}_merged.json"
        print(f"\nWriting merged file ({len(all_failed)} cases):")
        _write_csv(all_failed,  merged_csv)
        _write_json(all_failed, merged_json)

    # Tóm tắt
    print("\n" + "=" * 60)
    print(f"SUMMARY: {len(all_failed)} failed cases from {len(run_dirs)} runs")
    for rd, cases in per_run_results.items():
        metrics_file = rd / "metrics.json"
        em_f1 = ""
        if metrics_file.exists():
            try:
                m = json.loads(metrics_file.read_text(encoding="utf-8"))
                qa = m.get("qa_metrics", {})
                em_f1 = f"  EM={qa.get('ExactMatch','?'):.1%}  F1={qa.get('F1','?'):.1%}"
            except Exception:
                pass
        print(f"  {rd.name:<50} {len(cases):>4} failures{em_f1}")
    print("=" * 60)


if __name__ == "__main__":
    main()
