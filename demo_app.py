"""
demo_app.py — Interactive Web Demo for HippoRAG Thesis Defense

Usage:
    pip install gradio
    python demo_app.py
"""

import json, os, re, string, sys
from collections import Counter

# Ensure python can import from src directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

try:
    import gradio as gr
except ImportError:
    print("Gradio not installed. Run: pip install gradio")
    exit(1)

# ============================================================
# Data Loading
# ============================================================
def load_json(path):
    if not os.path.exists(path):
        print(f"  [WARN] Not found: {path}")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

print("Loading data...")
proposed_preds = load_json("outputs/20260527_1422_musique_cross-encoder/predictions.json") or []
base_preds = load_json("outputs/20260530_1405_musique_cross-encoder/predictions.json") or []
dataset = load_json("reproduce/dataset/musique.json") or []
case_studies_qa = load_json("scratch/case_study_comparison_qa.json") or []
case_studies_recall = load_json("scratch/case_study_comparison_recall.json") or []

proposed_by_q = {p["question"]: p for p in proposed_preds}
base_by_q = {p["question"]: p for p in base_preds}
dataset_by_q = {item["question"]: item for item in dataset}

# Build example list (recall-based first, then QA-based)
example_questions = []
for cs in case_studies_recall:
    example_questions.append(cs["question"])
for cs in case_studies_qa[:12]:
    if cs["question"] not in example_questions:
        example_questions.append(cs["question"])
print(f"Loaded {len(proposed_preds)} proposed, {len(base_preds)} base, {len(example_questions)} examples")

# ============================================================
# Evaluation Helpers
# ============================================================
def normalize_answer(s):
    if not s: return ""
    s = re.sub(r'\b(a|an|the)\b', ' ', s.lower())
    return ' '.join(''.join(c for c in s if c not in set(string.punctuation)).split())

def compute_f1(pred, gold):
    pt, gt = normalize_answer(pred).split(), normalize_answer(gold).split()
    common = Counter(pt) & Counter(gt)
    ns = sum(common.values())
    if ns == 0: return 0.0
    p, r = ns / len(pt), ns / len(gt)
    return (2 * p * r) / (p + r)

def best_f1(pred, golds):
    return max([compute_f1(pred, g) for g in golds], default=0.0)

def best_em(pred, golds):
    return max([1.0 if normalize_answer(pred) == normalize_answer(g) else 0.0 for g in golds], default=0.0)

# ============================================================
# Core Processing
# ============================================================
def format_docs_html(docs, gold_titles):
    if not docs:
        return "<p style='color:#94a3b8;'>No documents available.</p>"
    html = ""
    for i, doc in enumerate(docs[:5]):
        parts = doc.split("\n", 1)
        title = parts[0].strip()
        body = (parts[1].strip()[:250] + "...") if len(parts) > 1 else ""
        is_gold = title in gold_titles
        border = "#4ade80" if is_gold else "#334155"
        badge = ' <span style="background:#065f46;color:#6ee7b7;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:600;">GOLD</span>' if is_gold else ''
        html += f"""<div style="background:#1e293b;border-radius:8px;padding:12px 16px;margin-bottom:8px;border-left:3px solid {border};">
            <div style="display:flex;align-items:center;margin-bottom:4px;">
                <span style="color:#64748b;font-size:12px;margin-right:8px;">#{i+1}</span>
                <span style="color:#e2e8f0;font-weight:600;font-size:14px;">{title}</span>{badge}
            </div>
            <p style="color:#94a3b8;font-size:12px;margin:0;line-height:1.5;">{body}</p>
        </div>"""
    return html

def process_query(question):
    if not question or not question.strip():
        empty = "<p style='color:#94a3b8;'>Vui lòng nhập hoặc chọn một câu hỏi.</p>"
        return empty, "", "", ""

    pred_p = proposed_by_q.get(question)
    pred_b = base_by_q.get(question)
    item = dataset_by_q.get(question)

    if not pred_p and not pred_b:
        err = "<p style='color:#f87171;'>Lỗi: Câu hỏi không có trong tập predictions.</p>"
        return err, "", "", ""

    # Gold answers & titles
    gold_answers = []
    if pred_p and pred_p.get("gold_answers"):
        gold_answers = pred_p["gold_answers"]
    elif item:
        gold_answers = list(set(item.get("answer_aliases", []) + [item.get("answer", "")]))
        gold_answers = [g for g in gold_answers if g]

    gold_titles = set()
    if item:
        gold_titles = {p["title"] for p in item.get("paragraphs", []) if p.get("is_supporting", False)}

    # Scores
    ans_p = pred_p.get("answer", "N/A") if pred_p else "N/A"
    ans_b = pred_b.get("answer", "N/A") if pred_b else "N/A"
    f1_p, em_p = best_f1(ans_p, gold_answers), best_em(ans_p, gold_answers)
    f1_b, em_b = best_f1(ans_b, gold_answers), best_em(ans_b, gold_answers)

    gold_str = " | ".join(gold_answers) if gold_answers else "N/A"
    pc = "#4ade80" if f1_p >= 0.8 else ("#fbbf24" if f1_p >= 0.4 else "#f87171")
    bc = "#4ade80" if f1_b >= 0.8 else ("#fbbf24" if f1_b >= 0.4 else "#f87171")

    answer_html = f"""<div style="font-family:'Inter',sans-serif;">
        <div style="background:linear-gradient(135deg,#1e293b,#334155);border-radius:12px;padding:20px;margin-bottom:16px;border:1px solid #475569;">
            <h3 style="color:#94a3b8;margin:0 0 8px;font-size:14px;">GOLD ANSWER</h3>
            <p style="color:#f1f5f9;font-size:18px;font-weight:600;margin:0;">{gold_str}</p>
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;">
            <div style="background:linear-gradient(135deg,#022c22,#064e3b);border-radius:12px;padding:20px;border:1px solid #065f46;">
                <h3 style="color:#6ee7b7;margin:0 0 8px;font-size:14px;">PROPOSED (GLiNER2 + Graph-Path)</h3>
                <p style="color:#f1f5f9;font-size:18px;font-weight:600;margin:0 0 12px;">{ans_p}</p>
                <div style="display:flex;gap:12px;">
                    <span style="background:{pc}22;color:{pc};padding:4px 12px;border-radius:20px;font-size:13px;font-weight:600;">F1: {f1_p*100:.1f}%</span>
                    <span style="background:{pc}22;color:{pc};padding:4px 12px;border-radius:20px;font-size:13px;font-weight:600;">EM: {em_p:.0f}</span>
                </div>
            </div>
            <div style="background:linear-gradient(135deg,#2a1215,#451a1f);border-radius:12px;padding:20px;border:1px solid #7f1d1d;">
                <h3 style="color:#fca5a5;margin:0 0 8px;font-size:14px;">BASE (Standard HippoRAG)</h3>
                <p style="color:#f1f5f9;font-size:18px;font-weight:600;margin:0 0 12px;">{ans_b}</p>
                <div style="display:flex;gap:12px;">
                    <span style="background:{bc}22;color:{bc};padding:4px 12px;border-radius:20px;font-size:13px;font-weight:600;">F1: {f1_b*100:.1f}%</span>
                    <span style="background:{bc}22;color:{bc};padding:4px 12px;border-radius:20px;font-size:13px;font-weight:600;">EM: {em_b:.0f}</span>
                </div>
            </div>
        </div>
    </div>"""

    # Retrieved docs
    docs_p = pred_p.get("retrieved_docs", [])[:5] if pred_p else []
    docs_b = pred_b.get("retrieved_docs", [])[:5] if pred_b else []
    proposed_html = format_docs_html(docs_p, gold_titles)
    base_html = format_docs_html(docs_b, gold_titles)

    # Explanation
    explanation = ""
    if f1_p > f1_b:
        explanation = f"""<div style="background:linear-gradient(135deg,#1e1b4b,#312e81);border-radius:12px;padding:20px;border:1px solid #4338ca;margin-top:16px;">
            <h3 style="color:#a5b4fc;margin:0 0 12px;font-size:14px;">PHÂN TÍCH ĐƯỜNG ĐI TRÊN ĐỒ THỊ</h3>
            <p style="color:#e2e8f0;font-size:14px;line-height:1.6;margin:0;">
                Graph-Path Selector duyệt đồ thị tri thức bằng BFS để tìm đường đi bắc cầu giữa các thực thể hạt giống.
                Nhờ đó, các tài liệu chứa đáp án (được gán nhãn GOLD) được giữ lại trong ngữ cảnh,
                trong khi Base bị loãng năng lượng PPR và mất tài liệu quan trọng.
                <br><br>
                <strong>Kết quả:</strong> Proposed đạt F1={f1_p*100:.1f}% vs Base F1={f1_b*100:.1f}% (chênh lệch +{(f1_p-f1_b)*100:.1f}%)
            </p>
        </div>"""

    return answer_html, proposed_html, base_html, explanation


# ============================================================
# Live OpenIE Extraction
# ============================================================
DEFAULT_ENTITIES = {
    "person": "A person's name",
    "organization": "A company, institution, or group",
    "location": "A geographic place or structure",
    "award": "An award, trophy, or title",
    "date": "A specific year, date, or period"
}

DEFAULT_RELATIONS = {
    "lived_in": "A person lived or resides in a location",
    "educated_at": "A person studied at an organization",
    "member_of": "A person or entity belongs to an organization",
    "won": "A person or organization won an award or title",
    "served_as": "A person worked as a specific role or job",
    "born_in": "A person was born in a location",
    "parent_of": "A person is the parent of another person"
}

extractor_instance = None

def extract_live(passage, entities_str, relations_str):
    global extractor_instance
    if not passage or not passage.strip():
        return "<p style='color:#94a3b8;'>Vui lòng nhập văn bản cần trích xuất.</p>"
    
    try:
        ent_labels = {}
        for x in entities_str.split(","):
            x = x.strip().lower()
            if x:
                ent_labels[x] = f"A {x}"
        if not ent_labels:
            ent_labels = DEFAULT_ENTITIES
            
        rel_labels = {}
        for x in relations_str.split(","):
            x = x.strip().lower()
            if x:
                rel_labels[x] = f"A relation of {x}"
        if not rel_labels:
            rel_labels = DEFAULT_RELATIONS
            
        if extractor_instance is None:
            from gliner_pipeline.extractor import GLiNER2Extractor
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            extractor_instance = GLiNER2Extractor(model_name="fastino/gliner2-base-v1", device=device, quantize=False)
            
        res = extractor_instance.extract_single(passage, ent_labels, rel_labels)
        
        entities = res.get("extracted_entities", [])
        triples = res.get("extracted_triples", [])
        
        ent_html = "".join([f"<span style='background:#1e1b4b;color:#a5b4fc;border:1px solid #4338ca;padding:4px 10px;border-radius:15px;font-size:12px;font-weight:600;margin-right:6px;display:inline-block;margin-bottom:6px;'>{e}</span>" for e in entities])
        if not ent_html:
            ent_html = "<span style='color:#94a3b8;'>Không tìm thấy thực thể nào.</span>"
            
        triple_html = ""
        for t in triples:
            triple_html += f"""<div style="background:#1e293b;border-radius:8px;padding:8px 12px;margin-bottom:6px;border-left:3px solid #3b82f6;display:flex;align-items:center;font-size:13px;gap:8px;">
                <span style="color:#e2e8f0;font-weight:600;">{t[0]}</span>
                <span style="color:#60a5fa;font-family:monospace;background:#1d4ed833;padding:2px 8px;border-radius:12px;font-size:11px;">{t[1]}</span>
                <span style="color:#e2e8f0;font-weight:600;">{t[2]}</span>
            </div>"""
        if not triple_html:
            triple_html = "<span style='color:#94a3b8;'>Không tìm thấy quan hệ nào.</span>"
            
        html = f"""<div style="font-family:'Inter',sans-serif;margin-top:16px;">
            <div style="margin-bottom:16px;">
                <h4 style="color:#94a3b8;margin:0 0 8px;font-size:13px;">THỰC THỂ ĐÃ TRÍCH XUẤT ({len(entities)})</h4>
                <div style="display:flex;flex-wrap:wrap;">{ent_html}</div>
            </div>
            <div>
                <h4 style="color:#94a3b8;margin:0 0 8px;font-size:13px;">QUAN HỆ ĐÃ TRÍCH XUẤT ({len(triples)})</h4>
                <div>{triple_html}</div>
            </div>
        </div>"""
        return html
    except Exception as e:
        return f"<p style='color:#f87171;'>Lỗi trích xuất: {str(e)}</p>"


# ============================================================
# OpenIE Stats Tab
# ============================================================
def get_openie_stats_html():
    return """<div style="font-family:'Inter',sans-serif;padding:20px;">
        <h2 style="color:#e2e8f0;margin-bottom:20px;">So sánh chất lượng trích xuất OpenIE</h2>
        <table style="width:100%;border-collapse:collapse;background:#1e293b;border-radius:12px;overflow:hidden;">
            <thead>
                <tr style="background:#334155;">
                    <th style="padding:12px 16px;text-align:left;color:#94a3b8;font-size:13px;">Metric</th>
                    <th style="padding:12px 16px;text-align:center;color:#f87171;font-size:13px;">GPT-4o-mini (Free-form)</th>
                    <th style="padding:12px 16px;text-align:center;color:#4ade80;font-size:13px;">GLiNER2 (Schema-Guided)</th>
                </tr>
            </thead>
            <tbody>
                <tr style="border-top:1px solid #334155;">
                    <td style="padding:10px 16px;color:#e2e8f0;">Documents</td>
                    <td style="padding:10px 16px;color:#94a3b8;text-align:center;">11,656</td>
                    <td style="padding:10px 16px;color:#94a3b8;text-align:center;">11,656</td>
                </tr>
                <tr style="border-top:1px solid #334155;">
                    <td style="padding:10px 16px;color:#e2e8f0;">Total Triples</td>
                    <td style="padding:10px 16px;color:#94a3b8;text-align:center;">127,640</td>
                    <td style="padding:10px 16px;color:#94a3b8;text-align:center;">83,680</td>
                </tr>
                <tr style="border-top:1px solid #334155;background:#1a2332;">
                    <td style="padding:10px 16px;color:#fbbf24;font-weight:600;">Unique Relation Types</td>
                    <td style="padding:10px 16px;color:#f87171;text-align:center;font-weight:700;font-size:18px;">30,210</td>
                    <td style="padding:10px 16px;color:#4ade80;text-align:center;font-weight:700;font-size:18px;">176</td>
                </tr>
                <tr style="border-top:1px solid #334155;">
                    <td style="padding:10px 16px;color:#e2e8f0;">Avg Entity Words</td>
                    <td style="padding:10px 16px;color:#94a3b8;text-align:center;">2.00</td>
                    <td style="padding:10px 16px;color:#94a3b8;text-align:center;">1.90</td>
                </tr>
                <tr style="border-top:1px solid #334155;">
                    <td style="padding:10px 16px;color:#e2e8f0;">Cost</td>
                    <td style="padding:10px 16px;color:#f87171;text-align:center;">~$20 USD</td>
                    <td style="padding:10px 16px;color:#4ade80;text-align:center;font-weight:600;">$0 (Local)</td>
                </tr>
                <tr style="border-top:1px solid #334155;">
                    <td style="padding:10px 16px;color:#e2e8f0;">Time</td>
                    <td style="padding:10px 16px;color:#f87171;text-align:center;">~3-4 hours</td>
                    <td style="padding:10px 16px;color:#4ade80;text-align:center;font-weight:600;">~50 min</td>
                </tr>
            </tbody>
        </table>
        <div style="margin-top:24px;background:#1e293b;border-radius:12px;padding:20px;border:1px solid #334155;">
            <h3 style="color:#fbbf24;margin:0 0 12px;">Ý nghĩa: Giảm 99.4% Vocabulary Fragmentation</h3>
            <p style="color:#94a3b8;line-height:1.6;margin:0;">
                GPT-4o-mini sinh <strong>30,210</strong> nhãn quan hệ rời rạc (enrolled in, started at, trained at, befriended, went on a...), 
                gây phân mảnh đồ thị. GLiNER2 chuẩn hóa về <strong>176</strong> nhãn ngữ nghĩa thống nhất 
                (educated_at, member_of, served_as...), giúp PPR lan truyền hiệu quả hơn.
            </p>
        </div>
    </div>"""


# ============================================================
# Gradio UI
# ============================================================
custom_css = """
.gradio-container { max-width: 1200px !important; }
"""

with gr.Blocks(
    title="HippoRAG + GLiNER2 Demo",
    theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate"),
    css=custom_css,
) as demo:

    gr.HTML("""<div style="text-align:center;padding:20px 0;">
        <h1 style="background:linear-gradient(135deg,#667eea,#764ba2);-webkit-background-clip:text;-webkit-text-fill-color:transparent;font-size:2.2rem;font-weight:700;margin:0;">
            HippoRAG + GLiNER2 Pipeline Demo
        </h1>
        <p style="color:#94a3b8;font-size:1rem;margin-top:8px;">
            Multi-hop QA with Graph-Path Guided Context Selection — MuSiQue Dataset
        </p>
        <div style="display:flex;justify-content:center;gap:12px;margin-top:16px;">
            <span style="background:#1e293b;border:1px solid #334155;padding:6px 16px;border-radius:20px;color:#94a3b8;font-size:13px;">1000 queries</span>
            <span style="background:#1e293b;border:1px solid #334155;padding:6px 16px;border-radius:20px;color:#94a3b8;font-size:13px;">GLiNER2 205M params</span>
            <span style="background:#1e293b;border:1px solid #334155;padding:6px 16px;border-radius:20px;color:#94a3b8;font-size:13px;">Local Execution ($0 cost)</span>
        </div>
    </div>""")

    with gr.Tabs():
        with gr.TabItem("QA Demo"):
            example_dropdown = gr.Dropdown(
                choices=[""] + example_questions,
                label="Chọn Case Study (Proposed > Base)",
                value="",
                interactive=True,
            )
            with gr.Row():
                with gr.Column(scale=4):
                    question_input = gr.Textbox(
                        label="Nhập câu hỏi Multi-hop",
                        placeholder="Nhập câu hỏi từ tập MuSiQue...",
                        lines=2,
                    )
                with gr.Column(scale=1):
                    submit_btn = gr.Button("Tìm kiếm", variant="primary", size="lg")

            def on_dropdown_change(selected):
                return selected if selected else ""

            example_dropdown.change(
                fn=on_dropdown_change,
                inputs=example_dropdown,
                outputs=question_input,
            )

            answer_output = gr.HTML(label="So sánh câu trả lời")

            with gr.Row():
                with gr.Column():
                    gr.HTML("<h3 style='color:#6ee7b7;margin-bottom:8px;'>Proposed — Top 5 Documents</h3>")
                    proposed_docs = gr.HTML()
                with gr.Column():
                    gr.HTML("<h3 style='color:#fca5a5;margin-bottom:8px;'>Base — Top 5 Documents</h3>")
                    base_docs = gr.HTML()

            explanation_output = gr.HTML()

            submit_btn.click(
                fn=process_query,
                inputs=question_input,
                outputs=[answer_output, proposed_docs, base_docs, explanation_output],
            )
            question_input.submit(
                fn=process_query,
                inputs=question_input,
                outputs=[answer_output, proposed_docs, base_docs, explanation_output],
            )

        with gr.TabItem("Live OpenIE Extraction"):
            gr.HTML("<div style='padding:10px 0;'><h2 style='color:#e2e8f0;margin:0;'>Trích xuất tri thức thời gian thực với GLiNER2</h2><p style='color:#94a3b8;margin-top:4px;'>Nhập văn bản bất kỳ và định nghĩa nhãn để trích xuất thực thể & quan hệ live ($0 API cost).</p></div>")
            with gr.Row():
                with gr.Column(scale=3):
                    passage_input = gr.Textbox(
                        label="Văn bản đầu vào (Passage)",
                        placeholder="Ví dụ: Terry Venables is an English football manager who managed FC Barcelona and won Copa del Rey.",
                        lines=5
                    )
                with gr.Column(scale=2):
                    entities_input = gr.Textbox(
                        label="Entity Labels (phân cách bằng dấu phẩy, để trống dùng mặc định)",
                        placeholder="person, organization, location, award, date",
                        value=""
                    )
                    relations_input = gr.Textbox(
                        label="Relation Labels (phân cách bằng dấu phẩy, để trống dùng mặc định)",
                        placeholder="lived_in, educated_at, member_of, won, served_as, born_in, parent_of",
                        value=""
                    )
                    extract_btn = gr.Button("Trích xuất Triples (GLiNER2)", variant="primary")
            
            extraction_output = gr.HTML()
            
            extract_btn.click(
                fn=extract_live,
                inputs=[passage_input, entities_input, relations_input],
                outputs=extraction_output
            )

        with gr.TabItem("OpenIE Comparison"):
            gr.HTML(get_openie_stats_html())

        with gr.TabItem("About"):
            gr.HTML("""<div style="padding:20px;color:#e2e8f0;line-height:1.8;">
                <h2 style="color:#a5b4fc;">Đồ án: Cải tiến HippoRAG với GLiNER2 và Graph-Path Selector</h2>
                <h3 style="color:#fbbf24;margin-top:20px;">Đóng góp chính:</h3>
                <ol style="color:#94a3b8;">
                    <li><strong style="color:#e2e8f0;">GLiNER2 + Adaptive Schema Expansion:</strong> Thay thế GPT-4o-mini bằng mô hình local 205M params, giảm 99.4% phân mảnh quan hệ.</li>
                    <li><strong style="color:#e2e8f0;">Graph-Path BFS Selector:</strong> Thuật toán duyệt đồ thị tìm đường đi bắc cầu giữa các thực thể, cải thiện +3.68% F1.</li>
                    <li><strong style="color:#e2e8f0;">Post-hoc Triple Injection:</strong> Đồng bộ đồ thị trong 18 giây thay vì 50 phút.</li>
                </ol>
                <h3 style="color:#fbbf24;margin-top:20px;">Kết quả trên MuSiQue (1000 mẫu):</h3>
                <table style="border-collapse:collapse;margin-top:8px;">
                    <tr style="border-bottom:1px solid #334155;">
                        <th style="padding:8px 16px;text-align:left;color:#94a3b8;">Model</th>
                        <th style="padding:8px 16px;color:#94a3b8;">F1</th>
                        <th style="padding:8px 16px;color:#94a3b8;">EM</th>
                    </tr>
                    <tr style="border-bottom:1px solid #334155;">
                        <td style="padding:8px 16px;color:#4ade80;font-weight:600;">Proposed (GLiNER2 + Graph-Path)</td>
                        <td style="padding:8px 16px;color:#4ade80;font-weight:700;">45.77%</td>
                        <td style="padding:8px 16px;color:#4ade80;font-weight:700;">32.20%</td>
                    </tr>
                    <tr style="border-bottom:1px solid #334155;">
                        <td style="padding:8px 16px;color:#f87171;">Base (GPT-4o-mini OpenIE)</td>
                        <td style="padding:8px 16px;color:#f87171;">42.09%</td>
                        <td style="padding:8px 16px;color:#f87171;">29.00%</td>
                    </tr>
                </table>
            </div>""")

if __name__ == "__main__":
    print("\n🚀 Starting demo server...")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
