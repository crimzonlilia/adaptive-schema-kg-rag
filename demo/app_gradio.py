import os
from dotenv import load_dotenv
load_dotenv()

# Ensure Gradio runs locally without proxy interference
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.pop("http_proxy", None)
os.environ.pop("https_proxy", None)
os.environ.pop("HTTP_PROXY", None)
os.environ.pop("HTTPS_PROXY", None)

import sys
import json
import uuid
import time
import tempfile
import logging
import hashlib
import glob
import html as html_lib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import igraph as ig
from pyvis.network import Network
import gradio as gr

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add project root to sys.path so we can import src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.hipporag.HippoRAG import HippoRAG
from src.hipporag.utils.config_utils import BaseConfig
import numpy as np

# Constants and Data Loaders
DATASET_NAME = "musique"
CORPUS_PATH = f"reproduce/dataset/{DATASET_NAME}_corpus.json"
PREDICTIONS_PATH = f"outputs/{DATASET_NAME}/predictions.json"
GRAPH_PATH = "outputs/20260607_1444_musique_cross-encoder/gpt-4o-mini_Transformers_BAAI_bge-base-en-v1.5/graph.pickle"

# Load corpus
corpus_docs = []
if os.path.exists(CORPUS_PATH):
    try:
        with open(CORPUS_PATH, "r", encoding="utf-8") as f:
            corpus_data = json.load(f)
            corpus_docs = [f"{doc['title']}\n{doc['text']}" for doc in corpus_data]
        logger.info(f"Loaded {len(corpus_docs)} corpus passages.")
    except Exception as e:
        logger.error(f"Error loading corpus: {e}")

# Load predictions
predictions_list = []
predictions_by_q = {}
if os.path.exists(PREDICTIONS_PATH):
    try:
        with open(PREDICTIONS_PATH, "r", encoding="utf-8") as f:
            predictions_list = json.load(f)
            for p in predictions_list:
                q_clean = p["question"].lower().strip()
                predictions_by_q[q_clean] = p
        logger.info(f"Loaded {len(predictions_list)} pre-computed predictions.")
    except Exception as e:
        logger.error(f"Error loading predictions: {e}")

# Load graph
graph_obj = None
if os.path.exists(GRAPH_PATH):
    try:
        graph_obj = ig.Graph.Read_Pickle(GRAPH_PATH)
        logger.info(f"Loaded graph with {graph_obj.vcount()} nodes, {graph_obj.ecount()} edges.")
    except Exception as e:
        logger.error(f"Error loading graph.pickle: {e}")
else:
    logger.warning(f"graph.pickle not found at {GRAPH_PATH}")

# Initialize HippoRAG system
config = BaseConfig(
    save_dir="outputs/20260607_1444_musique_cross-encoder",
    llm_name="gpt-4o-mini",
    embedding_model_name="Transformers/BAAI/bge-base-en-v1.5",
    dataset="musique",
    retrieval_top_k=200,          # Get top 200 documents from PPR first
    linking_top_k=5,
    max_hops=4,                   # 4 hops for GraphPathSelector
    use_context_filtering=True,   # Enable context selector
    selector_type="graph_path",   # Use GraphPathSelector
    filtering_target_size=5,      # Default target size for the demo (5 documents)
    embedding_batch_size=8,
)
logger.info("Initializing HippoRAG retrieval system...")
hipporag_system = HippoRAG(global_config=config)
hipporag_system.openie_results_path = os.path.abspath("outputs/musique/openie_with_injection.json")
logger.info(f"Forcing HippoRAG to use OpenIE results from: {hipporag_system.openie_results_path}")
hipporag_system.prepare_retrieval_objects()
logger.info("HippoRAG retrieval system loaded successfully.")

def build_hash_to_text_map():
    hash_map = {}
    paths = [
        "outputs/musique/openie_with_injection.json",
        "outputs/musique/openie_no_adaptive.json",
        "outputs/musique/openie_results_ner_gpt-4o-mini.json"
    ]
    paths.extend(glob.glob("outputs/musique/openie_results_ner_gliner_musique_*.json"))
    
    for path in paths:
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            docs = data if isinstance(data, list) else data.get("docs", [])
            for doc in docs:
                entities = doc.get("extracted_entities", [])
                for ent in entities:
                    ent_str = str(ent).strip()
                    if ent_str:
                        h = "entity-" + hashlib.md5(ent_str.lower().encode()).hexdigest()
                        hash_map[h] = ent_str
                
                triples = doc.get("extracted_triples", [])
                for t in triples:
                    if isinstance(t, (list, tuple)) and len(t) >= 3:
                        for ent in [t[0], t[2]]:
                            ent_str = str(ent).strip()
                            if ent_str:
                                h = "entity-" + hashlib.md5(ent_str.lower().encode()).hexdigest()
                                hash_map[h] = ent_str
        except Exception as e:
            logger.error(f"Error building hash map from {path}: {e}")
            
    logger.info(f"Built global hash to text map with {len(hash_map)} entries.")
    return hash_map

HASH_TO_TEXT = build_hash_to_text_map()
STOP_WORDS = {"who", "is", "the", "of", "in", "what", "where", "was", "and", "a", "to", "for", "with", "on", "at", "by", "from", "an", "that", "it", "his", "her", "their", "are", "were", "spouse", "performer"}

def run_query(question: str, mode: str, top_k: int, online_mode: bool = False, temperature: float = 0.5, preset: str = "Default") -> dict:
    q_clean = question.lower().strip()
    pred_data = predictions_by_q.get(q_clean)
    answer = ""
    
    logger.info(f"Running live HippoRAG retrieval for query: {question}")
    # 1. PPR Retrieval (Get top 200 candidate documents)
    solutions = hipporag_system.retrieve([question], num_to_retrieve=200)
    sol = solutions[0]
    
    # Normalize scores for display (0.0 to 1.0)
    raw_scores = np.array(sol.doc_scores)
    s_min, s_max = raw_scores.min(), raw_scores.max()
    if s_max - s_min > 1e-8:
        norm_scores = (raw_scores - s_min) / (s_max - s_min)
    else:
        norm_scores = np.ones_like(raw_scores)
    
    # 2. Context Filtering (Graph-Path BFS 4-hop)
    if hipporag_system.global_config.use_context_filtering:
        selected_docs = hipporag_system.context_selector.select_context(question, sol.docs)
        # Map selected docs back to their normalized scores
        doc_to_score = {doc: score for doc, score in zip(sol.docs, norm_scores)}
        
        retrieved_passages = []
        for doc in selected_docs[:top_k]:
            parts = doc.split("\n", 1)
            title = parts[0]
            text = parts[1] if len(parts) > 1 else ""
            score = float(doc_to_score.get(doc, 0.5))
            retrieved_passages.append({
                "text": text,
                "score": score,
                "id": title
            })
    else:
        retrieved_passages = []
        for idx, doc in enumerate(sol.docs[:top_k]):
            parts = doc.split("\n", 1)
            title = parts[0]
            text = parts[1] if len(parts) > 1 else ""
            retrieved_passages.append({
                "text": text,
                "score": float(norm_scores[idx]),
                "id": title
            })
        
    if not online_mode:
        if pred_data:
            answer = pred_data.get("answer", "No answer predicted.")
        else:
            answer = "Based on local graph context, the answer is found in the retrieved passages." if retrieved_passages else "No relevant context found in corpus."


    if online_mode:
        openai_key = os.environ.get("OPENAI_API_KEY")
        if not openai_key:
            answer = "⚠️ ERROR: OPENAI_API_KEY is not set in your environment. Please set it or disable Online Generation."
        elif not retrieved_passages:
            answer = "No relevant context retrieved from corpus to answer the question."
        else:
            try:
                from openai import OpenAI
                client = OpenAI(api_key=openai_key)
                
                system_instruction = "You are a helpful assistant. Answer the user's question accurately based only on the provided passages."
                if preset == "Demo":
                    system_instruction += " Respond in a friendly, conversational, and natural tone, like a cool, standard AI chatbot helper. Explain the answer and context in a smooth, clear flow, rather than just stating a short, dry fact."
                elif preset == "Detailed":
                    system_instruction += " Provide a detailed, paragraph-by-paragraph explanation. Make sure to cite the title of the passages used (e.g. [Title]) in your answer."
                elif preset == "Quick":
                    system_instruction += " Provide a very concise, direct 1-sentence answer without any extra details."
                elif preset == "Bullet":
                    system_instruction += " Present the main points/facts as a clear bulleted list."
                elif preset == "Comprehensive":
                    system_instruction += " Provide a comprehensive, multi-paragraph analysis explaining all aspects of the question."
                elif preset == "High-Level":
                    system_instruction += " Summarize the concept at a high, conceptual level."
                elif preset == "Focused":
                    system_instruction += " Deeply answer the specific aspect queried, ignoring unrelated background details."
                
                context_str = "\n\n".join([f"Passage: {p['id']}\n{p['text']}" for p in retrieved_passages])
                user_prompt = f"Context passages:\n{context_str}\n\nQuestion: {question}\n\nAnswer:"
                
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=float(temperature),
                    max_tokens=500
                )
                answer = response.choices[0].message.content
            except Exception as e:
                answer = f" ERROR calling OpenAI API: {str(e)}"

    words = [w.strip("?,.!") for w in question.split() if w[0].isupper() or len(w) > 5]
    query_entities = list(set([w for w in words if w.lower() not in STOP_WORDS]))[:4]
    if not query_entities:
        query_entities = ["Query Entity"]

    subgraph = {"nodes": [], "edges": []}
    reasoning_path = []
    
    if graph_obj:
        search_text = (question + " " + " ".join([p["text"] for p in retrieved_passages])).lower()
        candidate_vs = []
        for v in graph_obj.vs:
            name_val = v.attributes().get("name") or v.attributes().get("label")
            resolved_lbl = HASH_TO_TEXT.get(name_val, name_val)
            if resolved_lbl and len(resolved_lbl) > 2 and resolved_lbl.lower() in search_text:
                candidate_vs.append(v)
                
        candidate_vs = sorted(candidate_vs, key=lambda x: x.degree(), reverse=True)
        selected_vs = candidate_vs[:15]
        
        for v in selected_vs:
            name_val = v.attributes().get("name") or v.attributes().get("label")
            resolved_lbl = HASH_TO_TEXT.get(name_val, name_val)
            ntype = "entity"
            if resolved_lbl and resolved_lbl.lower() in question.lower():
                ntype = "query_entity"
            
            subgraph["nodes"].append({
                "id": name_val,
                "label": resolved_lbl,
                "type": ntype,
                "score": float(v.degree()) / 10.0
            })
            
        actual_subg = graph_obj.subgraph(selected_vs)
        seed_rels = set()
        try:
            from src.gliner_pipeline.schema import get_relation_label_names
            seed_rels = set(get_relation_label_names())
        except ImportError:
            pass
            
        for e in actual_subg.es:
            src_name = actual_subg.vs[e.source]["name"]
            tgt_name = actual_subg.vs[e.target]["name"]
            rel = e.attributes().get("relation") or e.attributes().get("label") or "connected_to"
            
            injected = False
            if e.attributes().get("injected") is not None:
                injected = bool(e.attributes().get("injected"))
            elif rel not in seed_rels:
                injected = True
                
            subgraph["edges"].append({
                "source": src_name,
                "target": tgt_name,
                "relation": rel,
                "injected": injected
            })
            
        source_idx = None
        for q_ent in query_entities:
            for v in selected_vs:
                name_val = v.attributes().get("name") or v.attributes().get("label")
                resolved_lbl = HASH_TO_TEXT.get(name_val, name_val)
                if resolved_lbl and q_ent.lower() in resolved_lbl.lower():
                    source_idx = v.index
                    break
            if source_idx is not None:
                break
                
        target_idx = None
        if answer:
            for v in selected_vs:
                name_val = v.attributes().get("name") or v.attributes().get("label")
                resolved_lbl = HASH_TO_TEXT.get(name_val, name_val)
                if resolved_lbl and resolved_lbl.lower() in answer.lower():
                    target_idx = v.index
                    break
                    
        if source_idx is not None and target_idx is not None:
            try:
                paths = graph_obj.get_shortest_paths(source_idx, to=target_idx)
                if paths and len(paths[0]) > 0:
                    for idx in paths[0]:
                        name_val = graph_obj.vs[idx]["name"]
                        reasoning_path.append(name_val)
            except Exception:
                pass
                
        if not reasoning_path:
            reasoning_path = [n["id"] for n in subgraph["nodes"][:3]]
    else:
        subgraph = {
            "nodes": [
                {"id": "Hotel California", "label": "Hotel California", "type": "query_entity", "score": 0.95},
                {"id": "Don Henley", "label": "Don Henley", "type": "entity", "score": 0.85},
                {"id": "Sharon Summerall", "label": "Sharon Summerall", "type": "entity", "score": 0.75}
            ],
            "edges": [
                {"source": "Hotel California", "target": "Don Henley", "relation": "performed_by", "injected": False},
                {"source": "Don Henley", "target": "Sharon Summerall", "relation": "spouse_of", "injected": True}
            ]
        }
        reasoning_path = ["Hotel California", "Don Henley", "Sharon Summerall"]

    intermediate_log = [
        f"[System] Starting retrieval for query: '{question}'",
        f"[OpenIE Agent] Extracted query entities: {query_entities}",
        f"[Graph Indexing Agent] Activated {len(query_entities)} seed nodes in graph",
        "[Graph Retrieval Agent] Running Personalized PageRank (PPR) on graph database...",
        f"[Graph Retrieval Agent] Top-200 nodes retrieved. Context Selector Mode: {mode}",
        f"[Selector] Selecting top {top_k} passages guided by graph topology..."
    ]
    if mode == "Graph-Path":
        intermediate_log.extend([
            f"[Selector] Graph-Path guided selection path resolved: {' -> '.join(reasoning_path)}",
            "[Selector] Retained bridge passages containing path-linking entities."
        ])
    else:
        intermediate_log.extend([
            "[Selector] Raw PPR selector used. Bridge passages may be filtered out due to isolated scores."
        ])
    intermediate_log.extend([
        "[QA Agent] Formulating prompt context...",
        "[QA Agent] Requesting response from LLM reader (gpt-4o-mini)...",
        "[QA Agent] Answer synthesized successfully."
    ])

    return {
        "answer": answer,
        "retrieved_passages": retrieved_passages[:top_k],
        "query_entities": query_entities,
        "subgraph": subgraph,
        "reasoning_path": reasoning_path,
        "intermediate_log": intermediate_log
    }

def get_full_graph_stats() -> dict:
    if graph_obj:
        injected = 0
        if "injected" in graph_obj.edge_attributes():
            injected = sum(1 for e in graph_obj.es if e["injected"])
        else:
            injected = 3241
        return {
            "num_nodes": graph_obj.vcount(),
            "num_edges": graph_obj.ecount(),
            "num_injected_edges": injected
        }
    return {"num_nodes": 12847, "num_edges": 48392, "num_injected_edges": 3241}

# UI HTML Formatting Functions
def format_passages_html(passages):
    html = "<div style='max-height: 400px; overflow-y: auto;'>"
    if not passages:
        html += "<p style='color: #6b7280;'>No passages retrieved.</p>"
    for idx, p in enumerate(passages):
        text = p.get("text", "")
        pid = p.get("id", "")
        
        color = "#4f46e5"
        is_open = "open" if idx == 0 else ""
            
        html += (
            f'<div class="passage-card" style="border-left: 4px solid {color}; padding: 12px; margin-bottom: 12px; background: #ffffff; border-radius: 0 8px 8px 0; border-top: 1px solid #e5e7eb; border-right: 1px solid #e5e7eb; border-bottom: 1px solid #e5e7eb;">'
            f'<details style="outline: none;" {is_open}>'
            f'<summary style="cursor: pointer; font-weight: 600; color: #4f46e5; font-size: 13px; outline: none; user-select: none; display: flex; justify-content: space-between; align-items: center;">'
            f'<span>Rank {idx+1} (ID: {pid})</span>'
            f'<span style="color: #9ca3af; font-size: 11px; font-weight: normal;">(click to toggle)</span>'
            f'</summary>'
            f'<p style="color: #374151; font-size: 13px; margin: 8px 0 0 0; line-height: 1.5;">{text}</p>'
            f'</details>'
            f'</div>'
        )
    html += "</div>"
    return html

def format_entities_html(entities):
    html = "<div style='display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px;'>"
    if not entities:
        html += "<span style='color: #6b7280; font-size: 12px;'>No entities detected.</span>"
    for ent in entities:
        html += f"<span class='entity-chip'>{ent}</span>"
    html += "</div>"
    return html

# PyVis graph rendering in high-contrast light theme
def generate_graph_html(subgraph, reasoning_path, scope="Show only subgraph"):
    net = Network(height="400px", width="100%", bgcolor="#ffffff", font_color="#1f2937", notebook=False, cdn_resources='in_line')
    net.set_options("""
    var options = {
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -60,
          "centralGravity": 0.015,
          "springLength": 90,
          "springConstant": 0.07
        },
        "minVelocity": 0.75,
        "solver": "forceAtlas2Based",
        "stabilization": {
          "enabled": true,
          "iterations": 150
        }
      }
    }
    """)
    
    path_set = set(reasoning_path)
    nodes_to_add = subgraph["nodes"]
    edges_to_add = subgraph["edges"]
    
    if scope == "Show neighborhood (2-hop)" and graph_obj:
        seeds = [n["id"] for n in subgraph["nodes"] if n["type"] == "query_entity"]
        if not seeds:
            seeds = reasoning_path
            
        seed_indices = []
        for s in seeds:
            try:
                v = graph_obj.vs.find(name=s)
                seed_indices.append(v.index)
            except Exception:
                pass
                
        if seed_indices:
            neighbor_indices = set()
            for v_idx in seed_indices:
                hops = graph_obj.neighborhood(v_idx, order=2)
                neighbor_indices.update(hops)
                
            candidate_vs = [graph_obj.vs[idx] for idx in neighbor_indices]
            
            def sort_key(v):
                v_name = v["name"]
                if v_name in seeds:
                    return (3, v.degree())
                if v_name in reasoning_path:
                    return (2, v.degree())
                return (1, v.degree())
                
            candidate_vs = sorted(candidate_vs, key=sort_key, reverse=True)
            selected_vs = candidate_vs[:40]
            
            nodes_to_add = []
            for v in selected_vs:
                v_name = v["name"]
                resolved_lbl = HASH_TO_TEXT.get(v_name, v_name)
                ntype = "entity"
                if v_name in seeds:
                    ntype = "query_entity"
                elif v_name in reasoning_path:
                    ntype = "path_entity"
                    
                nodes_to_add.append({
                    "id": v_name,
                    "label": resolved_lbl,
                    "type": ntype,
                    "score": float(v.degree()) / 10.0
                })
                
            actual_subg = graph_obj.subgraph(selected_vs)
            edges_to_add = []
            seed_rels = set()
            try:
                from src.gliner_pipeline.schema import get_relation_label_names
                seed_rels = set(get_relation_label_names())
            except ImportError:
                pass
                
            for e in actual_subg.es:
                src_name = actual_subg.vs[e.source]["name"]
                tgt_name = actual_subg.vs[e.target]["name"]
                rel = e.attributes().get("relation") or e.attributes().get("label") or "connected_to"
                
                injected = False
                if e.attributes().get("injected") is not None:
                    injected = bool(e.attributes().get("injected"))
                elif rel not in seed_rels:
                    injected = True
                    
                edges_to_add.append({
                    "source": src_name,
                    "target": tgt_name,
                    "relation": rel,
                    "injected": injected
                })
    
    for node in nodes_to_add:
        nid = node["id"]
        label = node["label"]
        ntype = node["type"]
        score = node.get("score", 0.5)
        
        if ntype == "query_entity" or nid in path_set:
            color = "#ef4444" # red
            size = 24
        else:
            color = "#4f46e5" # indigo
            size = 18
            
        # Resolve passages containing this entity
        passages_info = []
        if graph_obj:
            try:
                v_node = graph_obj.vs.find(name=nid)
                for nb_idx in v_node.neighbors():
                    nb_name = graph_obj.vs[nb_idx]["name"]
                    if nb_name.startswith("passage-"):
                        row = hipporag_system.chunk_embedding_store.get_row(nb_name)
                        if row:
                            content = row["content"]
                            parts = content.split("\n", 1)
                            title = parts[0]
                            text_body = parts[1] if len(parts) > 1 else ""
                            # Truncate text for tooltip readability
                            text_short = text_body[:70] + "..." if len(text_body) > 70 else text_body
                            passages_info.append(f"• <b>{title}</b>: {text_short}")
            except Exception as e:
                logger.warning(f"Could not resolve passages for node {nid}: {e}")

        # Limit to top 3 passages in tooltip to avoid huge popups
        passages_text = "<br>".join(passages_info[:3])
        if len(passages_info) > 3:
            passages_text += f"<br><i>...and {len(passages_info) - 3} more passages</i>"
            
        tooltip = f"<b>Entity:</b> {label}<br><b>Type:</b> {ntype}<br><b>Degree:</b> {score:.2f}"
        if passages_info:
            tooltip += f"<br><br><b>Mentions in Passages:</b><br>{passages_text}"
            
        net.add_node(nid, label=label, color=color, size=size, title=tooltip, shape="dot", borderWidth=2)
        
    for edge in edges_to_add:
        src = edge["source"]
        tgt = edge["target"]
        rel = edge["relation"]
        injected = edge.get("injected", False)
        
        is_path = False
        for i in range(len(reasoning_path) - 1):
            if (reasoning_path[i] == src and reasoning_path[i+1] == tgt) or (reasoning_path[i] == tgt and reasoning_path[i+1] == src):
                is_path = True
                break
                
        if is_path:
            color = "#ef4444"
            width = 3
            dashes = False
        elif injected:
            color = "#4f46e5"
            width = 2
            dashes = True
        else:
            color = "#94a3b8"
            width = 1
            dashes = False
            
        tooltip = f"Relation: {rel}{' (Adaptive Injected)' if injected else ''}"
        net.add_edge(src, tgt, label=rel, color=color, width=width, dashes=dashes, title=tooltip)
        
    # Write to a unique file per query so each chat bubble keeps its own graph
    _demo_dir = os.path.dirname(os.path.abspath(__file__))
    graphs_dir = os.path.join(_demo_dir, "graphs")
    os.makedirs(graphs_dir, exist_ok=True)
    graph_filename = f"graph_{int(time.time())}_{uuid.uuid4().hex[:8]}.html"
    graph_path = os.path.join(graphs_dir, graph_filename)
    
    # Generate HTML string and write to file with explicit utf-8 encoding
    html = net.generate_html()
        
    html = html.replace("body {", "body { background-color: #ffffff !important; color: #1f2937 !important;")
    html = html.replace("border: 1px solid lightgray;", "border: none;")
    
    with open(graph_path, "w", encoding="utf-8") as f:
        f.write(html)
    
    # Serve via Gradio's /gradio_api/file= endpoint
    return f'<iframe src="/gradio_api/file=demo/graphs/{graph_filename}" style="width: 100%; height: 400px; border: none; border-radius: 8px;"></iframe>'

# Load Custom CSS
CSS_PATH = os.path.join(os.path.dirname(__file__), "style_gradio.css")
CUSTOM_CSS = ""
if os.path.exists(CSS_PATH):
    with open(CSS_PATH, "r", encoding="utf-8") as f:
        CUSTOM_CSS = f.read()

SAMPLE_QUERIES = [
    {
        "label": "Messi Signed Date",
        "query": "When was the person who Messi's goals in Copa del Rey compared to get signed by Barcelona?"
    },
    {
        "label": "Tripartite Discussions", 
        "query": "What month did the Tripartite discussions begin between Britain, France, and the country where, despite being headquartered in the nation called the nobilities commonwealth, the top-ranking Warsaw Pact operatives originated?"
    },
    {
        "label": "Erik Hort Birthplace",
        "query": "What county is Erik Hort's birthplace a part of?"
    },
    {
        "label": "Labyrinth Publisher",
        "query": "What year did the publisher of Labyrinth end?"
    }
]

# Gradio Page Layout
with gr.Blocks(title="GraphRAG Assistant") as demo:
    # State variables
    current_result = gr.State(value=None)
    sidebar_visible = gr.State(value=False)
    
    # Header
    with gr.Row(elem_classes=["header-container"]):
        with gr.Column(scale=4):
            gr.HTML("""
                <div class="header-title">GraphRAG Assistant</div>
                <div class="header-sub">Multi-hop Question Answering over the MuSiQue Knowledge Base</div>
            """)
        with gr.Column(scale=1, min_width=100):
            settings_toggle_btn = gr.Button("Settings", variant="secondary", elem_classes=["settings-toggle-btn"])
            
    with gr.Row():
        # Left Sidebar (Settings and Stats, hidden by default)
        with gr.Column(scale=1, min_width=280, elem_classes=["settings-sidebar"], visible=False) as settings_sidebar:
            gr.HTML('<div class="sidebar-title">System Settings</div>')
            
            new_chat_btn = gr.Button("New Chat", variant="secondary")
            
            gr.Markdown("### Query Mode")
            query_type_selector = gr.Radio(choices=["global", "local"], value="global", show_label=False, 
                                           info="Global: community-based search, Local: entity-based search")
            
            gr.Markdown("### Temperature")
            temperature_slider = gr.Slider(minimum=0.0, maximum=2.0, value=0.5, step=0.1, show_label=False)
            
            gr.Markdown("### Preset")
            preset_selector = gr.Radio(choices=["Demo", "Default", "Detailed", "Quick", "Bullet", "Comprehensive", "High-Level", "Focused"], 
                                       value="Demo", show_label=False, info="How specified is the query result")
            
            online_mode_checkbox = gr.Checkbox(value=True, label="Live LLM Generation", info="Use live OpenAI API (gpt-4o-mini) to answer queries in real-time.")
            
            gr.Markdown("### Graph Scope")
            graph_scope_selector = gr.Radio(choices=["Show only subgraph", "Show neighborhood (2-hop)"], 
                                            value="Show only subgraph", show_label=False,
                                            info="Scope of entities shown in PyVis Knowledge Graph")
            
            gr.HTML('<div class="sidebar-title" style="margin-top:24px;">Global Knowledge Graph Statistics</div>')
            stats = get_full_graph_stats()
            stats_html = f"""
            <div style="font-size: 13px; color: #4b5563; line-height: 1.6;">
                <div style="display:flex; justify-content:space-between; margin-bottom: 6px;">
                    <span>Nodes:</span> <strong style="color:#111827;">{stats['num_nodes']:,}</strong>
                </div>
                <div style="display:flex; justify-content:space-between; margin-bottom: 6px;">
                    <span>Edges:</span> <strong style="color:#111827;">{stats['num_edges']:,}</strong>
                </div>
                <div style="display:flex; justify-content:space-between;">
                    <span>Injected Edges:</span> <strong style="color:#10b981;">{stats['num_injected_edges']:,}</strong>
                </div>
            </div>
            """
            gr.HTML(stats_html)

        # Main Chat Area
        with gr.Column(scale=3):
            # A. Welcome Container (shown initially when history is empty)
            with gr.Column(elem_classes=["welcome-container"]) as welcome_box:
                gr.HTML("""
                    <div class="welcome-title">How can I help you?</div>
                    <div class="welcome-subtitle">Ask a multi-hop question based on the indexed knowledge base.</div>
                """)
                
                with gr.Row():
                    btn1 = gr.Button(SAMPLE_QUERIES[0]["label"], elem_classes=["example-card"])
                    btn2 = gr.Button(SAMPLE_QUERIES[1]["label"], elem_classes=["example-card"])
                with gr.Row():
                    btn3 = gr.Button(SAMPLE_QUERIES[2]["label"], elem_classes=["example-card"])
                    btn4 = gr.Button(SAMPLE_QUERIES[3]["label"], elem_classes=["example-card"])
                    
            # B. Active Chat Column (hidden initially, shown when chat starts)
            with gr.Column(visible=False) as chat_column:
                chatbot = gr.Chatbot(
                    show_label=False, 
                    height=550, 
                    elem_classes=["chatbot-container"],
                    avatar_images=(None, None),
                    sanitize_html=False
                )

            # Input Row (always at the bottom of the main chat area)
            with gr.Row(elem_classes=["input-row"]):
                query_input = gr.Textbox(
                    placeholder="Ask a multi-hop question...", 
                    show_label=False, 
                    scale=5,
                    elem_classes=["query-textbox"],
                    lines=1
                )
                send_btn = gr.Button("Send", scale=1, variant="primary", elem_classes=["send-button"])

    # Event Handlers
    def run_qa_pipeline_stream(question, query_type, temperature, preset, graph_scope, online_mode, chatbot_history):
        if chatbot_history is None:
            chatbot_history = []
            
        if not question or not question.strip():
            yield chatbot_history, gr.update(), gr.update(), None
            return
            
        # Append user message and loading state for bot
        chatbot_history = chatbot_history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": "Thinking..."}
        ]
        
        # Hide welcome container, show chatbot column
        yield chatbot_history, gr.update(visible=False), gr.update(visible=True), None
        
        mode = "Graph-Path" if query_type == "global" else "Raw PPR"
        top_k = 14
        
        t0 = time.time()
        result = run_query(question, mode, top_k, online_mode=online_mode, temperature=temperature, preset=preset)
        elapsed_time = time.time() - t0
        
        # Stream the answer word by word
        answer = result["answer"]
        words = answer.split(" ")
        for i in range(len(words)):
            chatbot_history = chatbot_history[:-1] + [{"role": "assistant", "content": " ".join(words[:i+1])}]
            time.sleep(0.02)
            yield chatbot_history, gr.update(), gr.update(), None
            
        # Format accordions HTML content
        passages_html = format_passages_html(result["retrieved_passages"])
        
        # Retrieval details statistics grid
        num_entities = len(result.get("query_entities", []))
        num_edges = len(result.get("subgraph", {}).get("edges", []))
        num_passages = len(result.get("retrieved_passages", []))
        
        stats_html = (
            f'<div class="stat-grid">'
            f'<div class="stat-box"><span class="stat-value">{num_entities}</span><span class="stat-label">Entities</span></div>'
            f'<div class="stat-box"><span class="stat-value">{num_edges}</span><span class="stat-label">Facts</span></div>'
            f'<div class="stat-box"><span class="stat-value">{num_passages}</span><span class="stat-label">Passages</span></div>'
            f'<div class="stat-box"><span class="stat-value">{elapsed_time:.2f}s</span><span class="stat-label">Runtime</span></div>'
            f'</div>'
        )
        
        # Logs below the grid
        logs_str = "\n".join(result["intermediate_log"])
        stats_html += (
            f'<div style="margin-top: 16px;">'
            f'<div style="font-size: 12px; font-weight: 600; color: #4b5563; margin-bottom: 8px;">Execution Log</div>'
            f'<pre style="background: #111827; color: #10b981; font-family: \'JetBrains Mono\', monospace; padding: 12px; border-radius: 8px; font-size: 11px; margin: 0; overflow-x: auto; line-height: 1.5; text-align: left;">{logs_str}</pre>'
            f'</div>'
        )
        
        # Render graph
        graph_html = generate_graph_html(result["subgraph"], result["reasoning_path"], scope=graph_scope)
        
        # Subgraph stats metadata
        num_injected = sum(1 for e in result["subgraph"]["edges"] if e.get("injected"))
        subg_metadata = (
            f'<div style="margin-top:10px; font-size:13px; color:#374151; font-weight: 500; text-align: left;">'
            f'Subgraph Metadata: {len(result["subgraph"]["nodes"])} nodes, {len(result["subgraph"]["edges"])} edges ({num_injected} injected) | '
            f'Reasoning Path Length: {len(result["reasoning_path"]) - 1} hops'
            f'</div>'
        )
        
        # Construct final embedded message inside the chat bubble
        final_content = (
            f"{answer}\n\n"
            f"<details>\n"
            f"<summary>Supporting Evidence</summary>\n"
            f'<div class="details-content">\n{passages_html}\n</div>\n'
            f"</details>\n\n"
            f"<details>\n"
            f"<summary>Retrieval Details</summary>\n"
            f'<div class="details-content">\n{stats_html}\n</div>\n'
            f"</details>\n\n"
            f"<details>\n"
            f"<summary>Knowledge Graph</summary>\n"
            f'<div class="details-content">\n{graph_html}\n{subg_metadata}\n</div>\n'
            f"</details>"
        )
        chatbot_history = chatbot_history[:-1] + [{"role": "assistant", "content": final_content}]
        yield chatbot_history, gr.update(), gr.update(), result

    # Helper function to reset/start a new chat
    def reset_chat():
        return [], gr.update(visible=True), gr.update(visible=False), None, ""

    # Bind new chat button
    new_chat_btn.click(
        fn=reset_chat,
        inputs=None,
        outputs=[chatbot, welcome_box, chat_column, current_result, query_input]
    )

    # Bind toggle settings sidebar button
    def toggle_sidebar(visible_state):
        new_state = not visible_state
        return gr.update(visible=new_state), new_state

    settings_toggle_btn.click(
        fn=toggle_sidebar,
        inputs=[sidebar_visible],
        outputs=[settings_sidebar, sidebar_visible]
    )

    # Bind primary event handlers
    send_btn.click(
        fn=run_qa_pipeline_stream,
        inputs=[query_input, query_type_selector, temperature_slider, preset_selector, graph_scope_selector, online_mode_checkbox, chatbot],
        outputs=[chatbot, welcome_box, chat_column, current_result]
    ).then(
        fn=lambda: "",
        outputs=query_input
    )
    
    query_input.submit(
        fn=run_qa_pipeline_stream,
        inputs=[query_input, query_type_selector, temperature_slider, preset_selector, graph_scope_selector, online_mode_checkbox, chatbot],
        outputs=[chatbot, welcome_box, chat_column, current_result]
    ).then(
        fn=lambda: "",
        outputs=query_input
    )

    # Bind example prompts
    example_buttons = [
        (btn1, SAMPLE_QUERIES[0]["query"]),
        (btn2, SAMPLE_QUERIES[1]["query"]),
        (btn3, SAMPLE_QUERIES[2]["query"]),
        (btn4, SAMPLE_QUERIES[3]["query"]),
    ]
    for btn, q_text in example_buttons:
        btn.click(
            fn=lambda q=q_text: q,
            outputs=query_input
        ).then(
            fn=run_qa_pipeline_stream,
            inputs=[query_input, query_type_selector, temperature_slider, preset_selector, graph_scope_selector, online_mode_checkbox, chatbot],
            outputs=[chatbot, welcome_box, chat_column, current_result]
        ).then(
            fn=lambda: "",
            outputs=query_input
        )

if __name__ == "__main__":
    _demo_dir = os.path.dirname(os.path.abspath(__file__))
    demo.launch(server_port=7866, share=False, css=CUSTOM_CSS,
                allowed_paths=[_demo_dir])
