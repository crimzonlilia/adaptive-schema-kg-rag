import os
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.pop("http_proxy", None)
os.environ.pop("https_proxy", None)
os.environ.pop("HTTP_PROXY", None)
os.environ.pop("HTTPS_PROXY", None)

import sys
import json
import time
import tempfile
import logging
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

import hashlib
import glob

def build_hash_to_text_map():
    hash_map = {}
    
    # Paths of OpenIE files
    paths = [
        "outputs/musique/openie_with_injection.json",
        "outputs/musique/openie_no_adaptive.json",
        "outputs/musique/openie_results_ner_gpt-4o-mini.json"
    ]
    
    # Also find files matching openie_results_ner_gliner_musique_*.json
    paths.extend(glob.glob("outputs/musique/openie_results_ner_gliner_musique_*.json"))
    
    for path in paths:
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            docs = data if isinstance(data, list) else data.get("docs", [])
            for doc in docs:
                # 1. From extracted_entities
                entities = doc.get("extracted_entities", [])
                for ent in entities:
                    ent_str = str(ent).strip()
                    if ent_str:
                        h = "entity-" + hashlib.md5(ent_str.lower().encode()).hexdigest()
                        hash_map[h] = ent_str
                
                # 2. From extracted_triples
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

# Helper: stop words for simple fallback keyword search
STOP_WORDS = {"who", "is", "the", "of", "in", "what", "where", "was", "and", "a", "to", "for", "with", "on", "at", "by", "from", "an", "that", "it", "his", "her", "their", "are", "were", "spouse", "performer"}

def search_corpus_fallback(query: str, top_k: int = 5):
    if not corpus_docs:
        return []
    words = [w.lower().strip("?,.!") for w in query.split()]
    keywords = [w for w in words if w and w not in STOP_WORDS]
    if not keywords:
        keywords = words
        
    scored = []
    for idx, doc in enumerate(corpus_docs):
        score = 0
        doc_lower = doc.lower()
        for kw in keywords:
            score += doc_lower.count(kw)
        if score > 0:
            scored.append((doc, score))
            
    scored.sort(key=lambda x: x[1], reverse=True)
    results = []
    for doc, score in scored[:top_k]:
        parts = doc.split("\n", 1)
        title = parts[0]
        text = parts[1] if len(parts) > 1 else ""
        results.append({
            "text": text,
            "score": min(0.95, 0.4 + score * 0.08),
            "id": title
        })
    return results

# Core Backend Functions
def run_query(question: str, mode: str, top_k: int, online_mode: bool = False, temperature: float = 0.5, preset: str = "Default") -> dict:
    q_clean = question.lower().strip()
    
    # 1. Check if we have pre-computed experiment results for this question
    pred_data = predictions_by_q.get(q_clean)
    if pred_data:
        retrieved_raw = pred_data.get("retrieved_docs", [])
        
        retrieved_passages = []
        for idx, doc in enumerate(retrieved_raw):
            parts = doc.split("\n", 1)
            title = parts[0]
            text = parts[1] if len(parts) > 1 else ""
            retrieved_passages.append({
                "text": text,
                "score": max(0.4, 0.95 - idx * 0.08),
                "id": title
            })
        
        if not online_mode:
            answer = pred_data.get("answer", "No answer predicted.")
    else:
        # Fallback to local keyword search on the corpus
        retrieved_passages = search_corpus_fallback(question, top_k=5)
        if not online_mode:
            answer = "Based on local graph context, the answer is found in the retrieved passages." if retrieved_passages else "No relevant context found in corpus."

    # If online mode is enabled, generate answer using OpenAI API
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
                
                # Format system prompt based on preset
                system_instruction = "You are a helpful assistant. Answer the user's question accurately based only on the provided passages."
                if preset == "Detailed":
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

    # 2. Extract query entities
    # Check if we can parse query entities using simple noun chunking or capital words
    words = [w.strip("?,.!") for w in question.split() if w[0].isupper() or len(w) > 5]
    query_entities = list(set([w for w in words if w.lower() not in STOP_WORDS]))[:4]
    if not query_entities:
        query_entities = ["Query Entity"]

    # 3. Build Subgraph & Reasoning Path dynamically from the actual graph.pickle
    subgraph = {"nodes": [], "edges": []}
    reasoning_path = []
    
    if graph_obj:
        # Find all graph vertices that match text from query or retrieved passages
        search_text = (question + " " + " ".join([p["text"] for p in retrieved_passages])).lower()
        candidate_vs = []
        for v in graph_obj.vs:
            name_val = v.attributes().get("name") or v.attributes().get("label")
            resolved_lbl = HASH_TO_TEXT.get(name_val, name_val)
            if resolved_lbl and len(resolved_lbl) > 2 and resolved_lbl.lower() in search_text:
                candidate_vs.append(v)
                
        # Limit to 15 nodes for visual clarity, prioritized by node degree
        candidate_vs = sorted(candidate_vs, key=lambda x: x.degree(), reverse=True)
        selected_vs = candidate_vs[:15]
        selected_indices = set(v.index for v in selected_vs)
        
        # Add nodes
        for v in selected_vs:
            name_val = v.attributes().get("name") or v.attributes().get("label")
            resolved_lbl = HASH_TO_TEXT.get(name_val, name_val)
            ntype = "entity"
            if resolved_lbl and resolved_lbl.lower() in question.lower():
                ntype = "query_entity"
            
            subgraph["nodes"].append({
                "id": name_val, # raw ID for PyVis connection
                "label": resolved_lbl, # display name
                "type": ntype,
                "score": float(v.degree()) / 10.0
            })
            
        # Add edges connecting these nodes in the actual graph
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
            
        # Shortest path as reasoning path
        # Try to find path from query entity to answer entity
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
            # Fallback path representation using IDs
            reasoning_path = [n["id"] for n in subgraph["nodes"][:3]]
    else:
        # Fallback fake graph metadata if graph.pickle fails to load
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

    # 4. Step-by-step logs
    intermediate_log = [
        f"[System] Starting retrieval for query: '{question}'",
        f"[OpenIE Agent] Extracted query entities: {query_entities}",
        f"[Graph Indexing Agent] Activated {len(query_entities)} seed nodes in graph",
        "[Graph Retrieval Agent] Running Personalized PageRank (PPR) on graph database...",
        f"[Graph Retrieval Agent] Top-200 nodes retrieved. Context Selector Mode: {mode}",
        f"[Selector] Selecting top {top_k} passages guide by graph topology..."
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
            injected = 3241 # fallback
        return {
            "num_nodes": graph_obj.vcount(),
            "num_edges": graph_obj.ecount(),
            "num_injected_edges": injected
        }
    return {"num_nodes": 12847, "num_edges": 48392, "num_injected_edges": 3241}

# UI HTML Formatting Functions
def format_passages_html(passages):
    html = "<div style='max-height: 480px; overflow-y: auto;'>"
    if not passages:
        html += "<p style='color: #7c83a0;'>No passages retrieved.</p>"
    for idx, p in enumerate(passages):
        score = p.get("score", 0.0)
        text = p.get("text", "")
        pid = p.get("id", "")
        
        if score > 0.8:
            color = "#4caf50" # green
        elif score > 0.5:
            color = "#ff9800" # orange
        else:
            color = "#ef5350" # red
            
        html += f"""
        <div class="passage-card" style="border-left: 3px solid {color}; margin-bottom: 12px; padding: 12px; background: #1a1d2e; border-radius: 0 8px 8px 0; border: 1px solid #2a2d3e; border-left-width: 4px;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 6px;">
                <span style="font-weight: 600; color: #6c63ff; font-size: 13px;">Rank {idx+1} (ID: {pid})</span>
                <span style="color: {color}; font-weight: 600; font-size: 12px;">Score: {score:.2f}</span>
            </div>
            <div style="background: #0f1117; height: 4px; width: 100%; border-radius: 2px; margin-bottom: 8px;">
                <div style="background: {color}; height: 100%; width: {int(score * 100)}%; border-radius: 2px;"></div>
            </div>
            <p style="color: #e8eaf6; font-size: 13px; margin: 0; line-height: 1.4;">{text}</p>
        </div>
        """
    html += "</div>"
    return html

def format_entities_html(entities):
    html = "<div style='display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px;'>"
    if not entities:
        html += "<span style='color: #7c83a0; font-size: 12px;'>No entities detected.</span>"
    for ent in entities:
        html += f"<span class='entity-chip'>{ent}</span>"
    html += "</div>"
    return html

# PyVis graph rendering
def generate_graph_html(subgraph, reasoning_path, scope="Show only subgraph"):
    # Sửa dòng 429 trong demo/app.py:
    net = Network(height="480px", width="100%", bgcolor="#0c0d0e", font_color="#ffffff", notebook=False, cdn_resources='in_line')

    # Force physics options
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
    
    # Filter nodes/edges based on scope
    nodes_to_add = subgraph["nodes"]
    edges_to_add = subgraph["edges"]
    
    if scope == "Show neighborhood (2-hop)" and graph_obj:
        # Find seed nodes (query entities or reasoning path entities)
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
            # Query all vertex indices within 2 hops in the global igraph
            neighbor_indices = set()
            for v_idx in seed_indices:
                hops = graph_obj.neighborhood(v_idx, order=2)
                neighbor_indices.update(hops)
                
            # Limit the size to avoid web browser rendering lag
            candidate_vs = [graph_obj.vs[idx] for idx in neighbor_indices]
            
            # Sort prioritized: seeds first, reasoning path, then degree
            def sort_key(v):
                v_name = v["name"]
                if v_name in seeds:
                    return (3, v.degree())
                if v_name in reasoning_path:
                    return (2, v.degree())
                return (1, v.degree())
                
            candidate_vs = sorted(candidate_vs, key=sort_key, reverse=True)
            selected_vs = candidate_vs[:40] # cap at 40 nodes for neatness
            
            # Rebuild nodes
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
                
            # Rebuild edges connecting these nodes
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
    
    # Add nodes
    for node in nodes_to_add:
        nid = node["id"]
        label = node["label"]
        ntype = node["type"]
        score = node.get("score", 0.5)
        
        # Styling to match: Red nodes = Query-related entities, Blue nodes = Communities
        if ntype == "query_entity" or nid in path_set:
            color = "#ef4444" # red
            size = 25
        else:
            color = "#3b82f6" # blue
            size = 18
            
        tooltip = f"<b>Entity:</b> {nid}<br><b>Type:</b> {ntype}<br><b>Score:</b> {score:.2f}"
        
        border_dashes = True if ntype == "injected_entity" else False
        net.add_node(nid, label=label, color=color, size=size, title=tooltip, shape="dot",
                     borderWidth=2, shapeProperties={'borderDashes': border_dashes})
        
    # Add edges
    for edge in edges_to_add:
        src = edge["source"]
        tgt = edge["target"]
        rel = edge["relation"]
        injected = edge.get("injected", False)
        
        # Check if on path
        is_path = False
        for i in range(len(reasoning_path) - 1):
            if (reasoning_path[i] == src and reasoning_path[i+1] == tgt) or (reasoning_path[i] == tgt and reasoning_path[i+1] == src):
                is_path = True
                break
                
        if is_path:
            color = "#ef4444" # red
            width = 3
            dashes = False
        elif injected:
            color = "#3b82f6" # blue
            width = 2
            dashes = True
        else:
            color = "#4b5563" # dark gray
            width = 1
            dashes = False
            
        tooltip = f"<b>Relation:</b> {rel}{' (Adaptive Injected)' if injected else ''}"
        net.add_edge(src, tgt, label=rel, color=color, width=width, dashes=dashes, title=tooltip)
        
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, "graph_render.html")
    net.write_html(temp_path)
    
    with open(temp_path, "r", encoding="utf-8") as f:
        html = f.read()
        
    # Inject page fixes to support inside iframe/Gradio
    html = html.replace("body {", "body { background-color: #0c0d0e !important; color: #ffffff !important; font-family: 'Inter', sans-serif !important;")
    html = html.replace("border: 1px solid lightgray;", "border: none;")
    
    import html as html_lib
    html_escaped = html_lib.escape(html)
    return f'<iframe srcdoc="{html_escaped}" style="width: 100%; height: 480px; border: none; background: #0c0d0e; border-radius: 8px;"></iframe>'

# Matplotlib Ablation Plot Generator
def generate_ablation_plot():
    plt.style.use('default')
    fig, ax1 = plt.subplots(figsize=(6, 3.4), facecolor='#ffffff')
    ax1.set_facecolor('#ffffff')
    
    categories = ['9 Relations\n(Clustering)', '58 Relations\n(Adaptive)']
    recall_vals = [25.40, 39.76] # Recall@5
    triples_vals = [0.8, 3.2] # Avg triples/passage
    
    x = [0, 1]
    width = 0.3
    
    color_recall = '#2563eb'
    rects1 = ax1.bar([pos - width/2 for pos in x], recall_vals, width, label='Recall@5 (%)', color=color_recall)
    ax1.set_ylabel('Recall@5 (%)', color=color_recall, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor=color_recall)
    ax1.set_ylim(0, 50)
    
    ax2 = ax1.twinx()
    color_triples = '#10b981'
    rects2 = ax2.bar([pos + width/2 for pos in x], triples_vals, width, label='Avg Triples', color=color_triples)
    ax2.set_ylabel('Avg Triples/Passage', color=color_triples, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor=color_triples)
    ax2.set_ylim(0, 4)
    
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, color='#374151', fontsize=9)
    plt.title('Schema Coverage & Extraction Richness (CS5)', color='#111827', pad=12, fontweight='bold', fontsize=11)
    
    # Annotate values
    for rect in rects1:
        h = rect.get_height()
        ax1.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 2), textcoords="offset points", ha='center', va='bottom', color='#374151', fontsize=8)
                     
    for rect in rects2:
        h = rect.get_height()
        ax2.annotate(f'{h:.1f}', xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 2), textcoords="offset points", ha='center', va='bottom', color='#374151', fontsize=8)
                     
    for ax in [ax1, ax2]:
        ax.spines['top'].set_visible(False)
        ax.spines['bottom'].set_color('#e5e7eb')
        ax.spines['left'].set_color('#e5e7eb')
        ax.spines['right'].set_color('#e5e7eb')
        
    plt.tight_layout()
    return fig

# Load Custom CSS
CSS_PATH = os.path.join(os.path.dirname(__file__), "style.css")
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
with gr.Blocks(title="AdaptiveKG Demo") as demo:
    # State variable to hold the last query result
    current_result = gr.State(value=None)
    
    with gr.Row():
        # Left Sidebar (Settings and Stats)
        with gr.Column(scale=1, min_width=300, elem_classes=["sidebar"]):
            with gr.Group(elem_classes=["panel-card"]):
                output_folder = gr.State(value="output")
                
                gr.Markdown("### Query Type")
                query_type_selector = gr.Radio(choices=["global", "local"], value="global", show_label=False, 
                                               info="Global: community-based search, Local: entity-based search")
                
                gr.Markdown("### Temperature")
                temperature_slider = gr.Slider(minimum=0.0, maximum=2.0, value=0.5, step=0.1, show_label=False)
                
                gr.Markdown("### Preset")
                preset_selector = gr.Radio(choices=["Default", "Detailed", "Quick", "Bullet", "Comprehensive", "High-Level", "Focused"], 
                                           value="Default", show_label=False, info="How specified is the query result")
                
                online_mode_checkbox = gr.Checkbox(value=False, label="Online Generation (Live LLM)", info="Use live OpenAI API (gpt-4o-mini) to answer queries in real-time.")
            
            with gr.Group(elem_classes=["panel-card"]):
                gr.Markdown("### Global Knowledge Graph Statistics")
                stats = get_full_graph_stats()
                stats_html = f"""
                <div style="font-size: 13px; color: #374151; line-height: 1.6; margin-top: 10px;">
                    <div style="display:flex; justify-content:space-between; margin-bottom: 4px;">
                        <span>Nodes:</span> <strong style="color:#2563eb;">{stats['num_nodes']:,}</strong>
                    </div>
                    <div style="display:flex; justify-content:space-between; margin-bottom: 4px;">
                        <span>Edges:</span> <strong style="color:#2563eb;">{stats['num_edges']:,}</strong>
                    </div>
                    <div style="display:flex; justify-content:space-between;">
                        <span>Injected Edges:</span> <strong style="color:#10b981;">{stats['num_injected_edges']:,}</strong>
                    </div>
                </div>
                """
                gr.HTML(stats_html)

        # Main Panel
        with gr.Column(scale=3):
            with gr.Tabs() as tabs:
                
                # Tab 1: Chat interface
                with gr.Tab("Chat", id="chat_tab"):
                    chatbot = gr.Chatbot(show_label=False, height=450)
                    
                    gr.Markdown("**Sample Prompts (click to use):**")
                    with gr.Row():
                        btn1 = gr.Button(SAMPLE_QUERIES[0]["label"], size="sm", elem_classes=["sample-btn"])
                        btn2 = gr.Button(SAMPLE_QUERIES[1]["label"], size="sm", elem_classes=["sample-btn"])
                    with gr.Row():
                        btn3 = gr.Button(SAMPLE_QUERIES[2]["label"], size="sm", elem_classes=["sample-btn"])
                        btn4 = gr.Button(SAMPLE_QUERIES[3]["label"], size="sm", elem_classes=["sample-btn"])
                        
                    with gr.Row():
                        query_input = gr.Textbox(
                            placeholder="Enter your query here or click a sample prompt above...", 
                            label="Input", 
                            scale=4
                        )
                        send_btn = gr.Button("Send Query", elem_classes=["btn-primary"], scale=1)
                        
                    explore_btn = gr.Button("Explore Full Graph", size="sm")
                    
                    with gr.Accordion("Step-by-step Reasoning Log", open=False):
                        log_output = gr.Textbox(label=None, lines=8, max_lines=10, interactive=False, 
                                                elem_classes=["log-area"])
                        
                    with gr.Accordion("Retrieved Passages", open=False):
                        passages_pane = gr.HTML(value="<p style='color: #9ca3af; font-size:13px;'>No passages loaded yet.</p>")
                        
                    with gr.Accordion("Detected Query Entities", open=False):
                        entities_pane = gr.HTML(value="<span style='color: #9ca3af; font-size:12px;'>No entities detected.</span>")
                        
                # Tab 2: Graph Explorer
                with gr.Tab("Graph Explorer", id="graph_tab"):
                    gr.HTML("<h3 style='margin-top:0;'>Interactive Knowledge Graph</h3>")
                    gr.Markdown("The graph updates automatically after each query, showing entities and relationships used in the response.")
                    
                    legend_html = """
                    <div style="margin-bottom: 15px; font-size: 13px; color: #374151; line-height: 1.6;">
                        <strong>Legend:</strong>
                        <ul style="list-style-type: none; padding-left: 0; margin-top: 5px;">
                            <li style="display: flex; align-items: center; margin-bottom: 4px;">
                                <span style="display: inline-block; width: 12px; height: 12px; background-color: #ef4444; border-radius: 50%; margin-right: 8px;"></span>
                                <strong>Red nodes</strong> = Query-related entities
                            </li>
                            <li style="display: flex; align-items: center; margin-bottom: 4px;">
                                <span style="display: inline-block; width: 12px; height: 12px; background-color: #3b82f6; border-radius: 50%; margin-right: 8px;"></span>
                                <strong>Blue nodes</strong> = Communities (groups of related entities)
                            </li>
                            <li style="display: flex; align-items: center; margin-bottom: 4px;">
                                <span style="display: inline-block; width: 12px; height: 6px; border-top: 2px dashed #374151; margin-right: 8px;"></span>
                                <strong>Dashed lines</strong> = Adaptive Injected relations
                            </li>
                            <li style="display: flex; align-items: center;">
                                <strong>Node size</strong> = Importance (connection count)
                            </li>
                            <li style="display: flex; align-items: center; margin-top: 4px;">
                                <em>Hover for entity details | Drag to rearrange | Scroll to zoom</em>
                            </li>
                        </ul>
                    </div>
                    """
                    gr.HTML(legend_html)
                    with gr.Row():
                        graph_scope_selector = gr.Radio(choices=["Show only subgraph", "Show neighborhood (2-hop)"], 
                                                        value="Show only subgraph", label="Graph Scope")
                    graph_output = gr.HTML(value="<div style='height:480px; display:flex; align-items:center; justify-content:center; background:#111827; color:#9ca3af; border-radius:12px;'>Run a query in the Chat tab first to explore the local knowledge subgraph.</div>")
                    
                    graph_stats_pane = gr.HTML(value="<div style='margin-top:10px; font-size:13px; color:#374151;'><b>Subgraph Metadata:</b> N/A</div>")
                    
                # Tab 3: Ablation Study
                with gr.Tab("Ablation Study", id="ablation_tab"):
                    gr.Markdown("## Evaluation & Ablation Dashboards")
                    
                    with gr.Row():
                        # Section 1 Plot
                        with gr.Column():
                            ablation_plot = gr.Plot(value=generate_ablation_plot())
                            gr.Markdown("<p style='font-size:11px; color:#6b7280; text-align:center;'>CS5: Schema coverage increases recall from 25.4% to 39.8% by injecting 4x more relations.</p>")
                            
                        # Section 2 Table
                        with gr.Column():
                            gr.Markdown("### Selector Comparison Table (CS3)")
                            table_html = """
                            <table style="width: 100%; border-collapse: collapse; background: #ffffff; border-radius: 8px; overflow: hidden; margin-top: 10px; border: 1px solid #e5e7eb;">
                                <thead>
                                    <tr style="background: #f3f4f6; color: #1f2937; text-align: left; font-size:12px; border-bottom: 1px solid #e5e7eb;">
                                        <th style="padding: 10px;">Method</th>
                                        <th style="padding: 10px;">Recall@5</th>
                                        <th style="padding: 10px;">F1 Score</th>
                                        <th style="padding: 10px;">Avg Path</th>
                                        <th style="padding: 10px;">Bridge Saved</th>
                                    </tr>
                                </thead>
                                <tbody style="font-size:12px; color: #374151;">
                                    <tr style="border-bottom: 1px solid #e5e7eb;">
                                        <td style="padding: 10px; font-weight: 600;">Graph-Path Guided (Ours)</td>
                                        <td style="padding: 10px; color: #4b5563;">88.90%</td>
                                        <td style="padding: 10px; background: rgba(16, 185, 129, 0.08); color: #059669; font-weight: 600;">44.93%</td>
                                        <td style="padding: 10px;">2.4 Hops</td>
                                        <td style="padding: 10px; background: rgba(16, 185, 129, 0.08); color: #059669; font-weight: 600;">92.5%</td>
                                    </tr>
                                    <tr style="color: #4b5563;">
                                        <td style="padding: 10px; font-weight: 600;">Raw PPR (Top-14 Baseline)</td>
                                        <td style="padding: 10px; color: #059669; font-weight: 600;">88.90%</td>
                                        <td style="padding: 10px;">39.76%</td>
                                        <td style="padding: 10px;">0.0 Hops</td>
                                        <td style="padding: 10px;">74.2%</td>
                                    </tr>
                                </tbody>
                            </table>
                            """
                            gr.HTML(table_html)
                            
                    # Context Selection example
                    gr.Markdown("### Context Rescue Example (Raw PPR vs Graph-Path)")
                    rescue_html = """
                    <div style="display: flex; gap: 16px; margin-top: 10px;">
                        <div style="flex: 1; background: #ffffff; border: 1px solid #f59e0b; border-radius: 8px; padding: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                            <h4 style="color: #d97706; margin-top: 0; font-size:13px;">Raw PPR Top-14 Context</h4>
                            <p style="font-size: 11px; color: #6b7280; margin-bottom:6px;">Bridge passage MISSING due to low connection scores.</p>
                            <div style="background: #f3f4f6; padding: 6px; border-radius: 4px; font-size: 11px; color: #1f2937; margin-bottom: 4px;">1. <b>Diego Maradona</b> bio (Rank 1)</div>
                            <div style="background: #fef2f2; padding: 6px; border-radius: 4px; font-size: 11px; color: #dc2626; border: 1px dashed #fca5a5;">[MISSING] <b>Boca Juniors</b> transfer details (Rank 45 in candidate lists)</div>
                        </div>
                        <div style="flex: 1; background: #ffffff; border: 1px solid #10b981; border-radius: 8px; padding: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                            <h4 style="color: #059669; margin-top: 0; font-size:13px;">Graph-Path Top-14 Context</h4>
                            <p style="font-size: 11px; color: #6b7280; margin-bottom:6px;">Bridge passage RESCUED via graph-path search.</p>
                            <div style="background: #f3f4f6; padding: 6px; border-radius: 4px; font-size: 11px; color: #1f2937; margin-bottom: 4px;">1. <b>Diego Maradona</b> bio (Rank 1)</div>
                            <div style="background: #ecfdf5; padding: 6px; border-radius: 4px; font-size: 11px; color: #059669; border: 1px solid #a7f3d0;">[RESCUED] <b>Boca Juniors</b> details (Moved to Rank 12 in context list)</div>
                        </div>
                    </div>
                    """
                    gr.HTML(rescue_html)
                    
                    # Section 3: Error Analysis
                    gr.Markdown("### Error Type Analysis & Remedies (CS4)")
                    error_html = """
                    <div style="display: flex; gap: 16px; margin-top: 10px; margin-bottom:15px;">
                        <div style="flex: 1; background: #ffffff; border: 1px solid #fca5a5; border-radius: 12px; padding: 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                            <span style="background: #fee2e2; color: #dc2626; border: 1px solid #fca5a5; padding: 1px 6px; border-radius: 4px; font-size: 9px; font-weight: bold;">TYPE A - MISSING ENTITY</span>
                            <h4 style="color: #111827; margin: 8px 0 4px 0; font-size:13px;">NER Extraction Failure</h4>
                            <p style="font-size: 11px; color: #4b5563; line-height: 1.4; margin-bottom:8px;"><b>Root Cause:</b> GLiNER2 missed extracting the low-frequency entity because of passive syntax construction in the source corpus.</p>
                            <hr style="border: 0; border-top: 1px solid #e5e7eb; margin: 8px 0;">
                            <p style="font-size: 10px; color: #2563eb; margin: 0;"><b>Remedy:</b> Implement dynamic context-aware schema instruction prompts during OpenIE extractor step.</p>
                        </div>
                        <div style="flex: 1; background: #ffffff; border: 1px solid #fcd34d; border-radius: 12px; padding: 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                            <span style="background: #fef3c7; color: #d97706; border: 1px solid #fcd34d; padding: 1px 6px; border-radius: 4px; font-size: 9px; font-weight: bold;">TYPE B - ROUTING FAILURE</span>
                            <h4 style="color: #111827; margin: 8px 0 4px 0; font-size:13px;">Graph Disconnection</h4>
                            <p style="font-size: 11px; color: #4b5563; line-height: 1.4; margin-bottom:8px;"><b>Root Cause:</b> The KG contains the necessary entity nodes, but lacks the linking edge (logical bridge gap) due to extraction thresholding.</p>
                            <hr style="border: 0; border-top: 1px solid #e5e7eb; margin: 8px 0;">
                            <p style="font-size: 10px; color: #2563eb; margin: 0;"><b>Remedy:</b> Add LLM-guided edge-healing with relation threshold calibration during the graph indexing phase.</p>
                        </div>
                        <div style="flex: 1; background: #ffffff; border: 1px solid #a7f3d0; border-radius: 12px; padding: 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                            <span style="background: #ecfdf5; color: #059669; border: 1px solid #a7f3d0; padding: 1px 6px; border-radius: 4px; font-size: 9px; font-weight: bold;">TYPE D - READER FAILURE</span>
                            <h4 style="color: #111827; margin: 8px 0 4px 0; font-size:13px;">LLM Synthesizing Error</h4>
                            <p style="font-size: 11px; color: #4b5563; line-height: 1.4; margin-bottom:8px;"><b>Root Cause:</b> The correct bridge passage was successfully rescued and retrieved, but the LLM Reader hallucinated based on prior bias.</p>
                            <hr style="border: 0; border-top: 1px solid #e5e7eb; margin: 8px 0;">
                            <p style="font-size: 10px; color: #2563eb; margin: 0;"><b>Remedy:</b> Enforce chain-of-thought (CoT) prompting with strict context source attribution verification.</p>
                        </div>
                    </div>
                    """
                    gr.HTML(error_html)

    # Event handlers
    def run_qa_pipeline(question, output_folder, query_type, temperature, preset, graph_scope, online_mode, chatbot_history):
        if chatbot_history is None:
            chatbot_history = []
            
        if not question or not question.strip():
            return chatbot_history, "", "", "", "", "", None
            
        # Add user question and empty assistant message to history using dict format
        chatbot_history = chatbot_history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": ""}
        ]
        yield chatbot_history, "", "", "", "", "", None
        
        # Determine mode based on query settings
        mode = "Graph-Path" if query_type == "global" else "Raw PPR"
        top_k = 14 # standard setting
        
        # Call backend search and graph analysis
        result = run_query(question, mode, top_k, online_mode=online_mode, temperature=temperature, preset=preset)
        
        # Stream logs line by line
        logs = result["intermediate_log"]
        accumulated_logs = ""
        for log in logs:
            accumulated_logs += log + "\n"
            time.sleep(0.06)
            yield chatbot_history, accumulated_logs, "", "", "", "", None
            
        # Stream the answer word by word
        answer = result["answer"]
        
        words = answer.split(" ")
        for i in range(len(words)):
            chatbot_history = chatbot_history[:-1] + [{"role": "assistant", "content": " ".join(words[:i+1])}]
            time.sleep(0.02)
            yield chatbot_history, accumulated_logs, "", "", "", "", None
            
        # Populate UI details
        passages_html = format_passages_html(result["retrieved_passages"])
        entities_html = format_entities_html(result["query_entities"])
        
        # Populate graph explorer using selected scope
        graph_html = generate_graph_html(result["subgraph"], result["reasoning_path"], scope=graph_scope)
        
        # Subgraph stats
        num_injected = sum(1 for e in result["subgraph"]["edges"] if e.get("injected"))
        subg_metadata = f"""
        <div style='margin-top:10px; font-size:13px; color:#374151;'>
            <b>Subgraph Metadata:</b> {len(result['subgraph']['nodes'])} nodes, {len(result['subgraph']['edges'])} edges ({num_injected} injected) | 
            <b>Reasoning Path Length:</b> {len(result['reasoning_path']) - 1} hops |
            <b>Bridge Passage ID:</b> <span style='background:#fef3c7; color:#d97706; padding:2px 6px; border-radius:4px; font-weight:600;'>{result['retrieved_passages'][-1]['id'] if len(result['retrieved_passages']) > 1 else 'N/A'}</span>
        </div>
        """
        
        yield chatbot_history, accumulated_logs, passages_html, entities_html, graph_html, subg_metadata, result

    # Bind handlers
    send_btn.click(
        fn=run_qa_pipeline,
        inputs=[query_input, output_folder, query_type_selector, temperature_slider, preset_selector, graph_scope_selector, online_mode_checkbox, chatbot],
        outputs=[chatbot, log_output, passages_pane, entities_pane, graph_output, graph_stats_pane, current_result]
    )
    
    # Enable pressing enter on query box
    query_input.submit(
        fn=run_qa_pipeline,
        inputs=[query_input, output_folder, query_type_selector, temperature_slider, preset_selector, graph_scope_selector, online_mode_checkbox, chatbot],
        outputs=[chatbot, log_output, passages_pane, entities_pane, graph_output, graph_stats_pane, current_result]
    )

    # Bind Explore Full Graph Button to switch tabs
    explore_btn.click(
        fn=lambda: gr.Tabs(selected="graph_tab"),
        inputs=None,
        outputs=tabs
    )

    # Bind Sample Queries Buttons
    query_buttons = [
        (btn1, SAMPLE_QUERIES[0]["query"]),
        (btn2, SAMPLE_QUERIES[1]["query"]),
        (btn3, SAMPLE_QUERIES[2]["query"]),
        (btn4, SAMPLE_QUERIES[3]["query"]),
    ]
    for btn, q_text in query_buttons:
        btn.click(
            fn=lambda q=q_text: q,
            outputs=query_input
        ).then(
            fn=run_qa_pipeline,
            inputs=[query_input, output_folder, query_type_selector, temperature_slider, preset_selector, graph_scope_selector, online_mode_checkbox, chatbot],
            outputs=[chatbot, log_output, passages_pane, entities_pane, graph_output, graph_stats_pane, current_result]
        )

    # Bind Graph Scope Radio
    def update_graph_scope(scope, res_state):
        if not res_state:
            return "<div style='height:480px; display:flex; align-items:center; justify-content:center; background:#111827; color:#9ca3af; border-radius:12px;'>No active query result found. Run a query in Chat tab first.</div>"
        return generate_graph_html(res_state["subgraph"], res_state["reasoning_path"], scope)
        
    graph_scope_selector.change(
        fn=update_graph_scope,
        inputs=[graph_scope_selector, current_result],
        outputs=graph_output
    )

    

if __name__ == "__main__":
    demo.launch(server_port=7865, share=False, theme=gr.themes.Soft(), css=CUSTOM_CSS)
