import os

# Set Hugging Face to offline mode by default to prevent timeouts
os.environ['HF_HUB_OFFLINE'] = '1'

import json
import argparse
import logging
import numpy as np
from pyvis.network import Network
from src.hipporag.HippoRAG import HippoRAG
from src.hipporag.utils.config_utils import BaseConfig
from src.hipporag.utils.misc_utils import compute_mdhash_id

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def extract_reasoning_subgraph(hipporag, seed_node_indices, target_doc_indices, max_nodes=100):
    """
    Extracts a subgraph that represents the reasoning path from seeds to target documents.
    """
    # Fix: Ensure indices are lists and check length safely
    seed_node_indices = list(seed_node_indices) if hasattr(seed_node_indices, '__len__') else []
    target_doc_indices = list(target_doc_indices) if hasattr(target_doc_indices, '__len__') else []
    
    if len(seed_node_indices) == 0 or len(target_doc_indices) == 0:
        return []

    # Find paths from any seed to any target
    # We use shortest paths as a proxy for reasoning chains
    path_node_indices = set()
    path_node_indices.update(seed_node_indices)
    path_node_indices.update(target_doc_indices)
    
    logger.info(f"Extracting paths from {len(seed_node_indices)} seeds to top {len(target_doc_indices)} documents...")
    
    # igraph get_shortest_paths can handle multiple targets
    for seed in seed_node_indices:
        paths = hipporag.graph.get_shortest_paths(seed, to=target_doc_indices, weights='weight', output='vpath')
        for path in paths:
            path_node_indices.update(path)
            
    # If we have too few nodes, add some high PPR nodes that are connected to the current set
    if len(path_node_indices) < max_nodes:
        # Get neighbors of current path nodes
        neighbors = set()
        for idx in path_node_indices:
            neighbors.update(hipporag.graph.neighbors(idx))
        
        # Sort neighbors by PPR score (we assume ppr_scores is available in the outer scope or passed)
        # For simplicity, we'll just return the current set for now and filter later if needed
        pass

    return list(path_node_indices)

def visualize_reasoning(dataset: str, query: str, exp_dir: str = None, top_k_docs: int = 5, output_file: str = "reasoning_graph.html"):
    # 1. Setup Configuration
    save_dir = exp_dir if exp_dir else f"outputs/{dataset}"
    
    config = BaseConfig(
        save_dir=save_dir,
        dataset=dataset,
        llm_name="gpt-4o-mini", 
        embedding_model_name="Transformers/BAAI/bge-base-en-v1.5",
        force_index_from_scratch=False,
        force_openie_from_scratch=False,
        linking_top_k=5,
        retrieval_top_k=200,
        damping=0.5
    )

    # 2. Initialize HippoRAG
    logger.info(f"Loading HippoRAG from: {save_dir}")
    hipporag = HippoRAG(global_config=config)
    
    # Try to find OpenIE path more flexibly
    openie_path = os.path.join(save_dir, f"openie_results_ner_gliner_{dataset}.json")
    if not os.path.exists(openie_path):
        # Fallback to dataset root if not in exp folder
        openie_path = os.path.join(f"outputs/{dataset}", f"openie_results_ner_gliner_{dataset}.json")
        
    if os.path.exists(openie_path):
        hipporag.openie_results_path = openie_path
    
    if not hipporag.ready_to_retrieve:
        hipporag.prepare_retrieval_objects()

    # 3. Perform Retrieval
    logger.info(f"Running retrieval for query: {query}")
    query_fact_scores = hipporag.get_fact_scores(query)
    top_k_fact_indices, top_k_facts, rerank_log = hipporag.rerank_facts(query, query_fact_scores)
    
    # Get PPR and retrieved Docs
    # We use a lower k for visualization to keep it clean
    sorted_doc_ids, sorted_doc_scores = hipporag.graph_search_with_fact_entities(
        query, 
        config.linking_top_k, 
        query_fact_scores, 
        top_k_facts, 
        top_k_fact_indices
    )
    
    # Extract raw PPR for all nodes to determine "glow"
    phrase_weights = np.zeros(len(hipporag.graph.vs))
    seed_nodes = []
    for rank, f in enumerate(top_k_facts):
        fact_score = query_fact_scores[top_k_fact_indices[rank]]
        for phrase in [f[0].lower(), f[2].lower()]:
            phrase_key = compute_mdhash_id(content=phrase, prefix="entity-")
            phrase_id = hipporag.node_name_to_vertex_idx.get(phrase_key, None)
            if phrase_id is not None:
                phrase_weights[phrase_id] += fact_score
                seed_nodes.append(phrase_id)
    
    node_weights = phrase_weights
    
    # Safety Check: If graph has no edges, don't use weights
    ppr_weights = 'weight' if hipporag.graph.ecount() > 0 else None
    
    all_pagerank_scores = hipporag.graph.personalized_pagerank(
        vertices=range(len(hipporag.graph.vs)),
        damping=config.damping,
        directed=False,
        weights=ppr_weights,
        reset=node_weights
    )
    
    # 4. Filter for Reasoning Subgraph
    target_docs = [hipporag.passage_node_idxs[i] for i in sorted_doc_ids[:top_k_docs]]
    seed_nodes = list(set(seed_nodes))
    viz_node_indices = extract_reasoning_subgraph(hipporag, seed_nodes, target_docs)
    
    # Calculate discovery steps for animation
    if seed_nodes:
        dists = hipporag.graph.distances(source=seed_nodes, target=viz_node_indices)
        min_dists = np.min(dists, axis=0)
        node_id_to_step = {viz_node_indices[i]: int(min_dists[i]) if np.isfinite(min_dists[i]) else 99 for i in range(len(viz_node_indices))}
    else:
        node_id_to_step = {idx: 0 for idx in viz_node_indices}

    max_step = max(node_id_to_step.values()) if node_id_to_step else 0

    # 5. Build Network
    net = Network(height="800px", width="100%", bgcolor="#0f172a", font_color="white", notebook=False)
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=200, spring_strength=0.05, damping=0.09, overlap=0)
    
    igraph_nodes = hipporag.graph.vs
    
    logger.info(f"Adding {len(viz_node_indices)} reasoning nodes...")
    
    # Styling Constants
    COLOR_SEED = "#10b981" # Emerald
    COLOR_ENTITY = "#3b82f6" # Blue
    COLOR_DOC = "#f59e0b" # Amber
    COLOR_WINNER = "#ef4444" # Red
    
    for idx in viz_node_indices:
        # Crucial Fix: Ensure idx is a native Python int
        u_idx = int(idx)
        node = igraph_nodes[u_idx]
        node_name = node["name"]
        
        # Ensure values are native Python types
        step = int(node_id_to_step.get(u_idx, 0))
        score = float(all_pagerank_scores[u_idx])
        
        is_winner = bool(u_idx in target_docs)
        is_seed = bool(u_idx in seed_nodes)
        
        node_type = "Entity"
        color = COLOR_ENTITY
        # Better scaling: base size + log-ish growth to prevent huge nodes
        size = float(15 + np.log1p(score * 1000) * 5)
        
        if node_name.startswith("chunk-"):
            row = hipporag.chunk_embedding_store.get_row(node_name)
            content = row["content"] if row else "..."
            label = f"DOC: {content[:30]}..."
            node_type = "Passage"
            color = COLOR_DOC
            if is_winner:
                color = COLOR_WINNER
                size += 10
        else:
            row = hipporag.entity_embedding_store.get_row(node_name)
            content = row["content"] if row else node_name
            label = content
            if is_seed:
                color = COLOR_SEED
                label = f"SEED: {content}"
                size += 5

        # Pyvis node definition
        net.add_node(
            u_idx, 
            label=str(label), 
            title=f"Step: {step}\nType: {node_type}\nScore: {score:.5f}\nContent: {content}", 
            color=color, 
            size=size,
            step=step,
            score=score,
            is_winner=is_winner
        )

    # Edges
    logger.info("Adding edges between reasoning nodes...")
    for edge in hipporag.graph.es:
        # Crucial Fix: Ensure source and target are native ints
        source = int(edge.source)
        target = int(edge.target)
        
        if source in viz_node_indices and target in viz_node_indices:
            edge_step = int(max(node_id_to_step[source], node_id_to_step[target]))
            edge_weight = float(edge["weight"])
            net.add_edge(source, target, width=edge_weight * 2, step=edge_step, color="#475569")
            
    # 6. Premium Template & JS
    html_content = net.generate_html()
    
    # Custom CSS and UI Injection
    # We use glassmorphism and modern colors
    premium_ui = f"""
    <style>
    body {{ margin: 0; background: #0f172a; font-family: 'Inter', sans-serif; overflow: hidden; }}
    #controls {{
        position: absolute; top: 20px; left: 20px; z-index: 1000;
        width: 320px; background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.1);
        padding: 24px; border-radius: 16px; color: white;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
    }}
    h2 {{ font-size: 1.2rem; margin: 0 0 8px 0; color: #38bdf8; }}
    .query {{ font-size: 0.9rem; color: #94a3b8; margin-bottom: 20px; font-style: italic; }}
    .step-label {{ display: flex; justify-content: space-between; font-size: 0.8rem; margin-bottom: 8px; color: #cbd5e1; }}
    input[type=range] {{ width: 100%; margin: 12px 0; accent-color: #38bdf8; }}
    .btn-group {{ display: flex; gap: 8px; margin-top: 16px; }}
    button {{
        flex: 1; padding: 10px; border-radius: 8px; border: none;
        background: #38bdf8; color: #0f172a; font-weight: 600;
        cursor: pointer; transition: all 0.2s;
    }}
    button:hover {{ background: #7dd3fc; transform: translateY(-1px); }}
    #trace-panel {{
        position: absolute; bottom: 20px; left: 20px; right: 20px; z-index: 1000;
        background: rgba(30, 41, 59, 0.7); backdrop-filter: blur(12px);
        border: 1px solid rgba(255,255,255,0.05); border-radius: 16px;
        padding: 20px; color: white; max-height: 150px; overflow-y: auto;
    }}
    .trace-item {{ padding: 8px 0; border-bottom: 1px solid rgba(255,255,255,0.05); font-size: 0.85rem; display: flex; gap: 12px; }}
    .trace-step {{ color: #38bdf8; font-weight: bold; min-width: 60px; }}
    .trace-content {{ color: #e2e8f0; }}
    
    /* Glow effect for canvas elements via SVG is hard, so we do it via node styling if possible, 
       but for now we'll use shadow property in Vis.js info */
    </style>
    
    <div id="controls">
        <h2>HippoRAG Reasoning</h2>
        <div class="query">"{query}"</div>
        
        <div class="step-label">
            <span>Discovery Progress</span>
            <span id="step-val">0</span>
        </div>
        <input type="range" id="step-slider" min="0" max="{max_step}" value="0">
        
        <div class="btn-group">
            <button id="play-btn">Play Flow</button>
            <button id="reset-btn" style="background: transparent; border: 1px solid #475569; color: white;">Reset</button>
        </div>
        
        <div style="margin-top: 24px; font-size: 0.75rem; color: #64748b;">
            <div style="display: flex; align-items: center; margin-bottom: 4px;">
                <div style="width: 10px; height: 10px; border-radius: 50%; background: {COLOR_SEED}; margin-right: 8px;"></div>
                Seed Concepts (Query Linked)
            </div>
            <div style="display: flex; align-items: center; margin-bottom: 4px;">
                <div style="width: 10px; height: 10px; border-radius: 50%; background: {COLOR_ENTITY}; margin-right: 8px;"></div>
                Entity Bridges
            </div>
            <div style="display: flex; align-items: center;">
                <div style="width: 10px; height: 10px; border-radius: 50%; background: {COLOR_WINNER}; margin-right: 8px;"></div>
                Chốt Nodes (Selected Passages)
            </div>
        </div>
    </div>
    
    <div id="trace-panel">
        <div id="trace-container">
            <div class="trace-item">
                <span class="trace-step">START</span>
                <span class="trace-content">Initializing graph search from seed entities...</span>
            </div>
        </div>
    </div>
    
    <script>
    setTimeout(function() {{
        const slider = document.getElementById('step-slider');
        const stepVal = document.getElementById('step-val');
        const playBtn = document.getElementById('play-btn');
        const resetBtn = document.getElementById('reset-btn');
        const traceContainer = document.getElementById('trace-container');
        
        const allNodes = nodes.get();
        const allEdges = edges.get();
        
        // Add shadow/glow to winner nodes
        const updatedNodes = allNodes.map(n => {{
            if (n.is_winner) {{
                n.shadow = {{ enabled: true, color: 'rgba(239, 68, 68, 0.6)', size: 15, x: 0, y: 0 }};
            }}
            return n;
        }});
        nodes.update(updatedNodes);

        function addTrace(step) {{
            const div = document.createElement('div');
            div.className = 'trace-item';
            let msg = "";
            if (step === 0) msg = "Identifying seed entities from query linking.";
            else if (step === 1) msg = "First hop: Exploring direct neighbors and relationships.";
            else msg = `Step ${{step}}: Propagating probability towards relevant document chunks.`;
            
            div.innerHTML = `<span class="trace-step">STEP ${{step}}</span><span class="trace-content">${{msg}}</span>`;
            traceContainer.prepend(div);
        }}

        function updateGraph(step) {{
            stepVal.innerText = step;
            
            // Filter
            const visibleNodes = allNodes.filter(n => n.step <= step);
            nodes.clear();
            nodes.add(visibleNodes);
            
            const visibleEdges = allEdges.filter(e => e.step <= step);
            edges.clear();
            edges.add(visibleEdges);
            
            if (step > 0) addTrace(step);
            
            // If it's the max step, highlight the winners more
            if (step === {max_step}) {{
                network.fit();
            }}
        }}
        
        slider.oninput = function() {{
            updateGraph(parseInt(this.value));
        }};
        
        resetBtn.onclick = () => {{ slider.value = 0; updateGraph(0); traceContainer.innerHTML = ''; }};

        let playing = false;
        let timer;
        playBtn.onclick = function() {{
            if (playing) {{
                clearInterval(timer);
                playBtn.innerText = "Play Flow";
                playing = false;
            }} else {{
                if (parseInt(slider.value) >= {max_step}) slider.value = 0;
                playing = true;
                playBtn.innerText = "Pause";
                timer = setInterval(() => {{
                    let val = parseInt(slider.value);
                    if (val < {max_step}) {{
                        val++;
                        slider.value = val;
                        updateGraph(val);
                    }} else {{
                        clearInterval(timer);
                        playBtn.innerText = "Play Flow";
                        playing = false;
                    }}
                }}, 1200);
            }}
        }};
        
        updateGraph(0);
        
    }}, 500);
    </script>
    """
    
    html_content = html_content.replace("</body>", premium_ui + "</body>")
    
    with open(output_file, "w") as f:
        f.write(html_content)
        
    print(f"\nSUCCESS: Premium reasoning visualization saved to {os.path.abspath(output_file)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Premium HippoRAG Reasoning Visualization")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name")
    parser.add_argument("--exp_dir", type=str, default=None, help="Path to experiment directory containing graph.pickle")
    parser.add_argument("--query", type=str, required=True, help="Query to visualize")
    parser.add_argument("--top_k", type=int, default=5, help="Number of retrieved docs to trace")
    parser.add_argument("--output", type=str, default="reasoning_graph.html", help="Output file")

    args = parser.parse_args()
    visualize_reasoning(args.dataset, args.query, args.exp_dir, args.top_k, args.output)
