import os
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

def visualize_retrieval(dataset: str, query: str, top_n_nodes: int = 50, output_file: str = "retrieval_graph.html"):
    # 1. Setup Configuration
    save_dir = f"outputs/{dataset}"
    
    # We use a minimal config but need to pointing to the right folders
    config = BaseConfig(
        save_dir=save_dir,
        dataset=dataset,
        llm_name="gpt-4o-mini", # Used for model labels in paths
        embedding_model_name="Transformers/BAAI/bge-base-en-v1.5",
        force_index_from_scratch=False,
        force_openie_from_scratch=False,
        linking_top_k=5,
        retrieval_top_k=200,
        damping=0.5
    )

    # 2. Initialize HippoRAG
    logger.info(f"Loading HippoRAG for dataset: {dataset}")
    hipporag = HippoRAG(global_config=config)
    
    # Manually ensure it uses our GLiNER results
    openie_path = os.path.join(save_dir, f"openie_results_ner_gliner_{dataset}.json")
    if os.path.exists(openie_path):
        hipporag.openie_results_path = openie_path
        logger.info(f"Using OpenIE results from: {openie_path}")
    
    # Load index/graph (if not already loaded by HippoRAG init)
    # Note: HippoRAG init might already load graph if pickle exists
    if not hipporag.ready_to_retrieve:
        hipporag.prepare_retrieval_objects()

    # 3. Perform Retrieval and Capture Scores
    logger.info(f"Running retrieval for query: {query}")
    
    # We call internal methods to get the full score distribution
    # 3.1. Get fact scores (linking step)
    query_fact_scores = hipporag.get_fact_scores(query)
    top_k_fact_indices, top_k_facts, rerank_log = hipporag.rerank_facts(query, query_fact_scores)
    
    # 3.2. Run Graph Search to get PPR scores
    # This returns (doc_ids, doc_scores)
    ppr_sorted_doc_ids, ppr_sorted_doc_scores = hipporag.graph_search_with_fact_entities(
        query, 
        config.linking_top_k, 
        query_fact_scores, 
        top_k_facts, 
        top_k_fact_indices
    )
    
    # We also need the raw PPR scores for all nodes in the graph
    # HippoRAG.run_ppr internally runs self.graph.personalized_pagerank
    # Let's extract that manually to get scores for entity nodes too
    
    # Identify Seed Nodes (from fact linking)
    seed_node_weights = np.zeros(len(hipporag.graph.vs))
    # Combine phrase and passage weights as done in HippoRAG.graph_search_with_fact_entities
    # (We skip repeating the normalization logic here and just run PPR again to capture full scores)
    
    # Recalculate node_weights for PPR (same as graph_search_with_fact_entities)
    phrase_weights = np.zeros(len(hipporag.graph.vs))
    passage_weights = np.zeros(len(hipporag.graph.vs))
    number_of_occurs = np.zeros(len(hipporag.graph.vs))

    for rank, f in enumerate(top_k_facts):
        fact_score = query_fact_scores[top_k_fact_indices[rank]]
        for phrase in [f[0].lower(), f[2].lower()]:
            phrase_key = compute_mdhash_id(content=phrase, prefix="entity-")
            phrase_id = hipporag.node_name_to_vertex_idx.get(phrase_key, None)
            if phrase_id is not None:
                phrase_weights[phrase_id] += fact_score
                number_of_occurs[phrase_id] += 1
    
    # Avoid div by zero
    mask = number_of_occurs > 0
    phrase_weights[mask] /= number_of_occurs[mask]
    
    # Filter to top linking k if needed
    # ... (skipping complex filtering for visualization visualization to keep seeds simple)
    
    node_weights = phrase_weights + passage_weights # passage_weights usually 0 or small
    
    # Run PPR to get ALL node scores
    all_pagerank_scores = hipporag.graph.personalized_pagerank(
        vertices=range(len(hipporag.graph.vs)),
        damping=config.damping,
        directed=False,
        weights='weight',
        reset=node_weights
    )
    
    # 4. Filter nodes for visualization
    # We want top seeds + top high-scoring nodes
    top_node_indices = np.argsort(all_pagerank_scores)[-top_n_nodes:][::-1].tolist()
    seed_node_indices = np.where(node_weights > 0)[0].tolist()
    
    viz_node_indices = list(set(top_node_indices + seed_node_indices))
    
    # 5. Build Pyvis Network with Animation Support
    # We want to show discovery steps (distance from seeds)
    # Calculate shortest paths from ANY seed to all nodes in subgraph
    if len(seed_node_indices) > 0:
        # Distance from any seed
        dists = hipporag.graph.distances(source=seed_node_indices, target=viz_node_indices)
        # For each target node, its discovery step is the min distance from any seed
        min_dists = np.min(dists, axis=0)
        # Convert to int, handle infinity
        node_id_to_step = {viz_node_indices[i]: int(min_dists[i]) if np.isfinite(min_dists[i]) else 99 for i in range(len(viz_node_indices))}
    else:
        node_id_to_step = {idx: 0 for idx in viz_node_indices}

    max_step = max(node_id_to_step.values()) if node_id_to_step else 0
    
    net = Network(height="750px", width="100%", bgcolor="#222222", font_color="white", notebook=False)
    net.force_atlas_2based()
    
    igraph_nodes = hipporag.graph.vs
    
    logger.info(f"Adding {len(viz_node_indices)} nodes with discovery steps...")
    
    for idx in viz_node_indices:
        node = igraph_nodes[idx]
        node_name = node["name"]
        step = node_id_to_step.get(idx, 0)
        
        content = "Unknown"
        node_type = "Unknown"
        color = "#97c2fc"
        
        if node_name.startswith("chunk-"):
            doc_row = hipporag.chunk_embedding_store.get_row(node_name)
            content = doc_row["content"] if doc_row else "Passage Content Missing"
            node_type = "Passage"
            color = "#ff9900"
            label = f"DOC [{idx}]"
        else:
            ent_row = hipporag.entity_embedding_store.get_row(node_name)
            content = ent_row["content"] if ent_row else node_name
            node_type = "Entity"
            color = "#00ccff"
            label = content
            
            if node_weights[idx] > 0:
                color = "#33cc33"
                label = f"SEED: {content}"

        score = all_pagerank_scores[idx]
        
        # We store the step in the 'level' attribute (used for hierarchical but we can use it for JS)
        # Or just custom attribute
        net.add_node(idx, label=label, title=f"Step: {step}\nType: {node_type}\nScore: {score:.5f}\nContent: {content}", 
                     color=color, value=score * 1000, step=step)

    # Add Edges
    logger.info("Adding edges...")
    for edge in hipporag.graph.es:
        source = edge.source
        target = edge.target
        if source in viz_node_indices and target in viz_node_indices:
            # Edge step is the max of its endpoints' steps
            edge_step = max(node_id_to_step[source], node_id_to_step[target])
            net.add_edge(source, target, value=edge["weight"], step=edge_step)
            
    # 6. Save and Inject Animation JS
    html_content = net.generate_html()
    
    # Custom JS logic for discovery animation
    animation_js = f"""
    <div id="controls" style="position: absolute; top: 10px; left: 10px; z-index: 1000; background: rgba(0,0,0,0.7); padding: 15px; border-radius: 8px; color: white; font-family: sans-serif;">
        <h3 style="margin: 0 0 10px 0;">HippoRAG Retrieval Process</h3>
        <div style="margin-bottom: 10px;">
            Discovery Step: <span id="step-val">0</span> / {max_step}
            <input type="range" id="step-slider" min="0" max="{max_step}" value="0" style="width: 100%; display: block; margin: 10px 0;">
        </div>
        <button id="play-btn" style="padding: 5px 15px; cursor: pointer;">▶ Play</button>
        <p style="font-size: 0.8em; margin: 10px 0 0 0;">Step 0: Seeds • Step 1+: Hops & Passages</p>
    </div>
    
    <script>
    // Wait for network to be initialized
    setTimeout(function() {{
        const slider = document.getElementById('step-slider');
        const stepVal = document.getElementById('step-val');
        const playBtn = document.getElementById('play-btn');
        
        // Save initial positions and full data
        const allNodes = nodes.get();
        const allEdges = edges.get();
        
        function updateGraph(step) {{
            stepVal.innerText = step;
            
            // Filter nodes
            const visibleNodes = allNodes.filter(n => n.step <= step);
            nodes.clear();
            nodes.add(visibleNodes);
            
            // Filter edges
            const visibleEdges = allEdges.filter(e => e.step <= step);
            edges.clear();
            edges.add(visibleEdges);
            
            network.fit();
        }}
        
        slider.oninput = function() {{
            updateGraph(parseInt(this.value));
        }};
        
        let playing = false;
        let timer;
        
        playBtn.onclick = function() {{
            if (playing) {{
                clearInterval(timer);
                playBtn.innerText = "▶ Play";
                playing = false;
            }} else {{
                if (parseInt(slider.value) >= {max_step}) slider.value = 0;
                playing = true;
                playBtn.innerText = "⏸ Pause";
                timer = setInterval(() => {{
                    let val = parseInt(slider.value);
                    if (val < {max_step}) {{
                        val++;
                        slider.value = val;
                        updateGraph(val);
                    }} else {{
                        clearInterval(timer);
                        playBtn.innerText = "▶ Play";
                        playing = false;
                    }}
                }}, 1000);
            }}
        }};
        
        // Start at step 0
        updateGraph(0);
        
    }}, 500);
    </script>
    """
    
    # Insert controls and script before </body>
    html_content = html_content.replace("</body>", animation_js + "</body>")
    
    with open(output_file, "w") as f:
        f.write(html_content)
        
    print(f"\nSUCCESS: Animated visualization saved to {os.path.abspath(output_file)}")
    print(f"Open this file in your browser. Use the slider to watch the retrieval spread!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize HippoRAG Retrieval")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (e.g., hotpotqa, musique)")
    parser.add_argument("--query", type=str, required=True, help="The query/question to visualize")
    parser.add_argument("--top_n", type=int, default=50, help="Number of top scoring nodes to show")
    parser.add_argument("--output", type=str, default="retrieval_graph.html", help="Output HTML file")

    args = parser.parse_args()
    
    visualize_retrieval(args.dataset, args.query, args.top_n, args.output)
