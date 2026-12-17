import os
import json
import numpy as np
from typing import List, Dict, Any, Tuple
from tqdm import tqdm
from sklearn.cluster import KMeans


class RAPTORRetriever:
    """A recursive clustering-based retriever modeled after RAPTOR.
    
    Clusters passage embeddings, generates summaries using the LLM,
    and boosts leaf passage retrieval scores using summary node similarities.
    """
    def __init__(self, 
                 corpus: List[str], 
                 passage_embeddings: np.ndarray,
                 embedding_model: Any,
                 llm_model: Any,
                 cache_dir: str,
                 n_clusters: int = 50,
                 alpha: float = 1.0):
        self.corpus = corpus
        self.passage_embeddings = passage_embeddings
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.cache_path = os.path.join(cache_dir, f"raptor_summaries_k{n_clusters}.json")
        self.n_clusters = min(n_clusters, len(corpus))
        self.alpha = alpha
        
        self.summaries = []
        self.summary_embeddings = None
        self.cluster_assignments = []
        
        self._build_tree()

    def _build_tree(self):
        # 1. Perform KMeans clustering on passage embeddings
        print(f"Clustering corpus into {self.n_clusters} clusters for RAPTOR...")
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.cluster_assignments = kmeans.fit_predict(self.passage_embeddings)
        
        # 2. Check if summaries are cached
        if os.path.exists(self.cache_path):
            print(f"Loading precomputed RAPTOR summaries from {self.cache_path}")
            with open(self.cache_path, "r", encoding="utf-8") as f:
                self.summaries = json.load(f)
        else:
            self._generate_summaries()
            
        # 3. Embed the summaries
        print("Embedding RAPTOR summaries...")
        self.summary_embeddings = self.embedding_model.batch_encode(
            self.summaries, 
            instruction="Represent this paragraph for retrieval:",
            norm=True
        )

    def _generate_summaries(self):
        print(f"Generating cluster summaries using LLM (this might take a while)...")
        # Group documents by cluster
        cluster_docs = {i: [] for i in range(self.n_clusters)}
        for doc_idx, cluster_idx in enumerate(self.cluster_assignments):
            cluster_docs[cluster_idx].append(self.corpus[doc_idx])
            
        self.summaries = []
        for cluster_idx in tqdm(range(self.n_clusters), desc="Summarizing Clusters"):
            docs_in_cluster = cluster_docs[cluster_idx]
            
            # Concatenate cluster documents (limit total length to avoid context window issues)
            combined_text = "\n\n".join(docs_in_cluster[:15])  # Take up to 15 documents
            
            prompt = (
                f"Write a concise Wikipedia-style paragraph summarizing the following related passages:\n\n"
                f"{combined_text}\n\n"
                f"Summary paragraph:"
            )
            
            try:
                # LLM infer returns a tuple (response_message, metadata, cache_hit)
                response = self.llm_model.infer(prompt)
                summary_text = response[0] if isinstance(response, tuple) else response
                summary_text = summary_text.strip()
            except Exception as e:
                print(f"Error generating summary for cluster {cluster_idx}: {e}")
                summary_text = f"Summary of cluster {cluster_idx}."
                
            self.summaries.append(summary_text)
            
        # Cache results
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self.summaries, f, indent=2, ensure_ascii=False)

    def get_scores(self, query: str, query_embedding: np.ndarray) -> np.ndarray:
        # Calculate cosine similarity with leaf passages
        leaf_scores = np.dot(self.passage_embeddings, query_embedding.T)
        leaf_scores = np.squeeze(leaf_scores) if leaf_scores.ndim == 2 else leaf_scores
        
        # Calculate cosine similarity with summary nodes
        summary_scores = np.dot(self.summary_embeddings, query_embedding.T)
        summary_scores = np.squeeze(summary_scores) if summary_scores.ndim == 2 else summary_scores
        
        # Propagate summary scores to leaf passages in those clusters
        final_scores = np.copy(leaf_scores)
        for doc_idx, cluster_idx in enumerate(self.cluster_assignments):
            summary_score = summary_scores[cluster_idx]
            # Boost leaf node score
            final_scores[doc_idx] += self.alpha * max(0.0, summary_score)
            
        return final_scores
