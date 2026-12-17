from sentence_transformers import CrossEncoder
from typing import List, Tuple, Dict
import logging

logger = logging.getLogger(__name__)

class CrossEncoderFilter:
    def __init__(self, hipporag):
        """
        Initializes the Cross-Encoder filter with the model specified in global_config.
        """
        model_name = hipporag.global_config.rerank_model_name
        logger.info(f"Loading Cross-Encoder model for reranking: {model_name}")
        self.model = CrossEncoder(model_name)
    
    def rerank(self,
               query: str,
               candidate_items: List[Tuple],
               candidate_indices: List[int],
               len_after_rerank: int = None) -> Tuple[List[int], List[Tuple], Dict]:
        """
        Reranks candidate facts based on cross-encoder similarity with the query.
        
        Args:
            query: The user query string.
            candidate_items: A list of triples (subject, predicate, object).
            candidate_indices: Original indices in the fact embedding store.
            len_after_rerank: Number of top facts to return.
            
        Returns:
            Tuple containing:
            - Sorted list of original indices.
            - Sorted list of actual triples.
            - Metadata dictionary.
        """
        
        if not candidate_items:
            return [], [], {'confidence': None}

        # Format candidates as text: "Subject Predicate Object"
        # Handling potential non-string elements safely
        candidate_texts = []
        for item in candidate_items:
            text = " ".join([str(x) for x in item])
            candidate_texts.append(text)
        
        # Cross-encoder expects pairs of [query, text]
        pairs = [[query, text] for text in candidate_texts]
        
        # Direct prediction in batch
        scores = self.model.predict(pairs)
        
        # Sort indices by scores in descending order
        indexed_scores = list(enumerate(scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        
        if len_after_rerank is not None:
            indexed_scores = indexed_scores[:len_after_rerank]
            
        sorted_indices = [candidate_indices[i] for i, _ in indexed_scores]
        sorted_items = [candidate_items[i] for i, _ in indexed_scores]
        confidence_scores = [float(score) for _, score in indexed_scores]
        
        return sorted_indices, sorted_items, {'confidence': confidence_scores}

    def __call__(self, *args, **kwargs):
        return self.rerank(*args, **kwargs)
