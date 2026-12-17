import numpy as np
import re
from typing import List

class BM25Retriever:
    """A pure Python/NumPy implementation of the BM25 retrieval algorithm.
    
    Avoids external library dependencies and provides fast vectorized scoring.
    """
    def __init__(self, corpus: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        
        self.doc_freqs = []
        self.doc_lens = []
        self.df = {}
        
        for doc in corpus:
            tokens = self._tokenize(doc)
            self.doc_lens.append(len(tokens))
            freqs = {}
            for t in tokens:
                freqs[t] = freqs.get(t, 0) + 1
            self.doc_freqs.append(freqs)
            
            for t in set(tokens):
                self.df[t] = self.df.get(t, 0) + 1
                
        self.avgdl = sum(self.doc_lens) / self.corpus_size if self.corpus_size > 0 else 1.0
        
        # Calculate standard Lucene/BM25 IDF
        self.idf = {}
        for word, freq in self.df.items():
            self.idf[word] = np.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

    def _tokenize(self, text: str) -> List[str]:
        # Simple whitespace and punctuation tokenization
        return re.findall(r'\w+', text.lower())

    def get_scores(self, query: str) -> np.ndarray:
        query_tokens = self._tokenize(query)
        scores = np.zeros(self.corpus_size)
        
        for q in query_tokens:
            if q not in self.idf:
                continue
            idf_val = self.idf[q]
            for doc_idx in range(self.corpus_size):
                f = self.doc_freqs[doc_idx].get(q, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_lens[doc_idx] / self.avgdl)
                scores[doc_idx] += idf_val * f * (self.k1 + 1) / denom
                
        return scores
