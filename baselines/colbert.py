import os
import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from huggingface_hub import hf_hub_download

class ColBERTv2Model(nn.Module):
    """Wrapper that loads colbertv2.0 model weights using standard transformers.
    
    Includes the BERT backbone and the 128-dim linear projection layer.
    """
    def __init__(self, model_name: str = "colbert-ir/colbertv2.0", device: str = "cuda"):
        super().__init__()
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        
        # Load backbone
        self.bert = AutoModel.from_pretrained("bert-base-uncased").to(self.device)
        self.linear = nn.Linear(768, 128, bias=False).to(self.device)
        
        # Download state dict manually
        try:
            checkpoint_path = hf_hub_download(repo_id=model_name, filename="pytorch_model.bin")
            state_dict = torch.load(checkpoint_path, map_location="cpu")
            
            # Load BERT weights
            bert_state = {k.replace("bert.", ""): v for k, v in state_dict.items() if k.startswith("bert.")}
            self.bert.load_state_dict(bert_state)
            
            # Load projection weights
            linear_weight = state_dict["linear.weight"]
            self.linear.weight.data.copy_(linear_weight)
        except Exception as e:
            print(f"Error loading ColBERTv2 weights: {e}. Falling back to default initialization.")
            
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.eval()

    def forward(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.bert(**inputs)
            projected = self.linear(outputs[0])  # [batch, seq_len, 128]
            # L2 normalization
            normalized = projected / torch.norm(projected, p=2, dim=-1, keepdim=True)
        return normalized, inputs["attention_mask"]


class ColBERTv2Retriever:
    """Retriever utilizing ColBERTv2 late-interaction (MaxSim) search."""
    def __init__(self, corpus: List[str], cache_path: str = None, device: str = "cuda"):
        self.corpus = corpus
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.model = ColBERTv2Model(device=device)
        
        # Load or compute document embeddings
        self.doc_embeddings = None
        self.doc_masks = None
        
        if cache_path and os.path.exists(cache_path):
            print(f"Loading precomputed ColBERTv2 document embeddings from {cache_path}")
            data = torch.load(cache_path, map_location="cpu")
            self.doc_embeddings = data["embeddings"].to(self.device)
            self.doc_masks = data["masks"].to(self.device)
        else:
            self._encode_corpus(cache_path)

    def _encode_corpus(self, cache_path: str = None):
        print(f"Encoding {len(self.corpus)} corpus documents with ColBERTv2...")
        batch_size = 32
        all_embeddings = []
        all_masks = []
        
        for i in tqdm(range(0, len(self.corpus), batch_size), desc="ColBERT Encoding"):
            batch_texts = self.corpus[i:i+batch_size]
            emb, mask = self.model(batch_texts)
            all_embeddings.append(emb.cpu())
            all_masks.append(mask.cpu())
            
        # Pad sequence lengths to be uniform for tensor concatenation
        max_len = max(emb.shape[1] for emb in all_embeddings)
        padded_embeddings = []
        padded_masks = []
        
        for emb, mask in zip(all_embeddings, all_masks):
            b, l, d = emb.shape
            if l < max_len:
                pad_emb = torch.zeros(b, max_len - l, d)
                pad_mask = torch.zeros(b, max_len - l, dtype=torch.long)
                emb = torch.cat([emb, pad_emb], dim=1)
                mask = torch.cat([mask, pad_mask], dim=1)
            padded_embeddings.append(emb)
            padded_masks.append(mask)
            
        self.doc_embeddings = torch.cat(padded_embeddings, dim=0).to(self.device)
        self.doc_masks = torch.cat(padded_masks, dim=0).to(self.device)
        
        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            print(f"Saving ColBERTv2 document embeddings to {cache_path}")
            torch.save({"embeddings": self.doc_embeddings.cpu(), "masks": self.doc_masks.cpu()}, cache_path)

    def get_scores(self, query: str) -> np.ndarray:
        # Encode query
        q_emb, _ = self.model([query])  # [1, q_len, 128]
        q_emb = q_emb.squeeze(0)  # [q_len, 128]
        
        scores = []
        batch_size = 512
        num_docs = self.doc_embeddings.shape[0]
        
        with torch.no_grad():
            for i in range(0, num_docs, batch_size):
                d_emb_batch = self.doc_embeddings[i:i+batch_size]  # [batch, max_d_len, 128]
                d_mask_batch = self.doc_masks[i:i+batch_size]  # [batch, max_d_len]
                
                # Compute late-interaction similarity: [batch, q_len, max_d_len]
                sim = torch.matmul(q_emb, d_emb_batch.transpose(1, 2))
                
                # Mask out padding tokens in documents
                sim = sim.masked_fill(~d_mask_batch.unsqueeze(1).bool(), -1e9)
                
                # MaxSim: max along document tokens, sum along query tokens
                max_sim, _ = torch.max(sim, dim=2)  # [batch, q_len]
                sum_sim = torch.sum(max_sim, dim=1)  # [batch]
                
                scores.append(sum_sim.cpu().numpy())
                
        return np.concatenate(scores)
