"""Main GPT model implementation."""

import torch
import torch.nn as nn
from typing import Optional
from .transformer_block import TransformerBlock
from .layers import LayerNorm

class GPTModel(nn.Module):
    """GPT language model with transformer architecture."""
    
    def __init__(self, cfg: dict):
        """
        Args:
            cfg: Model configuration dictionary
        """
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
    
    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            in_idx: Input token indices of shape (batch, seq_len)
            
        Returns:
            Logits of shape (batch, seq_len, vocab_size)
        """
        batch_size, seq_len = in_idx.shape
        
        # Token and positional embeddings
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        
        # Combine and apply dropout
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        
        # Transformer blocks
        x = self.trf_blocks(x)
        
        # Final normalization and projection
        x = self.final_norm(x)
        logits = self.out_head(x)
        
        return logits
    
    def get_num_params(self, non_embedding: bool = False) -> int:
        """
        Count the number of parameters.
        
        Args:
            non_embedding: If True, exclude embedding parameters
            
        Returns:
            Number of parameters
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.pos_emb.weight.numel()
            n_params -= self.tok_emb.weight.numel()
        return n_params