"""Feed-forward network component."""

import torch.nn as nn
from .layers import GELU

class FeedForward(nn.Module):
    """Position-wise feed-forward network."""
    
    def __init__(self, cfg: dict):
        """
        Args:
            cfg: Configuration dictionary with 'emb_dim' key
        """
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )
    
    def forward(self, x):
        """Apply feed-forward transformation."""
        return self.layers(x)