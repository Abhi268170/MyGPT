"""Custom neural network layers."""

import torch
import torch.nn as nn
from typing import Optional

class LayerNorm(nn.Module):
    """Layer normalization with learnable scale and shift."""
    
    def __init__(self, emb_dim: int, eps: float = 1e-5):
        """
        Args:
            emb_dim: Embedding dimension
            eps: Small constant for numerical stability
        """
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply layer normalization.
        
        Args:
            x: Input tensor of shape (batch, seq_len, emb_dim)
            
        Returns:
            Normalized tensor with same shape as input
        """
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """Gaussian Error Linear Unit activation function."""
    
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply GELU activation.
        
        Args:
            x: Input tensor
            
        Returns:
            Activated tensor
        """
        return 0.5 * x * (
            1 + torch.tanh(
                torch.sqrt(torch.tensor(2.0 / torch.pi)) * 
                (x + 0.044715 * torch.pow(x, 3))
            )
        )