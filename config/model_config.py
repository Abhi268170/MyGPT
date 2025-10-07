"""Model architecture configurations."""

from dataclasses import dataclass
from typing import Optional

@dataclass
class GPTConfig:
    """Configuration for GPT model architecture."""
    vocab_size: int = 50257
    context_length: int = 256
    emb_dim: int = 768
    n_heads: int = 12
    n_layers: int = 12
    drop_rate: float = 0.1
    qkv_bias: bool = False
    
    def __post_init__(self):
        """Validate configuration."""
        assert self.emb_dim % self.n_heads == 0, \
            f"emb_dim ({self.emb_dim}) must be divisible by n_heads ({self.n_heads})"

# Predefined configurations
GPT_CONFIG_124M = GPTConfig()

GPT_CONFIG_355M = GPTConfig(
    emb_dim=1024,
    n_layers=24,
    n_heads=16,
    context_length=1024,
    qkv_bias=True
)

MODEL_CONFIGS = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}