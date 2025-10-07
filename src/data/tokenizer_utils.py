"""Tokenizer utilities for text encoding/decoding."""

import torch
import tiktoken
from typing import Union

_tokenizer_cache = None


def get_tokenizer():
    """Get cached GPT-2 tokenizer."""
    global _tokenizer_cache
    if _tokenizer_cache is None:
        _tokenizer_cache = tiktoken.get_encoding("gpt2")
    return _tokenizer_cache


def text_to_token_ids(text: str, tokenizer=None) -> torch.Tensor:
    """
    Encode text to token IDs.
    
    Args:
        text: Input text string
        tokenizer: Optional tokenizer (creates one if None)
        
    Returns:
        Tensor of token IDs with shape (1, seq_len)
    """
    if tokenizer is None:
        tokenizer = get_tokenizer()
    
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor


def token_ids_to_text(token_ids: torch.Tensor, tokenizer=None) -> str:
    """
    Decode token IDs to text.
    
    Args:
        token_ids: Tensor of token IDs (can be 1D or 2D)
        tokenizer: Optional tokenizer (creates one if None)
        
    Returns:
        Decoded text string
    """
    if tokenizer is None:
        tokenizer = get_tokenizer()
    
    flat = token_ids.squeeze(0) if token_ids.dim() > 1 else token_ids
    return tokenizer.decode(flat.tolist())