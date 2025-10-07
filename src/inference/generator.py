"""Text generation utilities."""

import torch
from typing import Optional

def generate_text_simple(
    model,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int
) -> torch.Tensor:
    """
    Simple greedy text generation.
    
    Args:
        model: GPT model
        idx: Starting token indices of shape (batch, seq_len)
        max_new_tokens: Number of tokens to generate
        context_size: Maximum context length
        
    Returns:
        Generated token indices
    """
    model.eval()
    
    for _ in range(max_new_tokens):
        # Crop context if needed
        idx_cond = idx[:, -context_size:]
        
        # Get predictions
        with torch.no_grad():
            logits = model(idx_cond)
        
        # Focus on last time step
        logits = logits[:, -1, :]
        
        # Get most likely token
        probas = torch.softmax(logits, dim=-1)
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)
        
        # Append to sequence
        idx = torch.cat((idx, idx_next), dim=1)
    
    return idx


def generate(
    model,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    eos_id: Optional[int] = None
) -> torch.Tensor:
    """
    Advanced text generation with temperature and top-k sampling.
    
    Args:
        model: GPT model
        idx: Starting token indices
        max_new_tokens: Number of tokens to generate
        context_size: Maximum context length
        temperature: Sampling temperature (0.0 for greedy)
        top_k: Top-k tokens to consider
        eos_id: End-of-sequence token ID
        
    Returns:
        Generated token indices
    """
    model.eval()
    
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        
        with torch.no_grad():
            logits = model(idx_cond)
        
        logits = logits[:, -1, :]
        
        # Apply top-k filtering
        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val,
                torch.tensor(float('-inf')).to(logits.device),
                logits
            )
        
        # Apply temperature and sample
        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        
        # Check for end-of-sequence
        if eos_id is not None and idx_next == eos_id:
            break
        
        idx = torch.cat((idx, idx_next), dim=1)
    
    return idx