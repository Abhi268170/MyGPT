"""Dataset for GPT training."""

import torch
from torch.utils.data import Dataset
from typing import List

class GPTDatasetV1(Dataset):
    """Dataset for autoregressive language modeling."""
    
    def __init__(self, txt: str, tokenizer, max_length: int, stride: int):
        """
        Args:
            txt: Input text
            tokenizer: Tokenizer with encode method
            max_length: Maximum sequence length
            stride: Stride for sliding window
        """
        self.input_ids: List[torch.Tensor] = []
        self.target_ids: List[torch.Tensor] = []
        
        token_ids = tokenizer.encode(txt, allowed_special={'<|endoftext|>'})
        
        # Create input-target pairs with sliding window
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1:i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))
    
    def __len__(self) -> int:
        return len(self.input_ids)
    
    def __getitem__(self, idx: int):
        return self.input_ids[idx], self.target_ids[idx]