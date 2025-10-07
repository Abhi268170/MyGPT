"""Model utilities for loading, saving, and weight management."""

import torch
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


def save_checkpoint(
    model,
    optimizer,
    epoch: int,
    train_losses: list,
    val_losses: list,
    path: str
) -> None:
    """
    Save model checkpoint with training state.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        epoch: Current epoch
        train_losses: Training loss history
        val_losses: Validation loss history
        path: Path to save checkpoint
    """
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "train_losses": train_losses,
        "val_losses": val_losses,
    }
    
    torch.save(checkpoint, path)
    logger.info(f"Checkpoint saved to {path}")


def load_checkpoint(
    model,
    optimizer: Optional[Any] = None,
    path: str = None,
    device: torch.device = None
) -> Dict[str, Any]:
    """
    Load model checkpoint.
    
    Args:
        model: Model to load weights into
        optimizer: Optional optimizer to load state into
        path: Path to checkpoint file
        device: Device to load model onto
        
    Returns:
        Dictionary with checkpoint metadata
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    checkpoint = torch.load(path, map_location=device)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info(f"Model weights loaded from {path}")
    
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logger.info("Optimizer state loaded")
    
    metadata = {
        "epoch": checkpoint.get("epoch", 0),
        "train_losses": checkpoint.get("train_losses", []),
        "val_losses": checkpoint.get("val_losses", []),
    }
    
    return metadata


def assign_weight(left: torch.nn.Parameter, right: np.ndarray) -> torch.nn.Parameter:
    """
    Assign numpy array to PyTorch parameter with shape validation.
    
    Args:
        left: Target parameter
        right: Source numpy array
        
    Returns:
        New parameter with assigned values
        
    Raises:
        ValueError: If shapes don't match
    """
    if left.shape != right.shape:
        raise ValueError(
            f"Shape mismatch. Left: {left.shape}, Right: {right.shape}"
        )
    return torch.nn.Parameter(torch.tensor(right))


def load_gpt2_weights(model, params: Dict[str, Any]) -> None:
    """
    Load pretrained GPT-2 weights from OpenAI into model.
    
    Args:
        model: GPTModel instance
        params: Dictionary containing GPT-2 parameters
    """
    logger.info("Loading GPT-2 pretrained weights...")
    
    # Load embeddings
    model.pos_emb.weight = assign_weight(model.pos_emb.weight, params['wpe'])
    model.tok_emb.weight = assign_weight(model.tok_emb.weight, params['wte'])
    
    # Load transformer blocks
    for b in range(len(params["blocks"])):
        block_params = params["blocks"][b]
        
        # --- Attention weights ---
        q_w, k_w, v_w = np.split(
            block_params["attn"]["c_attn"]["w"], 3, axis=-1
        )
        model.trf_blocks[b].att.W_query.weight = assign_weight(
            model.trf_blocks[b].att.W_query.weight, q_w.T
        )
        model.trf_blocks[b].att.W_key.weight = assign_weight(
            model.trf_blocks[b].att.W_key.weight, k_w.T
        )
        model.trf_blocks[b].att.W_value.weight = assign_weight(
            model.trf_blocks[b].att.W_value.weight, v_w.T
        )
        
        # Attention biases
        q_b, k_b, v_b = np.split(
            block_params["attn"]["c_attn"]["b"], 3, axis=-1
        )
        model.trf_blocks[b].att.W_query.bias = assign_weight(
            model.trf_blocks[b].att.W_query.bias, q_b
        )
        model.trf_blocks[b].att.W_key.bias = assign_weight(
            model.trf_blocks[b].att.W_key.bias, k_b
        )
        model.trf_blocks[b].att.W_value.bias = assign_weight(
            model.trf_blocks[b].att.W_value.bias, v_b
        )
        
        # Attention output projection
        model.trf_blocks[b].att.out_proj.weight = assign_weight(
            model.trf_blocks[b].att.out_proj.weight,
            block_params["attn"]["c_proj"]["w"].T
        )
        model.trf_blocks[b].att.out_proj.bias = assign_weight(
            model.trf_blocks[b].att.out_proj.bias,
            block_params["attn"]["c_proj"]["b"]
        )
        
        # --- Feed-forward layers ---
        model.trf_blocks[b].ff.layers[0].weight = assign_weight(
            model.trf_blocks[b].ff.layers[0].weight,
            block_params["mlp"]["c_fc"]["w"].T
        )
        model.trf_blocks[b].ff.layers[0].bias = assign_weight(
            model.trf_blocks[b].ff.layers[0].bias,
            block_params["mlp"]["c_fc"]["b"]
        )
        model.trf_blocks[b].ff.layers[2].weight = assign_weight(
            model.trf_blocks[b].ff.layers[2].weight,
            block_params["mlp"]["c_proj"]["w"].T
        )
        model.trf_blocks[b].ff.layers[2].bias = assign_weight(
            model.trf_blocks[b].ff.layers[2].bias,
            block_params["mlp"]["c_proj"]["b"]
        )
        
        # --- LayerNorm layers ---
        model.trf_blocks[b].norm1.scale = assign_weight(
            model.trf_blocks[b].norm1.scale,
            block_params["ln_1"]["g"]
        )
        model.trf_blocks[b].norm1.shift = assign_weight(
            model.trf_blocks[b].norm1.shift,
            block_params["ln_1"]["b"]
        )
        model.trf_blocks[b].norm2.scale = assign_weight(
            model.trf_blocks[b].norm2.scale,
            block_params["ln_2"]["g"]
        )
        model.trf_blocks[b].norm2.shift = assign_weight(
            model.trf_blocks[b].norm2.shift,
            block_params["ln_2"]["b"]
        )
    
    # --- Final layers ---
    model.final_norm.scale = assign_weight(model.final_norm.scale, params["g"])
    model.final_norm.shift = assign_weight(model.final_norm.shift, params["b"])
    model.out_head.weight = assign_weight(model.out_head.weight, params["wte"])
    
    logger.info("GPT-2 weights loaded successfully")