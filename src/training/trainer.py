"""Training loop and evaluation."""

import torch
import logging
from typing import Tuple, List
from ..data.tokenizer_utils import text_to_token_ids, token_ids_to_text
from ..inference.generator import generate_text_simple

logger = logging.getLogger(__name__)

def calc_loss_batch(
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    model,
    device: torch.device
) -> torch.Tensor:
    """Calculate loss for a single batch."""
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1),
        target_batch.flatten()
    )
    return loss


def calc_loss_loader(
    data_loader,
    model,
    device: torch.device,
    num_batches: int = None
) -> float:
    """Calculate average loss over data loader."""
    total_loss = 0.0
    
    if len(data_loader) == 0:
        return float("nan")
    
    num_batches = min(num_batches or len(data_loader), len(data_loader))
    
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        loss = calc_loss_batch(input_batch, target_batch, model, device)
        total_loss += loss.item()
    
    return total_loss / num_batches


def evaluate_model(
    model,
    train_loader,
    val_loader,
    device: torch.device,
    eval_iter: int
) -> Tuple[float, float]:
    """Evaluate model on train and validation sets."""
    model.eval()
    
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, eval_iter)
    
    model.train()
    return train_loss, val_loss


def train_model_simple(
    model,
    train_loader,
    val_loader,
    optimizer,
    device: torch.device,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
    start_context: str,
    tokenizer
) -> Tuple[List[float], List[float], List[int]]:
    """
    Simple training loop.
    
    Returns:
        Tuple of (train_losses, val_losses, tokens_seen)
    """
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1
    
    for epoch in range(num_epochs):
        model.train()
        
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            
            tokens_seen += input_batch.numel()
            global_step += 1
            
            # Periodic evaluation
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                
                logger.info(
                    f"Ep {epoch+1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}"
                )
                
                # Generate sample text
                _generate_and_print_sample(
                    model, tokenizer, device, start_context
                )
    
    return train_losses, val_losses, track_tokens_seen


def _generate_and_print_sample(model, tokenizer, device, start_context):
    """Internal helper to generate and print sample text."""
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model,
            idx=encoded,
            max_new_tokens=50,
            context_size=context_size
        )
    
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    logger.info(f"Sample: {decoded_text.replace(chr(10), ' ')}")
    
    model.train()