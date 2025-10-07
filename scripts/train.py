"""Main training script."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
import argparse
import logging
from pathlib import Path
from dataclasses import asdict

from config.model_config import GPT_CONFIG_124M
from config.training_config import TrainingConfig
from src.models.gpt_model import GPTModel
from src.data.dataloader import create_dataloader_v1
from src.training.trainer import train_model_simple
from src.utils.device_utils import get_device
from src.utils.download_utils import download_text_data
from src.utils.model_utils import save_checkpoint

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Train GPT model')
    parser.add_argument('--data-path', type=str, default='data/the-verdict.txt')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=0.0004)
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(123)
    
    # Get device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Load data
    logger.info("Loading training data...")
    with open(args.data_path, 'r', encoding='utf-8') as f:
        text_data = f.read()
    
    # Split data
    train_ratio = 0.90
    split_idx = int(train_ratio * len(text_data))
    train_data = text_data[:split_idx]
    val_data = text_data[split_idx:]
    
    # Create dataloaders
    train_loader = create_dataloader_v1(
        train_data,
        batch_size=args.batch_size,
        max_length=GPT_CONFIG_124M.context_length,
        stride=GPT_CONFIG_124M.context_length,
        drop_last=True,
        shuffle=True
    )
    
    val_loader = create_dataloader_v1(
        val_data,
        batch_size=args.batch_size,
        max_length=GPT_CONFIG_124M.context_length,
        stride=GPT_CONFIG_124M.context_length,
        drop_last=False,
        shuffle=False
    )
    
    # Initialize model
    logger.info("Initializing model...")
    model = GPTModel(asdict(GPT_CONFIG_124M))
    model.to(device)
    
    num_params = model.get_num_params()
    logger.info(f"Model has {num_params:,} parameters")
    
    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.1
    )
    
    # Train model
    logger.info("Starting training...")
    train_losses, val_losses, tokens_seen = train_model_simple(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=args.epochs,
        eval_freq=5,
        eval_iter=5,
        start_context="Every effort moves you",
        tokenizer=None  # Will be created inside
    )
    
    # Save checkpoint
    checkpoint_path = Path(args.checkpoint_dir) / "final_model.pth"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=args.epochs,
        train_losses=train_losses,
        val_losses=val_losses,
        path=checkpoint_path
    )
    
    logger.info(f"Training complete! Model saved to {checkpoint_path}")


if __name__ == "__main__":
    main()