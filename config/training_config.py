"""Training hyperparameters and configurations."""

from dataclasses import dataclass
from typing import Optional

@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    batch_size: int = 2
    num_epochs: int = 10
    learning_rate: float = 0.0004
    weight_decay: float = 0.1
    eval_freq: int = 5
    eval_iter: int = 5
    max_length: int = 256
    stride: int = 256
    train_ratio: float = 0.90
    num_workers: int = 0
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    seed: int = 123