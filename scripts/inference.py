"""Inference script for text generation."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
import argparse
import logging
from pathlib import Path
from dataclasses import asdict

from config.model_config import GPT_CONFIG_124M
from src.models.gpt_model import GPTModel
from src.inference.generator import generate
from src.data.tokenizer_utils import text_to_token_ids, token_ids_to_text
from src.utils.device_utils import get_device
from src.utils.model_utils import load_checkpoint

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Generate text with GPT model')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--prompt', type=str, default="Every effort moves you",
                        help='Starting prompt for generation')
    parser.add_argument('--max-tokens', type=int, default=50,
                        help='Maximum number of tokens to generate')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Sampling temperature (0.0 for greedy)')
    parser.add_argument('--top-k', type=int, default=50,
                        help='Top-k tokens to consider')
    args = parser.parse_args()
    
    # Get device
    device = get_device()
    
    # Load model
    logger.info(f"Loading model from {args.checkpoint}...")
    model = GPTModel(asdict(GPT_CONFIG_124M))
    load_checkpoint(model, path=args.checkpoint, device=device)
    model.to(device)
    model.eval()
    
    # Encode prompt
    logger.info(f"Prompt: {args.prompt}")
    encoded = text_to_token_ids(args.prompt).to(device)
    
    # Generate
    logger.info("Generating text...")
    with torch.no_grad():
        token_ids = generate(
            model=model,
            idx=encoded,
            max_new_tokens=args.max_tokens,
            context_size=GPT_CONFIG_124M.context_length,
            temperature=args.temperature,
            top_k=args.top_k
        )
    
    # Decode and print
    output_text = token_ids_to_text(token_ids)
    print("\n" + "="*50)
    print("Generated Text:")
    print("="*50)
    print(output_text)
    print("="*50 + "\n")


if __name__ == "__main__":
    main()