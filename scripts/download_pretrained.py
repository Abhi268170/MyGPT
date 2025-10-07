"""Download pretrained GPT-2 weights from OpenAI."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse
import logging
from pathlib import Path

# This would import from gpt_download.py (external dependency)
# For now, showing the structure
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Download GPT-2 pretrained weights')
    parser.add_argument('--model-size', type=str, default='124M',
                        choices=['124M', '355M', '774M', '1558M'],
                        help='GPT-2 model size')
    parser.add_argument('--models-dir', type=str, default='gpt2',
                        help='Directory to save models')
    args = parser.parse_args()
    
    logger.info(f"Downloading GPT-2 {args.model_size} weights...")
    
    # Import here to avoid dependency issues
    try:
        from gpt_download import download_and_load_gpt2
        
        settings, params = download_and_load_gpt2(
            model_size=args.model_size,
            models_dir=args.models_dir
        )
        
        logger.info("Download complete!")
        logger.info(f"Settings: {settings}")
        logger.info(f"Parameters: {list(params.keys())}")
        
    except ImportError:
        logger.error("gpt_download module not found. Please download it first.")
        logger.error("URL: https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch05/01_main-chapter-code/gpt_download.py")


if __name__ == "__main__":
    main()