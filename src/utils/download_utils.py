"""Utilities for downloading data and pretrained weights."""

import urllib.request
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def download_file(url: str, destination: str, force: bool = False) -> Path:
    """
    Download a file from URL to destination.
    
    Args:
        url: URL to download from
        destination: Local file path
        force: Force download even if file exists
        
    Returns:
        Path to downloaded file
    """
    dest_path = Path(destination)
    
    if dest_path.exists() and not force:
        logger.info(f"File already exists: {dest_path}")
        return dest_path
    
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Downloading from {url} to {dest_path}...")
    
    try:
        urllib.request.urlretrieve(url, dest_path)
        logger.info("Download complete")
        return dest_path
    except Exception as e:
        logger.error(f"Download failed: {e}")
        raise


def download_text_data(
    url: Optional[str] = None,
    destination: str = "data/the-verdict.txt"
) -> Path:
    """
    Download the training text data.
    
    Args:
        url: URL to download from (uses default if None)
        destination: Where to save the file
        
    Returns:
        Path to downloaded file
    """
    if url is None:
        url = (
            "https://raw.githubusercontent.com/rasbt/"
            "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
            "the-verdict.txt"
        )
    
    return download_file(url, destination)