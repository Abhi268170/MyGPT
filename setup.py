"""Setup script for GPT-from-scratch package."""

from setuptools import setup, find_packages

setup(
    name="gpt-from-scratch",
    version="0.1.0",
    description="GPT language model implementation from scratch",
    author="Your Name",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "tiktoken>=0.5.0",
        "numpy>=1.24.0",
        "matplotlib>=3.7.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
        ],
    },
)