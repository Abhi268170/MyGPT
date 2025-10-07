
# Build a Large Language Model From Scratch

This project provides a comprehensive and educational implementation of a GPT (Generative Pre-trained Transformer) model from scratch in PyTorch. It is designed to be a learning resource for understanding the inner workings of large language models. The implementation is based on the book "Build a Large Language Model From Scratch" by Sebastian Raschka.

## Features

-   **GPT Model Implementation:** A clear and well-documented implementation of the GPT architecture.
-   **Training and Inference Scripts:** Scripts for training the model on a custom dataset and generating text.
-   **Pre-trained GPT-2 Weights:** Support for loading and using pre-trained weights from OpenAI's GPT-2 models.
-   **Modular and Configurable:** The code is organized into modules for data loading, model definition, training, and inference, with easy-to-use configuration files.
-   **Educational Focus:** The code is written with clarity and simplicity in mind, making it an excellent resource for learning about LLMs.

## Project Structure

The project is organized into the following directories:

-   `config/`: Configuration files for the model and training hyperparameters.
-   `data/`: Directory for storing training data.
-   `gpt2/`: Directory for storing downloaded pre-trained GPT-2 model files.
-   `notebooks/`: Jupyter notebooks for experimentation and analysis.
-   `scripts/`: Scripts for downloading data, training the model, and running inference.
-   `src/`: The main source code for the project, organized into sub-modules for data processing, model architecture, training, and inference.
-   `tests/`: Unit tests for the project.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/your-repository.git
    cd your-repository
    ```

2.  **Create a virtual environment:**
    ```bash
    python -m venv .venv
    source .venv/bin/activate
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Download the Data

The training data can be downloaded using the `download_data.py` script:

```bash
python scripts/download_data.py
```

This will download the `the-verdict.txt` file into the `data/` directory.

### 2. Download Pre-trained GPT-2 Weights (Optional)

You can download the pre-trained weights for different GPT-2 model sizes using the `download_pretrained.py` script. For example, to download the weights for the 124M parameter model:

```bash
python scripts/download_pretrained.py --model-size 124M
```

The downloaded files will be stored in the `gpt2/` directory.

### 3. Train the Model

To train the model, use the `train.py` script:

```bash
python scripts/train.py --data-path data/the-verdict.txt --checkpoint-dir checkpoints
```

You can customize the training process by modifying the arguments:

-   `--data-path`: Path to the training data.
-   `--checkpoint-dir`: Directory to save model checkpoints.
-   `--epochs`: Number of training epochs.
-   `--batch-size`: Batch size for training.
-   `--lr`: Learning rate.

### 4. Generate Text (Inference)

To generate text with a trained model, use the `inference.py` script:

```bash
python scripts/inference.py --checkpoint checkpoints/final_model.pth --prompt "Every effort moves you"
```

You can control the text generation process with the following arguments:

-   `--checkpoint`: Path to the model checkpoint.
-   `--prompt`: The starting prompt for text generation.
-   `--max-tokens`: The maximum number of tokens to generate.
-   `--temperature`: The sampling temperature for controlling creativity.
-   `--top-k`: The number of top-k tokens to consider during sampling.

## Configuration

The model and training hyperparameters can be easily modified in the following files:

-   `config/model_config.py`: Defines the architecture of the GPT model, such as the number of layers, heads, and embedding dimensions.
-   `config/training_config.py`: Defines the hyperparameters for the training process, such as the learning rate, batch size, and number of epochs.

## Contributing

Contributions are welcome! If you find any issues or have suggestions for improvements, please open an issue or submit a pull request.

## License

This project is licensed under the MIT License. See the `LICENSE` file for more details.
