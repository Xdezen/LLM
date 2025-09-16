# LLM Project

## Overview
This project implements a lightweight GPT-like language model (TinyGPT) for text generation. The model is trained on a custom dataset and supports tokenization, training, and text generation functionalities.

## Features
- **Custom Tokenizer**: A simple tokenizer for encoding and decoding text.
- **TinyGPT Model**: A lightweight transformer-based model for text generation.
- **Training Pipeline**: Train the model on a custom dataset.
- **Text Generation**: Generate text based on a given prompt.

## Project Structure
```
LLM/
├── config.py          # Configuration file for model and training parameters
├── debug.py           # Debugging script for testing the model
├── generate.py        # Script for generating text using the trained model
├── train.py           # Training script for the TinyGPT model
├── requirements.txt   # Python dependencies
├── tiny_gpt_model.pth # Pretrained model checkpoint
├── tokenizer.pkl      # Serialized tokenizer
├── data/
│   └── finaldata.csv  # Training dataset
├── models/
│   ├── __init__.py
│   └── tiny_gpt.py    # TinyGPT model implementation
├── utils/
│   ├── __init__.py
│   ├── dataset.py     # Dataset utilities
│   └── tokenizer.py   # Tokenizer implementation
└── __pycache__/       # Cached Python files
```

## Setup

### Prerequisites
- Python 3.8+
- PyTorch

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/Xdezen/LLM.git
   cd LLM
   ```
2. Create a virtual environment and activate it:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate  # On Windows
   source .venv/bin/activate  # On macOS/Linux
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training
To train the model, run:
```bash
python train.py
```
Ensure the dataset (`finaldata.csv`) is present in the `data/` directory.

### Text Generation
To generate text using the trained model, run:
```bash
python generate.py
```
Enter a prompt when prompted, and the model will generate text based on the input.

### Debugging
To debug the model or tokenizer, use:
```bash
python debug.py
```

## Configuration
Modify `config.py` to adjust model and training parameters:
- `DEVICE`: Device to use (`cpu` or `cuda`)
- `VOCAB_SIZE`: Vocabulary size
- `EMBED_DIM`: Embedding dimension
- `N_HEADS`: Number of attention heads
- `N_LAYERS`: Number of transformer layers
- `SEQ_LEN`: Maximum sequence length
- `EPOCHS`: Number of training epochs
- `BATCH_SIZE`: Training batch size
- `LR`: Learning rate

## Contributing
Contributions are welcome! Feel free to open issues or submit pull requests.
