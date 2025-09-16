DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"

DATA_PATH = "data/finaldata.csv" # your dataset path
MODEL_PATH = "models/tiny_gpt_model.pth"
TOKENIZER_PATH = "models/tokenizer.pkl"

# Model
VOCAB_SIZE = 5000
EMBED_DIM = 128
N_HEADS = 4
N_LAYERS = 2
SEQ_LEN = 32

# Training
BATCH_SIZE = 16
LR = 3e-4
EPOCHS = 10
