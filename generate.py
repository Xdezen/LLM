import torch
from models.tiny_gpt import TinyGPT
from utils.tokenizer import SimpleTokenizer
import pickle
import config

# --------------------------
# Device
# --------------------------
DEVICE = config.DEVICE

# --------------------------
# Load tokenizer
# --------------------------
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

vocab_size = config.VOCAB_SIZE  # Use the VOCAB_SIZE from config

# Pad tokenizer vocabulary to match checkpoint
if vocab_size < 5000:
    print(f"⚠️ Padding tokenizer vocab size from {vocab_size} to 5000")
    for i in range(vocab_size, 5000):
        tokenizer.vocab[f"<pad_{i}>"] = i
    vocab_size = 5000

# --------------------------
# Load model
# --------------------------
model = TinyGPT(
    vocab_size=vocab_size,
    embed_dim=config.EMBED_DIM,
    n_heads=config.N_HEADS,
    n_layers=config.N_LAYERS,
    seq_len=config.SEQ_LEN
).to(DEVICE)

try:
    model.load_state_dict(torch.load("tiny_gpt_model.pth", map_location=DEVICE))
    model.eval()
    print("✅ Model loaded successfully")
except Exception as e:
    print("⚠️ Could not load model:", e)
    exit()

# --------------------------
# User prompt
# --------------------------
prompt = input("Enter your prompt: ")

# Tokenize and clamp tokens
encoded_tokens = tokenizer.encode(prompt)
clamped_tokens = [min(max(0, i), vocab_size - 1) for i in encoded_tokens]
print("Encoded Tokens:", encoded_tokens)
print("Clamped Tokens:", clamped_tokens)
print("Vocab Size:", vocab_size)

context = torch.tensor([clamped_tokens], dtype=torch.long).to(DEVICE)

# --------------------------
# Generate
# --------------------------
try:
    out = model.generate(context, max_new_tokens=50)
    print("✨ Generated:", tokenizer.decode(out[0].tolist()))
except Exception as e:
    print("⚠️ Generation failed:", e)
