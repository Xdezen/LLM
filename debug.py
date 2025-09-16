import torch
import pandas as pd
from models.tiny_gpt import TinyGPT
from utils.tokenizer import SimpleTokenizer
import config

# ----------------------------
# Load captions + tokenizer
# ----------------------------
df = pd.read_csv("data/finaldata.csv")
captions = df["description"].astype(str).tolist()
all_text = " ".join(captions)

# Create tokenizer
tokenizer = SimpleTokenizer(all_text)
if hasattr(tokenizer, "stoi"):
    vocab_size = len(tokenizer.stoi)
else:
    vocab_size = config.VOCAB_SIZE

print(f"Tokenizer vocab size: {vocab_size}")

# ----------------------------
# Load model
# ----------------------------
model = TinyGPT(vocab_size, config.EMBED_DIM, config.N_HEADS,
                config.N_LAYERS, config.SEQ_LEN).to(config.DEVICE)

try:
    model.load_state_dict(torch.load("tiny_gpt_model.pth", map_location=config.DEVICE))
    print("✅ Model loaded successfully")
except Exception as e:
    print("⚠️ Could not load model:", e)

model.eval()

# ----------------------------
# User input & tokenization
# ----------------------------
user_input = input("Enter prompt: ")

# Split input into words (or simple tokens)
words = user_input.split()

# Encode each word
encoded_tokens = tokenizer.encode(user_input)
print("Token IDs:", encoded_tokens)

# Check which tokens are OOV
oov_words = []
for word, token_id in zip(words, encoded_tokens):
    if token_id >= vocab_size:
        oov_words.append(word)

if oov_words:
    print("⚠️ OOV words detected:", oov_words)
else:
    print("✅ All words are in vocab")

print("Max token ID:", max(encoded_tokens))
print("Vocab size used in model:", vocab_size)

# Clamp tokens to avoid embedding errors
clamped_tokens = [i if i < vocab_size else 0 for i in encoded_tokens]
context = torch.tensor([clamped_tokens], dtype=torch.long).to(config.DEVICE)

# ----------------------------
# Generate
# ----------------------------
try:
    out = model.generate(context, max_new_tokens=20)
    print("✨ Generated:", tokenizer.decode(out[0].tolist()))
except Exception as e:
    print("⚠️ Generation failed:", e)
