import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from models.tiny_gpt import TinyGPT
from utils.tokenizer import SimpleTokenizer
import config
import pickle

# --------------------------
# Device
# --------------------------
DEVICE = config.DEVICE

# --------------------------
# Load data
# --------------------------
df = pd.read_csv("./data/finaldata.csv")
captions = df["description"].astype(str).tolist()
all_text = " ".join(captions)

# --------------------------
# Tokenizer
# --------------------------
tokenizer = SimpleTokenizer(all_text, vocab_size=config.VOCAB_SIZE)

# Save tokenizer for later
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

# Encode all captions
encoded_captions = [tokenizer.encode(c) for c in captions]

# Pad/truncate to SEQ_LEN
SEQ_LEN = config.SEQ_LEN
def pad_seq(seq):
    if len(seq) > SEQ_LEN:
        return seq[:SEQ_LEN]
    return seq + [0]*(SEQ_LEN - len(seq))

inputs = torch.tensor([pad_seq(e) for e in encoded_captions], dtype=torch.long)

# --------------------------
# Model
# --------------------------
model = TinyGPT(
    vocab_size=config.VOCAB_SIZE,
    embed_dim=config.EMBED_DIM,
    n_heads=config.N_HEADS,
    n_layers=config.N_LAYERS,
    seq_len=config.SEQ_LEN
).to(DEVICE)

# --------------------------
# Optimizer + Loss
# --------------------------
optimizer = optim.Adam(model.parameters(), lr=config.LR)
criterion = nn.CrossEntropyLoss()

# --------------------------
# Training loop
vocab_size = config.VOCAB_SIZE
BATCH_SIZE = config.BATCH_SIZE
EPOCHS = config.EPOCHS

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for i in range(0, len(inputs), BATCH_SIZE):
        batch = inputs[i:i+BATCH_SIZE].to(DEVICE)
        optimizer.zero_grad()
        logits = model(batch)
        # Shift logits and targets for next-token prediction
        logits = logits[:, :-1, :].reshape(-1, vocab_size)
        targets = batch[:, 1:].reshape(-1)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {total_loss/((len(inputs)+BATCH_SIZE-1)//BATCH_SIZE):.4f}")

# --------------------------
# Save model
# --------------------------
torch.save(model.state_dict(), "tiny_gpt_model.pth")
print("✅ Model saved as tiny_gpt_model.pth")
