import torch
from torch.utils.data import Dataset

class CaptionDataset(Dataset):
    def __init__(self, captions, tokenizer, seq_len):
        self.captions = captions
        self.tokenizer = tokenizer
        self.seq_len = seq_len

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        tokens = self.tokenizer.encode(self.captions[idx])
        tokens = tokens[:self.seq_len]
        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)
        return x, y
