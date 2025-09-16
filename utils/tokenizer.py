class SimpleTokenizer:
    def __init__(self, text, vocab_size=None):
        chars = sorted(list(set(text)))
        self.vocab = {ch: i for i, ch in enumerate(chars)}
        self.reverse_vocab = {i: ch for ch, i in self.vocab.items()}

        # Pad the vocabulary to match the model's VOCAB_SIZE
        if vocab_size and len(self.vocab) < vocab_size:
            for i in range(len(self.vocab), vocab_size):
                self.vocab[f"<pad_{i}>"] = i
            self.reverse_vocab = {i: ch for ch, i in self.vocab.items()}

    def encode(self, text):
        return [self.vocab.get(ch, 0) for ch in text]  # Default to 0 for OOV

    def decode(self, tokens):
        return "".join([self.reverse_vocab.get(t, "") for t in tokens])
