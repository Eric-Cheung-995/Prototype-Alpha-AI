import torch
import os

class VocabManager:
    def __init__(self, path):
        self.path = path
        self.token_to_index = None
        self.index_to_token = None

    def load_or_create(self, tokens=None):

        SPECIAL_TOKENS = ["<PAD>", "<SOS>", "<EOS>"]
        #SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<SOS>", "<EOS>"] 

        # ----------------------
        # Load existing vocab
        # ----------------------
        if os.path.exists(self.path):
            self.token_to_index = torch.load(self.path)
            self.index_to_token = {i: t for t, i in self.token_to_index.items()}

            # 🔥 PATCH: ensure special tokens exist even in old files
            for tok in SPECIAL_TOKENS:
                if tok not in self.token_to_index:
                    new_index = len(self.token_to_index)
                    self.token_to_index[tok] = new_index

            self.index_to_token = {i: t for t, i in self.token_to_index.items()}

            return self.token_to_index

        # ----------------------
        # Create new vocab
        # ----------------------
        if tokens is None:
            tokens = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")

        # 🔥 FORCE include special tokens ALWAYS
        all_tokens = set(tokens)
        all_tokens.update(SPECIAL_TOKENS)

        vocab = SPECIAL_TOKENS + sorted(all_tokens - set(SPECIAL_TOKENS))

        self.token_to_index = {t: i for i, t in enumerate(vocab)}
        self.index_to_token = {i: t for t, i in self.token_to_index.items()}

        torch.save(self.token_to_index, self.path)

        return self.token_to_index