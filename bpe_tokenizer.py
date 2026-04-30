import json
import re
from collections import defaultdict


class BPETokenizer:
    def __init__(self, vocab_path, merges_path):
        self.vocab_path = vocab_path
        self.merges_path = merges_path

        self.token_to_index = {}
        self.index_to_token = {}
        self.merges = []

        self.byte_encoder = {}
        self.byte_decoder = {}

        self._load_vocab()
        self._load_merges()

    # ----------------------
    # Load vocab.json
    # ----------------------
    def _load_vocab(self):
        with open(self.vocab_path, "r", encoding="utf-8") as f:
            self.token_to_index = json.load(f)

        self.index_to_token = {i: t for t, i in self.token_to_index.items()}

    # ----------------------
    # Load merges.txt
    # ----------------------
    def _load_merges(self):
        with open(self.merges_path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()

        for line in lines:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) == 2:
                self.merges.append(tuple(parts))

        self.merge_ranks = {pair: i for i, pair in enumerate(self.merges)}

    # ----------------------
    # Split text into characters (BPE start state)
    # ----------------------
    def _pretokenize(self, text):
        # GPT-style whitespace handling
        text = re.sub(r"\s+", " ", text)
        chars = list(text)
        chars = ["Ġ" if c == " " else c for c in chars]
        return chars

    # ----------------------
    # Apply BPE merges
    # ----------------------
    def _get_pairs(self, tokens):
        pairs = set()
        for i in range(len(tokens) - 1):
            pairs.add((tokens[i], tokens[i + 1]))
        return pairs

    def _merge_tokens(self, tokens):
        while True:
            pairs = self._get_pairs(tokens)

            if not pairs:
                break

            # find best merge (lowest rank)
            best_pair = None
            best_rank = float("inf")

            for pair in pairs:
                if pair in self.merge_ranks:
                    rank = self.merge_ranks[pair]
                    if rank < best_rank:
                        best_rank = rank
                        best_pair = pair

            if best_pair is None:
                break

            new_tokens = []
            i = 0

            while i < len(tokens):
                if (
                    i < len(tokens) - 1
                    and (tokens[i], tokens[i + 1]) == best_pair
                ):
                    new_tokens.append(tokens[i] + tokens[i + 1])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1

            tokens = new_tokens

        return tokens

    # ----------------------
    # Encode text → token IDs
    # ----------------------
    def encode(self, text):
        tokens = self._pretokenize(text)
        tokens = self._merge_tokens(tokens)

        ids = []
        for t in tokens:
            if t in self.token_to_index:
                ids.append(self.token_to_index[t])
            elif "Ġ" + t in self.token_to_index:
                ids.append(self.token_to_index["Ġ" + t])
            else:
                # fallback (prevents crashes)
                continue

        return ids

    # ----------------------
    # Decode token IDs → text
    # ----------------------
    def decode(self, ids):
        tokens = [self.index_to_token[i] for i in ids if i in self.index_to_token]

        text = "".join(tokens)

        # Convert GPT-style spaces back
        text = text.replace("Ġ", " ")

        return text