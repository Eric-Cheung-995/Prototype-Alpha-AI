import torch
import torch.nn as nn


class SimpleAI(nn.Module):
    def __init__(self, input_size=256, hidden1=384, hidden2=192,
             num_classes=10, vocab_size=None, embed_dim=128):

        super(SimpleAI, self).__init__()

        self.input_size = input_size
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        # ----------------------
        # Sequence embedding (ONLY used if vocab is provided)
        # ----------------------
        if vocab_size is not None:
            self.embedding = nn.Embedding(vocab_size, embed_dim)
            lstm_input_size = embed_dim
        else:
            self.embedding = None
            lstm_input_size = input_size

        # ----------------------
        # Memory layer
        # ----------------------
        self.memory = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden1,
            batch_first=True
        )

        # ----------------------
        # Decision layers
        # ----------------------
        self.fc = nn.Sequential(
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, num_classes)
        )

    def pad_input(self, x):
        current_size = x.size(-1)

        if current_size < self.input_size:
            padding = self.input_size - current_size
            pad = torch.zeros(x.size(0), padding, device=x.device)
            x = torch.cat((x, pad), dim=1)

        elif current_size > self.input_size:
            x = x[:, :self.input_size]

        return x

    def forward(self, x, hidden=None):

        # ----------------------
        # VISION PATH (unchanged behavior)
        # ----------------------
        if self.embedding is None:
            if len(x.shape) > 2:
                x = x.view(x.size(0), -1)

            x = self.pad_input(x)
            x = x.unsqueeze(1)

        # ----------------------
        # SEQUENCE PATH (NEW CORRECT LOGIC)
        # ----------------------
        else:
            # x: (batch, seq_len)
            if x.dtype != torch.long:
                x = x.long()

            x = self.embedding(x)  # (batch, seq_len, embed_dim)

        # ----------------------
        # LSTM
        # ----------------------
        x, hidden = self.memory(x, hidden)

        x = x[:, -1, :]

        output = self.fc(x)

        return output, hidden