import torch
import torch.nn as nn
import torch.nn.functional as F


class Seq2SeqAI(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        hidden_size=256,
        num_layers=1,
        sos_token=0,
        eos_token=1,
        dropout=0.2
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.sos_token = sos_token
        self.eos_token = eos_token

        # Embedding
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # Encoder
        self.encoder = nn.LSTM(
            embed_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Decoder
        self.decoder = nn.LSTM(
            embed_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Attention (CRITICAL ADDITION)
        self.attn = nn.Linear(hidden_size * 2, hidden_size)
        self.attn_v = nn.Linear(hidden_size, 1, bias=False)

        # Output
        self.fc_out = nn.Linear(hidden_size * 2, vocab_size)

        self.dropout = nn.Dropout(dropout)

    def attention(self, hidden, encoder_outputs):
        # hidden: (layers, batch, hidden)
        hidden = hidden[-1].unsqueeze(1)  # (batch, 1, hidden)

        seq_len = encoder_outputs.size(1)
        hidden = hidden.repeat(1, seq_len, 1)

        energy = torch.tanh(
            self.attn(torch.cat((hidden, encoder_outputs), dim=2))
        )

        attn = self.attn_v(energy).squeeze(2)

        return F.softmax(attn, dim=1)

    def forward(self, encoder_input, decoder_input):
        # Encode
        enc_emb = self.embedding(encoder_input)
        encoder_outputs, (hidden, cell) = self.encoder(enc_emb)

        dec_emb = self.embedding(decoder_input)

        outputs = []

        for t in range(dec_emb.size(1)):
            input_t = dec_emb[:, t:t+1, :]

            out, (hidden, cell) = self.decoder(input_t, (hidden, cell))

            # Attention
            attn_weights = self.attention(hidden, encoder_outputs).unsqueeze(1)
            context = torch.bmm(attn_weights, encoder_outputs)

            out = self.dropout(out[:, -1, :])

            combined = torch.cat((out, context.squeeze(1)), dim=1)

            logits = self.fc_out(combined)

            outputs.append(logits.unsqueeze(1))

        return torch.cat(outputs, dim=1)