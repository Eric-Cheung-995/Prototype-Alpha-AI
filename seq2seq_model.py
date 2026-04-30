import torch
import torch.nn as nn
import torch.nn.functional as F


class Seq2SeqHTML(nn.Module):
    def __init__(self, vocab_size, sos_token, eos_token, embed_dim=128, hidden_dim=256):
        super().__init__()

        self.vocab_size = vocab_size
        self.sos_token = sos_token
        self.eos_token = eos_token
        self.hidden_dim = hidden_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # Encoder
        self.encoder = nn.LSTM(embed_dim, hidden_dim, batch_first=True)

        # Decoder
        self.decoder = nn.LSTM(embed_dim, hidden_dim, batch_first=True)

        # Attention
        self.attn = nn.Linear(hidden_dim * 2, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

        self.fc = nn.Linear(hidden_dim * 2, vocab_size)

    def attention(self, hidden, encoder_outputs):

        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]

        hidden = hidden[-1].unsqueeze(1).repeat(1, src_len, 1)

        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))

        attention = self.v(energy).squeeze(2)

        return F.softmax(attention, dim=1)

    def forward(self, src, tgt=None, teacher_forcing_ratio=0.5):

        batch_size = src.size(0)

        src_emb = self.embedding(src)
        encoder_outputs, (hidden, cell) = self.encoder(src_emb)

        outputs = []

        decoder_input = torch.full(
            (batch_size, 1),
            self.sos_token,
            dtype=torch.long,
            device=src.device
        )

        max_len = tgt.size(1) if tgt is not None else 100

        for t in range(max_len):

            dec_emb = self.embedding(decoder_input)

            out, (hidden, cell) = self.decoder(dec_emb, (hidden, cell))
            
            attn_weights = self.attention(hidden, encoder_outputs).unsqueeze(1)
            context = torch.bmm(attn_weights, encoder_outputs)
            
            out = out[:, -1, :]
            combined = torch.cat((out, context.squeeze(1)), dim=1)
            
            pred = self.fc(combined)
            outputs.append(pred.unsqueeze(1))
            
            use_teacher = (
                tgt is not None and torch.rand(1).item() < teacher_forcing_ratio
            )
            
            if use_teacher:
                decoder_input = tgt[:, t].unsqueeze(1)
            else:
                next_token = pred.argmax(dim=1).unsqueeze(1)
            
                # 🔥 EOS STOP CONDITION (ONLY ACTIVE DURING INFERENCE)
                if tgt is None and (next_token == self.eos_token).all():
                    break
            
                decoder_input = next_token

        return torch.cat(outputs, dim=1)