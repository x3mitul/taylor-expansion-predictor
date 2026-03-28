"""
LSTMSeq2Seq baseline model for Taylor expansion prediction.
3-layer encoder-decoder LSTM with attention, hidden_dim=512.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2


class LSTMSeq2Seq(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, num_layers=3, dropout=0.3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.encoder = nn.LSTM(embed_dim, hidden_dim, num_layers,
                               batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.decoder = nn.LSTM(embed_dim + hidden_dim, hidden_dim, num_layers,
                               batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.output_proj = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def encode(self, src):
        embedded = self.dropout(self.embedding(src))
        enc_out, (h, c) = self.encoder(embedded)
        return enc_out, h, c

    def attend(self, dec_hidden, enc_out):
        # dec_hidden: (B, H), enc_out: (B, T, H)
        dec_exp = dec_hidden.unsqueeze(1).expand_as(enc_out)
        energy = self.attention(torch.cat([dec_exp, enc_out], dim=-1)).squeeze(-1)
        weights = F.softmax(energy, dim=-1)
        context = (weights.unsqueeze(2) * enc_out).sum(dim=1)
        return context

    def forward(self, src, tgt):
        enc_out, h, c = self.encode(src)
        embedded_tgt = self.dropout(self.embedding(tgt[:, :-1]))
        outputs = []
        for t in range(embedded_tgt.size(1)):
            context = self.attend(h[-1], enc_out)
            dec_in = torch.cat([embedded_tgt[:, t:t+1], context.unsqueeze(1)], dim=-1)
            dec_out, (h, c) = self.decoder(dec_in, (h, c))
            outputs.append(self.output_proj(dec_out.squeeze(1)))
        return torch.stack(outputs, dim=1)

    @torch.no_grad()
    def predict(self, src, max_len=150):
        self.eval()
        enc_out, h, c = self.encode(src)
        bs = src.size(0)
        token = torch.full((bs,), SOS_IDX, dtype=torch.long, device=src.device)
        predictions = []
        finished = torch.zeros(bs, dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            embedded = self.dropout(self.embedding(token.unsqueeze(1)))
            context = self.attend(h[-1], enc_out)
            dec_in = torch.cat([embedded, context.unsqueeze(1)], dim=-1)
            dec_out, (h, c) = self.decoder(dec_in, (h, c))
            logits = self.output_proj(dec_out.squeeze(1))
            token = logits.argmax(dim=-1).masked_fill(finished, PAD_IDX)
            predictions.append(token)
            finished = finished | (token == EOS_IDX)
            if finished.all():
                break
        return torch.stack(predictions, dim=1)
