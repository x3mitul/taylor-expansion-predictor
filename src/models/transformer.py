"""
TransformerSeq2Seq model for Taylor expansion prediction.
Architecture: 6 enc + 6 dec layers, 8 heads, d_model=512, d_ff=2048
Pre-LayerNorm, sinusoidal positional encoding, tied embedding weights.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2


class SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class TransformerSeq2Seq(nn.Module):
    def __init__(self, vocab_size, d_model=512, nhead=8, n_enc=6, n_dec=6,
                 d_ff=2048, dropout=0.1, max_len=512):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        self.pe = SinusoidalPE(d_model, max_len, dropout)
        self.embed_scale = math.sqrt(d_model)

        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                               dim_feedforward=d_ff, dropout=dropout,
                                               batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_enc,
                                             norm=nn.LayerNorm(d_model))

        dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead,
                                               dim_feedforward=d_ff, dropout=dropout,
                                               batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_dec,
                                             norm=nn.LayerNorm(d_model))

        self.output_proj = nn.Linear(d_model, vocab_size, bias=False)
        self.output_proj.weight = self.embedding.weight  # tied weights
        self._init_params()

    def _init_params(self):
        for p in self.parameters():
            if p.dim() > 1 and p is not self.embedding.weight:
                nn.init.xavier_uniform_(p)

    def _embed(self, ids):
        return self.pe(self.embedding(ids) * self.embed_scale)

    def encode(self, src):
        pad = (src == PAD_IDX)
        return self.encoder(self._embed(src), src_key_padding_mask=pad), pad

    def decode_step(self, tgt, memory, mem_pad):
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1), device=tgt.device)
        tgt_pad = (tgt == PAD_IDX)
        out = self.decoder(self._embed(tgt), memory, tgt_mask=tgt_mask,
                           tgt_key_padding_mask=tgt_pad, memory_key_padding_mask=mem_pad)
        return self.output_proj(out)

    def forward(self, src, tgt):
        memory, src_pad = self.encode(src)
        return self.decode_step(tgt, memory, src_pad)

    @torch.no_grad()
    def predict(self, src, max_len=150):
        self.eval()
        memory, mem_pad = self.encode(src)
        bs = src.size(0)
        decoded = torch.full((bs, 1), SOS_IDX, dtype=torch.long, device=src.device)
        finished = torch.zeros(bs, dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            logits = self.decode_step(decoded, memory, mem_pad)
            next_tok = logits[:, -1, :].argmax(dim=-1).masked_fill(finished, PAD_IDX)
            decoded = torch.cat([decoded, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == EOS_IDX)
            if finished.all():
                break
        return decoded[:, 1:]

    @torch.no_grad()
    def beam_search(self, src, beam_size=10, max_len=150, length_penalty=1.0):
        """Returns list of top-k (score, token_sequence) tuples, sorted by score."""
        self.eval()
        assert src.size(0) == 1
        memory, mem_pad = self.encode(src)
        mem_b = memory.repeat(beam_size, 1, 1)
        pad_b = mem_pad.repeat(beam_size, 1)
        live_seqs = torch.full((beam_size, 1), SOS_IDX, dtype=torch.long, device=src.device)
        live_scores = torch.zeros(beam_size, device=src.device)
        live_scores[1:] = -1e9
        finished = []
        for _ in range(max_len):
            logits = self.decode_step(live_seqs, mem_b, pad_b)
            lp = F.log_softmax(logits[:, -1, :], dim=-1)
            scores = live_scores.unsqueeze(1) + lp
            V = scores.size(1)
            flat = scores.reshape(-1)
            topk = min(beam_size * 2, flat.size(0))
            top_s, top_i = flat.topk(topk)
            new_seqs, new_scores = [], []
            for s, bi, ti in zip(top_s, top_i // V, top_i % V):
                nt = ti.item()
                ns = torch.cat([live_seqs[bi:bi+1], torch.tensor([[nt]], device=src.device)], dim=1)
                if nt == EOS_IDX:
                    finished.append((s.item() / ((ns.size(1) - 1) ** length_penalty), ns.squeeze(0)))
                else:
                    new_seqs.append(ns)
                    new_scores.append(s)
                if len(new_seqs) == beam_size:
                    break
            if not new_seqs or len(finished) >= beam_size:
                break
            live_seqs = torch.cat(new_seqs, dim=0)
            live_scores = torch.stack(new_scores)
            ab = live_seqs.size(0)
            mem_b = memory.repeat(ab, 1, 1)
            pad_b = mem_pad.repeat(ab, 1)
        if not finished:
            best_idx = live_scores.argmax()
            return [(live_scores[best_idx].item(), live_seqs[best_idx, 1:])]
        finished.sort(key=lambda x: x[0], reverse=True)
        return finished
