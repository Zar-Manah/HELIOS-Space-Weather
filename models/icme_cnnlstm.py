"""CNN-LSTM: the architecture of the current leader on this benchmark.

Li et al. (2025) reach F1 0.8129 on the same 230 events with a CNN feature
extractor followed by a 64-unit LSTM over a 288-step (24 h) window.  Every
member of our ensemble so far is the same residual U-Net, so the members share
one inductive bias no matter how many we train.  Adding the leader's own
architecture is the cheapest source of genuinely different mistakes, and
averaging different mistakes is what the ensemble is for.

Layout
------
    stem conv  ->  4 strided conv blocks (x16 downsample)  ->  BiLSTM
                ->  4 upsample+skip blocks                  ->  1x1 head

The strided convolutions give the LSTM an 18-step sequence for a 24 h window:
long enough to model the passage of a magnetic cloud, short enough for the
recurrence to see the whole event.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1, k: int = 5):
        super().__init__()
        self.norm = nn.GroupNorm(min(8, c_in), c_in)
        self.conv = nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2)

    def forward(self, x):
        return self.conv(F.gelu(self.norm(x)))


class CNNLSTM(nn.Module):
    def __init__(self, n_features: int = 60, channels=(64, 64, 128, 128, 256),
                 lstm_hidden: int = 64, causal: bool = False, dropout: float = 0.1,
                 out_heads: int = 1):
        super().__init__()
        assert not causal, "the CNN-LSTM member is trained offline only"
        self.causal = False
        self.widths = list(channels)
        c = list(channels)

        self.stem = nn.Sequential(nn.Conv1d(n_features, c[0], 7, padding=3),
                                  nn.GroupNorm(min(8, c[0]), c[0]), nn.GELU())

        self.enc = nn.ModuleList()
        prev = c[0]
        for ch in c:
            self.enc.append(Block(prev, ch, stride=2))
            prev = ch

        self.lstm = nn.LSTM(ch, lstm_hidden, num_layers=1, batch_first=True,
                            bidirectional=True)
        self.bridge = nn.Conv1d(2 * lstm_hidden, c[-1], 1)

        self.dec = nn.ModuleList()
        chain = list(reversed(c))  # 256, 128, 128, 64, 64
        for j in range(len(chain) - 1):
            c_in = chain[j] if j else chain[0]
            skip = chain[j + 1]
            self.dec.append(Block(c_in + skip, skip, stride=1))

        self.drop = nn.Dropout(dropout)
        self.out_heads = out_heads
        self.head = nn.Conv1d(c[0], out_heads, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        skips = []
        for enc in self.enc:
            h = enc(h)
            skips.append(h)

        seq, _ = self.lstm(h.transpose(1, 2))
        h = self.bridge(seq.transpose(1, 2))

        for j, dec in enumerate(self.dec):
            h = F.interpolate(h, scale_factor=2, mode="nearest")
            skip = skips[-2 - j]
            if h.shape[-1] != skip.shape[-1]:
                n = min(h.shape[-1], skip.shape[-1])
                h, skip = h[..., :n], skip[..., :n]
            h = dec(torch.cat([h, skip], dim=1))

        h = F.interpolate(h, size=x.shape[-1], mode="nearest")
        h = self.head(self.drop(h))
        return h.squeeze(1) if self.out_heads == 1 else h


if __name__ == "__main__":
    m = CNNLSTM(n_features=60).eval()
    x = torch.randn(2, 60, 288)
    print("params:", sum(p.numel() for p in m.parameters() if p.requires_grad))
    print("out:", tuple(m(x).shape))
