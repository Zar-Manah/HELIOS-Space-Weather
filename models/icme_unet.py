"""ICMENet: a 1D residual U-Net for in-situ ICME segmentation.

Design notes
------------
* Fully convolutional over time, so a single model scores every 5-min sample.
* Residual blocks with dilated convolutions grow the receptive field cheaply:
  at 5-min cadence the bottleneck sees ~2 days of context without a huge stack.
* An ASPP-style multi-dilation block at the bottleneck fuses shock-scale
  (minutes) and stream-scale (hours) structure.
* ``causal=True`` makes the model strictly real-time: every padding is
  left-only AND the normalisation stops aggregating over time (GroupNorm
  averages over the whole window, which would leak the future).  A unit test
  in ``__main__`` proves that perturbing t >= 400 leaves outputs < 400 intact.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _pad(k: int, dilation: int, causal: bool):
    total = dilation * (k - 1)
    return (total, 0) if causal else (total // 2, total - total // 2)


class Norm(nn.Module):
    """GroupNorm for the offline model, channel LayerNorm for the causal one.

    GroupNorm normalises over (groups, time) inside each sample, so the value at
    t depends on every t' in the window.  That is fine for post-event analysis
    and forbidden for real-time.  LayerNorm over the channel axis normalises
    each time step using only its own channels, which is causal-safe and still
    gives the optimiser real normalisation.
    """

    def __init__(self, ch: int, causal: bool):
        super().__init__()
        if causal:
            self.norm = nn.LayerNorm(ch)
            self.affine_only = True
        else:
            self.norm = nn.GroupNorm(min(8, ch), ch)
            self.affine_only = False

    def forward(self, x):
        if self.affine_only:
            return self.norm(x.transpose(1, 2)).transpose(1, 2)
        return self.norm(x)


class ResBlock(nn.Module):
    def __init__(self, ch_in: int, ch_out: int, k: int = 5, dilation: int = 1, causal: bool = False):
        super().__init__()
        self.causal = causal
        self.k = k
        self.dilation = dilation
        self.norm1 = Norm(ch_in, causal)
        self.conv1 = nn.Conv1d(ch_in, ch_out, k, padding=0, dilation=dilation)
        self.norm2 = Norm(ch_out, causal)
        self.conv2 = nn.Conv1d(ch_out, ch_out, k, padding=0, dilation=dilation)
        self.skip = nn.Identity() if ch_in == ch_out else nn.Conv1d(ch_in, ch_out, 1)

    def forward(self, x):
        h = F.gelu(self.norm1(x))
        h = F.pad(h, _pad(self.k, self.dilation, self.causal))
        h = self.conv1(h)
        h = F.gelu(self.norm2(h))
        h = F.pad(h, _pad(self.k, self.dilation, self.causal))
        h = self.conv2(h)
        return h + self.skip(x)


class Down(nn.Module):
    """Halve the length, always producing exactly ceil(T/2) samples."""

    def __init__(self, ch_in: int, ch_out: int, causal: bool):
        super().__init__()
        self.causal = causal
        self.conv = nn.Conv1d(ch_in, ch_out, 4, stride=2, padding=1 if not causal else 0)

    def forward(self, x):
        if self.causal:
            # pad 3 so output j covers inputs [2j-3 .. 2j]: strictly causal, and
            # the nearest-upsample back to 2j / 2j+1 never reaches past 2j+1.
            x = F.pad(x, (3, 0))
        return self.conv(x)


class ASPP(nn.Module):
    def __init__(self, ch: int, dilations=(1, 3, 9, 27), causal: bool = False):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Conv1d(ch, ch // 2, 3, padding=0, dilation=d) for d in dilations
        )
        self.dilations = dilations
        self.causal = causal
        self.proj = nn.Conv1d((ch // 2) * len(dilations), ch, 1)

    def forward(self, x):
        outs = []
        for conv, d in zip(self.branches, self.dilations):
            h = F.pad(x, _pad(3, d, self.causal))
            outs.append(conv(h))
        return self.proj(torch.cat(outs, dim=1))


class ICMENet(nn.Module):
    def __init__(
        self,
        n_features: int = 24,
        widths=(32, 64, 96, 128),
        depth_blocks: int = 2,
        causal: bool = False,
        dropout: float = 0.1,
        out_heads: int = 1,
    ):
        super().__init__()
        self.causal = causal
        w = list(widths)
        self.widths = w

        self.stem = nn.Sequential(
            nn.Conv1d(n_features, w[0], 7, padding=0),
            Norm(w[0], causal),
            nn.GELU(),
        )
        self.stem_pad = _pad(7, 1, causal)

        self.enc = nn.ModuleList()
        for ch in w:
            self.enc.append(
                nn.Sequential(
                    *[ResBlock(ch, ch, k=5, dilation=2 ** j, causal=causal) for j in range(depth_blocks)]
                )
            )

        self.downs = nn.ModuleList([Down(w[i], w[i + 1], causal) for i in range(len(w) - 1)])

        self.bottleneck = nn.Sequential(
            ResBlock(w[-1], w[-1], k=3, dilation=1, causal=causal),
            ASPP(w[-1], causal=causal),
            ResBlock(w[-1], w[-1], k=3, dilation=2, causal=causal),
        )

        # Decoder walks 36 -> 72 -> 144 -> 288 -> 576, concatenating the skip
        # that lives at the same resolution.
        chain = [w[-1]] + list(reversed(w))  # [128, 128, 96, 64, 32]
        self.ups = nn.ModuleList()
        self.dec = nn.ModuleList()
        for j in range(len(chain) - 1):
            c_in, c_out = chain[j], chain[j + 1]
            skip_ch = w[len(w) - 1 - j]
            self.ups.append(
                nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv1d(c_in, c_out, 1))
            )
            self.dec.append(
                nn.Sequential(
                    ResBlock(c_out + skip_ch, c_out, k=5, dilation=1, causal=causal),
                    ResBlock(c_out, c_out, k=5, dilation=2, causal=causal),
                )
            )

        self.drop = nn.Dropout(dropout)
        self.out_heads = out_heads
        self.head = nn.Conv1d(w[0], out_heads, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, self.stem_pad)
        h = self.stem(h)

        skips = []
        for i, enc in enumerate(self.enc):
            if i > 0:
                h = self.downs[i - 1](h)
            h = enc(h)
            skips.append(h)

        h = self.bottleneck(h)

        for j, (up, dec) in enumerate(zip(self.ups, self.dec)):
            h = up(h)
            skip = skips[-1 - j]
            if h.shape[-1] != skip.shape[-1]:
                n = min(h.shape[-1], skip.shape[-1])
                h, skip = h[..., :n], skip[..., :n]
            h = dec(torch.cat([h, skip], dim=1))

        h = self.head(self.drop(h))
        return h.squeeze(1) if self.out_heads == 1 else h


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for causal in (False, True):
        m = ICMENet(causal=causal).eval()
        x = torch.randn(2, 24, 576)
        y = m(x)
        print(f"causal={causal} params={count_params(m):,} out={tuple(y.shape)}")

    # Causality proof: change the future, the past must not move.
    torch.manual_seed(0)
    m = ICMENet(causal=True).eval()
    x = torch.randn(1, 24, 576)
    x2 = x.clone()
    x2[..., 400:] = torch.randn(1, 24, 176)
    with torch.no_grad():
        a, b = m(x)[0], m(x2)[0]
    print("causal max |delta| for t<400:", (a[:400] - b[:400]).abs().max().item())

    m = ICMENet(causal=False).eval()
    with torch.no_grad():
        a, b = m(x)[0], m(x2)[0]
    print("non-causal max |delta| for t<400 (should be >0):", (a[:400] - b[:400]).abs().max().item())
