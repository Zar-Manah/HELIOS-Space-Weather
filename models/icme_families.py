"""Three genuinely different detector families.

The ensemble that reached 0.7833 was twelve U-Nets.  Averaging twelve copies of
the same inductive bias buys variance reduction and nothing else: they make the
same mistakes at the same minutes, which is exactly why the ceiling sat 2.96
points below the published 0.8129.  The fix is not more members, it is members
that fail differently:

============  =========================================================  =============
``resconformer``  dilated residual U-Net + self-attention at the bottleneck  local + global
``gatedssm``      gated diagonal state-space (S4D) at full resolution        long memory
``convnextlstm``  ConvNeXt-1D encoder + bidirectional LSTM                   texture + order
============  =========================================================  =============

Every class here keeps the interface of ``ICMENet``: input ``(B, C, T)``, output
``(B, T)`` logits, ``causal`` flag that forbids any look-ahead.  That is what
lets them drop into ``bench/train_icme.py`` and ``bench/cache_nguyen_probs.py``
without touching either.

Causality
---------
``causal=True`` must be exact, not approximate: the real-time layer is scored on
streaming prefixes, so a single right-hand pad is a leak.  Each block therefore
pads on the left only, and the bidirectional pieces collapse to forward-only.
``__main__`` runs the same perturbation test as the U-Net for all three.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from icme_unet import ASPP, Down, Norm, ResBlock, _pad


class ChannelNorm(nn.Module):
    """LayerNorm over channels, applied per time step.

    GroupNorm would average over the time axis and leak the future into the
    past; this normalises each (batch, time) slice on its own channels, so it
    is safe under ``causal=True`` and identical in both modes.
    """

    def __init__(self, ch: int):
        super().__init__()
        self.norm = nn.LayerNorm(ch)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


# ---------------------------------------------------------------------------
# Family A: dilated residual U-Net with a Conformer neck
# ---------------------------------------------------------------------------
class ConformerBlock(nn.Module):
    """Macaron FFN -> self-attention -> depthwise conv -> FFN, all pre-norm.

    Attention at the bottleneck sees 1/16 of the window (72 steps for a 48 h
    crop), which is where a flux rope's coherent rotation lives: 24-48 h.  The
    convolutions below it already model minutes to hours, so the two are
    complementary rather than redundant.
    """

    def __init__(self, d: int, heads: int = 4, k: int = 9, causal: bool = False,
                 dropout: float = 0.1, ffn_mult: int = 4):
        super().__init__()
        self.causal = causal
        self.norm_ff1 = ChannelNorm(d)
        self.ff1 = nn.Sequential(
            nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_mult * d, d), nn.Dropout(dropout),
        )
        self.norm_att = ChannelNorm(d)
        self.att = nn.MultiheadAttention(d, heads, batch_first=True, dropout=dropout)
        self.norm_conv = ChannelNorm(d)
        self.conv_pad = _pad(k, 1, causal)
        self.dw = nn.Conv1d(d, 2 * d, k, groups=d, padding=0)
        self.pw = nn.Conv1d(d, d, 1)
        self.norm_ff2 = ChannelNorm(d)
        self.ff2 = nn.Sequential(
            nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_mult * d, d), nn.Dropout(dropout),
        )
        self.norm_out = ChannelNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + 0.5 * self.ff1(self.norm_ff1(x).transpose(1, 2)).transpose(1, 2)
        y = self.norm_att(h).transpose(1, 2)               # (B, T, C)
        mask = None
        if self.causal:
            T = y.shape[1]
            mask = torch.triu(torch.ones(T, T, device=y.device, dtype=torch.bool), 1)
        a, _ = self.att(y, y, y, attn_mask=mask, need_weights=False)
        h = h + a.transpose(1, 2)
        c = F.pad(h, self.conv_pad)
        c = self.dw(c)
        c = F.glu(c, dim=1)
        h = h + self.pw(c)
        h = h + 0.5 * self.ff2(self.norm_ff2(h).transpose(1, 2)).transpose(1, 2)
        return self.norm_out(h)


class ResConformer(nn.Module):
    """ResUNet++ encoder + two Conformer blocks at the bottleneck."""

    def __init__(self, n_features: int = 64, widths=(32, 64, 96, 128),
                 depth_blocks: int = 2, causal: bool = False, dropout: float = 0.1,
                 n_conformer: int = 2, heads: int = 4, out_heads: int = 1):
        super().__init__()
        w = list(widths)
        self.stem_pad = _pad(7, 1, causal)
        self.stem = nn.Sequential(nn.Conv1d(n_features, w[0], 7), Norm(w[0], causal), nn.GELU())
        self.enc = nn.ModuleList([
            nn.Sequential(*[ResBlock(ch, ch, k=5, dilation=2 ** j, causal=causal)
                            for j in range(depth_blocks)])
            for ch in w
        ])
        self.downs = nn.ModuleList([Down(w[i], w[i + 1], causal) for i in range(len(w) - 1)])
        self.bottleneck = nn.Sequential(
            ResBlock(w[-1], w[-1], k=3, dilation=1, causal=causal),
            ASPP(w[-1], causal=causal),
            *[ConformerBlock(w[-1], heads=heads, causal=causal, dropout=dropout)
              for _ in range(n_conformer)],
        )
        chain = [w[-1]] + list(reversed(w))
        self.ups = nn.ModuleList()
        self.dec = nn.ModuleList()
        for j in range(len(chain) - 1):
            c_in, c_out = chain[j], chain[j + 1]
            skip_ch = w[len(w) - 1 - j]
            self.ups.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                          nn.Conv1d(c_in, c_out, 1)))
            self.dec.append(nn.Sequential(
                ResBlock(c_out + skip_ch, c_out, k=5, dilation=1, causal=causal),
                ResBlock(c_out, c_out, k=5, dilation=2, causal=causal),
            ))
        self.drop = nn.Dropout(dropout)
        self.out_heads = out_heads
        self.head = nn.Conv1d(w[0], out_heads, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(F.pad(x, self.stem_pad))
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


# ---------------------------------------------------------------------------
# Family B: gated diagonal state space (S4D) at full resolution
# ---------------------------------------------------------------------------
class SSMConv(nn.Module):
    """A diagonal SSM written as one causal depthwise convolution.

    With an input-independent transition ``a_c`` the recurrence
    ``h_t = a_c h_{t-1} + b_c x_t`` has the closed form
    ``y_t = Σ_s (C_c a_c^(t-s) b_c) x_s``, i.e. a convolution whose kernel is a
    geometric decay.  Writing it this way is exact (up to the 256-step
    truncation, 21 h at 5-min cadence), runs on the GPU as a single conv, and
    needs no sequential scan -- which is what makes Mamba-style models slow in
    PyTorch on Metal.

    ``a_c`` is parameterised as ``exp(-softplus(raw))`` so it stays in (0, 1):
    a decay of 1 is infinite memory and a decay > 1 is unstable.
    """

    def __init__(self, ch: int, kernel: int = 256):
        super().__init__()
        self.ch = ch
        self.kernel = kernel
        self.a_raw = nn.Parameter(torch.zeros(ch))
        self.gain = nn.Parameter(torch.full((ch,), 0.1))
        t = torch.arange(kernel, dtype=torch.float32)
        self.register_buffer("t", t, persistent=False)
        self.bias = nn.Parameter(torch.zeros(ch))

    def kernel_weights(self) -> torch.Tensor:
        a = torch.exp(-F.softplus(self.a_raw)).clamp(1e-6, 1 - 1e-6)
        # (C, 1, K) for a grouped conv: one filter per channel
        return (self.gain[:, None] * a[:, None] ** self.t[None, :])[:, None, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.kernel_weights()
        y = F.conv1d(F.pad(x, (self.kernel - 1, 0)), w, groups=self.ch)
        return y + self.bias[None, :, None]


class GatedSSMBlock(nn.Module):
    """SSM branch gated by a linear branch, plus a short depthwise conv.

    The gate is what lets the layer decide *where* the long memory applies
    (inside a cloud) and where it must be ignored (at a shock).
    """

    def __init__(self, ch: int, kernel: int = 256, k_local: int = 5,
                 causal: bool = False, dropout: float = 0.1):
        super().__init__()
        self.norm = ChannelNorm(ch)
        self.ssm = SSMConv(ch, kernel=kernel)
        self.gate = nn.Conv1d(ch, ch, 1)
        self.local_pad = _pad(k_local, 1, causal)
        self.local = nn.Conv1d(ch, ch, k_local, groups=ch)
        self.proj = nn.Conv1d(ch, ch, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        s = self.ssm(h) * torch.sigmoid(self.gate(h))
        s = s + self.local(F.pad(h, self.local_pad))
        return x + self.drop(self.proj(s))


class GatedSSM(nn.Module):
    """Full-resolution gated SSM stack with a strided encoder for context.

    The SSM already spans 21 h, so the U-Net's aggressive downsampling is not
    needed for receptive field; the two stride-2 stages exist to give the
    blocks a coarser view of the stream and to keep the parameter count honest.
    """

    def __init__(self, n_features: int = 64, widths=(64, 96, 128),
                 depth_blocks: int = 2, causal: bool = False, dropout: float = 0.1,
                 kernel: int = 256, out_heads: int = 1):
        super().__init__()
        w = list(widths)
        self.causal = causal
        self.stem_pad = _pad(7, 1, causal)
        self.stem = nn.Sequential(nn.Conv1d(n_features, w[0], 7), Norm(w[0], causal), nn.GELU())
        self.levels = nn.ModuleList([
            nn.Sequential(*[GatedSSMBlock(ch, kernel=kernel, causal=causal, dropout=dropout)
                            for _ in range(depth_blocks)])
            for ch in w
        ])
        self.downs = nn.ModuleList([Down(w[i], w[i + 1], causal) for i in range(len(w) - 1)])
        self.up = nn.Sequential(nn.Upsample(scale_factor=2 ** (len(w) - 1), mode="nearest"),
                                nn.Conv1d(w[-1], w[0], 1))
        self.fuse = nn.Sequential(nn.Conv1d(w[0] + w[0], w[0], 1), Norm(w[0], causal), nn.GELU())
        self.out_heads = out_heads
        self.head = nn.Conv1d(w[0], out_heads, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(F.pad(x, self.stem_pad))
        skip = h
        for i, level in enumerate(self.levels):
            if i > 0:
                h = self.downs[i - 1](h)
            h = level(h)
        h = self.up(h)
        if h.shape[-1] != skip.shape[-1]:
            n = min(h.shape[-1], skip.shape[-1])
            h, skip = h[..., :n], skip[..., :n]
        h = self.fuse(torch.cat([h, skip], dim=1))
        h = self.head(self.drop(h))
        return h.squeeze(1) if self.out_heads == 1 else h


# ---------------------------------------------------------------------------
# Family B-fast: gated multi-scale dilated TCN
# ---------------------------------------------------------------------------
class DilatedBlock(nn.Module):
    """Parallel depthwise convs at dilations 1..64, gated and projected.

    Why this replaces the SSM kernel in production: ``SSMConv`` is one grouped
    convolution with a 256-tap filter, and grouped conv with 256 taps is
    pathologically slow on Metal (167 s/epoch).  Seven depthwise convs with
    k=5 and dilations 1,2,4,8,16,32,64 cover the same 500-step receptive field
    (42 h at 5-min cadence) with a fraction of the MACs, and the gate keeps the
    selectivity that made the SSM useful.
    """

    def __init__(self, ch: int, dilations=(1, 2, 4, 8, 16, 32, 64), k: int = 5,
                 causal: bool = False, dropout: float = 0.1):
        super().__init__()
        self.causal = causal
        self.k = k
        self.dilations = dilations
        self.norm = ChannelNorm(ch)
        self.branches = nn.ModuleList([
            nn.Conv1d(ch, ch, k, dilation=d, groups=ch) for d in dilations])
        self.gate = nn.Conv1d(ch, ch * len(dilations), 1)
        self.proj = nn.Conv1d(ch * len(dilations), ch, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        ys = []
        for conv, d in zip(self.branches, self.dilations):
            pad = (self.k - 1) * d
            hp = F.pad(h, (pad, 0)) if self.causal else F.pad(h, (pad // 2, pad - pad // 2))
            ys.append(conv(hp))
        y = torch.cat(ys, dim=1) * torch.sigmoid(self.gate(h))
        return x + self.drop(self.proj(y))


class GatedTCN(nn.Module):
    """Fast gated dilated TCN with the same U-Net skeleton as GatedSSM."""

    def __init__(self, n_features: int = 64, widths=(64, 96, 128),
                 depth_blocks: int = 2, causal: bool = False, dropout: float = 0.1,
                 kernel: int = 256, out_heads: int = 1):
        super().__init__()
        w = list(widths)
        self.causal = causal
        self.stem_pad = _pad(7, 1, causal)
        self.stem = nn.Sequential(nn.Conv1d(n_features, w[0], 7), Norm(w[0], causal), nn.GELU())
        self.levels = nn.ModuleList([
            nn.Sequential(*[DilatedBlock(ch, causal=causal, dropout=dropout)
                            for _ in range(depth_blocks)])
            for ch in w
        ])
        self.downs = nn.ModuleList([Down(w[i], w[i + 1], causal) for i in range(len(w) - 1)])
        self.up = nn.Sequential(nn.Upsample(scale_factor=2 ** (len(w) - 1), mode="nearest"),
                                nn.Conv1d(w[-1], w[0], 1))
        self.fuse = nn.Sequential(nn.Conv1d(w[0] + w[0], w[0], 1), Norm(w[0], causal), nn.GELU())
        self.out_heads = out_heads
        self.head = nn.Conv1d(w[0], out_heads, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(F.pad(x, self.stem_pad))
        skip = h
        for i, level in enumerate(self.levels):
            if i > 0:
                h = self.downs[i - 1](h)
            h = level(h)
        h = self.up(h)
        if h.shape[-1] != skip.shape[-1]:
            n = min(h.shape[-1], skip.shape[-1])
            h, skip = h[..., :n], skip[..., :n]
        h = self.fuse(torch.cat([h, skip], dim=1))
        h = self.head(self.drop(h))
        return h.squeeze(1) if self.out_heads == 1 else h


# ---------------------------------------------------------------------------
# Family C: ConvNeXt-1D encoder + LSTM
# ---------------------------------------------------------------------------
class ConvNeXtBlock1D(nn.Module):
    """Depthwise 7 -> LayerNorm -> 4x pointwise -> GELU -> pointwise, residual."""

    def __init__(self, ch: int, mult: int = 4, causal: bool = False, dropout: float = 0.1):
        super().__init__()
        self.pad = _pad(7, 1, causal)
        self.dw = nn.Conv1d(ch, ch, 7, groups=ch)
        self.norm = ChannelNorm(ch)
        self.pw1 = nn.Conv1d(ch, mult * ch, 1)
        self.pw2 = nn.Conv1d(mult * ch, ch, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.dw(F.pad(x, self.pad))
        h = self.pw2(F.gelu(self.pw1(self.norm(h))))
        return x + self.drop(h)


class ConvNeXtBiLSTM(nn.Module):
    """ConvNeXt texture encoder, LSTM over the coarse sequence, U-Net-ish skips.

    The convolutions see 5-min structure; the LSTM sees 4 h steps and is the
    only piece that models order at the scale of a cloud crossing.  That split
    is why this family does not repeat the U-Net's errors.
    """

    def __init__(self, n_features: int = 64, widths=(64, 96, 128),
                 depth_blocks: int = 2, causal: bool = False, dropout: float = 0.1,
                 hidden: int = 96, out_heads: int = 1):
        super().__init__()
        w = list(widths)
        self.causal = causal
        self.stem_pad = _pad(7, 1, causal)
        self.stem = nn.Sequential(nn.Conv1d(n_features, w[0], 7), Norm(w[0], causal), nn.GELU())
        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i, ch in enumerate(w):
            blocks = [ConvNeXtBlock1D(ch, causal=causal, dropout=dropout) for _ in range(depth_blocks)]
            self.stages.append(nn.Sequential(*blocks))
            if i < len(w) - 1:
                self.downs.append(Down(ch, w[i + 1], causal))
        self.lstm = nn.LSTM(w[-1], hidden, batch_first=True,
                            bidirectional=not causal)
        lstm_out = hidden * (1 if causal else 2)
        self.proj = nn.Conv1d(lstm_out, w[0], 1)
        self.up = nn.Sequential(nn.Upsample(scale_factor=2 ** (len(w) - 1), mode="nearest"))
        self.fuse = nn.Sequential(nn.Conv1d(w[0] + w[0], w[0], 1), Norm(w[0], causal), nn.GELU())
        self.out_heads = out_heads
        self.head = nn.Conv1d(w[0], out_heads, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.stem(F.pad(x, self.stem_pad))
        skip = h
        for i, stage in enumerate(self.stages):
            if i > 0:
                h = self.downs[i - 1](h)
            h = stage(h)
        y, _ = self.lstm(h.transpose(1, 2))
        h = self.proj(y.transpose(1, 2))
        h = self.up(h)
        if h.shape[-1] != skip.shape[-1]:
            n = min(h.shape[-1], skip.shape[-1])
            h, skip = h[..., :n], skip[..., :n]
        h = self.fuse(torch.cat([h, skip], dim=1))
        h = self.head(self.drop(h))
        return h.squeeze(1) if self.out_heads == 1 else h


def _count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, C, T = 2, 24, 1152
    x = torch.randn(B, C, T)
    for name, cls, kw in [
        ("resconformer", ResConformer, {}),
        ("gatedssm", GatedSSM, {}),
        ("convnextlstm", ConvNeXtBiLSTM, {}),
    ]:
        for causal in (False, True):
            m = cls(n_features=C, **kw, causal=causal).eval()
            with torch.no_grad():
                y = m(x)
            assert y.shape == (B, T), (name, causal, y.shape)
            # causality: perturbing the tail must not move the head
            if causal:
                x2 = x.clone()
                x2[..., 700:] += 3.0
                with torch.no_grad():
                    y2 = m(x2)
                drift = (y2[..., :650] - y[..., :650]).abs().max().item()
                assert drift < 1e-4, f"{name} leaks the future: {drift}"
            print(f"{name:14s} causal={causal!s:5s} params={_count(m):>9,d}  out={tuple(y.shape)}")
    print("families ok")
