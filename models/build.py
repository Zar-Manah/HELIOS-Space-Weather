"""One place that turns a checkpoint's metadata into a model instance.

Five architectures live here: our residual U-Net (the workhorse of every member
so far), the CNN-LSTM of the benchmark leader, and the three heterogeneous
families that exist to stop the ensemble from being twelve copies of one
inductive bias.

Training and caching both go through ``build`` so a checkpoint is always
reconstructed with the architecture it was trained with, never by guessing from
the tag.
"""
from __future__ import annotations

from icme_cnnlstm import CNNLSTM
from icme_families import ConvNeXtBiLSTM, GatedSSM, ResConformer
from icme_unet import ICMENet

ARCHS = ("unet", "cnnlstm", "resconformer", "gatedssm", "gatedtcn", "convnextlstm")

# Default widths per architecture: the U-Net and CNN-LSTM keep the values every
# existing checkpoint was trained with, the new families get a width that puts
# them in the same 0.5-2.5 M parameter band.
DEFAULT_WIDTHS = {
    "unet": "32,64,96,128",
    "cnnlstm": "64,64,128,128,256",
    "resconformer": "32,64,96,128",
    "gatedssm": "96,128,192",
    "gatedtcn": "96,128,192",
    "convnextlstm": "64,96,128",
}


def build(arch: str, n_features: int, widths, causal: bool = False, out_heads: int = 1):
    """``out_heads=1`` reproduces every existing checkpoint bit for bit.

    ``out_heads=4`` swaps only the final 1x1 convolution, so the trunk, the
    receptive field and the parameter count (minus 3 weights) stay identical to
    the single-head model.  That is deliberate: the multitask run has to be
    comparable with the single-task run it replaces, not a different network.
    """
    if arch == "cnnlstm":
        return CNNLSTM(n_features=n_features, channels=tuple(widths), causal=causal,
                       out_heads=out_heads)
    if arch == "unet":
        return ICMENet(n_features=n_features, widths=tuple(widths), causal=causal,
                       out_heads=out_heads)
    if arch == "resconformer":
        return ResConformer(n_features=n_features, widths=tuple(widths), causal=causal,
                            out_heads=out_heads)
    if arch == "gatedtcn":
        from icme_families import GatedTCN
        return GatedTCN(n_features=n_features, widths=widths, causal=causal,
                        out_heads=out_heads)
    if arch == "gatedssm":
        return GatedSSM(n_features=n_features, widths=tuple(widths), causal=causal,
                        out_heads=out_heads)
    if arch == "convnextlstm":
        return ConvNeXtBiLSTM(n_features=n_features, widths=tuple(widths), causal=causal,
                              out_heads=out_heads)
    raise ValueError(f"unknown arch {arch!r}; expected one of {ARCHS}")
