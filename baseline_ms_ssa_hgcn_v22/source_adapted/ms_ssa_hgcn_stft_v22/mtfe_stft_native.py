# -*- coding: utf-8 -*-
"""mtfe_stft_native.py - STFT-native MTFE adapter for MS_SSA_HGCN_STFT_V22.

Replaces the raw-EEG MTFE front-end with a spectral/temporal/multiscale decomposition
computed directly on the V2.2 STFT tensor (B, 53, 18, 70).

For each of 5 contiguous frequency bands we produce a (B, 9*3 = 27, 18, 53) tensor from
3 streams: spectral (1x1 conv on freq bins), temporal/SSM (conv + CascadedBilateralSSM),
multiscale (TemporalDownsample + adaptive pool). These feed the author
FeatureSelectionModule(input_dim=27, num_heads=9) verbatim.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .mtfe import CascadedBilateralSSM, TemporalDownsample


class _BandStreamModule(nn.Module):
    """One band: 14 freq bins -> (B,9,18,53) via 3 streams, then concat -> (B,27,18,53)."""
    def __init__(self):
        super().__init__()
        # stream1: spectral (1x1 conv over freq bins -> 9 channels)
        self.spectral_conv = nn.Conv2d(14, 9, kernel_size=(1, 1), bias=False)
        self.spectral_bn = nn.BatchNorm2d(9)
        # stream2: temporal context conv over W (time) + author CascadedBilateralSSM
        self.temporal_conv = nn.Conv2d(14, 9, kernel_size=(1, 5), padding=(0, 2), bias=False)
        self.temporal_bn = nn.BatchNorm2d(9)
        self.ssm = CascadedBilateralSSM(9, 9)
        # stream3: project 14->9 then multiscale temporal downsampling (author TD) + pool back
        self.p3_conv = nn.Conv2d(14, 9, kernel_size=(1, 1), bias=False)
        self.p3_bn = nn.BatchNorm2d(9)
        self.tdown = TemporalDownsample(9, kernel_size=8, stride=8, padding=0)
        self.pool = nn.AdaptiveAvgPool2d((18, 53))
        self.elu = nn.ELU(inplace=False)

    def forward(self, x):
        # x: (B, 14, 18, 53) channels=freq, H=electrode, W=time
        s1 = self.elu(self.spectral_bn(self.spectral_conv(x)))
        s2 = self.elu(self.temporal_bn(self.temporal_conv(x)))
        s2 = self.ssm(s2)
        s3 = self.elu(self.p3_bn(self.p3_conv(x)))
        s3 = self.tdown(s3)
        s3 = self.pool(s3)
        out = torch.cat([s1, s2, s3], dim=1)  # (B, 27, 18, 53)
        return out


class STFTNativeMTFE(nn.Module):
    """STFT (B, T=53, C=18, F=70) -> 5 band tensors each (B,27,18,53)."""
    def __init__(self, freq_bins=70, n_bands=5, steps=53):
        super().__init__()
        self.freq_bins = freq_bins
        self.n_bands = n_bands
        self.steps = steps
        self.bands = nn.ModuleList([_BandStreamModule() for _ in range(n_bands)])

    def forward(self, x):
        # x: (B, T, C, F) = (B, 53, 18, 70)
        B = x.size(0)
        x = x.permute(0, 2, 1, 3)           # (B, C=18, T=53, F=70)
        Fb = self.freq_bins // self.n_bands  # 14
        outs = []
        for b, band_mod in enumerate(self.bands):
            xb = x[:, :, :, b*Fb:(b+1)*Fb]       # (B,18,53,14)
            xb = xb.permute(0, 3, 1, 2).contiguous()  # (B,14,18,53)
            outs.append(band_mod(xb))
        return outs  # list of 5 x (B,27,18,53)