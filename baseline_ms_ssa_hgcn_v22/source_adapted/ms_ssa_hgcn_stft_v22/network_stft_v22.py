# -*- coding: utf-8 -*-
"""network_stft_v22.py — MS_SSA_HGCN_STFT_V22 full model.

STFT-native, protocol-aligned reimplementation of MS-SSA-HGCN under the V2.2 unified
event-LOSO protocol (Owner decision STFT_ONLY_AUTHOR_METHOD_MATCHING).

Pipeline (author mapping):
    STFT (B,53,18,70)
      -> STFTNativeMTFE             (replaces raw-EEG MTFE front-end: spectral/temporal/
                                       state-space + multiscale, five band features)
      -> FeatureSelectionModule     (author ./mlafs.py, verbatim) five-band sparse attention
      -> reshape (as author network.py)
      -> MSGCN                      (author ./msgcn.py, verbatim) local electrode graphs +
                                       global cross-band graph
      -> ClassificationHead         (author ./network.py, verbatim)
      -> logits (B,2)

The only architectural change is the MTFE front-end (raw-EEG -> STFT-native). All
downstream modules reuse the author source with no functional change (mne dependency in
msgcn.py replaced by a deterministic standard_1020 positional table; see that file).
"""
import torch
import torch.nn as nn
from .mtfe_stft_native import STFTNativeMTFE
from .mlafs import FeatureSelectionModule
from .msgcn import MSGCN


class ClassificationHead(nn.Module):
    """Author's ClassificationHead from network.py, verbatim."""
    def __init__(self):
        super(ClassificationHead, self).__init__()
        self.conv1 = nn.Conv2d(96 * 5, 48, kernel_size=(1, 1), stride=1, padding=(0, 0), bias=True)
        self.bn1 = nn.BatchNorm2d(48)
        self.conv2 = nn.Conv2d(48, 2, kernel_size=(1, 1), stride=1, padding=(0, 0), bias=True)
        self.elu = nn.ELU(inplace=False)
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=1)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # NOTE: author's ClassificationHead applies conv1 then conv2 directly (ELU defined
        # but unused in forward). We preserve the author behavior verbatim.
        x = self.conv1(x)
        output = self.conv2(x)
        return output


class MS_SSA_HGCN_STFT_V22(nn.Module):
    def __init__(self, feature_dim=96, input_channels=18, num_bands=5,
                 freq_bins=70, steps=53, feature_dim_band=27):
        super(MS_SSA_HGCN_STFT_V22, self).__init__()
        self.feature_dim = feature_dim
        self.input_channels = input_channels
        self.num_bands = num_bands
        self.freq_bins = freq_bins
        self.steps = steps

        # STFT-native front-end replacing raw-EEG MTFE
        self.stft_mtfe = STFTNativeMTFE(freq_bins=freq_bins, n_bands=num_bands, steps=steps)

        # Author multi-level sparse attention (input_dim = 27 from 3-stream concat, num_heads=9)
        self.mlafs = FeatureSelectionModule(input_dim=feature_dim_band, num_heads=9, output_dim=feature_dim)

        # Author hierarchical graph (local electrode + global cross-band), dim=96, 18 nodes
        self.msgcn = MSGCN(dim=feature_dim, num_channels=input_channels, reduction=16, device='cpu')

        self.classifier = ClassificationHead()
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=1)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1)

    def forward(self, x):
        # x: (B, 53, 18, 70) STFT
        band_features = self.stft_mtfe(x)          # list of 5 x (B,27,18,53)
        mlafs_output = self.mlafs(band_features)   # (B, 96*5, 18, 1)

        batch_size = mlafs_output.size(0)
        # author reshape: (B,96,5,18) -> (B,96*5,1,18)
        mlafs_output = mlafs_output.view(batch_size, self.feature_dim, self.num_bands, self.input_channels)
        mlafs_output = mlafs_output.permute(0, 1, 3, 2).contiguous()
        mlafs_output = mlafs_output.view(batch_size, self.feature_dim * self.num_bands, 1, self.input_channels)

        graph_output, global_adj, local_adjs = self.msgcn(mlafs_output)
        predictions = self.classifier(graph_output).squeeze()
        return predictions