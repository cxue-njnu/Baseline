import sys, torch
sys.path.insert(0, r'E:\seizure pred\baseline_ms_ssa_hgcn_v22\source_adapted')
from ms_ssa_hgcn_stft_v22.mlafs import FeatureSelectionModule
from ms_ssa_hgcn_stft_v22 import msgcn
from ms_ssa_hgcn_stft_v22.msgcn import MSGCN
# Build the ClassificationHead equivalent: author's is inside network.py (not copied); replicate from network.py
import torch.nn as nn
class ClassificationHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(96*5, 48, kernel_size=(1,1), stride=1, padding=(0,0), bias=True)
        self.bn1 = nn.BatchNorm2d(48)
        self.conv2 = nn.Conv2d(48, 2, kernel_size=(1,1), stride=1, padding=(0,0), bias=True)
        self.elu = nn.ELU(inplace=False)
    def forward(self, x):
        x = self.conv1(x); x = self.elu(x); out = self.conv2(x); return out
# Test FeatureSelectionModule with our planned band shape (B,27,18,53)
fsm = FeatureSelectionModule(input_dim=27, num_heads=9, output_dim=96)
feats = [torch.randn(2,27,18,53) for _ in range(5)]
out = fsm(feats)
print('fsm out', out.shape)  # expect (2, 480, 18, 1)
# then reshape per network.py: (B,96,5,18)->(B,96*5,1,18)
B=2
o2 = out.view(B, 96, 5, 18).permute(0,1,3,2).contiguous().view(B, 96*5, 1, 18)
print('reshaped', o2.shape)
m = MSGCN(dim=96, num_channels=18, reduction=16, device='cpu')
graph_out, gadj, ladjs = m(o2)
print('graph_out', graph_out.shape)
clf = ClassificationHead()
logits = clf(graph_out)
print('logits', logits.shape)