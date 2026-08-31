import sys, torch
sys.path.insert(0, r'E:\seizure pred\baseline_ms_ssa_hgcn_v22\source_adapted')
from ms_ssa_hgcn_stft_v22.network_stft_v22 import MS_SSA_HGCN_STFT_V22
m = MS_SSA_HGCN_STFT_V22(feature_dim=96, input_channels=18, num_bands=5, freq_bins=70, steps=53)
B=2
x = torch.randn(B, 53, 18, 70)
y = m(x)
print('logits', y.shape)
tot = sum(p.numel() for p in m.parameters())
tr  = sum(p.numel() for p in m.parameters() if p.requires_grad)
print('TOTAL_PARAMS', tot, 'TRAINABLE', tr)
for name, mod in [('flb', m.stft_mtfe),('mlafs',m.mlafs),('msgcn',m.msgcn),('classifier',m.classifier)]:
    print(name, sum(p.numel() for p in mod.parameters()))
loss = y.sum()
loss.backward()
print('backward ok')
print('nan', (y != y).any().item(), 'inf', (torch.abs(y) == float('inf')).any().item())