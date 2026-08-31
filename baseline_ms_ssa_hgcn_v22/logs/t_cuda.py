import sys, torch
sys.path.insert(0, r'E:/seizure pred/baseline_ms_ssa_hgcn_v22/source_adapted')
from ms_ssa_hgcn_stft_v22.network_stft_v22 import MS_SSA_HGCN_STFT_V22
torch.manual_seed(42)
m = MS_SSA_HGCN_STFT_V22(feature_dim=96, input_channels=18, num_bands=5, freq_bins=70, steps=53)
m2 = m.cuda()
x = torch.randn(2, 53, 18, 70).cuda()
y = m2(x)
print('cuda forward ok', tuple(y.shape))
na = any(bool((p.abs() != p.abs()).any()) for p in m2.parameters())
nf = all(torch.isfinite(p).all() for p in m2.parameters())
print('nan', na, 'finite params', nf)