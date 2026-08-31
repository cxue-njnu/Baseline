import sys, torch
sys.path.insert(0, r'E:\seizure pred\baseline_ms_ssa_hgcn_v22\source_adapted')
from ms_ssa_hgcn_stft_v22.mtfe import StateSpaceLayer, CascadedBilateralSSM, TemporalDownsample
print('imports ok')
B=2
x = torch.randn(B, 9, 18, 53)
ssl = StateSpaceLayer(feature_dim=9, state_dim=32)
y = ssl(x)
print('SSL out', y.shape)
cb = CascadedBilateralSSM(9, 9)
z = cb(x)
print('CB out', z.shape)
td = TemporalDownsample(9, kernel_size=4, stride=4, padding=0)
w = td(x)
print('TD out', w.shape)