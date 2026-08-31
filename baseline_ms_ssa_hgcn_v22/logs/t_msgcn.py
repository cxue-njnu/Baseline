import sys, torch
sys.path.insert(0, r'E:\seizure pred\baseline_ms_ssa_hgcn_v22\source_adapted')
from ms_ssa_hgcn_stft_v22.msgcn import MSGCN
from ms_ssa_hgcn_stft_v22.electrode_positions import compute_electrode_positions as cep
adj = cep(18)
print('adj shape', adj.shape, 'finite', bool(torch.isfinite(adj).all()), 'sym', bool(torch.allclose(adj, adj.T)))
print('diag', float(torch.diag(adj).abs().max()))
m = MSGCN(dim=96, num_channels=18, reduction=16, device='cpu')
n = sum(p.numel() for p in m.parameters())
print('MSGCN params', n)
B=2
x = torch.randn(B, 480, 1, 18)
out, gadj, ladjs = m(x)
print('out', out.shape, 'gadj', gadj.shape, 'n_local', len(ladjs), 'local0', ladjs[0].shape)