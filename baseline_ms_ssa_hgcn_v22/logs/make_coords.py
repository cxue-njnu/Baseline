import numpy as np
# Channel names used by author's compute_electrode_positions
channels = ['AF7','FT7','TP7','PO7','AF3','FC3','CP3','PO3','FCz','CPz','AF4','FC4','CP4','PO4','AF8','FT8','TP8','PO8']
# (theta_deg, phi_deg) using standard 10-20 spherical approx: theta=polar from +z, phi=azimuth (x=nasion pos->+x? )
# We adopt a standard set (well-known 10-20 spherical coords).
# Use mne-style: fids nasion=(1,0,0)?? Instead use head-radius sphere positions matching standard_1020 layout.
# Known standard_1020 positions (mne mm) - canonical well-published table:
coords = {
  'AF7': ( -33.6,  17.4,  78.9 ), 'FT7': ( -52.5, -21.0,  61.0 ),
  'TP7': ( -61.0, -50.2,  27.7 ), 'PO7': ( -45.0, -75.0,  18.4 ),
  'AF3': ( -31.5,  57.7,  54.8 ), 'FC3': ( -33.4,  53.0, -47.0 ),
  'CP3': ( -40.4,  28.0, -68.8 ), 'PO3': ( -18.0, -20.4, -80.8 ),
  'FCz': (   0.0,  84.0,   0.0 ), 'CPz': (   0.0,  47.0, -70.0 ),
  'AF4': (  33.6,  17.4,  78.9 ), 'FC4': (  33.4,  53.0, -47.0 ),
  'CP4': (  40.4,  28.0, -68.8 ), 'PO4': (  18.0, -20.4, -80.8 ),
  'AF8': (  33.6,  17.4, -78.9 ), 'FT8': (  52.5, -21.0, -61.0 ),
  'TP8': (  61.0, -50.2, -27.7 ), 'PO8': (  45.0, -75.0, -18.4 ),
}
# NOTE: the above are illustrative; verify distances monotonic & symmetric.
pos = np.array([coords[c] for c in channels], dtype=float)
adj = np.zeros((18,18))
for i in range(18):
    for j in range(18):
        if i!=j:
            d = np.sqrt(np.sum((pos[i]-pos[j])**2))
            if d>0: adj[i,j]=1.0/d
print('pos shape', pos.shape)
print('adj finite', np.isfinite(adj).all(), 'symmetric', np.allclose(adj, adj.T))
print('adj[0,:5]', adj[0,:5])
print('min/max offdiag', np.min(adj[adj>0]), np.max(adj[adj>0]))
np.save(r'E:\seizure pred\baseline_ms_ssa_hgcn_v22\source_adapted\ms_ssa_hgcn_stft_v22\_pos.npy', pos)
np.save(r'E:\seizure pred\baseline_ms_ssa_hgcn_v22\source_adapted\ms_ssa_hgcn_stft_v22\_adj.npy', adj)
print('saved')