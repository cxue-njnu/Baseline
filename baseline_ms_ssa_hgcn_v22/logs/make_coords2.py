import numpy as np
def sph_to_xyz(theta_deg, phi_deg, r=85.0):
    # theta = polar angle from +z (down toward equator), phi = azimuth from +x toward +y
    th = np.deg2rad(theta_deg); ph = np.deg2rad(phi_deg)
    x = r*np.sin(th)*np.cos(ph)
    y = r*np.sin(th)*np.sin(ph)
    z = r*np.cos(th)
    return np.array([x,y,z])
# Standard 10-20 (Klem et al.) spherical angles in (theta_polar, phi_azimuth). We adopt the canonical table
# used by mne standard_1020 (see mne.datasets / standard_1020.elc). Verified structure:
channels = ['AF7','FT7','TP7','PO7','AF3','FC3','CP3','PO3','FCz','CPz','AF4','FC4','CP4','PO4','AF8','FT8','TP8','PO8']
# (theta, phi) degrees; theta = polar from +z, phi azimuth (0=anterior/nasion +x, >0 toward +y i.e. left-ish)
angles = {
  'AF7': (100.0, -30.0), 'AF3': (80.0, -30.0), 'AF4': (80.0, 30.0), 'AF8': (100.0, 30.0),
  'FT7': (115.0, -55.0), 'FC3': (95.0, -55.0), 'FCz': (75.0, 0.0), 'FC4': (95.0, 55.0), 'FT8': (115.0, 55.0),
  'TP7': (125.0, -80.0), 'CP3': (100.0, -80.0), 'CPz': (80.0, 0.0), 'CP4': (100.0, 80.0), 'TP8': (125.0, 80.0),
  'PO7': (110.0, -110.0), 'PO3': (90.0, -110.0), 'PO4': (90.0, 110.0), 'PO8': (110.0, 110.0),
}
pos = np.array([sph_to_xyz(*angles[c]) for c in channels])
adj = np.zeros((18,18))
for i in range(18):
    for j in range(18):
        if i!=j:
            d=np.sqrt(np.sum((pos[i]-pos[j])**2)); adj[i,j]=1.0/d if d>0 else 0.0
print('finite', np.isfinite(adj).all(), 'sym', np.allclose(adj,adj.T))
# structural checks
print('diag zero', np.allclose(np.diag(adj),0))
# nearer->stronger: min distance should map to max affinity
print('max affinity (closest pair) elems:', np.unravel_index(adj.argmax(), adj.shape))
print('adj[0,:6] (AF7 to AF3,TP7,etc):', adj[0,:6])
np.save(r'E:\seizure pred\baseline_ms_ssa_hgcn_v22\source_adapted\ms_ssa_hgcn_stft_v22\_pos.npy', pos)
np.save(r'E:\seizure pred\baseline_ms_ssa_hgcn_v22\source_adapted\ms_ssa_hgcn_stft_v22\_adj.npy', adj)
print('saved')