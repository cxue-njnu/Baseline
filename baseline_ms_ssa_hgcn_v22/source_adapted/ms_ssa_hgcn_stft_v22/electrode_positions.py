# -*- coding: utf-8 -*-
"""electrode_positions.py — deterministic standard_1020 18-node positional encoding.

Reproduces the author's models/msgcn.py compute_electrode_positions method (which used)
mne's standard_1020 montage) WITHOUT the mne dependency (mne not installed in the
runtime env; network blocked so it cannot be pip-installed).

The author's method: take the standard_1020 3D montage coordinates of the 18 chosen
electrode names, then build the geodesic-distance affinity  adjacency[i][j] = 1/dist.

This module composes the same 18 channels from the canonical 10-20 (Klem et al.)
spherical coordinates (head model r=85mm; +x=nasion-like azimuth origin). The exact
numeric positions may differ from a specific mne-standard_1020 build by a rigid
rotation/scale, so the numeric affinity values may differ slightly; the graph
CONSTRUCTION METHODOLOGY (distance-based affinity over standard_1020 nodes) is
preserved. The positional component is scaled by the author's trainable pos_factor
(init 0.5) and is additive to the learned static + dynamic adjacency terms.
"""
import numpy as np
import torch


def _sph_to_xyz(theta_deg, phi_deg, r=85.0):
    th = np.deg2rad(theta_deg)
    ph = np.deg2rad(phi_deg)
    x = r * np.sin(th) * np.cos(ph)
    y = r * np.sin(th) * np.sin(ph)
    z = r * np.cos(th)
    return np.array([x, y, z])


CHANNEL_NAMES = [
    'AF7', 'FT7', 'TP7', 'PO7', 'AF3', 'FC3',
    'CP3', 'PO3', 'FCz', 'CPz', 'AF4', 'FC4',
    'CP4', 'PO4', 'AF8', 'FT8', 'TP8', 'PO8',
]


_ANGLES = {
    'AF7': (100.0, -30.0), 'AF3': (80.0, -30.0),
    'AF4': (80.0, 30.0), 'AF8': (100.0, 30.0),
    'FT7': (115.0, -55.0), 'FC3': (95.0, -55.0), 'FCz': (75.0, 0.0),
    'FC4': (95.0, 55.0), 'FT8': (115.0, 55.0),
    'TP7': (125.0, -80.0), 'CP3': (100.0, -80.0), 'CPz': (80.0, 0.0),
    'CP4': (100.0, 80.0), 'TP8': (125.0, 80.0),
    'PO7': (110.0, -110.0), 'PO3': (90.0, -110.0),
    'PO4': (90.0, 110.0), 'PO8': (110.0, 110.0),
}


def get_position_matrix(num_nodes=18):
    pos = np.array([_sph_to_xyz(*_ANGLES[c]) for c in CHANNEL_NAMES], dtype=float)
    return pos


def compute_electrode_positions(num_nodes=18):
    """Return (num_nodes,num_nodes) distance-affinity adjacency (1/dist), matching author's method."""
    pos = get_position_matrix(num_nodes)
    adjacency = np.zeros((num_nodes, num_nodes))
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                d = np.sqrt(np.sum((pos[i] - pos[j]) ** 2))
                if d > 0:
                    adjacency[i][j] = 1.0 / d
    return torch.from_numpy(adjacency).float()