# -*- coding: utf-8 -*-
"""dataset_v22.py — PyTorch dataset over V2.2 feature stores (STFT input only).

Resolves each clip_id to its row in the HDF5 STFT stores (V2.2 incremental or V2.1 reused,
resolved relative to the package root). Applies a TRAIN-only normalizer lazily.
Returns per item: stft (53,18,70) float32, label int, clip_id, case_id, edf_file.
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset


def clip_basename(edf_file):
    return os.path.splitext(os.path.basename(edf_file))[0]


def resolve_store_path(root, case_id, edf_file, source):
    base = clip_basename(edf_file)
    if source == 'V2_2_INCREMENTAL':
        return os.path.join(root, 'v2_2_literature_aligned', 'incremental_features', case_id, base + '.h5')
    return os.path.join(root, "features", case_id, base + ".h5")


def build_feature_lookup(root, want_clip_ids, rows_by_id):
    import csv
    idx = os.path.join(root, "v2_2_literature_aligned", "feature_index", "feature_index_v2_2.csv")
    lookup = {}
    want = set(want_clip_ids)
    with open(idx, 'r') as fh:
        rd = csv.DictReader(fh)
        for row in rd:
            c = row['clip_id']
            if c in want and c not in lookup:
                src = row.get('feature_source', 'V2_1_REUSED')
                st = resolve_store_path(root, row['case_id'], row['edf_file'], src)
                lookup[c] = (st, int(float(row['feature_row'])))
    return lookup


class STFTFeatureDataset(Dataset):
    def __init__(self, records, feature_lookup, normalizer=None, stores=None):
        self.records = list(records)
        self.lookup = feature_lookup
        self.normalizer = normalizer  # dict 'mean'/'std' arrays (70,) or None
        self.stores = stores if stores is not None else {}

    def _open(self, path):
        import h5py
        if path not in self.stores:
            self.stores[path] = h5py.File(path, 'r')
        return self.stores[path]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        cid = r['clip_id']
        store_path, row = self.lookup.get(cid, (None, None))
        if store_path is None or not os.path.exists(store_path):
            raise FileNotFoundError('store missing for %s' % cid)
        f = self._open(store_path)
        stft = f['stft'][row].astype(np.float32)
        if self.normalizer is not None:
            stft = (stft - self.normalizer['mean']) / self.normalizer['std']
        label = int(f['label'][row] if 'label' in f else r['label'])
        return (torch.from_numpy(stft), label, r['clip_id'], r['case_id'], r['edf_file'])


def stream_train_stats(records, lookup, stores=None):
    import h5py
    s = np.zeros(70, dtype=np.float64); sq = np.zeros(70, dtype=np.float64); n = 0
    cache = stores if stores is not None else {}
    def open_(p):
        if p not in cache: cache[p] = h5py.File(p, 'r')
        return cache[p]
    for r in records:
        cid = r['clip_id']
        sp, row = lookup.get(cid, (None, None))
        if sp is None: raise FileNotFoundError(cid)
        a = open_(sp)['stft'][row].astype(np.float64)
        s += a.sum(axis=(0, 1)); sq += (a * a).sum(axis=(0, 1)); n += a.shape[0] * a.shape[1]
    mean = s / n
    var = np.maximum(sq / n - mean * mean, 1e-12)
    std = np.sqrt(var)
    return {'mean': mean.astype(np.float32), 'std': std.astype(np.float32)}, cache