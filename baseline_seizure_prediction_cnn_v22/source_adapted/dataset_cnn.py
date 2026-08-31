# -*- coding: utf-8 -*-
"""dataset_cnn.py — PyTorch dataset over V2.2 feature stores, shaped for the 3D-CNN.

Reuses the V2.2 STFT store layout ((N,53,18,70)=(sample,time,channel,freq)) exactly like
dataset_v22.py, and re-shapes each sample into the CNN's channels_first 5D tensor
(1, C=18, T=53, F=70) so the author's 3D conv operates over (channel, time, freq).

Normalization: TRAIN-only per-fold, computed by stream_train_stats, applied elementwise.
Returns per item: cnn_input (1,18,53,70) float32, label int, clip_id, case_id, edf_file.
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


def to_cnn_tensor(stft_sample):
    """stft_sample: (T=53, C=18, F=70) -> (1, C, T, F).
    Permute (T,C,F) -> (C,T,F) then add the singleton input-channel axis."""
    return stft_sample.transpose(1, 0, 2)[None, ...]          # (C, T, F) then -> (1,C,T,F)


def preload_split(records, feature_lookup, normalizer, stores=None, order=None):
    """Preload a split's STFT features into memory as one (N,1,C,T,F) float32 array.

    `records` are the fold split rows; `feature_lookup` maps clip_id -> (store_path,row).
    `normalizer` (dict mean/std over freq bins) is applied while reading. The returned array
    is contiguous so each __getitem__ is a pure in-memory slice (~µs) instead of a 2.4 ms
    HDF5 random read. This is a pure performance optimization: the data values, order,
    normalization and labels are identical to the lazy HDF5 path.
    """
    import h5py
    cache = stores if stores is not None else {}
    N = len(records)
    labs = np.empty(N, dtype=np.int64)
    arr = None
    for i, r in enumerate(records):
        cid = r['clip_id']
        sp, row = feature_lookup.get(cid, (None, None))
        if sp is None or not os.path.exists(sp):
            raise FileNotFoundError('store missing for %s' % cid)
        f = cache.setdefault(sp, h5py.File(sp, 'r'))
        stft = f['stft'][row].astype(np.float32)          # (T,C,F)
        if arr is None:
            T, C, F = stft.shape
            arr = np.empty((N, T, C, F), dtype=np.float32)
        if normalizer is not None:
            stft = (stft - normalizer['mean']) / normalizer['std']
        arr[i] = stft
        labs[i] = int(f['label'][row] if 'label' in f else r['label'])
    # (N,T,C,F) -> (N,C,T,F) -> (N,1,C,T,F), contiguous
    x = np.ascontiguousarray(arr.transpose(0, 2, 1, 3))[:, None, :, :, :]
    return x, labs, cache


def preload_train_and_stats(records, feature_lookup, stores=None):
    """Single HDF5 pass over the TRAIN split that both (a) computes frequency-bin
    normalization stats and (b) preloads the train features, avoiding a double read.

    Returns (norm, Xmem, Ymem, cache): norm dict mean/std (70,), and the preloaded
    (N,1,C,T,F) array / labels for the train split.
    """
    import h5py
    cache = stores if stores is not None else {}
    N = len(records)
    arr = None
    labs = np.empty(N, dtype=np.int64)
    s = np.zeros(70, dtype=np.float64); sq = np.zeros(70, dtype=np.float64); n = 0
    for i, r in enumerate(records):
        cid = r['clip_id']
        sp, row = feature_lookup.get(cid, (None, None))
        if sp is None:
            raise FileNotFoundError(cid)
        f = cache.setdefault(sp, h5py.File(sp, 'r'))
        a = f['stft'][row].astype(np.float32)             # (53,18,70)=(T,C,F)
        if arr is None:
            T, C, F = a.shape
            arr = np.empty((N, T, C, F), dtype=np.float32)
        arr[i] = a
        labs[i] = int(f['label'][row] if 'label' in f else r['label'])
        sa = a.astype(np.float64)
        s += sa.sum(axis=(0, 1)); sq += (sa * sa).sum(axis=(0, 1)); n += sa.shape[0] * sa.shape[1]
    mean = (s / n); var = np.maximum(sq / n - mean * mean, 1e-12); std = np.sqrt(var)
    norm = {'mean': mean.astype(np.float32), 'std': std.astype(np.float32)}
    arr = (arr - norm['mean']) / norm['std']
    x = np.ascontiguousarray(arr.transpose(0, 2, 1, 3))[:, None, :, :, :]
    return norm, x, labs, cache


class STFTFeatureDataset(Dataset):
    def __init__(self, records, feature_lookup, normalizer=None, stores=None, Xmem=None, Ymem=None):
        self.records = list(records)
        self.lookup = feature_lookup
        self.normalizer = normalizer  # dict 'mean'/'std' arrays (70,) applied over freq axis
        self.stores = stores if stores is not None else {}
        # Optional preloaded buffers (N,1,C,T,F) float32 / (N,) labels — fast in-memory path.
        self.Xmem = Xmem
        self.Ymem = Ymem

    def _open(self, path):
        import h5py
        if path not in self.stores:
            self.stores[path] = h5py.File(path, 'r')
        return self.stores[path]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        # Fast path: in-memory preloaded buffers (avoids per-sample HDF5 reads).
        if self.Xmem is not None:
            return (torch.from_numpy(self.Xmem[idx]), int(self.Ymem[idx]),
                    self.records[idx]['clip_id'], self.records[idx]['case_id'], self.records[idx]['edf_file'])
        # Lazy HDF5 path (used when not preloaded).
        r = self.records[idx]
        cid = r['clip_id']
        store_path, row = self.lookup.get(cid, (None, None))
        if store_path is None or not os.path.exists(store_path):
            raise FileNotFoundError('store missing for %s' % cid)
        f = self._open(store_path)
        stft = f['stft'][row].astype(np.float32)   # (53,18,70) (time,channel,freq)
        if self.normalizer is not None:
            stft = (stft - self.normalizer['mean']) / self.normalizer['std']
        label = int(f['label'][row] if 'label' in f else r['label'])
        x = to_cnn_tensor(stft)                     # (1,18,53,70)
        return (torch.from_numpy(x), label, r['clip_id'], r['case_id'], r['edf_file'])


def stream_train_stats(records, lookup, stores=None):
    import h5py
    s = np.zeros(70, dtype=np.float64); sq = np.zeros(70, dtype=np.float64); n = 0
    cache = stores if stores is not None else {}
    def open_(p):
        if p not in cache:
            cache[p] = h5py.File(p, 'r')
        return cache[p]
    for r in records:
        cid = r['clip_id']
        sp, row = lookup.get(cid, (None, None))
        if sp is None:
            raise FileNotFoundError(cid)
        a = open_(sp)['stft'][row].astype(np.float64)     # (53,18,70)
        s += a.sum(axis=(0, 1))
        sq += (a * a).sum(axis=(0, 1))
        n += a.shape[0] * a.shape[1]
    mean = s / n
    var = np.maximum(sq / n - mean * mean, 1e-12)
    std = np.sqrt(var)
    return {'mean': mean.astype(np.float32), 'std': std.astype(np.float32)}, cache
