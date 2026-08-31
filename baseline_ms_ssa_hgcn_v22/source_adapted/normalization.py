# -*- coding: utf-8 -*-
"""normalization.py — TRAIN-only per-fold normalization for MS_SSA_HGCN_STFT_V22.

V2.2 protocol requires all normalization statistics be computed ONLY from the current
fold's TRAIN split. Dev/Test use the train-derived stats (no leakage). Normalizer
provenance is saved with each run.

We z-normalize each frequency bin (STFT feature values) using TRAIN mean/std per bin.
Shape: STFT (53,18,70). Stats computed over the (all clips x time x channels) per bin ->
mean/std of shape (70,), applied elementwise across all positions for that bin.
"""
import numpy as np


def compute_train_stats(stft_array):
    """stft_array: (N,53,18,70). Returns (mean(70,), std(70,)) computed only from this data."""
    a = np.asarray(stft_array, dtype=np.float64)
    # mean/std over all clips, time, channels per freq bin (axis 0,1,2 within bin axis 3 becomes (N*53*18,70) after transpose)
    flat = a.transpose(0, 1, 2, 3).reshape(-1, a.shape[3])
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std[std < 1e-8] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def apply_normalize(stft_array, mean, std):
    a = np.asarray(stft_array, dtype=np.float32)
    return ((a - mean) / std).astype(np.float32)


def save_normalizer(path, mean, std, case_id, fold, train_counts):
    import json, os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    blobs = {"mean": mean.tolist(), "std": std.tolist(), "case_id": case_id,
             "fold": fold, "train_n": int(train_counts), "source": "TRAIN_ONLY"}
    with open(path, 'w') as fh:
        json.dump(blobs, fh)
    return path