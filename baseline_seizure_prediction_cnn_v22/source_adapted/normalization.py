# -*- coding: utf-8 -*-
"""normalization.py — TRAIN-only per-fold normalization for the CNN reproduction.

V2.2 protocol requires all normalization statistics be computed ONLY from the current
fold's TRAIN split. Dev/Test use the train-derived stats (no leakage).

We z-normalize each frequency bin over the STFT store (53,18,70) using TRAIN mean/std per
bin (shape (70,)), applied elementwise across time/channel — identical to the baseline
MS_SSA_HGCN_STFT_V22 normalizer.
"""
import numpy as np


def compute_train_stats(stft_array):
    """stft_array: (N,53,18,70). Returns (mean(70,), std(70,)) from this data only.
    Stats are computed over (clip x time x channel) per frequency bin."""
    a = np.asarray(stft_array, dtype=np.float64)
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
