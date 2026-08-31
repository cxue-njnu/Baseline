# -*- coding: utf-8 -*-
"""train_v22.py - training/evaluation for MS_SSA_HGCN_STFT_V22 under the V2.2 protocol.

Frozen settings (see configs/ms_ssa_hgcn_v22_seed42.json):
- optimizer Adam (author), lr=1e-3, weight_decay=5e-4
- scheduler StepLR(step_size=20, gamma=0.1) (author)
- epochs ceiling 60, early stopping on DEV AUC patience 8
- loss: CrossEntropyLoss (mean over batch)
- class balance: WeightedRandomSampler over TRAIN only; NO class-weighted loss (no double balancing)
- normalization: TRAIN-only, computed by streaming; checkpoint selection: best DEV AUC; TEST once.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import roc_auc_score

from dataset_v22 import STFTFeatureDataset, stream_train_stats
from folds_v22 import load_fold


def _collate(batch):
    stfts = torch.stack([b[0] for b in batch], dim=0)
    labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    metas = [(b[2], b[3], b[4]) for b in batch]
    return stfts, labels, metas


def _balanced_sampler(labels, generator=None):
    # WeightedRandomSampler(replacement=True) uses an internal generator. If we don't seed one,
    # each process/run resamples differently (non-deterministic batches despite torch.manual_seed).
    # We therefore always hand a manually-seeded Generator for full seed42 reproducibility.
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=2)
    weights = np.array([1.0 / (counts[c] if counts[c] > 0 else 1) for c in labels], dtype=np.float64)
    return WeightedRandomSampler(weights, num_samples=len(labels), replacement=True, generator=generator)


def _auc(all_labels, all_probs):
    if len(set(all_labels)) < 2 or len(all_labels) == 0:
        return 0.5
    return float(roc_auc_score(all_labels, all_probs))


def run_fold(model, cfg, v22_root, fold, feature_lookup, device, out_dir):
    seed = cfg['seed']
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    g = torch.Generator().manual_seed(seed)
    train_rows, dev_rows, test_rows = load_fold(v22_root, fold)
    norm, cache = stream_train_stats(train_rows, feature_lookup)
    tr = STFTFeatureDataset(train_rows, feature_lookup, normalizer=norm, stores=cache)
    de = STFTFeatureDataset(dev_rows, feature_lookup, normalizer=norm, stores=cache)
    te = STFTFeatureDataset(test_rows, feature_lookup, normalizer=norm, stores=cache)
    _smpl = _balanced_sampler([r['label'] for r in train_rows], generator=g)
    tr_loader = DataLoader(tr, batch_size=cfg['batch'], sampler=_smpl, collate_fn=_collate, num_workers=0)
    de_loader = DataLoader(de, batch_size=cfg['batch'], shuffle=False, collate_fn=_collate, num_workers=0)
    te_loader = DataLoader(te, batch_size=cfg['batch'], shuffle=False, collate_fn=_collate, num_workers=0)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=cfg['lr_step'], gamma=cfg['lr_gamma'])

    best_dev = -1.0; best_epoch = -1; best_state = None; patience = 0
    for epoch in range(cfg['epochs']):
        model.train(); tot = 0.0; cnt = 0
        for stfts, labels, _ in tr_loader:
            stfts, labels = stfts.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(stfts), labels)
            loss.backward(); optimizer.step()
            tot += loss.item() * labels.size(0); cnt += labels.size(0)
        dev_auc = _evaluate(model, de_loader, device)
        if dev_auc > best_dev:
            best_dev = dev_auc; best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        scheduler.step()
        if patience >= cfg['early_stop_patience']:
            break

    model.load_state_dict(best_state)
    test_auc, probs, labels = _evaluate(model, te_loader, device, return_probs=True)
    ckpt_path = os.path.join(out_dir, 'seed%s' % seed, 'checkpoints', 'MS_SSA_HGCN_STFT_V22_' + fold + '.pt')
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save({'model_state': best_state, 'best_epoch': best_epoch, 'best_dev_auc': float(best_dev),
                'seed': seed}, ckpt_path)
    return dict(best_epoch=best_epoch, best_dev=float(best_dev), test_auc=float(test_auc),
                test_probs=probs, test_labels=labels, checkpoint=ckpt_path, fold=fold, seed=seed)


def _evaluate(model, loader, device, return_probs=False):
    model.eval(); all_probs = []; all_labels = []
    with torch.no_grad():
        for stfts, labels, _ in loader:
            stfts = stfts.to(device)
            p = torch.softmax(model(stfts), dim=1)[:, 1].detach().cpu().numpy()
            all_probs.extend(p.tolist()); all_labels.extend(labels.numpy().tolist())
    auc = _auc(all_labels, all_probs)
    if return_probs:
        return auc, all_probs, all_labels
    return auc